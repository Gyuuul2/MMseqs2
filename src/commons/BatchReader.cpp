#include "BatchReader.h"
#include "Debug.h"
#include "FastSort.h"
#include "FileUtil.h"
#include "S3Client.h"
#include "Util.h"
#include "simd.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <ctime>
#include <unistd.h>

#ifdef __linux__
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/vfs.h>
#endif

StorageType getStorageType(int fd) {
    if (fd <= S3Client::OBJECT_FD || S3Client::isUpload(fd)) {
        return STORAGE_S3;
    }
#ifdef __linux__
    struct statfs fs;
    if (fstatfs(fd, &fs) != 0) {
        return STORAGE_UNKNOWN;
    }
    // GPFS, Lustre | NFS | tmpfs | ext2/3/4, xfs, btrfs, f2fs, zfs, overlayfs
    switch (static_cast<unsigned int>(fs.f_type)) {
        case 0x47504653: case 0x0BD00BD0:
            return STORAGE_PARALLEL_FS;
        case 0x6969:
            return STORAGE_NFS;
        case 0x01021994:
            return STORAGE_MEMORY;
        case 0xEF53: case 0x58465342: case 0x9123683E: case 0xF2F52010: case 0x2FC12FC1: case 0x794C7630:
            break;
        default:
            return STORAGE_UNKNOWN;
    }
    struct stat st;
    if (fstat(fd, &st) == 0) {
        const char *queues[] = { "queue", "../queue" };
        for (size_t i = 0; i < 2; i++) {
            char path[64];
            snprintf(path, sizeof(path), "/sys/dev/block/%u:%u/%s/rotational", major(st.st_dev), minor(st.st_dev), queues[i]);
            FILE *file = fopen(path, "r");
            if (file != NULL) {
                int rotational = fgetc(file);
                fclose(file);
                return (rotational == '1') ? STORAGE_LOCAL_DISK : STORAGE_LOCAL_FLASH;
            }
        }
    }
#endif
    return STORAGE_LOCAL_FLASH;
}

static int getStorageThreads(StorageType storage, int maxIoThreads) {
    switch (storage) {
        case STORAGE_LOCAL_FLASH: case STORAGE_MEMORY: case STORAGE_S3: return maxIoThreads;
        case STORAGE_PARALLEL_FS: return std::min(128, maxIoThreads);
        case STORAGE_LOCAL_DISK: return 1;
        default: return std::min(16, maxIoThreads);
    }
}

BatchReader::BatchReader(int maxIoThreads, int fd)
    : nextSplitReadRequest(0), readError(0), readErrorFileName(NULL), startingThreads(0), readingThreads(0), isClosing(false) {
    maxThreads = std::max(1, getStorageThreads(getStorageType(fd), maxIoThreads));
}

BatchReader::~BatchReader() {
    waitForReads();
    {
        std::lock_guard<std::mutex> lock(readMutex);
        isClosing = true;
    }
    startCondition.notify_all();
    for (size_t i = 0; i < preadThreads.size(); i++) {
        preadThreads[i].join();
    }
}

void BatchReader::readSync(const std::vector<ReadRequest> &requests) {
    readAsync(requests, true);
    waitForReads();
}

void BatchReader::waitForReads() {
    readWithPread();
    {
        std::unique_lock<std::mutex> lock(readMutex);
        // no request is left for threads that did not start
        startingThreads = 0;
        while (readingThreads > 0) {
            doneCondition.wait(lock);
        }
    }
    if (readError != 0) {
        Debug(Debug::ERROR) << "Cannot read " << readErrorFileName << ": " << (readError > 0 ? strerror(readError) : "unexpected end of file") << "\n";
        EXIT(EXIT_FAILURE);
    }
}

void BatchReader::readAsync(const std::vector<ReadRequest> &requests, bool callingThreadReads) {
    waitForReads();
    splitReadRequests.clear();
    nextSplitReadRequest = 0;
    size_t objectSize = 0;
    for (size_t i = 0; i < requests.size(); i++) {
        objectSize += (requests[i].fd <= S3Client::OBJECT_FD) ? requests[i].minSize : 0;
    }
    // little data is read in smaller parts, each has a connection
    const size_t minObjectRequestSize = MAX_READ_REQUEST_SIZE / 2;
    const size_t objectRequestSize = (objectSize / minObjectRequestSize <= static_cast<size_t>(maxThreads)) ? minObjectRequestSize : MAX_READ_REQUEST_SIZE;
    for (size_t i = 0; i < requests.size(); i++) {
        const ReadRequest &request = requests[i];
        const size_t requestSize = (request.fd <= S3Client::OBJECT_FD) ? objectRequestSize : MAX_READ_REQUEST_SIZE;
        size_t end = request.fileOffset + request.size;
        size_t minEnd = request.fileOffset + request.minSize;
        for (size_t at = request.fileOffset; at < minEnd;) {
            size_t next = std::min((at / requestSize + 1) * requestSize, end);
            // read a short rest with the last part
            if (request.fd < S3Client::OBJECT_FD && minEnd < next + MAX_READ_REQUEST_SIZE / 16) {
                next = end;
            }
            ReadRequest split = request;
            split.destination += at - request.fileOffset;
            split.fileOffset = at;
            split.size = next - at;
            split.minSize = std::min(next, minEnd) - at;
            splitReadRequests.push_back(split);
            at = next;
        }
    }
    size_t threads = std::min(static_cast<size_t>(maxThreads), splitReadRequests.size());
    threads -= (callingThreadReads && threads > 0) ? 1 : 0;
    std::lock_guard<std::mutex> lock(readMutex);
    while (preadThreads.size() < threads) {
        preadThreads.emplace_back(&BatchReader::readBatches, this);
    }
    startingThreads = threads;
    for (size_t i = 0; i < threads; i++) {
        startCondition.notify_one();
    }
}

void BatchReader::readBatches() {
    std::unique_lock<std::mutex> lock(readMutex);
    while (true) {
        while (startingThreads == 0 && isClosing == false) {
            startCondition.wait(lock);
        }
        if (startingThreads == 0) {
            return;
        }
        startingThreads--;
        readingThreads++;
        lock.unlock();
        readWithPread();
        lock.lock();
        readingThreads--;
        if (readingThreads == 0) {
            doneCondition.notify_all();
        }
    }
}

bool BatchReader::preadRequest(const ReadRequest &request, int &error) {
    if (request.fd <= S3Client::OBJECT_FD) {
        S3Client::read(request.fileName, request.destination, request.fileOffset, request.minSize);
        return true;
    }
    size_t pageSize = Util::getPageSize();
    for (size_t done = 0; done < request.minSize;) {
        ssize_t count = pread(request.fd, request.destination + done, request.size - done, request.fileOffset + done);
        if (count < 0 && errno == EINTR) {
            continue;
        }
        if (count < static_cast<ssize_t>(std::min(pageSize, request.minSize - done))) {
            error = (count < 0) ? errno : -1;
            return false;
        }
        done += count;
        if (done < request.minSize) {
            done -= done % pageSize;
        }
    }
    return true;
}

void BatchReader::readWithPread() {
    while (__atomic_load_n(&readError, __ATOMIC_RELAXED) == 0) {
        size_t i = __sync_fetch_and_add(&nextSplitReadRequest, 1);
        if (i >= splitReadRequests.size()) {
            return;
        }
        const ReadRequest &request = splitReadRequests[i];
        int error = 0;
        time_t failedSince = 0;
        unsigned int attempts = 0;
        while (preadRequest(request, error) == false) {
            if (__atomic_load_n(&readError, __ATOMIC_RELAXED) != 0
                || FileUtil::waitBeforePreadRetry(request.fd, request.fileName, error, (error > 0) ? strerror(error) : "unexpected end of file", failedSince, attempts) == false) {
                if (__sync_bool_compare_and_swap(&readError, 0, error)) {
                    readErrorFileName = request.fileName;
                }
                return;
            }
        }
    }
}

const size_t BatchReader::MAX_READ_REQUEST_SIZE;
const size_t BatchReader::MAX_INFLIGHT_READ_SIZE;
const size_t BatchWriter::BUFFER_SIZE;
const size_t BatchWriter::STRIPE_SIZE;

BatchWriter::BatchWriter(size_t memorySize, int maxIoThreads, int fd)
    : activeClosingCount(0), currentBuffer(NULL), isClosing(false), writtenSize(0) {

    size_t threads = std::max((size_t) 1, std::min(static_cast<size_t>(getStorageThreads(getStorageType(fd), maxIoThreads)), memorySize / STRIPE_SIZE / 2));
    // little memory gives smaller buffers, not fewer writers
    bufferSize = std::min(BUFFER_SIZE, memorySize / std::max((size_t) 3, 2 * threads) / Util::getPageSize() * Util::getPageSize());
    size_t bufferCount = memorySize / bufferSize - threads;
    // a page more for O_DIRECT alignment
    size_t joinSize = bufferSize + Util::getPageSize();
    allocatedSize = bufferCount * bufferSize + threads * joinSize;
    memory = (char *) mem_align(Util::getPageSize(), allocatedSize);
    buffers.resize(bufferCount);
    for (size_t i = 0; i < bufferCount; i++) {
        buffers[i].data = memory + i * bufferSize;
        freeBuffers.push_back(&buffers[i]);
    }
    for (size_t i = 0; i < threads; i++) {
        writeThreads.emplace_back(&BatchWriter::writeBuffers, this, memory + bufferCount * bufferSize + i * joinSize);
    }
}

BatchWriter::~BatchWriter() {
    waitForWrites();
    {
        std::lock_guard<std::mutex> lock(bufferMutex);
        isClosing = true;
    }
    fullCondition.notify_all();
    for (size_t i = 0; i < writeThreads.size(); i++) {
        writeThreads[i].join();
    }
    Util::releasePages(memory, allocatedSize);
    free(memory);
}

void BatchWriter::queueCopiedBuffer(Buffer *buffer) {
    if (buffer != currentBuffer && buffer->activeCopyCount == 0) {
        fullBuffers.push_back(buffer);
        fullCondition.notify_one();
    }
}

void BatchWriter::queueCurrentBuffer() {
    if (currentBuffer != NULL) {
        Buffer *buffer = currentBuffer;
        currentBuffer = NULL;
        queueCopiedBuffer(buffer);
    }
}

bool BatchWriter::canCloseFile() {
    if (closings.empty()) {
        return false;
    }
    const size_t fd = fileno(closings.front().first);
    return fd >= pendingSizes.size() || pendingSizes[fd] == 0;
}

void BatchWriter::write(int fd, const char *fileName, const char *data, size_t size, size_t fileOffset) {
    copy(reserve(fd, fileName, data, size, fileOffset));
}

BatchWriter::CopyRequest BatchWriter::reserve(int fd, const char *fileName, const char *data, size_t size, size_t fileOffset) {
    CopyRequest copyRequest = { NULL, NULL, NULL, 0 };
    for (size_t done = 0; done < size;) {
        std::unique_lock<std::mutex> lock(bufferMutex);
        while (currentBuffer == NULL && freeBuffers.empty()) {
            freeCondition.wait(lock);
        }
        if (currentBuffer == NULL) {
            currentBuffer = freeBuffers.back();
            freeBuffers.pop_back();
        }
        Buffer *buffer = currentBuffer;
        size_t bufferOffset = buffer->size;
        size_t copySize = size - done;
        if (copySize >= bufferSize - bufferOffset) {
            currentBuffer = NULL;
        }
        if (copySize > bufferSize - bufferOffset) {
            // end the buffer at a stripe or page boundary
            size_t start = fileOffset + done;
            size_t end = start + bufferSize - bufferOffset;
            size_t cut = end - end % STRIPE_SIZE;
            if (cut < start + (end - start) / 2) {
                cut = end - end % Util::getPageSize();
            }
            // an object is written at once
            copySize = (cut > start && fd != S3Client::OBJECT_FD) ? cut - start : 0;
            if (copySize == 0) {
                queueCopiedBuffer(buffer);
                continue;
            }
        }
        WriteRequest request = { fd, fileName, bufferOffset, copySize, fileOffset + done };
        buffer->writeRequests.push_back(request);
        if (fd >= 0) {
            pendingSizes.resize(std::max(pendingSizes.size(), static_cast<size_t>(fd) + 1), 0);
            pendingSizes[fd] += copySize;
        }
        buffer->size += copySize;
        buffer->activeCopyCount++;
        lock.unlock();
        copyRequest = { buffer, buffer->data + bufferOffset, data + done, copySize };
        done += copySize;
        // the caller copies the last part
        if (done < size) {
            copy(copyRequest);
        }
    }
    return copyRequest;
}

void BatchWriter::copy(const CopyRequest &copyRequest) {
    if (copyRequest.size == 0) {
        return;
    }
    memcpy(copyRequest.destination, copyRequest.data, copyRequest.size);
    std::lock_guard<std::mutex> lock(bufferMutex);
    copyRequest.buffer->activeCopyCount--;
    queueCopiedBuffer(copyRequest.buffer);
}

void BatchWriter::waitForWrites() {
    std::unique_lock<std::mutex> lock(bufferMutex);
    queueCurrentBuffer();
    while (freeBuffers.size() != buffers.size() || activeClosingCount > 0) {
        freeCondition.wait(lock);
    }
}

void BatchWriter::close(FILE *file, const std::string &fileName) {
    std::unique_lock<std::mutex> lock(bufferMutex);
    queueCurrentBuffer();
    while (activeClosingCount > 0) {
        freeCondition.wait(lock);
    }
    closings.push_back(std::make_pair(file, fileName));
    activeClosingCount++;
    fullCondition.notify_one();
}

void BatchWriter::remove(const std::string &fileName, const std::vector<std::string> &objectKeys) {
    std::lock_guard<std::mutex> lock(bufferMutex);
    removals.emplace_back(fileName, objectKeys);
    fullCondition.notify_one();
}

size_t BatchWriter::getWrittenSize() {
    std::lock_guard<std::mutex> lock(bufferMutex);
    return writtenSize;
}

void BatchWriter::writeBuffers(char *joinedWrites) {
    std::unique_lock<std::mutex> lock(bufferMutex);
    while (true) {
        while (fullBuffers.empty() && canCloseFile() == false && removals.empty()) {
            if (isClosing) {
                return;
            }
            fullCondition.wait(lock);
        }
        if (canCloseFile()) {
            std::pair<FILE *, std::string> closing = closings.front();
            closings.pop_front();
            lock.unlock();
            S3Client::closeTmpFile(closing.first, closing.second);
            lock.lock();
            activeClosingCount--;
            freeCondition.notify_all();
            continue;
        }
        if (fullBuffers.empty()) {
            std::pair<std::string, std::vector<std::string> > removal;
            removal.swap(removals.front());
            removals.pop_front();
            lock.unlock();
            if (removal.second.empty()) {
                S3Client::removeFile(removal.first);
            } else {
                S3Client::removeObjects(removal.second);
            }
            lock.lock();
            continue;
        }
        Buffer *buffer = fullBuffers.front();
        fullBuffers.pop_front();
        lock.unlock();
        std::vector<WriteRequest> &writeRequests = buffer->writeRequests;
        SORT_SERIAL(writeRequests.begin(), writeRequests.end(), WriteRequest::compareByFile);
        size_t pageSize = Util::getPageSize();
        // join consecutive writes
        for (size_t first = 0, last = 0; first < writeRequests.size(); first = last) {
            size_t joinedSize = 0;
            for (last = first; last < writeRequests.size() && writeRequests[last].fd == writeRequests[first].fd && writeRequests[last].fileOffset == writeRequests[first].fileOffset + joinedSize; last++) {
                joinedSize += writeRequests[last].size;
            }
            const WriteRequest &firstRequest = writeRequests[first];
            const char *writeData = buffer->data + firstRequest.bufferOffset;
            if (last > first + 1) {
                // file pages start at page aligned memory
                char *joined = joinedWrites + firstRequest.fileOffset % pageSize;
                for (size_t request = first, joinedPos = 0; request < last; joinedPos += writeRequests[request].size, request++) {
                    memcpy(joined + joinedPos, buffer->data + writeRequests[request].bufferOffset, writeRequests[request].size);
                }
                writeData = joined;
            }
            S3Client::write(firstRequest.fd, firstRequest.fileName, writeData, joinedSize, firstRequest.fileOffset);
        }
        lock.lock();
        for (size_t i = 0; i < writeRequests.size(); i++) {
            if (writeRequests[i].fd >= 0) {
                pendingSizes[writeRequests[i].fd] -= writeRequests[i].size;
            }
        }
        writeRequests.clear();
        writtenSize += buffer->size;
        buffer->size = 0;
        freeBuffers.push_back(buffer);
        freeCondition.notify_all();
    }
}
