#include "BatchReader.h"
#include "Debug.h"
#include "FastSort.h"
#include "FileUtil.h"
#include "MMseqsNode.h"
#include "S3Client.h"
#include "Util.h"
#include "simd.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <ctime>
#include <fcntl.h>
#include <unistd.h>

#ifdef __linux__
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/vfs.h>
#endif

StorageKind getStorageKind(int fd) {
    if (fd == S3Client::OBJECT_FD || S3Client::isUpload(fd)) {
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

const char *getStorageName(StorageKind storage) {
    switch (storage) {
        case STORAGE_LOCAL_FLASH: return "local flash";
        case STORAGE_LOCAL_DISK: return "a local disk";
        case STORAGE_MEMORY: return "memory";
        case STORAGE_PARALLEL_FS: return "a parallel file system";
        case STORAGE_NFS: return "NFS";
        case STORAGE_S3: return "S3";
        default: return "unknown storage";
    }
}

static int getStorageMaxInflightRequests(StorageKind storage, int maxIoThreads) {
    switch (storage) {
        case STORAGE_PARALLEL_FS: return 128;
        case STORAGE_NFS: return 16;
        case STORAGE_LOCAL_DISK: return 1;
        case STORAGE_LOCAL_FLASH: case STORAGE_MEMORY: case STORAGE_S3: return maxIoThreads;
        default: return 16;
    }
}

BatchReader::BatchReader(int maxIoThreads, int fdToDetectStorage) : nextSplitReadRequest(0), readError(0), readErrorFileName(NULL) {
    storage = getStorageKind(fdToDetectStorage);
    maxInflightRequests = std::max(1, std::min(getStorageMaxInflightRequests(storage, maxIoThreads), maxIoThreads));
}

BatchReader::~BatchReader() {
    waitAsyncRead();
}

void BatchReader::readAsync(const std::vector<ReadRequest> &requests) {
    startRead(requests, false);
}

void BatchReader::readSync(const std::vector<ReadRequest> &requests) {
    startRead(requests, true);
    waitAsyncRead();
}

void BatchReader::waitAsyncRead() {
    readWithPread();
    for (size_t i = 0; i < preadThreads.size(); i++) {
        preadThreads[i].join();
    }
    preadThreads.clear();
    if (readError != 0) {
        Debug(Debug::ERROR) << "Cannot read " << readErrorFileName << ": " << (readError > 0 ? strerror(readError) : "unexpected end of file") << "\n";
        EXIT(EXIT_FAILURE);
    }
}

void BatchReader::startRead(const std::vector<ReadRequest> &requests, bool callingThreadReads) {
    waitAsyncRead();
    splitReadRequests.clear();
    nextSplitReadRequest = 0;
    for (size_t i = 0; i < requests.size(); i++) {
        const ReadRequest &request = requests[i];
        size_t end = request.fileOffset + request.size;
        size_t minEnd = request.fileOffset + request.minSize;
        for (size_t at = request.fileOffset; at < minEnd;) {
            size_t next = std::min((at / MAX_READ_REQUEST_SIZE + 1) * MAX_READ_REQUEST_SIZE, end);
            ReadRequest split = request;
            split.destination += at - request.fileOffset;
            split.fileOffset = at;
            split.size = next - at;
            split.minSize = std::min(next, minEnd) - at;
            splitReadRequests.push_back(split);
            at = next;
        }
    }
    size_t threads = std::min(static_cast<size_t>(maxInflightRequests), splitReadRequests.size());
    for (size_t i = callingThreadReads ? 1 : 0; i < threads; i++) {
        preadThreads.emplace_back(&BatchReader::readWithPread, this);
    }
}

bool BatchReader::preadRequest(const ReadRequest &request, size_t pageSize, int &error) {
    if (request.fd == S3Client::OBJECT_FD) {
        S3Client::read(request.fileName, request.destination, request.fileOffset, request.minSize);
        return true;
    }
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
    size_t pageSize = Util::getPageSize();
    while (__atomic_load_n(&readError, __ATOMIC_RELAXED) == 0) {
        size_t i = __sync_fetch_and_add(&nextSplitReadRequest, 1);
        if (i >= splitReadRequests.size()) {
            return;
        }
        const ReadRequest &request = splitReadRequests[i];
        int error = 0;
        if (preadRequest(request, pageSize, error) == false && retryRead(request, error) == false) {
            if (__sync_bool_compare_and_swap(&readError, 0, error)) {
                readErrorFileName = request.fileName;
            }
            return;
        }
    }
}

bool BatchReader::retryRead(const ReadRequest &request, int &error) {
    time_t failedSince = 0;
    unsigned int attempts = 0;
    while (__atomic_load_n(&readError, __ATOMIC_RELAXED) == 0
           && FileUtil::waitBeforeReadRetry(request.fd, request.fileName, error, (error > 0) ? strerror(error) : "unexpected end of file", failedSince, attempts)) {
        if (preadRequest(request, Util::getPageSize(), error)) {
            return true;
        }
    }
    return false;
}

const size_t BatchReader::MAX_READ_REQUEST_SIZE;
const size_t BatchReader::MAX_INFLIGHT_READ_SIZE;
const size_t BatchWriter::BUFFER_SIZE;
const size_t BatchWriter::STRIPE_SIZE;

BatchWriter::BatchWriter(size_t memorySize, int maxIoThreads, int fdToDetectStorage)
    : bufferSize(std::min(BUFFER_SIZE, std::max(Util::getPageSize(), memorySize / 3 / Util::getPageSize() * Util::getPageSize()))), currentBuffer(NULL), busyBufferCount(0),
      isClosing(false), writtenBytes(0), bufferedFd(-1), directFd(-1) {
    // each thread has a join buffer, threads take at most half
    size_t threads = std::max((size_t) 1, std::min((size_t) std::min(getStorageMaxInflightRequests(getStorageKind(fdToDetectStorage), maxIoThreads), maxIoThreads), memorySize / bufferSize / 2));
    size_t bufferCount = std::max((size_t) 2, memorySize / bufferSize - std::min(memorySize / bufferSize, threads));
    // a page more for O_DIRECT alignment
    size_t joinSize = bufferSize + Util::getPageSize();
    allocatedSize = bufferCount * bufferSize + threads * joinSize;
    memory = (char *) mem_align(Util::getPageSize(), allocatedSize);
    buffers.resize(bufferCount);
    for (size_t i = 0; i < bufferCount; i++) {
        buffers[i].data = memory + i * bufferSize;
        buffers[i].size = 0;
        buffers[i].activeCopyCount = 0;
        freeBuffers.push_back(&buffers[i]);
    }
    for (size_t i = 0; i < threads; i++) {
        writeThreads.emplace_back(&BatchWriter::writeBuffers, this, memory + bufferCount * bufferSize + i * joinSize);
    }
}

BatchWriter::~BatchWriter() {
    waitWrites();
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
    if (directFd >= 0) {
        close(directFd);
    }
}

void BatchWriter::queueCopiedBuffer(Buffer *buffer) {
    if (buffer != currentBuffer && buffer->activeCopyCount == 0) {
        fullBuffers.push_back(buffer);
        fullCondition.notify_one();
    }
}

void BatchWriter::write(int fd, const char *fileName, const char *data, size_t size, size_t fileOffset) {
    for (size_t done = 0; done < size;) {
        std::unique_lock<std::mutex> lock(bufferMutex);
        while (currentBuffer == NULL && freeBuffers.empty()) {
            freeCondition.wait(lock);
        }
        if (currentBuffer == NULL) {
            currentBuffer = freeBuffers.back();
            freeBuffers.pop_back();
            busyBufferCount++;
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
            copySize = (cut > start) ? cut - start : 0;
            if (copySize == 0) {
                queueCopiedBuffer(buffer);
                continue;
            }
        }
        WriteRequest request = { fd, fileName, bufferOffset, copySize, fileOffset + done };
        buffer->writeRequests.push_back(request);
        buffer->size += copySize;
        buffer->activeCopyCount++;
        lock.unlock();
        memcpy(buffer->data + bufferOffset, data + done, copySize);
        lock.lock();
        buffer->activeCopyCount--;
        queueCopiedBuffer(buffer);
        done += copySize;
    }
}

void BatchWriter::waitWrites() {
    std::unique_lock<std::mutex> lock(bufferMutex);
    if (currentBuffer != NULL) {
        Buffer *buffer = currentBuffer;
        currentBuffer = NULL;
        queueCopiedBuffer(buffer);
    }
    while (busyBufferCount != 0) {
        freeCondition.wait(lock);
    }
}

void BatchWriter::setDirectFile(int fd, const std::string &fileName) {
    // O_DIRECT only on local devices
    int newDirectFd = -1;
#ifdef O_DIRECT
    StorageKind storage = getStorageKind(fd);
    if (storage == STORAGE_LOCAL_FLASH || storage == STORAGE_LOCAL_DISK) {
        newDirectFd = ::open(fileName.c_str(), O_WRONLY | O_CLOEXEC | O_DIRECT);
    }
#else
    (void) fileName;
#endif
    std::lock_guard<std::mutex> lock(bufferMutex);
    bufferedFd = (newDirectFd >= 0) ? fd : -1;
    directFd = newDirectFd;
}

size_t BatchWriter::getWrittenBytes() {
    std::lock_guard<std::mutex> lock(bufferMutex);
    return writtenBytes;
}

void BatchWriter::writeBuffers(char *joinedWrites) {
    std::unique_lock<std::mutex> lock(bufferMutex);
    while (true) {
        while (fullBuffers.empty() && isClosing == false) {
            fullCondition.wait(lock);
        }
        if (fullBuffers.empty()) {
            return;
        }
        Buffer *buffer = fullBuffers.front();
        fullBuffers.pop_front();
        int bufferedFd = this->bufferedFd;
        int directFd = this->directFd;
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
            bool isDirect = firstRequest.fd == bufferedFd;
            const char *writeData = buffer->data + firstRequest.bufferOffset;
            if (last > first + 1 || isDirect) {
                // file pages start at page aligned memory
                char *joined = joinedWrites + firstRequest.fileOffset % pageSize;
                for (size_t request = first, joinedPos = 0; request < last; joinedPos += writeRequests[request].size, request++) {
                    memcpy(joined + joinedPos, buffer->data + writeRequests[request].bufferOffset, writeRequests[request].size);
                }
                writeData = joined;
            }
            if (isDirect == false) {
                S3Client::write(firstRequest.fd, firstRequest.fileName, writeData, joinedSize, firstRequest.fileOffset);
                continue;
            }
            // whole pages with O_DIRECT until it fails
            size_t end = firstRequest.fileOffset + joinedSize;
            size_t directStart = std::min((firstRequest.fileOffset + pageSize - 1) / pageSize * pageSize, end);
            size_t directEnd = std::max(end / pageSize * pageSize, directStart);
            size_t directBytes;
            {
                MMseqsNode::IoCall io("pwrite", firstRequest.fileName);
                int writeError;
                directBytes = FileUtil::tryPwriteAll(directFd, writeData + (directStart - firstRequest.fileOffset), directEnd - directStart, directStart, writeError);
            }
            if (directBytes < directEnd - directStart) {
                directEnd = directStart;
                lock.lock();
                this->bufferedFd = (this->bufferedFd == bufferedFd) ? -1 : this->bufferedFd;
                lock.unlock();
                bufferedFd = -1;
            }
            FileUtil::pwriteAll(firstRequest.fd, firstRequest.fileName, writeData, directStart - firstRequest.fileOffset, firstRequest.fileOffset);
            FileUtil::pwriteAll(firstRequest.fd, firstRequest.fileName, writeData + (directEnd - firstRequest.fileOffset), end - directEnd, directEnd);
        }
        writeRequests.clear();
        lock.lock();
        writtenBytes += buffer->size;
        buffer->size = 0;
        freeBuffers.push_back(buffer);
        busyBufferCount--;
        freeCondition.notify_all();
    }
}
