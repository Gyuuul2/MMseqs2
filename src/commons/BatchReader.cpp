#include "BatchReader.h"
#include "Debug.h"
#include "FileUtil.h"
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

StorageType getStorageType(int fd) {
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

static int getStorageMaxInflightRequests(StorageType storage, int maxIoThreads) {
    switch (storage) {
        case STORAGE_PARALLEL_FS: return 128;
        case STORAGE_NFS: return 16;
        case STORAGE_LOCAL_DISK: return 1;
        case STORAGE_LOCAL_FLASH: case STORAGE_MEMORY: return maxIoThreads;
        default: return 16;
    }
}

BatchReader::BatchReader(int maxIoThreads, int fdToDetectStorage) : nextSplitReadRequest(0), readError(0), readErrorFileName(NULL) {
    maxInflightRequests = std::max(1, std::min(getStorageMaxInflightRequests(getStorageType(fdToDetectStorage), maxIoThreads), maxIoThreads));
}

BatchReader::~BatchReader() {
    waitForReads();
}

void BatchReader::readAsync(const std::vector<ReadRequest> &requests) {
    startRead(requests, false);
}

void BatchReader::readSync(const std::vector<ReadRequest> &requests) {
    startRead(requests, true);
    waitForReads();
}

void BatchReader::waitForReads() {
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
    waitForReads();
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
