#ifndef MMSEQS_BATCHREADER_H
#define MMSEQS_BATCHREADER_H

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "Timer.h"

#ifdef HAVE_IO_URING
struct io_uring_sqe;
struct io_uring_cqe;
#endif

enum StorageKind { STORAGE_LOCAL_FLASH, STORAGE_LOCAL_DISK, STORAGE_MEMORY, STORAGE_PARALLEL_FS, STORAGE_NFS, STORAGE_S3, STORAGE_UNKNOWN };
StorageKind getStorageKind(int fd);
const char *getStorageName(StorageKind storage);

class BatchReader {
public:
    // reads are split at multiples of MAX_READ_REQUEST_SIZE
    static const size_t MAX_READ_REQUEST_SIZE = 16 * 1024 * 1024;
    // 64 requests if unaligned, the smallest ring
    static const size_t MAX_INFLIGHT_READ_SIZE = 63 * MAX_READ_REQUEST_SIZE;

    struct ReadRequest {
        int fileToRead;
        const char *fileName;
        char *destination;
        size_t fileOffset;
        size_t bytesToRead;
        size_t minBytesToRead;
    };

    BatchReader(int maxIoThreads, int fdToDetectStorage);
    ~BatchReader();

    // with io_uring, the thread calling readAsync must call waitAsyncRead
    void readAsync(const std::vector<ReadRequest> &requests);
    void waitAsyncRead();
    void readSync(const std::vector<ReadRequest> &requests);
    // one request from S3 or with pread, false and error set if a pread fails
    static bool preadRequest(const ReadRequest &request, size_t pageSize, int &error);

    StorageKind getStorage() const {
        return storage;
    }
    int getMaxInflightRequests() const {
        return maxInflightRequests;
    }
    bool usesIoUring() const {
#ifdef HAVE_IO_URING
        return ringFd >= 0;
#else
        return false;
#endif
    }
    double getWaitSeconds() const {
        return waitSeconds;
    }

private:
    void startRead(const std::vector<ReadRequest> &requests, bool callingThreadReads);
    void readWithPread();
    bool retryRead(const ReadRequest &request, int &error);

    StorageKind storage;
    int maxInflightRequests;
    std::vector<ReadRequest> splitReadRequests;
    size_t nextSplitReadRequest;
    // errno, -1 for an unexpected end of file
    int readError;
    const char *readErrorFileName;
    double waitSeconds;
    std::vector<std::thread> preadThreads;
#ifdef HAVE_IO_URING
    void readWithRing(bool waitForAll);

    std::thread ringThread;
    int ringFd;
    bool isRingWorkerCountLimited;
    unsigned int inflightReadRequestCount;
    unsigned int inflightReadLimit;
    std::vector<ReadRequest> failedReadRequests;
    int failedReadError;
    const char *failedReadFileName;
    char *ring;
    size_t ringSize;
    io_uring_sqe *sqes;
    size_t sqeSize;
    unsigned int *sqHead;
    unsigned int *sqTail;
    unsigned int sqMask;
    unsigned int *cqHead;
    unsigned int *cqTail;
    unsigned int cqMask;
    io_uring_cqe *cqes;
#endif
};

class BatchWriter {
public:
    BatchWriter(size_t memorySize, int maxIoThreads, int fdToDetectStorage);
    ~BatchWriter();

    void write(int fd, const char *fileName, const char *data, size_t size, size_t fileOffset);
    // whole pages of later writes to fd go through fileName opened again with O_DIRECT, if fd is on a local device
    void setDirectFile(int fd, const std::string &fileName);
    // no caller may be in write
    void waitWrites();
    // waiting callers or write threads call report about every reportSeconds, waitWrites at the end
    void setReport(const std::function<void(size_t)> &report, double reportSeconds);
    // seconds with a caller waiting for a buffer or in waitWrites
    double getWaitSeconds() const {
        return waitSeconds;
    }

private:
    static const size_t BUFFER_SIZE = 64 * 1024 * 1024;
    // buffers end at a multiple of a common Lustre stripe size where they can
    static const size_t STRIPE_SIZE = 4 * 1024 * 1024;
    struct WriteRequest {
        int fd;
        const char *fileName;
        size_t bufferOffset;
        size_t size;
        size_t fileOffset;

        static bool compareByFile(const WriteRequest &first, const WriteRequest &second) {
            return first.fd < second.fd || (first.fd == second.fd && first.fileOffset < second.fileOffset);
        }
    };
    struct Buffer {
        char *data;
        size_t size;
        size_t activeCopyCount;
        std::vector<WriteRequest> writeRequests;
    };
    void queueCopiedBuffer(Buffer *buffer);
    void writeBuffers(char *joinedWrites);
    void wait(std::unique_lock<std::mutex> &lock);
    void reportIfDue(std::unique_lock<std::mutex> &lock, bool isDue);

    const size_t bufferSize;
    char *memory;
    size_t allocatedSize;
    std::vector<Buffer> buffers;
    std::vector<Buffer *> freeBuffers;
    std::deque<Buffer *> fullBuffers;
    Buffer *currentBuffer;
    size_t busyBufferCount;
    bool isClosing;
    std::mutex bufferMutex;
    std::condition_variable freeCondition;
    std::condition_variable fullCondition;
    std::vector<std::thread> writeThreads;
    size_t writtenBytes;
    std::function<void(size_t)> report;
    double reportSeconds;
    Timer reportTimer;
    bool isReporting;
    size_t waitingCount;
    double waitSeconds;
    Timer waitTimer;
    int bufferedFd;
    int directFd;
};

#endif
