#ifndef MMSEQS_BATCHREADER_H
#define MMSEQS_BATCHREADER_H

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

enum StorageKind { STORAGE_LOCAL_FLASH, STORAGE_LOCAL_DISK, STORAGE_MEMORY, STORAGE_PARALLEL_FS, STORAGE_NFS, STORAGE_S3, STORAGE_UNKNOWN };
StorageKind getStorageKind(int fd);
const char *getStorageName(StorageKind storage);

class BatchReader {
public:
    // reads are split at multiples of MAX_READ_REQUEST_SIZE
    static const size_t MAX_READ_REQUEST_SIZE = 16 * 1024 * 1024;
    // 64 requests if unaligned
    static const size_t MAX_INFLIGHT_READ_SIZE = 63 * MAX_READ_REQUEST_SIZE;

    struct ReadRequest {
        int fd;
        const char *fileName;
        char *destination;
        size_t fileOffset;
        size_t size;
        size_t minSize;
    };

    BatchReader(int maxIoThreads, int fdToDetectStorage);
    ~BatchReader();

    void readAsync(const std::vector<ReadRequest> &requests);
    void waitAsyncRead();
    void readSync(const std::vector<ReadRequest> &requests);
    static bool preadRequest(const ReadRequest &request, size_t pageSize, int &error);

    StorageKind getStorage() const {
        return storage;
    }
    int getMaxInflightRequests() const {
        return maxInflightRequests;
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
    std::vector<std::thread> preadThreads;
};

class BatchWriter {
public:
    BatchWriter(size_t memorySize, int maxIoThreads, int fdToDetectStorage);
    ~BatchWriter();

    void write(int fd, const char *fileName, const char *data, size_t size, size_t fileOffset);
    // O_DIRECT on local devices
    void setDirectFile(int fd, const std::string &fileName);
    // no caller may be in write
    void waitWrites();
    size_t getWrittenBytes();

private:
    static const size_t BUFFER_SIZE = 64 * 1024 * 1024;
    // common Lustre stripe size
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
    int bufferedFd;
    int directFd;
};

#endif
