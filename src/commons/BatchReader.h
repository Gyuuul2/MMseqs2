#ifndef MMSEQS_BATCHREADER_H
#define MMSEQS_BATCHREADER_H

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

enum StorageType { STORAGE_LOCAL_FLASH, STORAGE_LOCAL_DISK, STORAGE_MEMORY, STORAGE_PARALLEL_FS, STORAGE_NFS, STORAGE_S3, STORAGE_UNKNOWN };
StorageType getStorageType(int fd);

class BatchReader {
public:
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

    BatchReader(int maxIoThreads, int fd);
    ~BatchReader();

    void readAsync(const std::vector<ReadRequest> &requests, bool callingThreadReads = false);
    void waitForReads();
    void readSync(const std::vector<ReadRequest> &requests);
    static bool preadRequest(const ReadRequest &request, int &error);

private:
    void readWithPread();
    void readBatches();

    int maxThreads;
    std::vector<ReadRequest> splitReadRequests;
    size_t nextSplitReadRequest;
    // errno, -1 for an unexpected end of file
    int readError;
    const char *readErrorFileName;
    // the threads stay for the next reads
    std::vector<std::thread> preadThreads;
    std::mutex readMutex;
    std::condition_variable startCondition;
    std::condition_variable doneCondition;
    size_t startingThreads;
    size_t readingThreads;
    bool isClosing;
};

class BatchWriter {
    struct Buffer;

public:
    struct CopyRequest {
        Buffer *buffer;
        char *destination;
        const char *data;
        size_t size;
    };

    BatchWriter(size_t memorySize, int maxIoThreads, int fd);
    ~BatchWriter();

    void write(int fd, const char *fileName, const char *data, size_t size, size_t fileOffset);
    // write in two steps with parallel copies
    CopyRequest reserve(int fd, const char *fileName, const char *data, size_t size, size_t fileOffset);
    void copy(const CopyRequest &copyRequest);

    void waitForWrites();
    // a writer closes the file after its last write, one file at a time
    void close(FILE *file, const std::string &fileName);
    void remove(const std::string &fileName, const std::vector<std::string> &objectKeys);
    size_t getWrittenSize();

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
    void queueCurrentBuffer();
    bool canCloseFile();
    void writeBuffers(char *joinedWrites);

    size_t bufferSize;
    char *memory;
    size_t allocatedSize;
    std::vector<Buffer> buffers;
    std::vector<Buffer *> freeBuffers;
    std::deque<Buffer *> fullBuffers;
    // bytes left to write by file descriptor
    std::vector<size_t> pendingSizes;
    std::deque<std::pair<FILE *, std::string> > closings;
    size_t activeClosingCount;
    std::deque<std::pair<std::string, std::vector<std::string> > > removals;
    Buffer *currentBuffer;
    bool isClosing;
    std::mutex bufferMutex;
    std::condition_variable freeCondition;
    std::condition_variable fullCondition;
    std::vector<std::thread> writeThreads;
    size_t writtenSize;
};

#endif
