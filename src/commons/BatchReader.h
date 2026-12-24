#ifndef MMSEQS_BATCHREADER_H
#define MMSEQS_BATCHREADER_H

#include <cstddef>
#include <string>
#include <thread>
#include <vector>

enum StorageType { STORAGE_LOCAL_FLASH, STORAGE_LOCAL_DISK, STORAGE_MEMORY, STORAGE_PARALLEL_FS, STORAGE_NFS, STORAGE_UNKNOWN };
StorageType getStorageType(int fd);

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
    void waitForReads();
    void readSync(const std::vector<ReadRequest> &requests);
    static bool preadRequest(const ReadRequest &request, size_t pageSize, int &error);

private:
    void startRead(const std::vector<ReadRequest> &requests, bool callingThreadReads);
    void readWithPread();
    bool retryRead(const ReadRequest &request, int &error);

    int maxInflightRequests;
    std::vector<ReadRequest> splitReadRequests;
    size_t nextSplitReadRequest;
    // errno, -1 for an unexpected end of file
    int readError;
    const char *readErrorFileName;
    std::vector<std::thread> preadThreads;
};

#endif
