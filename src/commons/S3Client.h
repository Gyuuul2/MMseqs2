#ifndef MMSEQS_S3CLIENT_H
#define MMSEQS_S3CLIENT_H

#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

class Parameters;

class S3Client {
public:
    // openFile gives S3 files smaller fds
    static const int OBJECT_FD = -2;
    static const size_t SEGMENT_SIZE = 64 * 1024 * 1024;

    static bool isEnabled() {
        return enabled;
    }
    static void init(const Parameters &par, bool needLocalTmp = true);

    // small files name the size
    static FILE *createFile(const std::string &fileName);
    static void closeFile(FILE *file, const std::string &fileName);
    static int openFile(const std::string &fileName, int flags, size_t *size = NULL);
    static void removeFile(const std::string &fileName);

    // objects without small files
    static FILE *createTmpFile(const std::string &fileName);
    static size_t closeTmpFile(FILE *file, const std::string &fileName);
    static bool isUpload(int fd);
    static size_t getMaxStagingSize();
    static void write(int fd, const char *fileName, const char *data, size_t size, size_t offset);
    static void addHole(int fd, size_t offset, size_t size);
    // one segment of a file in memory
    static void writeSegment(const std::string &fileName, const char *data, size_t size, size_t segment);

    static void read(const std::string &fileName, char *destination, size_t offset, size_t size);
    static void addSegmentObjectKeys(std::vector<std::string> &objectKeys, const std::string &fileName, size_t size);
    static void removeObjects(const std::vector<std::string> &objectKeys);
    static size_t getMaxCleanupHandles();
    // removeObjects leaves the remaining objects
    static void stopRemoving();
    static void removeFiles(const std::string &fileNamePrefix);

private:
    static bool enabled;
};

#endif
