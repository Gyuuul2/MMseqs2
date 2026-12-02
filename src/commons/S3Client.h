#ifndef MMSEQS_S3CLIENT_H
#define MMSEQS_S3CLIENT_H

#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

// a file is a set of write-once segment objects below --s3-tmp, keyed by its real path
class S3Client {
public:
    // fd of a file in S3
    static const int OBJECT_FD = -2;
    static const size_t SEGMENT_SIZE = 64 * 1024 * 1024;

    static bool isEnabled() {
        return enabled;
    }
    static void init(const std::string &uri, const std::string &stagingDirectory, int threads);

    // one staging file per segment in stagingDirectory, deleted at once; a segment goes up when its bytes are written or holes
    static FILE *createUpload(const std::string &fileName);
    static bool isUpload(int fd);
    // segment 0 and a partly written segment of each open upload, and three segments per writing thread
    static size_t getMaxStagingSize();
    // pwrite to fd, or to the staging files of an upload
    static void write(int fd, const char *fileName, const char *data, size_t size, size_t offset);
    static void addHole(int fd, size_t offset, size_t size);
    // uploads the other segments and closes the file
    static void finishUpload(FILE *file);

    static void read(const std::string &fileName, char *destination, size_t offset, size_t size);
    // the segments of fileName that lie wholly in [offset, offset + size), the last one ends at fileSize
    static void addSegmentKeys(std::vector<std::string> &keys, const std::string &fileName, size_t offset, size_t size, size_t fileSize);
    // a failure leaves objects behind and only warns
    static void removeObjects(const std::vector<std::string> &keys);
    // every segment of the files whose names start with fileNamePrefix
    static void removeFiles(const std::string &fileNamePrefix);

    // the node log gets the transfers since the last call
    static void startPhase(const std::string &phase);

private:
    static bool enabled;
};

#endif
