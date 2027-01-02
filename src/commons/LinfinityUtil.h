#ifndef LINFINITYUTIL_H
#define LINFINITYUTIL_H

#include "MMseqsNode.h"

class BatchWriter;
template <typename T> class DBReader;

class LinfinityUtil {
public:
    static void writeRepBits(const std::string &db, DBReader<DBKeyType> &seqDbr, const uint64_t *bits, size_t firstKey, size_t keyCount);
    static void writeThreadBuffers(BatchWriter &batchWriter, FILE *dataFile, const std::string &dataFileName, FILE *indexFile, const std::string &indexFileName,
                                   std::vector<std::string> &threadBuffers, std::vector<std::vector<uint64_t> > &threadEntries, size_t &dataSize, size_t &indexSize);
    static void closeClusterFiles(FILE *dataFile, const std::string &dataFileName, FILE *indexFile, const std::string &indexFileName, size_t dataSize, size_t indexSize);
    static void reportUnusableLocalTmp(const std::string &reason);
    static std::string checkLocalTmp(const std::string &localTmp, const std::string &dbFile);
};

#endif
