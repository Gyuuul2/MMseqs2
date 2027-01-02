#ifndef LINFINITYUTIL_H
#define LINFINITYUTIL_H

#include "MMseqsNode.h"

class BatchWriter;
template <typename T> class DBReader;

struct ClusterMember {
    DBKeyType repKey;
    DBKeyType memberKey;
    // offset of its sequence
    size_t offset;

    static bool compareByRep(const ClusterMember &first, const ClusterMember &second) {
        return first.repKey < second.repKey || (first.repKey == second.repKey && first.memberKey < second.memberKey);
    }
};

class LinfinityUtil {
public:
    static std::string getSeedMemberRequestsFileName(const std::string &db, size_t node);
    static std::vector<size_t> setupTargetSplits(DBReader<DBKeyType> &seqDbr, size_t smallestMemoryLimit);
    static void writeMemberSequences(DBReader<DBKeyType> &seqDbr, ClusterPair *pairs, size_t pairCount, const std::vector<size_t> &splitKeyOffsets, BatchWriter &batchWriter,
                                     FILE *file, const std::string &fileName, std::vector<size_t> &flushOffsets, size_t &writtenSize);
    static uint64_t *readRepBits(const std::string &db, const std::vector<size_t> &fileKeyOffsets, size_t firstKey, size_t keyCount);
    static void writeRepBits(const std::string &db, DBReader<DBKeyType> &seqDbr, const uint64_t *bits, size_t firstKey, size_t keyCount);
    static std::vector<size_t> getClusterKeyOffsets(const std::string &barrierFile, const std::string &clu, size_t keyCount);
    static void writeThreadBuffers(BatchWriter &batchWriter, FILE *dataFile, const std::string &dataFileName, FILE *indexFile, const std::string &indexFileName,
                                   std::vector<std::string> &threadBuffers, std::vector<std::vector<uint64_t> > &threadEntries, size_t &dataSize, size_t &indexSize);
    static void closeClusterFiles(FILE *dataFile, const std::string &dataFileName, FILE *indexFile, const std::string &indexFileName, size_t dataSize, size_t indexSize);
    static void writeClustering(const std::string &index, const std::string &exchange, const std::string &clu, const uint64_t *singletonBits, size_t firstKey, size_t keyCount);
    static void reportUnusableLocalTmp(const std::string &reason);
    static std::string checkLocalTmp(const std::string &localTmp, const std::string &dbFile);
};

#endif
