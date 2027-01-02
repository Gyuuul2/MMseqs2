#ifndef MMSEQS_NODE_H
#define MMSEQS_NODE_H

#include "IndexTypes.h"
#include "Debug.h"

#include <cstdio>
#include <ctime>
#include <string>
#include <vector>

struct ClusterPair {
    DBKeyType repKey;
    DBKeyType memberKey;

    static bool compareByMember(const ClusterPair &first, const ClusterPair &second) {
        return first.memberKey < second.memberKey;
    }

    static bool compareByRep(const ClusterPair &first, const ClusterPair &second) {
        if (first.repKey != second.repKey) {
            return first.repKey < second.repKey;
        }
        if ((first.memberKey == first.repKey) != (second.memberKey == second.repKey)) {
            return first.memberKey == first.repKey;
        }
        return first.memberKey < second.memberKey;
    }
};

class MMseqsNode {
public:
    static const unsigned int MASTER = 0;

    static unsigned int rank;
    static unsigned int nodeCount;

    static void init();
    static inline bool isMaster() {
        return rank == MASTER;
    }
    // with two or more nodes the master only clusters
    static inline unsigned int getFirstAlignNode() {
        return (nodeCount > 1) ? 1 : 0;
    }

    class WaitWarning {
    public:
        WaitWarning();
        void check(const std::string &what);

    private:
        time_t start;
        size_t nextSeconds;
    };

    static void publishRunFile(const std::string &file, const std::string &content);
    static std::string waitForRunFile(const std::string &file);
    static std::string gatherRunFiles(const std::string &prefix);

    static void checkExchangeFile(const std::string &fileName, size_t size, uint64_t fileNumber, const char *stage, bool mayRewrite);
    static const size_t EXCHANGE_FILE_HEADER_SIZE = 2 * sizeof(uint64_t);
    static FILE *createExchangeFile(const std::string &fileName, uint64_t fileNumber);
    static int tryOpenExchangeFile(const std::string &file, size_t expectedSize, uint64_t fileNumber,
                                   size_t &observedSize, uint64_t &observedFileNumber, int &lastError, int openFlags = 0);
    static int waitForExchangeFile(const std::string &file, size_t size, uint64_t fileNumber);
    static uint64_t getRecordChecksum(const char *data, size_t size);
    static std::string describeExchangeFile(size_t size, size_t observedSize, uint64_t fileNumber, uint64_t observedFileNumber, int error);
    static void checkRecordChecksum(const char *data, size_t size, uint64_t checksum, const char *fileName, size_t fileOffset);

    static std::string barrier(const std::string &file, const std::string &content = "");
    static std::string removeOnceRead(const std::string &file, const std::string &content = "");

    static void printPhaseTime(const std::string &phase, Timer &timer);
    static void printPeakMemory(const std::string &file);
    struct PrintedProgress {
        PrintedProgress() : printedPermille(0), printedSeconds(0) {}
        Timer timer;
        size_t printedPermille;
        double printedSeconds;
    };
    static void printProgress(PrintedProgress &progress, size_t before, size_t after, size_t total);

    // host:device of a directory on local flash, empty otherwise
    static std::string getLocalDevice(const std::string &dir);
    static size_t getSmallestMemoryLimit(const std::string &file, size_t memoryLimit, int threads, const std::string &localDirectory = "", size_t *localNodeCount = NULL);

    struct ExchangeReader {
        ExchangeReader(int fd, const std::string &fileName, size_t pos, size_t end)
            : fd(fd), fileName(fileName), pos(pos), end(end), bufferPos(0), bufferEnd(0), punchEnd(pos) {}
        int fd;
        std::string fileName;
        size_t pos;
        size_t end;
        std::vector<char> buffer;
        size_t bufferPos;
        size_t bufferEnd;
        size_t punchEnd;
    };

    static size_t writeExchangeTable(int fd, const std::string &fileName, const std::vector<size_t> &flushOffsets, size_t columnCount, const std::vector<size_t> &tail, size_t tableOffset);
    static void readExchangeTableColumns(int fd, const std::string &fileName, size_t tableOffset, size_t flushCount, size_t columnBegin, size_t columnEnd, std::vector<size_t> &offsets);
    static void closeExchangeTableFile(FILE *file, const std::string &fileName, const std::vector<size_t> &flushOffsets, size_t columnCount, size_t tableOffset);
    static int openExchangeTableFile(const std::string &fileName, size_t columnBegin, size_t columnEnd, std::vector<size_t> &offsets, size_t *tableOffset = NULL);
    static size_t readExchangeCompressedBlocks(std::vector<ExchangeReader> &readers, const std::vector<std::vector<std::pair<size_t, size_t> > > &readerLengthOffsets, size_t bufferMemory, size_t maxCompressedBlockSize,
                                               size_t bufferBegin, size_t bufferEnd, char *buffer, std::vector<std::pair<size_t, size_t> > *compressedBlocks);
    static void closeExchangeFiles(const std::vector<int> &fds, const std::string &exchange);

    static void removeExchanges(const std::string &db, const std::vector<std::string> &exchanges);
};

#endif
