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
    static bool republishRunFile(const std::string &file);
    static std::string waitForRunFile(const std::string &file);
    static std::string gatherRunFiles(const std::string &prefix, unsigned int firstNode = MASTER);

    struct ProgressFile {
        ProgressFile() : fd(-1), invalidSince(0), invalidAttempts(0) {}
        ProgressFile(const ProgressFile &) = delete;
        ProgressFile &operator=(const ProgressFile &) = delete;
        ~ProgressFile();
        void publish(const std::string &content);
        bool read(std::string &content);
        size_t read(char *data, size_t size, size_t offset);

        std::string file;
        int fd;
        std::vector<char> buffer;
        time_t invalidSince;
        unsigned int invalidAttempts;
    };

    static void checkExchangeFile(const std::string &fileName, size_t size, uint64_t fileNumber, const char *stage, bool mayRewrite);
    static size_t readExchangeIndexLines(ProgressFile &index, size_t firstLine, size_t wordsPerLine, std::vector<uint64_t> &lines);
    static const size_t EXCHANGE_FILE_HEADER_SIZE = 2 * sizeof(uint64_t);
    static FILE *createExchangeFile(const std::string &fileName, uint64_t fileNumber);
    static void writeExchangeFile(const std::string &fileName, uint64_t fileNumber, const char *data, size_t size, const std::string &indexFile,
                                  const std::vector<uint64_t> &line);
    static void republishExchangeIndex(const std::string &indexFile, size_t wordsPerLine, std::vector<uint64_t> &lines);
    static int tryOpenExchangeFile(const std::string &file, size_t expectedSize, uint64_t fileNumber,
                                   size_t &observedSize, uint64_t &observedFileNumber, int &lastError, int openFlags = 0, uint64_t magic = 0);
    // without a magic the file is of this run
    static int waitForExchangeFile(const std::string &file, size_t size, uint64_t fileNumber, uint64_t magic = 0);
    static uint64_t getRecordChecksum(const char *data, size_t size);
    static std::string describeExchangeFile(size_t size, size_t observedSize, uint64_t fileNumber, uint64_t observedFileNumber, int error);
    static void checkRecordChecksum(const char *data, size_t size, uint64_t checksum, const char *fileName, size_t fileOffset);

    static std::string barrier(const std::string &file, const std::string &content = "", unsigned int firstNode = MASTER);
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
        ExchangeReader(int fd, const std::string &fileName, size_t pos, size_t end, char *ownRecords = NULL)
            : fd(fd), fileName(fileName), pos(pos), end(end), bufferPos(0), bufferEnd(0), recordEnd(0), lastRecord(0), ownRecords(ownRecords), punchEnd(pos),
              encodedPos(0), encodedEnd(0), prevPair() {}
        int fd;
        std::string fileName;
        size_t pos;
        size_t end;
        std::vector<char> buffer;
        size_t bufferPos;
        size_t bufferEnd;
        size_t recordEnd;
        size_t lastRecord;
        char *ownRecords;
        size_t punchEnd;
        std::vector<char> encoded;
        size_t encodedPos;
        size_t encodedEnd;
        ClusterPair prevPair;
    };

    // cutOffsets become encoded offsets
    static void writeExchangeRecords(const char *records, const std::vector<size_t> &threadOffsets, std::vector<size_t> &cutOffsets, size_t skipBegin, size_t skipEnd,
                                     bool isClusterPair, bool (*compare)(const ClusterPair &, const ClusterPair &), FILE *file, const std::string &fileName, size_t fileOffset);

    static size_t writeExchangeTable(int fd, const std::string &fileName, const std::vector<size_t> &flushOffsets, size_t columnCount, const std::vector<size_t> &tail, size_t tableOffset);
    static void readExchangeTableColumns(int fd, const std::string &fileName, size_t tableOffset, size_t flushCount, size_t columnBegin, size_t columnEnd, std::vector<size_t> &offsets);
    static void closeExchangeTableFile(FILE *file, const std::string &fileName, const std::vector<size_t> &flushOffsets, size_t columnCount, size_t tableOffset);
    static int openExchangeTableFile(const std::string &fileName, size_t columnBegin, size_t columnEnd, std::vector<size_t> &offsets, size_t *tableOffset = NULL);
    static void addExchangeFlush(std::vector<size_t> &flushOffsets, size_t &writtenSize, const std::vector<size_t> &nodeOffsets);
    static void keepOwnExchangeRecords(const std::string &exchange, const char *records, size_t size);
    static std::string closeExchange(FILE *file, const std::string &fileName, const std::string &indexFile, const std::vector<size_t> &flushOffsets);
    static void openExchange(const std::string &index, const std::string &exchange, std::vector<ExchangeReader> &readers, std::vector<int> &fds);
    static size_t readExchangeRecordsUpTo(std::vector<ExchangeReader> &readers, size_t bufferMemory,
                                          bool (*compare)(const ClusterPair &, const ClusterPair &), const ClusterPair &last,
                                          std::vector<char> &records, std::vector<size_t> *recordOffsets);
    static size_t readExchangeCompressedBlocks(std::vector<ExchangeReader> &readers, const std::vector<std::vector<std::pair<size_t, size_t> > > &readerLengthOffsets, size_t bufferMemory, size_t maxCompressedBlockSize,
                                               size_t bufferBegin, size_t bufferEnd, char *buffer, std::vector<std::pair<size_t, size_t> > *compressedBlocks);
    static void closeExchangeFiles(const std::vector<int> &fds, const std::string &exchange);

    struct ClusterPairWriter {
        ClusterPairWriter(const std::string &exchange, size_t pairCapacity, bool (*compare)(const ClusterPair &, const ClusterPair &), const std::vector<size_t> &nodeKeyOffsets,
                          std::vector<size_t> *balancedKeyOffsets);
        ~ClusterPairWriter();
        void add(DBKeyType repKey, DBKeyType memberKey) {
            if (pairCount == pairCapacity) {
                flush();
            }
            pairs[pairCount++] = { repKey, memberKey };
        }

        void add(const ClusterPair *newPairs, size_t newPairCount);
        void flush();
        std::string close(const uint64_t *singletonBits, size_t firstKey, size_t keyCount);

        const std::string exchange;
        const std::string fileName;
        FILE *file;
        ClusterPair *pairs;
        const size_t pairCapacity;
        size_t pairCount;
        bool (*compare)(const ClusterPair &, const ClusterPair &);
        const std::vector<size_t> &nodeKeyOffsets;
        std::vector<size_t> *balancedKeyOffsets;
        std::vector<size_t> binOffsets;
        std::vector<size_t> binByteOffsets;
        std::vector<size_t> flushOffsets;
        size_t writtenSize;
        size_t keptPairCount;
    };

    static void removeExchanges(const std::string &db, const std::vector<std::string> &exchanges);
};

#endif
