#ifndef MMSEQS_NODE_H
#define MMSEQS_NODE_H

#include "Debug.h"

#include <ctime>
#include <string>
#include <vector>

class MMseqsNode {
public:
    static const unsigned int MASTER = 0;

    static unsigned int rank;
    static unsigned int nodeCount;

    static void init();
    static inline bool isMaster() {
        return rank == MASTER;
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

    static size_t readExchangeCompressedBlocks(std::vector<ExchangeReader> &readers, const std::vector<std::vector<std::pair<size_t, size_t> > > &readerLengthOffsets, size_t bufferMemory, size_t maxCompressedBlockSize,
                                               size_t bufferBegin, size_t bufferEnd, char *buffer, std::vector<std::pair<size_t, size_t> > *compressedBlocks);
    static void closeExchangeFiles(const std::vector<int> &fds, const std::string &exchange);

    static void removeExchanges(const std::string &db, const std::vector<std::string> &exchanges);
};

#endif
