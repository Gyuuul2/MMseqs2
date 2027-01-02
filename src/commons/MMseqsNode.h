#ifndef MMSEQS_NODE_H
#define MMSEQS_NODE_H

#include "Debug.h"

#include <ctime>
#include <string>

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
};

#endif
