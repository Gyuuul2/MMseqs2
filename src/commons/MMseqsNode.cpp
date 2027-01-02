#include "MMseqsNode.h"
#include "Debug.h"
#include "FileUtil.h"
#include "Util.h"
#include "Timer.h"
#include "ByteParser.h"

#include <cerrno>
#include <ctime>
#include <cstring>
#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <fcntl.h>
#include <unistd.h>
#include <sys/resource.h>
#include <sys/stat.h>

unsigned int MMseqsNode::rank = 0;
unsigned int MMseqsNode::nodeCount = 1;
static std::string runId;
static std::mutex progressMutex;

void MMseqsNode::init() {
    setvbuf(stdout, NULL, _IOLBF, 0);
    // Open MPI, MPICH/Intel MPI, then SLURM
    const char *rankVariables[][2] = { { "OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE" }, { "PMI_RANK", "PMI_SIZE" }, { "SLURM_PROCID", "SLURM_STEP_NUM_TASKS" } };
    for (size_t i = 0; i < ARRAY_SIZE(rankVariables); i++) {
        const char *procId = getenv(rankVariables[i][0]);
        const char *taskCount = getenv(rankVariables[i][1]);
        if (procId != NULL && taskCount != NULL) {
            rank = strtoul(procId, NULL, 10);
            nodeCount = strtoul(taskCount, NULL, 10);
            break;
        }
    }

    const char *runVariables[] = { "SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_RESTART_COUNT", "OMPI_MCA_ess_base_jobid", "PMIX_NAMESPACE", "MMSEQS_RUN_ID" };
    runId.clear();
    for (size_t i = 0; i < ARRAY_SIZE(runVariables); i++) {
        const char *value = getenv(runVariables[i]);
        runId += std::string(value != NULL ? value : "") + "\t";
    }
    runId += "\n";

    if (nodeCount == 0 || rank >= nodeCount) {
        Debug(Debug::ERROR) << "Invalid node rank " << rank << " for " << nodeCount << " nodes\n";
        EXIT(EXIT_FAILURE);
    }
    // errors only until parseParameters
    if (isMaster() == false) {
        Debug::setDebugLevel(Debug::ERROR);
    }
    FileUtil::fixRlimitNoFile(true);
}

// wait on an empty file, NFS caches missing names
static std::string readPublishedFile(const std::string &file) {
    int flags = FileUtil::needsDirectoryRefresh(file) ? (O_RDONLY | O_CREAT) : O_RDONLY;
    time_t failedSince = 0;
    unsigned int attempts = 0;
    for (;;) {
        int fd = FileUtil::openFd(file, flags);
        int error = (fd < 0) ? errno : 0;
        time_t start = time(NULL);
        for (unsigned int waits = 0; error == ENOENT && (flags & O_CREAT) != 0; waits++) {
            if (time(NULL) - start >= 60) {
                Debug(Debug::ERROR) << "Cannot open " << file << ": " << strerror(error) << ". Its directory must be shared by all nodes\n";
                EXIT(EXIT_FAILURE);
            }
            FileUtil::sleepInWait(waits);
            FileUtil::refreshDirectory(file);
            fd = FileUtil::openFd(file, flags);
            error = (fd < 0) ? errno : 0;
        }
        if (error == ENOENT) {
            return std::string();
        }

        std::string content;
        if (fd >= 0) {
            struct stat sb;
            if (fstat(fd, &sb) == 0) {
                content.resize(sb.st_size);
                if (FileUtil::tryPreadAll(fd, &content[0], content.size(), 0, error) < content.size()) {
                    content.clear();
                }
            } else {
                error = errno;
            }
            close(fd);
        }
        if (error == 0) {
            return content;
        }
        // ESTALE or EIO right after a rename
        FileUtil::waitBeforeReadRetry((fd < 0) ? "open" : "read", file, error, failedSince, attempts);
    }
}

MMseqsNode::WaitWarning::WaitWarning() : start(time(NULL)), nextSeconds(600) {}

void MMseqsNode::WaitWarning::check(const std::string &what) {
    if (static_cast<size_t>(time(NULL) - start) >= nextSeconds) {
        Debug(Debug::WARNING) << "Node " << rank << " has waited " << nextSeconds << " s for " << what << ". This is normal while another node still works, otherwise check that all nodes are running and use the same temporary folder\n";
        nextSeconds *= 2;
    }
}

static void sleepSpreadByRank(Timer &timer) {
    double seconds = std::min(2.56, std::max(0.001 * std::max(MMseqsNode::nodeCount, 10u), timer.getTimediff() / 64));
    // spread the waits by rank
    usleep(static_cast<useconds_t>(seconds * (0.8 + 0.4 * (MMseqsNode::rank % 16) / 15.0) * 1e6));
}

static bool readRunFile(const std::string &file, std::string &content) {
    if (MMseqsNode::nodeCount > 1 && runId.find_first_not_of("\t\n") == std::string::npos) {
        Debug(Debug::ERROR) << "The nodes have no job id. Set MMSEQS_RUN_ID to an id unique to this run\n";
        EXIT(EXIT_FAILURE);
    }
    content = readPublishedFile(file);
    if (content.compare(0, runId.size(), runId) != 0) {
        return false;
    }
    content.erase(0, runId.size());
    return true;
}

std::string MMseqsNode::waitForRunFile(const std::string &file) {
    std::string content;
    WaitWarning warning;
    Timer timer;
    while (readRunFile(file, content) == false) {
        sleepSpreadByRank(timer);
        warning.check(file);
    }
    return content;
}

void MMseqsNode::publishRunFile(const std::string &file, const std::string &content) {
    FileUtil::publishFile(file, runId + content);
}

std::string MMseqsNode::gatherRunFiles(const std::string &prefix) {
    std::vector<std::string> nodeContents(nodeCount);
#pragma omp parallel for schedule(dynamic, 1)
    for (unsigned int node = 0; node < nodeCount; node++) {
        std::string file = prefix + SSTR(node);
        nodeContents[node] = waitForRunFile(file);
        FileUtil::remove(file.c_str());
    }
    std::string content;
    for (unsigned int node = 0; node < nodeCount; node++) {
        content += nodeContents[node];
    }
    return content;
}

std::string MMseqsNode::removeOnceRead(const std::string &file, const std::string &content) {
    publishRunFile(file + ".read." + SSTR(rank), content);
    if (isMaster() == false) {
        return "";
    }
    std::string nodeContents = gatherRunFiles(file + ".read.");
    FileUtil::remove(file.c_str());
    return nodeContents;
}

std::string MMseqsNode::barrier(const std::string &file, const std::string &content) {
    publishRunFile(file + "." + SSTR(rank), content);
    if (isMaster()) {
        publishRunFile(file, gatherRunFiles(file + "."));
    }
    return waitForRunFile(file);
}

void MMseqsNode::printPhaseTime(const std::string &phase, Timer &timer) {
    Debug(Debug::INFO) << "Time for " << phase << ": " << timer.lap() << "\n";
    timer.reset();
}

void MMseqsNode::printPeakMemory(const std::string &file) {
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    size_t peakMemory = usage.ru_maxrss;
#ifndef __APPLE__
    // kilobytes on Linux
    peakMemory *= 1024;
#endif
    std::string nodeLines = removeOnceRead(file, SSTR(rank) + "\t" + SSTR(peakMemory) + "\n");
    if (isMaster() == false) {
        return;
    }
    size_t largestNode = 0;
    size_t largestMemory = 0;
    size_t totalMemory = 0;
    for (char *line = (char *) nodeLines.c_str(); *line != '\0'; line = Util::skipLine(line)) {
        const char *columns[2];
        Util::getFieldsOfLine(line, columns, 2);
        size_t memory = Util::fast_atoi<size_t>(columns[1]);
        if (memory > largestMemory) {
            largestNode = Util::fast_atoi<size_t>(columns[0]);
            largestMemory = memory;
        }
        totalMemory += memory;
    }
    Debug(Debug::INFO) << "Peak memory: " << ByteParser::formatBytes(largestMemory);
    if (nodeCount > 1) {
        Debug(Debug::INFO) << " on node " << largestNode << ", average " << ByteParser::formatBytes(totalMemory / nodeCount) << " on " << nodeCount << " nodes";
    }
    Debug(Debug::INFO) << "\n";
}

void MMseqsNode::printProgress(PrintedProgress &progress, size_t before, size_t after, size_t total) {
    size_t from = std::min(before, total) * 1000 / std::max(total, (size_t) 1);
    size_t to = std::min(after, total) * 1000 / std::max(total, (size_t) 1);
    if (from >= to) {
        return;
    }
    std::lock_guard<std::mutex> lock(progressMutex);
    double seconds = progress.timer.getTimediff();
    double lineSeconds = (to / 10 > progress.printedPermille / 10) ? 60 : 600;
    if (to <= progress.printedPermille || (to < 1000 && seconds < progress.printedSeconds + lineSeconds)) {
        return;
    }
    progress.printedPermille = to;
    progress.printedSeconds = seconds;
    const size_t barWidth = 65;
    std::string bar(to * barWidth / 1000, '=');
    bar.append(barWidth - bar.size(), ' ');
    Debug(Debug::INFO) << "[" << bar << "] " << to / 10 << "." << to % 10 << "% " << progress.timer.lapProgress() << "\n";
}
