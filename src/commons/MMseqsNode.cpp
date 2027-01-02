// include xxhash early to avoid incompatibilites with SIMDe
#define XXH_INLINE_ALL
#include "xxhash.h"

#include "MMseqsNode.h"
#include "Debug.h"
#include "FileUtil.h"
#include "Parameters.h"
#include "Util.h"
#include "FastSort.h"
#include "Timer.h"
#include "BatchReader.h"
#include "ByteParser.h"
#include "S3Client.h"

#include <zstd.h>
#include <cerrno>
#include <cstdio>
#include <ctime>
#include <cstring>
#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <numeric>
#include <fcntl.h>
#include <unistd.h>
#include <sys/resource.h>
#include <sys/stat.h>

#ifdef OPENMP
#include <omp.h>
#endif

unsigned int MMseqsNode::rank = 0;
unsigned int MMseqsNode::nodeCount = 1;
const size_t MMseqsNode::EXCHANGE_FILE_HEADER_SIZE;
static std::string runId;
static std::vector<MMseqsNode::ExchangeReader> ownExchangeReaders;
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

// false without a file of an earlier run
bool MMseqsNode::republishRunFile(const std::string &file) {
    const std::string content = readPublishedFile(file);
    if (content.empty()) {
        return false;
    }
    publishRunFile(file, content.substr(content.find('\n') + 1));
    return true;
}

std::string MMseqsNode::gatherRunFiles(const std::string &prefix, unsigned int firstNode) {
    std::vector<std::string> nodeContents(nodeCount);
#pragma omp parallel for schedule(dynamic, 1)
    for (unsigned int node = firstNode; node < nodeCount; node++) {
        std::string file = prefix + SSTR(node);
        nodeContents[node] = waitForRunFile(file);
        FileUtil::remove(file.c_str());
    }
    std::string content;
    for (unsigned int node = firstNode; node < nodeCount; node++) {
        content += nodeContents[node];
    }
    return content;
}

static std::string toHex(uint64_t value) {
    char buffer[17];
    snprintf(buffer, sizeof(buffer), "%016llx", static_cast<unsigned long long>(value));
    return buffer;
}

struct ExchangeFileHeader {
    uint64_t magic;
    uint64_t fileNumber;
};
static_assert(sizeof(ExchangeFileHeader) == MMseqsNode::EXCHANGE_FILE_HEADER_SIZE, "Unexpected exchange file header layout");

static uint64_t getExchangeFileMagic() {
    uint64_t magic = 0x4d4d533258434831ULL;
    for (size_t i = 0; i < runId.size(); i++) {
        magic = (magic ^ static_cast<unsigned char>(runId[i])) * 1099511628211ULL;
    }
    return magic;
}

uint64_t MMseqsNode::getRecordChecksum(const char *data, size_t size) {
    // a restarted run reads S3 objects again
    return XXH64(data, size, S3Client::isEnabled() ? 0 : getExchangeFileMagic());
}

void MMseqsNode::checkRecordChecksum(const char *data, size_t size, uint64_t checksum, const char *fileName, size_t fileOffset) {
    uint64_t found = getRecordChecksum(data, size);
    if (found != checksum) {
        Debug(Debug::ERROR) << "Cannot read " << fileName << ": checksum " << toHex(found) << " of the " << size << " bytes at offset " << fileOffset << " expected " << toHex(checksum) << "\n"
                            << "Run the same command again to redo this step\n";
        EXIT(EXIT_FAILURE);
    }
}

std::string MMseqsNode::describeExchangeFile(size_t size, size_t observedSize, uint64_t fileNumber, uint64_t observedFileNumber, int error) {
    return " (found " + (observedSize == SIZE_MAX ? std::string("no file") : SSTR(observedSize) + " bytes")
           + (observedFileNumber == UINT64_MAX ? std::string("") : ", number " + SSTR(observedFileNumber))
           + ", expected " + SSTR(size) + " bytes, number " + SSTR(fileNumber) + (error == 0 ? std::string("") : std::string(": ") + strerror(error)) + ")";
}

MMseqsNode::ProgressFile::~ProgressFile() {
    if (fd >= 0) {
        close(fd);
    }
}

// size, checksum, content
void MMseqsNode::ProgressFile::publish(const std::string &content) {
    const uint64_t header[2] = { content.size(), XXH64(content.data(), content.size(), getExchangeFileMagic()) };
    std::string record((const char *) header, sizeof(header));
    record += content;
    if (FileUtil::needsDirectoryRefresh(file)) {
        FileUtil::publishFile(file, record);
        return;
    }
    FileUtil::pwriteSynced(fd, file, O_WRONLY | O_CREAT, record.data(), record.size(), 0);
}

bool MMseqsNode::ProgressFile::read(std::string &content) {
    uint64_t header[2];
    size_t readSize;
    for (size_t size = std::max(buffer.size(), Util::getPageSize());; size *= 2) {
        buffer.resize(size);
        readSize = read(buffer.data(), size, 0);
        if (readSize < sizeof(header)) {
            return false;
        }
        memcpy(header, buffer.data(), sizeof(header));
        if (readSize < size || header[0] <= readSize - sizeof(header)) {
            break;
        }
    }
    if (header[0] > readSize - sizeof(header) || XXH64(buffer.data() + sizeof(header), header[0], getExchangeFileMagic()) != header[1]) {
        if (FileUtil::hasFailedTooLong(invalidSince, invalidAttempts, 3600)) {
            Debug(Debug::ERROR) << "Cannot read " << file << ": it is still incomplete after " << invalidAttempts << " reads\n"
                                << "Run the same command again to redo this step\n";
            EXIT(EXIT_FAILURE);
        }
        return false;
    }
    invalidAttempts = 0;
    content.assign(buffer.data() + sizeof(header), header[0]);
    return true;
}

size_t MMseqsNode::ProgressFile::read(char *data, size_t size, size_t offset) {
    time_t failedSince = 0;
    unsigned int attempts = 0;
    for (;;) {
        if (fd < 0) {
            fd = FileUtil::openListedFd(file, O_RDONLY | O_CLOEXEC);
            int openError = (fd < 0) ? errno : 0;
            if (openError == ENOENT) {
                return 0;
            }
            if (fd < 0) {
                FileUtil::waitBeforeReadRetry("open", file, openError, failedSince, attempts);
                continue;
            }
        }
        ssize_t readSize;
        do {
            readSize = pread(fd, data, size, offset);
        } while (readSize < 0 && errno == EINTR);
        int readError = (readSize < 0) ? errno : 0;
        int closeError = 0;
        if (readError != 0 || FileUtil::needsDirectoryRefresh(file)) {
            closeError = (close(fd) != 0) ? errno : 0;
            fd = -1;
        }
        if (closeError == EINTR) {
            return 0;
        }
        int error = (readError != 0) ? readError : closeError;
        if (error == 0) {
            return static_cast<size_t>(readSize);
        }
        FileUtil::waitBeforeReadRetry("read", file, error, failedSince, attempts);
    }
}

void MMseqsNode::checkExchangeFile(const std::string &fileName, size_t size, uint64_t fileNumber, const char *stage, bool mayRewrite) {
    ExchangeFileHeader expected = { getExchangeFileMagic(), fileNumber };
    for (int attempt = 0;; attempt++) {
        size_t fileSize;
        int fd = FileUtil::openSharedFd(fileName, O_RDONLY, &fileSize);
        ExchangeFileHeader found = { 0, 0 };
        int readError = 0;
        size_t readSize = FileUtil::tryPreadAll(fd, (char *) &found, sizeof(found), 0, readError);
        if (readSize == sizeof(found) && fileSize == size && found.magic == expected.magic
            && found.fileNumber == expected.fileNumber) {
            close(fd);
            return;
        }
        std::string state = "found " + SSTR(fileSize) + " bytes, magic " + toHex(found.magic) + ", number " + SSTR(found.fileNumber) + " expected "
                            + SSTR(size) + " bytes, magic " + toHex(expected.magic) + ", number " + SSTR(expected.fileNumber);
        if (attempt > 0 || mayRewrite == false) {
            Debug(Debug::ERROR) << "File " << fileName << " is not complete " << stage << ": " << state << ". Run the same command again to redo this step\n";
            EXIT(EXIT_FAILURE);
        }
        Debug(Debug::WARNING) << "Cannot verify " << fileName << " " << stage << ": " << state << ". Writing its header again\n";
        // rewrite the whole first page
        std::vector<char> page(std::max(sizeof(expected), std::min(Util::getPageSize(), fileSize)), 0);
        FileUtil::preadAll(fd, fileName.c_str(), page.data(), std::min(page.size(), fileSize), 0);
        close(fd);
        memcpy(page.data(), &expected, sizeof(expected));
        fd = FileUtil::openSharedFd(fileName, O_WRONLY);
        FileUtil::pwriteAll(fd, fileName.c_str(), page.data(), page.size(), 0);
        if (fsync(fd) != 0 || close(fd) != 0) {
            int error = errno;
            Debug(Debug::ERROR) << "Cannot flush " << fileName << ": " << strerror(error) << "\n";
            EXIT(EXIT_FAILURE);
        }
    }
}

size_t MMseqsNode::readExchangeIndexLines(ProgressFile &index, size_t firstLine, size_t wordsPerLine, std::vector<uint64_t> &lines) {
    size_t lineSize = wordsPerLine * sizeof(uint64_t);
    size_t readSize = index.read((char *) lines.data(), lines.size() * sizeof(uint64_t), firstLine * lineSize);
    size_t lineCount = 0;
    while ((lineCount + 1) * lineSize <= readSize && lines[lineCount * wordsPerLine] == firstLine + lineCount
           && lines[(lineCount + 1) * wordsPerLine - 1] == getExchangeFileMagic()) {
        lineCount++;
    }
    if (lineCount > 0 || (lineCount + 1) * lineSize > readSize) {
        index.invalidAttempts = 0;
    } else if (FileUtil::hasFailedTooLong(index.invalidSince, index.invalidAttempts)) {
        Debug(Debug::ERROR) << "Cannot read " << index.file << ": line " << firstLine << " has number " << lines[0] << " and magic " << toHex(lines[wordsPerLine - 1]) << " expected " << firstLine
                            << " and " << toHex(getExchangeFileMagic()) << "\n"
                            << "Run the same command again to redo this step\n";
        EXIT(EXIT_FAILURE);
    }
    return lineCount;
}

FILE *MMseqsNode::createExchangeFile(const std::string &fileName, uint64_t fileNumber) {
    FILE *file = S3Client::createTmpFile(fileName);
    ExchangeFileHeader header = { getExchangeFileMagic(), fileNumber };
    if (fwrite(&header, sizeof(header), 1, file) != 1 || fflush(file) != 0) {
        Debug(Debug::ERROR) << "Cannot write " << fileName << ". Please check the free disk space\n";
        EXIT(EXIT_FAILURE);
    }
    return file;
}

static void writeExchangeChunk(FILE *file, const char *data, size_t size, size_t offset, int &writeError) {
    size_t bytes = std::min(BatchReader::MAX_READ_REQUEST_SIZE, size - offset);
    int chunkError;
    if (FileUtil::tryPwriteAll(fileno(file), data + offset, bytes, MMseqsNode::EXCHANGE_FILE_HEADER_SIZE + offset, chunkError) < bytes) {
#pragma omp atomic write
        writeError = chunkError;
    }
}

void MMseqsNode::writeExchangeFile(const std::string &fileName, uint64_t fileNumber, const char *data, size_t size, const std::string &indexFile,
                                   const std::vector<uint64_t> &line) {
    FILE *file = FileUtil::openAndDelete(fileName.c_str(), "w");
    int writeError = 0;
    bool isInParallel = false;
#ifdef OPENMP
    isInParallel = omp_in_parallel() != 0;
#endif
    size_t firstPageDataSize = std::min(size, Util::getPageSize() - EXCHANGE_FILE_HEADER_SIZE);
    // a nested parallel loop would use one thread
    if (isInParallel) {
#pragma omp taskloop grainsize(1) shared(file, writeError)
        for (size_t offset = firstPageDataSize; offset < size; offset += BatchReader::MAX_READ_REQUEST_SIZE) {
            writeExchangeChunk(file, data, size, offset, writeError);
        }
    } else {
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t offset = firstPageDataSize; offset < size; offset += BatchReader::MAX_READ_REQUEST_SIZE) {
            writeExchangeChunk(file, data, size, offset, writeError);
        }
    }
    // write the first page last
    ExchangeFileHeader header = { getExchangeFileMagic(), fileNumber };
    std::vector<char> page((const char *) &header, (const char *) &header + sizeof(header));
    page.insert(page.end(), data, data + firstPageDataSize);
    if (writeError == 0) {
        FileUtil::tryPwriteAll(fileno(file), page.data(), page.size(), 0, writeError);
    }
    int closeError = FileUtil::tryCloseSharedFile(file, fileName);
    writeError = (writeError != 0) ? writeError : closeError;
    if (writeError != 0) {
        time_t failedSince = 0;
        unsigned int attempts = 0;
        FileUtil::waitBeforeWriteRetry(fileName, writeError, failedSince, attempts);
        int fd = -1;
        FileUtil::pwriteSynced(fd, fileName, O_WRONLY | O_CREAT | O_TRUNC, data + firstPageDataSize, size - firstPageDataSize, EXCHANGE_FILE_HEADER_SIZE + firstPageDataSize);
        FileUtil::pwriteSynced(fd, fileName, O_WRONLY, page.data(), page.size(), 0);
        close(fd);
    }
    checkExchangeFile(fileName, EXCHANGE_FILE_HEADER_SIZE + size, fileNumber, "after closing it", false);
    if (indexFile.empty()) {
        return;
    }
    // the magic of the file and of the line
    std::vector<uint64_t> words(line);
    std::fill(words.end() - 2, words.end(), getExchangeFileMagic());
    size_t lineSize = words.size() * sizeof(uint64_t);
    time_t failedSince = 0;
    unsigned int attempts = 0;
    for (;;) {
        int fd = FileUtil::openSharedFd(indexFile, O_WRONLY);
        int error;
        FileUtil::tryPwriteAll(fd, (const char *) words.data(), lineSize, words[0] * lineSize, error);
        int closeError = FileUtil::tryCloseSharedFd(fd, indexFile);
        error = (error != 0) ? error : closeError;
        if (error == 0) {
            return;
        }
        FileUtil::waitBeforeWriteRetry(indexFile, error, failedSince, attempts);
    }
}

// the files of an earlier run keep their magic
void MMseqsNode::republishExchangeIndex(const std::string &indexFile, size_t wordsPerLine, std::vector<uint64_t> &lines) {
    for (size_t word = wordsPerLine - 1; word < lines.size(); word += wordsPerLine) {
        lines[word] = getExchangeFileMagic();
    }
    FileUtil::publishFile(indexFile, std::string((const char *) lines.data(), lines.size() * sizeof(uint64_t)));
}

int MMseqsNode::tryOpenExchangeFile(const std::string &file, size_t expectedSize, uint64_t fileNumber,
                                    size_t &observedSize, uint64_t &observedFileNumber, int &lastError, int openFlags, uint64_t magic) {
    observedSize = SIZE_MAX;
    observedFileNumber = UINT64_MAX;
    lastError = 0;
    int fd = FileUtil::openListedFd(file, O_RDONLY | O_CLOEXEC | openFlags);
    if (fd < 0) {
        lastError = errno;
        return -1;
    }
    struct stat fileStat;
    if (fstat(fd, &fileStat) == 0) {
        observedSize = static_cast<size_t>(fileStat.st_size);
        if (observedSize == expectedSize) {
            ExchangeFileHeader header;
            bool isRead = FileUtil::tryPreadAll(fd, (char *) &header, sizeof(header), 0, lastError) == sizeof(header);
            if (isRead && header.magic == ((magic == 0) ? getExchangeFileMagic() : magic)) {
                observedFileNumber = header.fileNumber;
                if (observedFileNumber == fileNumber) {
                    return fd;
                }
            }
        }
    } else {
        lastError = errno;
    }
    close(fd);
    return -1;
}

int MMseqsNode::waitForExchangeFile(const std::string &file, size_t size, uint64_t fileNumber, uint64_t magic) {
    Timer timer;
    time_t failedSince = 0;
    unsigned int attempts = 0;
    for (;;) {
        size_t observedSize;
        uint64_t observedFileNumber;
        int lastError;
        int fd = tryOpenExchangeFile(file, size, fileNumber, observedSize, observedFileNumber, lastError, O_RDWR, magic);
        if (fd >= 0) {
            return fd;
        }
        if (lastError != 0 && lastError != ENOENT) {
            FileUtil::waitBeforeReadRetry("open", file, lastError, failedSince, attempts);
            continue;
        }
        if (FileUtil::hasFailedTooLong(failedSince, attempts)) {
            Debug(Debug::ERROR) << "Cannot open " << file << " after " << static_cast<size_t>(timer.getTimediff()) << " s"
                                << describeExchangeFile(size, observedSize, fileNumber, observedFileNumber, lastError) << "\nRun the same command again to redo this step\n";
            EXIT(EXIT_FAILURE);
        }
        sleepSpreadByRank(timer);
    }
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

std::string MMseqsNode::barrier(const std::string &file, const std::string &content, unsigned int firstNode) {
    publishRunFile(file + "." + SSTR(rank), content);
    if (rank == firstNode) {
        publishRunFile(file, gatherRunFiles(file + ".", firstNode));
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

std::string MMseqsNode::getLocalDevice(const std::string &dir) {
    std::string device;
    int fd = open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    struct stat sb;
    if (fd >= 0 && getStorageType(fd) == STORAGE_LOCAL_FLASH && fstat(fd, &sb) == 0) {
        char host[256] = "";
        gethostname(host, sizeof(host) - 1);
        device = std::string(host) + ":" + SSTR((size_t) sb.st_dev);
    }
    if (fd >= 0) {
        close(fd);
    }
    return device;
}

size_t MMseqsNode::getSmallestMemoryLimit(const std::string &file, size_t memoryLimit, int threads, const std::string &localDirectory, size_t *localNodeCount) {
    std::string localDevice = localDirectory.empty() ? "" : getLocalDevice(localDirectory);
    std::string lineEnd = localDevice.empty() ? "\n" : "\t" + localDevice + "\n";
    std::string nodeLimits = barrier(file, SSTR(memoryLimit) + ((threads > 0) ? "\t" + SSTR(threads) : "") + lineEnd);
    size_t smallestLimit = memoryLimit;
    size_t sameDevice = 0;
    for (char *line = (char *) nodeLimits.c_str(); *line != '\0'; line = Util::skipLine(line)) {
        const char *columns[2];
        Util::getWordsOfLine(line, columns, 2);
        if (threads > 0 && Util::fast_atoi<int>(columns[1]) != threads) {
            Debug(Debug::ERROR) << "Run all nodes with the same --threads\n";
            EXIT(EXIT_FAILURE);
        }
        smallestLimit = std::min(smallestLimit, Util::fast_atoi<size_t>(columns[0]));
        char *end = Util::skipLine(line);
        sameDevice += localDevice.empty() == false && static_cast<size_t>(end - line) >= lineEnd.size() && lineEnd.compare(0, std::string::npos, end - lineEnd.size(), lineEnd.size()) == 0;
    }
    if (localNodeCount != NULL) {
        *localNodeCount = sameDevice;
    }
    return smallestLimit;
}

// column-major
size_t MMseqsNode::writeExchangeTable(int fd, const std::string &fileName, const std::vector<size_t> &flushOffsets, size_t columnCount, const std::vector<size_t> &tail, size_t tableOffset) {
    size_t flushCount = flushOffsets.size() / columnCount;
    std::vector<size_t> table(flushOffsets.size());
#pragma omp parallel for schedule(static)
    for (size_t column = 0; column < columnCount; column++) {
        for (size_t flush = 0; flush < flushCount; flush++) {
            table[column * flushCount + flush] = flushOffsets[flush * columnCount + column];
        }
    }
    table.insert(table.end(), tail.begin(), tail.end());
    const size_t tableSize = table.size() * sizeof(size_t);
    // S3 uploads one segment per thread
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t pos = 0; pos < tableSize; pos += S3Client::SEGMENT_SIZE) {
        S3Client::write(fd, fileName.c_str(), (const char *) table.data() + pos, std::min(S3Client::SEGMENT_SIZE, tableSize - pos), tableOffset + pos);
    }
    return tableOffset + tableSize;
}

void MMseqsNode::readExchangeTableColumns(int fd, const std::string &fileName, size_t tableOffset, size_t flushCount, size_t columnBegin, size_t columnEnd, std::vector<size_t> &offsets) {
    offsets.resize((columnEnd - columnBegin + 1) * flushCount);
    FileUtil::preadAll(fd, fileName.c_str(), (char *) offsets.data(), offsets.size() * sizeof(size_t), tableOffset + columnBegin * flushCount * sizeof(size_t));
    for (size_t i = 0; i < offsets.size(); i++) {
        if (offsets[i] > tableOffset || (i >= flushCount && offsets[i] < offsets[i - flushCount])) {
            Debug(Debug::ERROR) << "Cannot read " << fileName << ": the offset " << offsets[i] << " of its table is not valid\n"
                                << "Run the same command again to redo this step\n";
            EXIT(EXIT_FAILURE);
        }
    }
}

void MMseqsNode::closeExchangeTableFile(FILE *file, const std::string &fileName, const std::vector<size_t> &flushOffsets, size_t columnCount, size_t tableOffset) {
    writeExchangeTable(fileno(file), fileName, flushOffsets, columnCount, {tableOffset, flushOffsets.size() / columnCount}, tableOffset);
    S3Client::closeFile(file, fileName);
}

int MMseqsNode::openExchangeTableFile(const std::string &fileName, size_t columnBegin, size_t columnEnd, std::vector<size_t> &offsets, size_t *tableOffset) {
    size_t size;
    int fd = S3Client::openFile(fileName, O_RDONLY, &size);
    uint64_t tail[2];
    FileUtil::preadAll(fd, fileName.c_str(), (char *) tail, sizeof(tail), size - sizeof(tail));
    readExchangeTableColumns(fd, fileName, tail[0], tail[1], columnBegin, columnEnd, offsets);
    if (tableOffset != NULL) {
        *tableOffset = tail[0];
    }
    return fd;
}

void MMseqsNode::addExchangeFlush(std::vector<size_t> &flushOffsets, size_t &writtenSize, const std::vector<size_t> &nodeOffsets) {
    for (size_t node = 0; node <= nodeCount; node++) {
        flushOffsets.push_back(writtenSize + nodeOffsets[node]);
    }
    writtenSize = flushOffsets.back();
}

static const size_t EXCHANGE_BUFFER_SIZE = 1024 * 1024;

void MMseqsNode::keepOwnExchangeRecords(const std::string &exchange, const char *records, size_t size) {
    char *ownRecords = static_cast<char *>(malloc(size));
    Util::checkAllocation(ownRecords, "Can not allocate own record memory in MMseqsNode");
#pragma omp parallel for schedule(static)
    for (size_t pos = 0; pos < size; pos += EXCHANGE_BUFFER_SIZE) {
        memcpy(ownRecords + pos, records + pos, std::min(EXCHANGE_BUFFER_SIZE, size - pos));
    }
    ownExchangeReaders.push_back(ExchangeReader(-1, exchange, 0, size, ownRecords));
}

std::string MMseqsNode::closeExchange(FILE *file, const std::string &fileName, const std::string &indexFile, const std::vector<size_t> &flushOffsets) {
    size_t flushCount = flushOffsets.size() / (nodeCount + 1);
    size_t writtenSize = (flushCount > 0) ? flushOffsets.back() : 0;
    writeExchangeTable(fileno(file), fileName, flushOffsets, nodeCount + 1, std::vector<size_t>(), writtenSize);
    S3Client::closeFile(file, fileName);
    return barrier(indexFile, SSTR(writtenSize) + "\t" + SSTR(flushCount) + "\n");
}

void MMseqsNode::openExchange(const std::string &index, const std::string &exchange, std::vector<ExchangeReader> &readers, std::vector<int> &fds) {
    fds.assign(nodeCount, -1);
    std::vector<size_t> writtenSizes(nodeCount);
    std::vector<size_t> flushCounts(nodeCount);
    char *line = (char *) index.c_str();
    for (size_t node = 0; node < nodeCount; node++, line = Util::skipLine(line)) {
        const char *columns[2];
        Util::getWordsOfLine(line, columns, 2);
        writtenSizes[node] = Util::fast_atoi<size_t>(columns[0]);
        flushCounts[node] = Util::fast_atoi<size_t>(columns[1]);
    }

    std::vector<std::vector<size_t> > flushOffsets(nodeCount);
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t node = 0; node < nodeCount; node++) {
        if (flushCounts[node] == 0) {
            continue;
        }
        std::string file = exchange + "." + SSTR(node);
        // writable to punch holes
        fds[node] = S3Client::openFile(file, O_RDWR);
        readExchangeTableColumns(fds[node], file, writtenSizes[node], flushCounts[node], rank, rank + 1, flushOffsets[node]);
    }
    for (size_t node = 0; node < nodeCount; node++) {
        for (size_t flush = 0; flush < flushCounts[node]; flush++) {
            size_t pos = flushOffsets[node][flush];
            size_t end = flushOffsets[node][flushCounts[node] + flush];
            if (pos < end) {
                readers.push_back(ExchangeReader(fds[node], exchange + "." + SSTR(node), pos, end));
            }
        }
    }

    for (size_t i = 0; i < ownExchangeReaders.size();) {
        if (ownExchangeReaders[i].fileName != exchange) {
            i++;
            continue;
        }
        readers.push_back(ownExchangeReaders[i]);
        ownExchangeReaders.erase(ownExchangeReaders.begin() + i);
    }
}

static size_t getUnreadSize(const MMseqsNode::ExchangeReader &reader) {
    return reader.end - reader.pos + reader.encodedEnd - reader.encodedPos;
}

static const char *getReaderData(const MMseqsNode::ExchangeReader &reader) {
    return (reader.ownRecords != NULL) ? reader.ownRecords : reader.buffer.data();
}

// free the disk space of the read part, in whole blocks of 1 MiB
static void punchReadBlocks(MMseqsNode::ExchangeReader &reader, size_t readEnd) {
    const size_t blockSize = 1024 * 1024;
    size_t begin = MathUtil::roundUp(reader.punchEnd, blockSize);
    size_t end = readEnd / blockSize * blockSize;
    if (reader.fd >= 0 && end > begin) {
        FileUtil::punchHole(reader.fd, begin, end - begin);
        reader.punchEnd = end;
    }
}

// the read that fills the buffer of a reader
static BatchReader::ReadRequest prepareExchangeRead(MMseqsNode::ExchangeReader &reader, size_t size, size_t bufferSize, bool isEncoded) {
    BatchReader::ReadRequest request = { reader.fd, reader.fileName.c_str(), NULL, reader.pos, 0, 0 };
    if (reader.ownRecords != NULL) {
        reader.bufferEnd = std::max(reader.bufferEnd, std::min(reader.end, reader.bufferPos + std::max(size, bufferSize)));
        reader.pos = reader.bufferEnd;
        return request;
    }
    if (reader.bufferEnd - reader.bufferPos >= size || getUnreadSize(reader) == 0) {
        return request;
    }
    size_t unusedSize = isEncoded ? reader.encodedEnd - reader.encodedPos : reader.bufferEnd - reader.bufferPos;
    if (reader.pos - unusedSize >= reader.punchEnd + 1024 * 1024 * 1024) {
        punchReadBlocks(reader, reader.pos - unusedSize);
    }

    if (reader.bufferEnd > reader.bufferPos) {
        memmove(reader.buffer.data(), reader.buffer.data() + reader.bufferPos, reader.bufferEnd - reader.bufferPos);
    }
    reader.bufferEnd -= reader.bufferPos;
    reader.recordEnd -= std::min(reader.recordEnd, reader.bufferPos);
    reader.lastRecord -= std::min(reader.lastRecord, reader.bufferPos);
    reader.bufferPos = 0;
    if (reader.encodedPos > 0) {
        memmove(reader.encoded.data(), reader.encoded.data() + reader.encodedPos, reader.encodedEnd - reader.encodedPos);
    }
    reader.encodedEnd -= reader.encodedPos;
    reader.encodedPos = 0;

    std::vector<char> &data = isEncoded ? reader.encoded : reader.buffer;
    size_t &dataEnd = isEncoded ? reader.encodedEnd : reader.bufferEnd;
    size_t readerBufferSize = std::min(std::max(size, bufferSize), dataEnd + reader.end - reader.pos);
    if (data.size() < readerBufferSize) {
        data.resize(readerBufferSize);
    }

    request.destination = data.data() + dataEnd;
    request.size = std::min(data.size() - dataEnd, reader.end - reader.pos);
    request.minSize = request.size;
    reader.pos += request.size;
    dataEnd += request.size;
    return request;
}

static void fillExchangeReader(MMseqsNode::ExchangeReader &reader, size_t size, size_t bufferSize, bool isEncoded = false) {
    const BatchReader::ReadRequest request = prepareExchangeRead(reader, size, bufferSize, isEncoded);
    for (size_t offset = 0; offset < request.size; offset += BatchReader::MAX_READ_REQUEST_SIZE) {
        FileUtil::preadAll(request.fd, request.fileName, request.destination + offset, std::min(BatchReader::MAX_READ_REQUEST_SIZE, request.size - offset), request.fileOffset + offset);
    }
}

static void decodeExchangeReader(MMseqsNode::ExchangeReader &reader, size_t size, bool isClusterPair, bool byMember) {
    size_t headerSize = sizeof(ClusterPair) + (isClusterPair ? 0 : sizeof(unsigned int));
    const char *end = reader.encoded.data() + reader.encodedEnd;
    while (reader.bufferEnd - reader.bufferPos < size && reader.encodedPos < reader.encodedEnd) {
        const char *data = reader.encoded.data() + reader.encodedPos;
        ClusterPair prevPair = reader.prevPair;
        if (*data == 0) {
            prevPair.repKey = 0;
            prevPair.memberKey = 0;
            data++;
        }
        uint64_t keyDelta;
        uint64_t otherKeyDelta;
        uint64_t length = 0;
        if ((data = Util::getVarint(data, end, keyDelta)) == NULL || (data = Util::getVarint(data, end, otherKeyDelta)) == NULL
            || (isClusterPair == false && ((data = Util::getVarint(data, end, length)) == NULL || static_cast<size_t>(end - data) < length))) {
            break;
        }
        DBKeyType prevKey = byMember ? prevPair.memberKey : prevPair.repKey;
        DBKeyType key = prevKey + keyDelta - 1;
        DBKeyType otherKey = ((key == prevKey) ? (byMember ? prevPair.repKey : prevPair.memberKey) : key) + ((otherKeyDelta >> 1) ^ (0 - (otherKeyDelta & 1)));
        ClusterPair pair = { byMember ? otherKey : key, byMember ? key : otherKey };
        if (reader.buffer.size() < reader.bufferEnd + headerSize + length) {
            reader.buffer.resize(std::max(reader.bufferEnd + headerSize + length, std::min(2 * reader.buffer.size(), reader.bufferPos + size + headerSize)));
        }
        char *record = reader.buffer.data() + reader.bufferEnd;
        memcpy(record, &pair, sizeof(ClusterPair));
        if (isClusterPair == false) {
            unsigned int recordLength = static_cast<unsigned int>(length);
            memcpy(record + sizeof(ClusterPair), &recordLength, sizeof(unsigned int));
            memcpy(record + headerSize, data, length);
            data += length;
        }
        reader.bufferEnd += headerSize + length;
        reader.prevPair = pair;
        reader.encodedPos = data - reader.encoded.data();
    }
    if (reader.bufferEnd - reader.bufferPos < size && reader.encodedPos < reader.encodedEnd && reader.pos == reader.end) {
        Debug(Debug::ERROR) << "Cannot read " << reader.fileName << ": its last record is cut off\n"
                            << "Run the same command again to redo this step\n";
        EXIT(EXIT_FAILURE);
    }
}

static void releaseExchangeReader(MMseqsNode::ExchangeReader &reader) {
    if (getUnreadSize(reader) == 0 && reader.bufferEnd > 0 && reader.bufferPos == reader.bufferEnd) {
        if (reader.ownRecords != NULL) {
            Util::releasePages(reader.ownRecords, reader.end);
            free(reader.ownRecords);
            reader.ownRecords = NULL;
        } else {
            punchReadBlocks(reader, reader.end);
            std::vector<char>().swap(reader.buffer);
            std::vector<char>().swap(reader.encoded);
        }
        reader.bufferPos = 0;
        reader.bufferEnd = 0;
        reader.recordEnd = 0;
        reader.lastRecord = 0;
    }
}

// 0 if the record is cut off
static size_t getRecordSize(const char *record, size_t bytes) {
    const size_t headerSize = sizeof(ClusterPair) + sizeof(unsigned int);
    if (bytes < headerSize) {
        return 0;
    }
    unsigned int length;
    memcpy(&length, record + sizeof(ClusterPair), sizeof(unsigned int));
    return (bytes >= headerSize + length) ? headerSize + length : 0;
}

size_t MMseqsNode::readExchangeRecordsUpTo(std::vector<ExchangeReader> &readers, size_t bufferMemory,
                                           bool (*compare)(const ClusterPair &, const ClusterPair &), const ClusterPair &last,
                                           std::vector<char> &records, std::vector<size_t> *recordOffsets) {
    size_t bufferSize = std::max(EXCHANGE_BUFFER_SIZE, bufferMemory / 2 / std::max((size_t) 1, readers.size()));
    size_t threads = static_cast<size_t>(Parameters::getInstance().threads);
    bool isClusterPair = recordOffsets == NULL;
    bool byMember = compare == ClusterPair::compareByMember;
    std::vector<char> needsRead(readers.size());
    for (size_t i = 0; i < readers.size(); i++) {
        const ExchangeReader &reader = readers[i];
        needsRead[i] = getUnreadSize(reader) > 0 && (reader.bufferEnd - reader.bufferPos < bufferSize / 2 || reader.recordEnd == reader.bufferPos);
    }

    std::vector<BatchReader::ReadRequest> readRequests(readers.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < readers.size(); i++) {
        if (needsRead[i]) {
            readRequests[i] = prepareExchangeRead(readers[i], bufferSize, bufferSize, true);
        }
    }
    // readers of files come first
    if (readers.empty() == false) {
        BatchReader(threads, readers[0].fd).readSync(readRequests);
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < readers.size(); i++) {
        ExchangeReader &reader = readers[i];
        if (needsRead[i] == false) {
            continue;
        }
        for (size_t fillSize = bufferSize; ; fillSize *= 2) {
            fillExchangeReader(reader, fillSize, fillSize, true);
            decodeExchangeReader(reader, fillSize, isClusterPair, byMember);
            const char *data = getReaderData(reader);
            if (isClusterPair && reader.bufferEnd - reader.recordEnd >= sizeof(ClusterPair)) {
                reader.recordEnd += (reader.bufferEnd - reader.recordEnd) / sizeof(ClusterPair) * sizeof(ClusterPair);
                reader.lastRecord = reader.recordEnd - sizeof(ClusterPair);
            }
            for (size_t size; isClusterPair == false && (size = getRecordSize(data + reader.recordEnd, reader.bufferEnd - reader.recordEnd)) > 0; reader.recordEnd += size) {
                reader.lastRecord = reader.recordEnd;
            }
            if (reader.recordEnd > reader.bufferPos || getUnreadSize(reader) == 0) {
                break;
            }
        }
    }

    ClusterPair lastRead = last;
    for (size_t i = 0; i < readers.size(); i++) {
        if (getUnreadSize(readers[i]) > 0) {
            ClusterPair readerLast;
            memcpy(&readerLast, getReaderData(readers[i]) + readers[i].lastRecord, sizeof(ClusterPair));
            if (compare(readerLast, lastRead)) {
                lastRead = readerLast;
            }
        }
    }

    std::vector<size_t> readerByteOffsets(readers.size() + 1, 0);
    std::vector<size_t> readerRecordOffsets(readers.size() + 1, 0);
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < readers.size(); i++) {
        const ExchangeReader &reader = readers[i];
        const char *data = getReaderData(reader);
        size_t pos = reader.bufferPos;
        size_t recordCount = 0;
        if (isClusterPair) {
            const ClusterPair *pairs = (const ClusterPair *) (data + reader.bufferPos);
            recordCount = std::upper_bound(pairs, pairs + (reader.recordEnd - reader.bufferPos) / sizeof(ClusterPair), lastRead, compare) - pairs;
            pos += recordCount * sizeof(ClusterPair);
        }
        for (ClusterPair pair; isClusterPair == false && pos < reader.recordEnd; pos += getRecordSize(data + pos, reader.recordEnd - pos), recordCount++) {
            memcpy(&pair, data + pos, sizeof(ClusterPair));
            if (compare(lastRead, pair)) {
                break;
            }
        }
        readerByteOffsets[i + 1] = pos - reader.bufferPos;
        readerRecordOffsets[i + 1] = recordCount;
    }

    std::partial_sum(readerByteOffsets.begin(), readerByteOffsets.end(), readerByteOffsets.begin());
    std::partial_sum(readerRecordOffsets.begin(), readerRecordOffsets.end(), readerRecordOffsets.begin());
    if (records.size() < readerByteOffsets.back()) {
        records.resize(readerByteOffsets.back());
    }
    if (recordOffsets != NULL) {
        recordOffsets->resize(readerRecordOffsets.back() + 1);
        recordOffsets->back() = readerByteOffsets.back();
    }

    size_t copySize = std::max(EXCHANGE_BUFFER_SIZE, readerByteOffsets.back() / threads + 1);
    size_t copyCount = (readerByteOffsets.back() + copySize - 1) / copySize;
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t threadCopy = 0; threadCopy < copyCount; threadCopy++) {
        size_t copyBegin = threadCopy * copySize;
        size_t copyEnd = std::min(readerByteOffsets.back(), copyBegin + copySize);
        for (size_t i = std::upper_bound(readerByteOffsets.begin(), readerByteOffsets.end(), copyBegin) - readerByteOffsets.begin() - 1; i < readers.size() && readerByteOffsets[i] < copyEnd; i++) {
            size_t from = std::max(copyBegin, readerByteOffsets[i]);
            size_t to = std::min(copyEnd, readerByteOffsets[i + 1]);
            memcpy(records.data() + from, getReaderData(readers[i]) + readers[i].bufferPos + (from - readerByteOffsets[i]), to - from);
        }
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < readers.size(); i++) {
        ExchangeReader &reader = readers[i];
        if (recordOffsets != NULL) {
            size_t pos = readerByteOffsets[i];
            for (size_t record = readerRecordOffsets[i]; record < readerRecordOffsets[i + 1]; record++) {
                (*recordOffsets)[record] = pos;
                pos += getRecordSize(records.data() + pos, readerByteOffsets[i + 1] - pos);
            }
        }
        reader.bufferPos += readerByteOffsets[i + 1] - readerByteOffsets[i];
        releaseExchangeReader(reader);
    }
    return readerRecordOffsets.back();
}

static bool isLongerLength(const std::pair<size_t, size_t> &bin, size_t length) {
    return bin.first > length;
}

size_t MMseqsNode::readExchangeCompressedBlocks(std::vector<ExchangeReader> &readers, const std::vector<std::vector<std::pair<size_t, size_t> > > &readerLengthOffsets, size_t bufferMemory, size_t maxCompressedBlockSize,
                                                size_t bufferBegin, size_t bufferEnd, char *buffer, std::vector<std::pair<size_t, size_t> > *compressedBlocks) {
    if (readers.empty()) {
        return SIZE_MAX;
    }
    size_t bufferSize = std::max(4 * sizeof(uint64_t) + maxCompressedBlockSize, bufferMemory / readers.size());
    size_t nextOffset = SIZE_MAX;
#pragma omp parallel reduction(min:nextOffset)
    {
        std::vector<std::pair<size_t, size_t> > threadBlocks;
        ZSTD_DCtx *dctx = ZSTD_createDCtx();
        if (dctx == NULL) {
            Debug(Debug::ERROR) << "ZSTD_createDCtx() error\n";
            EXIT(EXIT_FAILURE);
        }
#pragma omp for schedule(dynamic, 1) nowait
        for (size_t i = 0; i < readers.size(); i++) {
            ExchangeReader &reader = readers[i];
            // consecutive blocks mostly share their length
            std::vector<std::pair<size_t, size_t> >::const_iterator lengthOffset = readerLengthOffsets[i].end();
            uint64_t blockHeader[4];
            for (;;) {
                fillExchangeReader(reader, sizeof(blockHeader), bufferSize);
                if (reader.bufferEnd - reader.bufferPos < sizeof(blockHeader)) {
                    break;
                }
                memcpy(blockHeader, getReaderData(reader) + reader.bufferPos, sizeof(blockHeader));
                if (lengthOffset == readerLengthOffsets[i].end() || lengthOffset->first != blockHeader[0]) {
                    lengthOffset = std::lower_bound(readerLengthOffsets[i].begin(), readerLengthOffsets[i].end(), blockHeader[0], isLongerLength);
                }
                size_t offset = lengthOffset->second + blockHeader[1];
                if (offset >= bufferEnd) {
                    nextOffset = std::min(nextOffset, offset);
                    break;
                }
                fillExchangeReader(reader, sizeof(blockHeader) + blockHeader[3], bufferSize);
                if (reader.bufferEnd - reader.bufferPos < sizeof(blockHeader) + blockHeader[3]) {
                    Debug(Debug::ERROR) << "Cannot read " << reader.fileName << ": its last record is cut off\n"
                                        << "Run the same command again to redo this step\n";
                    EXIT(EXIT_FAILURE);
                }
                const char *data = getReaderData(reader) + reader.bufferPos + sizeof(blockHeader);
                if (blockHeader[3] == blockHeader[2]) {
                    memcpy(buffer + (offset - bufferBegin), data, blockHeader[2]);
                } else if (ZSTD_decompressDCtx(dctx, buffer + (offset - bufferBegin), blockHeader[2], data, blockHeader[3]) != blockHeader[2]) {
                    Debug(Debug::ERROR) << "Cannot decompress a record of " << reader.fileName << "\n";
                    EXIT(EXIT_FAILURE);
                }
                if (compressedBlocks != NULL) {
                    threadBlocks.push_back(std::make_pair(offset, blockHeader[2]));
                }
                reader.bufferPos += sizeof(blockHeader) + blockHeader[3];
            }
            releaseExchangeReader(reader);
        }
        ZSTD_freeDCtx(dctx);
        if (compressedBlocks != NULL) {
#pragma omp critical
            compressedBlocks->insert(compressedBlocks->end(), threadBlocks.begin(), threadBlocks.end());
        }
    }
    return nextOffset;
}

void MMseqsNode::closeExchangeFiles(const std::vector<int> &fds, const std::string &exchange) {
    for (size_t node = 0; node < fds.size(); node++) {
        if (fds[node] >= 0 && close(fds[node]) != 0) {
            Debug(Debug::ERROR) << "Cannot close " << exchange << "." << node << "\n";
            EXIT(EXIT_FAILURE);
        }
    }
}

static const size_t BALANCE_BINS_PER_NODE = 1024;

static size_t getBinKey(size_t keyEnd, size_t bin) {
    size_t binCount = BALANCE_BINS_PER_NODE * MMseqsNode::nodeCount;
    return keyEnd / binCount * bin + keyEnd % binCount * bin / binCount;
}

static void addBinOffsets(const ClusterPair *pairs, size_t pairCount, bool (*compare)(const ClusterPair &, const ClusterPair &), size_t keyEnd, std::vector<size_t> &binOffsets) {
    size_t binCount = BALANCE_BINS_PER_NODE * MMseqsNode::nodeCount;
    size_t flushBegin = binOffsets.size();
    binOffsets.resize(flushBegin + binCount + 1);
#pragma omp parallel for schedule(static)
    for (size_t bin = 0; bin < binCount; bin++) {
        DBKeyType binKey = static_cast<DBKeyType>(getBinKey(keyEnd, bin));
        ClusterPair binFirstPair = { binKey, binKey };
        binOffsets[flushBegin + bin] = std::lower_bound(pairs, pairs + pairCount, binFirstPair, compare) - pairs;
    }
    binOffsets[flushBegin + binCount] = pairCount;
}

// key delta + 1, zigzag delta, 0 resets both
void MMseqsNode::writeExchangeRecords(const char *records, const std::vector<size_t> &threadOffsets, std::vector<size_t> &cutOffsets, size_t skipBegin, size_t skipEnd,
                                      bool isClusterPair, bool (*compare)(const ClusterPair &, const ClusterPair &), FILE *file, const std::string &fileName, size_t fileOffset) {
    bool byMember = compare == ClusterPair::compareByMember;
    size_t headerSize = sizeof(ClusterPair) + (isClusterPair ? 0 : sizeof(unsigned int));
    size_t threads = threadOffsets.size() - 1;
    std::vector<std::vector<char> > threadRecords(threads);
    std::vector<size_t> cutEncodedOffsets(cutOffsets.size(), 0);
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t thread = 0; thread < threads; thread++) {
        std::vector<char> &encoded = threadRecords[thread];
        size_t encodedSize = 0;
        size_t cut = std::upper_bound(cutOffsets.begin(), cutOffsets.end(), threadOffsets[thread]) - cutOffsets.begin();
        ClusterPair prevPair = { 0, 0 };
        bool isDeltaReset = true;
        for (size_t pos = threadOffsets[thread]; pos < threadOffsets[thread + 1];) {
            for (; cut < cutOffsets.size() && cutOffsets[cut] <= pos; cut++) {
                cutEncodedOffsets[cut] = encodedSize;
                isDeltaReset = true;
            }
            if (pos >= skipBegin && pos < skipEnd) {
                pos = skipEnd;
                isDeltaReset = true;
                continue;
            }
            ClusterPair pair;
            memcpy(&pair, records + pos, sizeof(ClusterPair));
            unsigned int length = 0;
            if (isClusterPair == false) {
                memcpy(&length, records + pos + sizeof(ClusterPair), sizeof(unsigned int));
            }
            // reset byte and three varints at most
            size_t maxSize = 31 + length;
            if (encoded.size() < encodedSize + maxSize) {
                encoded.resize(std::max(2 * encoded.size(), encodedSize + maxSize));
            }
            char *data = encoded.data() + encodedSize;
            if (isDeltaReset) {
                prevPair.repKey = 0;
                prevPair.memberKey = 0;
                *data++ = 0;
                isDeltaReset = false;
            }
            DBKeyType key = byMember ? pair.memberKey : pair.repKey;
            DBKeyType otherKey = byMember ? pair.repKey : pair.memberKey;
            DBKeyType prevKey = byMember ? prevPair.memberKey : prevPair.repKey;
            uint64_t otherKeyDelta = static_cast<uint64_t>(otherKey) - ((key == prevKey) ? (byMember ? prevPair.repKey : prevPair.memberKey) : key);
            data += Util::putVarint(data, static_cast<uint64_t>(key) - prevKey + 1);
            data += Util::putVarint(data, (otherKeyDelta << 1) ^ (0 - (otherKeyDelta >> 63)));
            if (isClusterPair == false) {
                data += Util::putVarint(data, length);
                memcpy(data, records + pos + headerSize, length);
                data += length;
            }
            encodedSize = data - encoded.data();
            prevPair = pair;
            pos += headerSize + length;
        }
        encoded.resize(encodedSize);
    }

    std::vector<size_t> encodedOffsets(threads + 1, 0);
    for (size_t thread = 0; thread < threads; thread++) {
        encodedOffsets[thread + 1] = encodedOffsets[thread] + threadRecords[thread].size();
    }
    for (size_t i = 0; i < cutOffsets.size(); i++) {
        size_t thread = std::upper_bound(threadOffsets.begin(), threadOffsets.end(), cutOffsets[i]) - threadOffsets.begin() - 1;
        cutOffsets[i] = encodedOffsets[thread] + ((threadOffsets[thread] == cutOffsets[i]) ? 0 : cutEncodedOffsets[i]);
    }
#pragma omp parallel for schedule(static)
    for (size_t thread = 0; thread < threads; thread++) {
        S3Client::write(fileno(file), fileName.c_str(), threadRecords[thread].data(), threadRecords[thread].size(), fileOffset + encodedOffsets[thread]);
    }
}

static void writeEncodedPairs(const ClusterPair *pairs, size_t pairCount, std::vector<size_t> &cutOffsets, size_t skipBegin, size_t skipEnd, bool (*compare)(const ClusterPair &, const ClusterPair &),
                              FILE *file, const std::string &fileName, size_t fileOffset) {
    int threads = Parameters::getInstance().threads;
    std::vector<size_t> threadOffsets(threads + 1);
    for (int thread = 0; thread <= threads; thread++) {
        threadOffsets[thread] = pairCount * thread / threads * sizeof(ClusterPair);
    }
    MMseqsNode::writeExchangeRecords((const char *) pairs, threadOffsets, cutOffsets, skipBegin, skipEnd, true, compare, file, fileName, fileOffset);
}

static size_t writePairs(const ClusterPair *pairs, size_t pairCount, bool (*compare)(const ClusterPair &, const ClusterPair &), const std::vector<size_t> &nodeKeyOffsets,
                         FILE *file, const std::string &exchange, const std::string &fileName, std::vector<size_t> &flushOffsets, size_t &writtenSize, size_t ownPairLimit) {
    std::vector<size_t> nodeOffsets(MMseqsNode::nodeCount + 1, pairCount * sizeof(ClusterPair));
    for (size_t node = 0; node < MMseqsNode::nodeCount; node++) {
        ClusterPair nodeFirstPair = { static_cast<DBKeyType>(nodeKeyOffsets[node]), static_cast<DBKeyType>(nodeKeyOffsets[node]) };
        nodeOffsets[node] = (std::lower_bound(pairs, pairs + pairCount, nodeFirstPair, compare) - pairs) * sizeof(ClusterPair);
    }

    size_t ownBegin = nodeOffsets[MMseqsNode::rank];
    size_t ownSize = std::min(nodeOffsets[MMseqsNode::rank + 1] - ownBegin, ownPairLimit * sizeof(ClusterPair));
    writeEncodedPairs(pairs, pairCount, nodeOffsets, ownBegin, ownBegin + ownSize, compare, file, fileName, writtenSize);
    if (ownSize > 0) {
        MMseqsNode::keepOwnExchangeRecords(exchange, (const char *) pairs + ownBegin, ownSize);
    }
    MMseqsNode::addExchangeFlush(flushOffsets, writtenSize, nodeOffsets);
    return ownSize / sizeof(ClusterPair);
}

MMseqsNode::ClusterPairWriter::ClusterPairWriter(const std::string &exchange, size_t pairCapacity, bool (*compare)(const ClusterPair &, const ClusterPair &), const std::vector<size_t> &nodeKeyOffsets,
                                                 std::vector<size_t> *balancedKeyOffsets)
    : exchange(exchange), fileName(exchange + "." + SSTR(rank)), file(S3Client::createFile(fileName)), pairs(static_cast<ClusterPair *>(malloc(pairCapacity * sizeof(ClusterPair)))),
      pairCapacity(pairCapacity), pairCount(0), compare(compare), nodeKeyOffsets(nodeKeyOffsets), balancedKeyOffsets(balancedKeyOffsets), writtenSize(0), keptPairCount(0) {
    Util::checkAllocation(pairs, "Can not allocate pairs memory in ClusterPairWriter");
}

MMseqsNode::ClusterPairWriter::~ClusterPairWriter() {
    free(pairs);
}

void MMseqsNode::ClusterPairWriter::add(const ClusterPair *newPairs, size_t newPairCount) {
    for (size_t begin = 0, end; begin < newPairCount; begin = end) {
        if (pairCount == pairCapacity) {
            flush();
        }
        end = std::min(newPairCount, begin + pairCapacity - pairCount);
#pragma omp parallel for schedule(static)
        for (size_t i = begin; i < end; i++) {
            pairs[pairCount + i - begin] = newPairs[i];
        }
        pairCount += end - begin;
    }
}

void MMseqsNode::ClusterPairWriter::flush() {
    SORT_PARALLEL(pairs, pairs + pairCount, compare);
    if (balancedKeyOffsets != NULL) {
        addBinOffsets(pairs, pairCount, compare, nodeKeyOffsets[nodeCount], binOffsets);
        // each bin decodes on its own
        std::vector<size_t> binCutOffsets(binOffsets.end() - BALANCE_BINS_PER_NODE * nodeCount - 1, binOffsets.end());
        for (size_t bin = 0; bin < binCutOffsets.size(); bin++) {
            binCutOffsets[bin] *= sizeof(ClusterPair);
        }
        writeEncodedPairs(pairs, pairCount, binCutOffsets, 0, 0, compare, file, fileName, writtenSize);
        writtenSize += binCutOffsets.back();
        binByteOffsets.insert(binByteOffsets.end(), binCutOffsets.begin(), binCutOffsets.end());
    } else {
        keptPairCount += writePairs(pairs, pairCount, compare, nodeKeyOffsets, file, exchange, fileName, flushOffsets, writtenSize, pairCapacity - keptPairCount);
    }
    pairCount = 0;
}

std::string MMseqsNode::ClusterPairWriter::close(const uint64_t *singletonBits, size_t firstKey, size_t keyCount) {
    SORT_PARALLEL(pairs, pairs + pairCount, compare);
    if (balancedKeyOffsets != NULL) {
        addBinOffsets(pairs, pairCount, compare, nodeKeyOffsets[nodeCount], binOffsets);
        size_t binCount = BALANCE_BINS_PER_NODE * nodeCount;
        size_t keyEnd = nodeKeyOffsets[nodeCount];
        std::vector<uint64_t> binLines(binCount, 0);
#pragma omp parallel for schedule(static)
        for (size_t bin = 0; bin < binCount; bin++) {
            for (size_t binOffset = bin; binOffset < binOffsets.size(); binOffset += binCount + 1) {
                binLines[bin] += binOffsets[binOffset + 1] - binOffsets[binOffset];
            }
            size_t from = std::max(firstKey, getBinKey(keyEnd, bin));
            size_t to = std::min(firstKey + keyCount, getBinKey(keyEnd, bin + 1));
            if (singletonBits != NULL && from < to) {
                binLines[bin] += Util::countSetBits(singletonBits, from - firstKey, to - firstKey);
            }
        }

        std::string binFile = exchange + ".bins";
        publishRunFile(binFile + "." + SSTR(rank), std::string((const char *) binLines.data(), binCount * sizeof(uint64_t)));
        std::vector<uint64_t> nodeBinOffsets(nodeCount + 1, binCount);
        if (isMaster()) {
            std::string nodeBinLines = gatherRunFiles(binFile + ".");
            std::fill(binLines.begin(), binLines.end(), 0);
            uint64_t totalLines = 0;
            for (size_t i = 0; i < nodeCount * binCount; i++) {
                uint64_t lineCount;
                memcpy(&lineCount, nodeBinLines.data() + i * sizeof(uint64_t), sizeof(uint64_t));
                binLines[i % binCount] += lineCount;
                totalLines += lineCount;
            }
            nodeBinOffsets[0] = 0;
            size_t bin = 0;
            uint64_t linesBefore = 0;
            for (size_t node = 1; node < nodeCount; node++) {
                while (linesBefore * nodeCount < totalLines * node) {
                    linesBefore += binLines[bin++];
                }
                nodeBinOffsets[node] = bin;
            }
            publishRunFile(binFile, std::string((const char *) nodeBinOffsets.data(), nodeBinOffsets.size() * sizeof(uint64_t)));
        }

        std::string offsetData = waitForRunFile(binFile);
        removeOnceRead(binFile);
        memcpy(nodeBinOffsets.data(), offsetData.data(), nodeBinOffsets.size() * sizeof(uint64_t));
        balancedKeyOffsets->resize(nodeCount + 1);
        for (size_t node = 0; node <= nodeCount; node++) {
            (*balancedKeyOffsets)[node] = getBinKey(keyEnd, nodeBinOffsets[node]);
        }

        std::vector<size_t> nodeOffsets(nodeCount + 1);
        size_t flushOffset = 0;
        for (size_t flushBegin = 0; flushBegin < binByteOffsets.size(); flushBegin += binCount + 1) {
            for (size_t node = 0; node <= nodeCount; node++) {
                nodeOffsets[node] = binByteOffsets[flushBegin + nodeBinOffsets[node]];
            }
            addExchangeFlush(flushOffsets, flushOffset, nodeOffsets);
        }
        std::vector<size_t>().swap(binOffsets);
        std::vector<size_t>().swap(binByteOffsets);
    }

    if (pairCount > 0) {
        writePairs(pairs, pairCount, compare, (balancedKeyOffsets != NULL) ? *balancedKeyOffsets : nodeKeyOffsets, file, exchange, fileName, flushOffsets, writtenSize, pairCapacity - keptPairCount);
        pairCount = 0;
    }
    Util::releasePages(pairs, pairCapacity * sizeof(ClusterPair));
    free(pairs);
    pairs = NULL;
    return closeExchange(file, fileName, exchange + ".index", flushOffsets);
}

void MMseqsNode::removeExchanges(const std::string &db, const std::vector<std::string> &exchanges) {
    barrier(db + ".merged");
    S3Client::removeFile(exchanges.back() + "." + SSTR(rank));
    for (size_t i = 0; isMaster() && i < exchanges.size(); i++) {
        FileUtil::remove((exchanges[i] + ".index").c_str());
    }
    printPeakMemory(db + ".merged");
}
