// include xxhash early to avoid incompatibilites with SIMDe
#define XXH_INLINE_ALL
#include "xxhash.h"

#include "MMseqsNode.h"
#include "Debug.h"
#include "FileUtil.h"
#include "Parameters.h"
#include "Util.h"
#include "FastSort.h"
#include "DBReader.h"
#include "itoa.h"
#include "Timer.h"
#include "BatchReader.h"
#include "S3Client.h"

#include <cerrno>
#include <cstdio>
#include <ctime>
#include <cstring>
#include <algorithm>
#include <cstdlib>
#include <atomic>
#include <cstddef>
#include <deque>
#include <map>
#include <mutex>
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

#ifdef OPENMP
#include <omp.h>
#endif

unsigned int MMseqsNode::rank = 0;
unsigned int MMseqsNode::count = 1;
const size_t MMseqsNode::EXCHANGE_FILE_HEADER_BYTES;
static std::string runId;
static bool isRunIdMissing = false;
static size_t sentExchangeSize = 0;
static size_t sentOtherNodeExchangeSize = 0;
static std::map<std::string, std::vector<std::pair<char *, size_t> > > ownExchangeRecords;
static std::string nodeLog;
static std::mutex nodeLogMutex;
static std::mutex progressMutex;
static const unsigned int MAX_READ_POLLS = 400;

void MMseqsNode::init() {
    setvbuf(stdout, NULL, _IOLBF, 0);
    // Open MPI, MPICH/Intel MPI, then SLURM
    const char *rankVariables[][2] = { { "OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE" }, { "PMI_RANK", "PMI_SIZE" }, { "SLURM_PROCID", "SLURM_STEP_NUM_TASKS" } };
    for (size_t i = 0; i < ARRAY_SIZE(rankVariables); i++) {
        const char *procId = getenv(rankVariables[i][0]);
        const char *taskCount = getenv(rankVariables[i][1]);
        if (procId != NULL && taskCount != NULL) {
            rank = strtoul(procId, NULL, 10);
            count = strtoul(taskCount, NULL, 10);
            break;
        }
    }

    const char *runVariables[] = { "SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_RESTART_COUNT", "OMPI_MCA_ess_base_jobid", "PMIX_NAMESPACE", "MMSEQS_RUN_ID", "MMSEQS_STEP_ID" };
    runId.clear();
    for (size_t i = 0; i < ARRAY_SIZE(runVariables); i++) {
        const char *value = getenv(runVariables[i]);
        runId += std::string(value != NULL ? value : "") + "\t";
    }
    runId += "\n";

    // e.g. Hydra (MPICH, Intel MPI) gives its ranks no job id
    isRunIdMissing = count > 1 && runId.find_first_not_of("\t\n") == std::string::npos;
    if (count == 0 || rank >= count) {
        Debug(Debug::ERROR) << "Invalid node rank " << rank << " for " << count << " nodes\n";
        EXIT(EXIT_FAILURE);
    }
    // errors only until parseParameters
    if (isMaster() == false) {
        Debug::setDebugLevel(Debug::ERROR);
    }
}

// poll on an empty file, NFS caches missing names
static std::string readPolledFile(const std::string &file) {
    int flags = FileUtil::needsDirectoryRefresh(file) ? (O_RDONLY | O_CREAT) : O_RDONLY;
    time_t failedSince = 0;
    unsigned int attempts = 0;
    for (;;) {
        int fd = FileUtil::openFile(file, flags);
        int error = (fd < 0) ? errno : 0;
        time_t start = time(NULL);
        for (unsigned int polls = 0; error == ENOENT && (flags & O_CREAT) != 0; polls++) {
            if (time(NULL) - start >= 60) {
                Debug(Debug::ERROR) << "Cannot open " << file << ": " << strerror(error) << ". Its directory must be shared by all nodes\n";
                EXIT(EXIT_FAILURE);
            }
            FileUtil::sleepBeforePoll(polls, 7);
            FileUtil::refreshDirectory(file);
            fd = FileUtil::openFile(file, flags);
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
                // a short read is a replaced file, poll again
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
        if (FileUtil::canRetryRead(file, error, failedSince, attempts) == false) {
            Debug(Debug::ERROR) << "Cannot " << ((fd < 0) ? "open " : "read ") << file << ": " << strerror(error) << "\n";
            EXIT(EXIT_FAILURE);
        }
    }
}

static const size_t WAIT_WARNING_SECONDS = 600;
static const double PROGRESS_LINE_SECONDS = 60;
static const double PROGRESS_STALL_SECONDS = 600;

MMseqsNode::WaitWarning::WaitWarning() : start(time(NULL)), nextSeconds(WAIT_WARNING_SECONDS) {}

void MMseqsNode::WaitWarning::reset() {
    start = time(NULL);
    nextSeconds = WAIT_WARNING_SECONDS;
}

bool MMseqsNode::WaitWarning::isDue() const {
    return static_cast<size_t>(time(NULL) - start) >= nextSeconds;
}

void MMseqsNode::WaitWarning::check(const std::string &what) {
    if (isDue()) {
        Debug(Debug::WARNING) << "Node " << rank << " has waited " << nextSeconds << " s for " << what << ". Long steps are normal at large scale. "
                              << "If no node makes progress, check that all nodes are running and use the same shared temporary folder\n";
        nextSeconds *= 2;
    }
}

static void sleepInWait(Timer &waited) {
    double seconds = std::min(2.56, std::max(0.001 * std::max(MMseqsNode::count, 10u), waited.getTimediff() / 64));
    // spread the polls by rank
    usleep(static_cast<useconds_t>(seconds * (0.8 + 0.4 * (MMseqsNode::rank % 16) / 15.0) * 1e6));
}

std::string MMseqsNode::waitForRunFile(const std::string &file) {
    std::string content;
    WaitWarning warning;
    Timer waited;
    while (readRunFile(file, content) == false) {
        sleepInWait(waited);
        warning.check(file);
    }
    return content;
}

bool MMseqsNode::readRunFile(const std::string &file, std::string &content) {
    if (isRunIdMissing) {
        Debug(Debug::ERROR) << "The nodes have no job id. Set MMSEQS_RUN_ID to an id unique to this run\n";
        EXIT(EXIT_FAILURE);
    }
    content = readPolledFile(file);
    if (content.compare(0, runId.size(), runId) != 0) {
        return false;
    }
    content.erase(0, runId.size());
    return true;
}

void MMseqsNode::publishRunFile(const std::string &file, const std::string &content) {
    FileUtil::publishFile(file, runId + content);
}

void MMseqsNode::waitForRunFilesChange(const std::string &prefix, std::string &content) {
    for (unsigned int polls = 4;; polls++) {
        std::string nodeContents;
        for (unsigned int node = 0; node < count; node++) {
            std::string nodeContent;
            if (readRunFile(prefix + SSTR(node), nodeContent)) {
                nodeContents += nodeContent;
            }
        }
        if (nodeContents != content) {
            content.swap(nodeContents);
            return;
        }
        FileUtil::sleepBeforePoll(polls, 7);
    }
}

void MMseqsNode::listDirectory(const std::string &directory, std::vector<std::string> &names) {
    names.clear();
    DIR *handle = opendir(directory.c_str());
    if (handle == NULL) {
        return;
    }
    for (struct dirent *entry; (entry = readdir(handle)) != NULL;) {
        names.push_back(entry->d_name);
    }
    closedir(handle);
}

std::string MMseqsNode::gatherRunFiles(const std::string &prefix) {
    std::vector<std::string> nodeContents(count);
#pragma omp parallel for schedule(dynamic, 1)
    for (unsigned int node = 0; node < count; node++) {
        std::string file = prefix + SSTR(node);
        nodeContents[node] = waitForRunFile(file);
        FileUtil::removeSharedFile(file);
    }
    std::string content;
    for (unsigned int node = 0; node < count; node++) {
        content += nodeContents[node];
    }
    return content;
}

void MMseqsNode::publishLog(FILE *file, const std::string &log, PolledFile &progress, size_t key, size_t size) {
    bool isFlushed;
    {
        IoCall io("flush", log);
        isFlushed = fflush(file) == 0 && fsync(fileno(file)) == 0;
    }
    if (isFlushed == false) {
        Debug(Debug::ERROR) << "Cannot flush " << log << "\n";
        EXIT(EXIT_FAILURE);
    }
    progress.publish(SSTR(key) + "\t" + SSTR(size) + "\n");
}

void MMseqsNode::publishLog(int &fd, const std::string &log, PolledFile &progress, size_t key, const char *data, size_t size, size_t offset) {
    FileUtil::pwriteSynced(fd, log, O_WRONLY, data, size, offset);
    progress.publish(SSTR(key) + "\t" + SSTR(offset + size) + "\n");
}

void MMseqsNode::waitForLog(const std::string &log, size_t &key, size_t &size) {
    PolledFile progress(log + ".progress", true);
    WaitWarning warning;
    Timer waited;
    std::string content;
    while (progress.read(content) == false) {
        sleepInWait(waited);
        warning.check(progress.file);
    }
    const char *columns[2];
    if (Util::getWordsOfLine((char *) content.c_str(), columns, 2) < 2) {
        Debug(Debug::ERROR) << "Cannot read " << progress.file << "\n";
        EXIT(EXIT_FAILURE);
    }
    key = Util::fast_atoi<size_t>(columns[0]);
    size = Util::fast_atoi<size_t>(columns[1]);
}

void MMseqsNode::readLog(const std::string &log, size_t from, size_t to, char *data) {
    size_t size = to - from;
    if (size == 0) {
        return;
    }
    // NFS can expose the progress before the log
    time_t failedSince = 0;
    unsigned int attempts = 0;
    for (unsigned int polls = 0; polls < MAX_READ_POLLS;) {
        int fd = FileUtil::openListedFile(log);
        int error = (fd < 0) ? errno : 0;
        bool isRead = false;
        if (fd >= 0) {
            int readError;
            {
                IoCall io("pread", log);
                isRead = FileUtil::tryPreadAll(fd, data, size, from, readError) == size;
            }
            IoCall io("close", log);
            int closeError = (close(fd) != 0) ? errno : 0;
            error = (readError != 0) ? readError : ((closeError != EINTR) ? closeError : 0);
            isRead = isRead && closeError == 0;
        }
        // poll again for a missing log
        if (error != 0 && (fd >= 0 || error != ENOENT)) {
            if (FileUtil::canRetryRead(log, error, failedSince, attempts) == false) {
                Debug(Debug::ERROR) << "Cannot " << ((fd < 0) ? "open " : "read ") << log << ": " << strerror(error) << "\n";
                EXIT(EXIT_FAILURE);
            }
            continue;
        }
        if (isRead) {
            return;
        }
        attempts = 0;
        FileUtil::sleepBeforePoll(polls++);
    }
    Debug(Debug::ERROR) << "Cannot read " << log << " bytes " << from << " to " << to << ", the file is shorter. Run the same command again to redo this step\n";
    EXIT(EXIT_FAILURE);
}

void MMseqsNode::removeLog(const std::string &log) {
    FileUtil::removeSharedFile(log);
    FileUtil::removeSharedFile(log + ".progress");
}

static std::string toHex(uint64_t value) {
    char buffer[17];
    snprintf(buffer, sizeof(buffer), "%016llx", static_cast<unsigned long long>(value));
    return buffer;
}

// chunk of an append-only log
struct LogChunkHeader {
    uint64_t magic;
    uint64_t chunkNumber;
    uint64_t key;
    uint64_t size;
    uint64_t dataChecksum;
    uint64_t headerChecksum;
};

static uint64_t getChunkHeaderChecksum(const LogChunkHeader &header) {
    return XXH64(&header, offsetof(LogChunkHeader, headerChecksum), 0);
}

void MMseqsNode::appendLog(LogWriter &log, size_t key, const char *data, size_t size) {
    LogChunkHeader header = { getExchangeFileMagic(), ++log.chunks, key, size, XXH64(data, size, 0), 0 };
    header.headerChecksum = getChunkHeaderChecksum(header);
    FileUtil::pwriteSynced(log.fd, log.file, O_WRONLY | O_CREAT, data, size, log.offset, (const char *) &header, sizeof(header));
    log.offset += sizeof(header) + size;
}

bool MMseqsNode::readLog(LogReader &log, std::vector<uint64_t> &words, size_t maxSize) {
    log.buffer.resize(std::max(sizeof(LogChunkHeader), Util::getPageSize()));
    time_t failedSince = 0;
    unsigned int attempts = 0;
    size_t chunks = 0;
    for (;;) {
        int fd = FileUtil::openListedFile(log.file, O_RDONLY | O_CLOEXEC);
        int error = (fd < 0) ? errno : 0;
        if (error == ENOENT) {
            return false;
        }
        // a short read is a chunk not visible yet
        size_t bufferOffset = 0;
        size_t bufferSize = 0;
        while (error == 0 && (chunks == 0 || words.size() * sizeof(uint64_t) < maxSize)) {
            LogChunkHeader header;
            if (log.offset + sizeof(header) > bufferOffset + bufferSize) {
                IoCall io("pread", log.file);
                bufferOffset = log.offset;
                bufferSize = FileUtil::tryPreadAll(fd, log.buffer.data(), log.buffer.size(), bufferOffset, error);
                if (bufferSize < sizeof(header)) {
                    break;
                }
            }
            memcpy(&header, log.buffer.data() + log.offset - bufferOffset, sizeof(header));
            bool isVisible = getChunkHeaderChecksum(header) == header.headerChecksum;
            size_t wordBegin = words.size();
            if (isVisible) {
                words.resize(wordBegin + (header.size + sizeof(uint64_t) - 1) / sizeof(uint64_t));
                char *data = (char *) (words.data() + wordBegin);
                size_t dataOffset = log.offset + sizeof(header);
                size_t buffered = std::min(header.size, bufferOffset + bufferSize - std::min(dataOffset, bufferOffset + bufferSize));
                memcpy(data, log.buffer.data() + dataOffset - bufferOffset, buffered);
                if (buffered < header.size) {
                    IoCall io("pread", log.file);
                    isVisible = FileUtil::tryPreadAll(fd, data + buffered, header.size - buffered, dataOffset + buffered, error) == header.size - buffered;
                }
                isVisible = isVisible && XXH64(data, header.size, 0) == header.dataChecksum;
            }
            if (isVisible == false) {
                words.resize(wordBegin);
                // a file server may stall the writer for minutes
                if (error == 0 && FileUtil::hasFailedTooLong(log.failedSince, log.failedReads, 3600)) {
                    Debug(Debug::ERROR) << "Cannot read " << log.file << ": the chunk at offset " << log.offset << " is still incomplete after " << log.failedReads << " reads\n"
                                        << "Run the same command again to redo this step\n";
                    EXIT(EXIT_FAILURE);
                }
                break;
            }
            if (header.magic != getExchangeFileMagic() || header.chunkNumber != log.chunks + 1 || header.size % sizeof(uint64_t) != 0) {
                Debug(Debug::ERROR) << "Cannot read " << log.file << ": the chunk at offset " << log.offset << " has magic " << toHex(header.magic) << ", chunk " << header.chunkNumber
                                    << " and " << header.size << " bytes, expected magic " << toHex(getExchangeFileMagic()) << ", chunk " << log.chunks + 1 << " and whole words\n"
                                    << "Run the same command again to redo this step\n";
                EXIT(EXIT_FAILURE);
            }
            log.offset += sizeof(header) + header.size;
            log.chunks++;
            log.key = header.key;
            log.size += header.size;
            log.failedReads = 0;
            chunks++;
        }
        if (fd >= 0) {
            IoCall io("close", log.file);
            close(fd);
        }
        if (error == 0 || chunks > 0) {
            return chunks > 0;
        }
        if (FileUtil::canRetryRead(log.file, error, failedSince, attempts) == false) {
            Debug(Debug::ERROR) << "Cannot " << ((fd < 0) ? "open " : "read ") << log.file << ": " << strerror(error) << "\n";
            EXIT(EXIT_FAILURE);
        }
    }
}

std::string MMseqsNode::describeLog(const LogReader &log) {
    std::string description = SSTR(log.chunks) + " chunks, " + formatBytes(log.size) + ", up to position " + SSTR(log.key);
    if (log.failedReads > 0) {
        description += ", next chunk at offset " + SSTR(log.offset) + " still incomplete after " + SSTR(log.failedReads) + " reads in " + SSTR(time(NULL) - log.failedSince) + " s";
    }
    return description;
}

static const size_t IO_CALL_FILE_CHARS = 64;

struct MMseqsNode::IoCall::Slot {
    Slot() : start(0), op(""), isUsed(true) {
        for (size_t i = 0; i < IO_CALL_FILE_CHARS; i++) {
            file[i].store('\0', std::memory_order_relaxed);
        }
    }
    // 0 while no call is in flight
    std::atomic<int64_t> start;
    std::atomic<const char *> op;
    std::atomic<char> file[IO_CALL_FILE_CHARS];
    std::atomic<bool> isUsed;
};

static std::mutex ioSlotsMutex;
// never freed, threads may still call at exit
static std::deque<MMseqsNode::IoCall::Slot> *ioSlots = new std::deque<MMseqsNode::IoCall::Slot>();

struct ThreadIoSlot {
    ThreadIoSlot() : slot(NULL) {}
    ~ThreadIoSlot() {
        if (slot != NULL) {
            slot->isUsed.store(false, std::memory_order_release);
        }
    }
    MMseqsNode::IoCall::Slot *slot;
};
static thread_local ThreadIoSlot threadIoSlot;

MMseqsNode::IoCall::IoCall(const char *op, const char *file) : slot(threadIoSlot.slot) {
    if (slot == NULL) {
        std::lock_guard<std::mutex> lock(ioSlotsMutex);
        for (size_t i = 0; i < ioSlots->size() && slot == NULL; i++) {
            bool isUsed = false;
            slot = (*ioSlots)[i].isUsed.compare_exchange_strong(isUsed, true) ? &(*ioSlots)[i] : NULL;
        }
        if (slot == NULL) {
            ioSlots->emplace_back();
            slot = &ioSlots->back();
        }
        threadIoSlot.slot = slot;
    }
    // a nested call shows the outer one
    if (slot->start.load(std::memory_order_relaxed) != 0) {
        slot = NULL;
        return;
    }
    // a reader that sees the new name sees start change
    std::atomic_thread_fence(std::memory_order_release);
    size_t length = strlen(file);
    const char *tail = file + length - std::min(length, IO_CALL_FILE_CHARS - 1);
    for (size_t i = 0; i < IO_CALL_FILE_CHARS; i++) {
        bool isCut = i < 3 && tail > file;
        slot->file[i].store(isCut ? '.' : ((tail + i < file + length) ? tail[i] : '\0'), std::memory_order_relaxed);
    }
    slot->op.store(op, std::memory_order_relaxed);
    slot->start.store(time(NULL), std::memory_order_release);
}

MMseqsNode::IoCall::~IoCall() {
    if (slot != NULL) {
        slot->start.store(0, std::memory_order_release);
    }
}

std::string MMseqsNode::IoCall::describeOldest() {
    int64_t now = time(NULL);
    int64_t oldest = now - 1;
    std::string description;
    std::lock_guard<std::mutex> lock(ioSlotsMutex);
    for (size_t i = 0; i < ioSlots->size(); i++) {
        Slot &slot = (*ioSlots)[i];
        int64_t start = slot.start.load(std::memory_order_acquire);
        if (start == 0 || start > oldest) {
            continue;
        }
        char file[IO_CALL_FILE_CHARS];
        for (size_t c = 0; c < IO_CALL_FILE_CHARS; c++) {
            file[c] = slot.file[c].load(std::memory_order_relaxed);
        }
        const char *op = slot.op.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (slot.start.load(std::memory_order_relaxed) != start) {
            continue;
        }
        file[IO_CALL_FILE_CHARS - 1] = '\0';
        oldest = start;
        description = std::string(op) + " " + file + " for " + SSTR(now - start) + " s";
    }
    return description;
}

struct ExchangeFileHeader {
    uint64_t magic;
    uint64_t exchangeFileNumber;
};
static_assert(sizeof(ExchangeFileHeader) == MMseqsNode::EXCHANGE_FILE_HEADER_BYTES, "Unexpected exchange file header layout");

uint64_t MMseqsNode::getExchangeFileMagic() {
    uint64_t magic = 0x4d4d533258434831ULL;
    for (size_t i = 0; i < runId.size(); i++) {
        magic = (magic ^ static_cast<unsigned char>(runId[i])) * 1099511628211ULL;
    }
    return magic;
}

uint64_t MMseqsNode::getRecordChecksum(const char *data, size_t size) {
    return XXH64(data, size, getExchangeFileMagic());
}

void MMseqsNode::checkRegion(const char *data, size_t size, uint64_t checksum, const char *fileName, size_t fileOffset) {
    uint64_t found = getRecordChecksum(data, size);
    if (found != checksum) {
        Debug(Debug::ERROR) << "Cannot read " << fileName << ": checksum " << toHex(found) << " of the " << size << " bytes at offset " << fileOffset << " expected " << toHex(checksum) << "\n"
                            << "Run the same command again to redo this step\n";
        EXIT(EXIT_FAILURE);
    }
}

std::string MMseqsNode::describeExchangeFile(size_t size, size_t observedSize, uint64_t fileNumber, uint64_t observedFileNumber, int error) {
    return " (expected " + SSTR(size) + " bytes, observed " + (observedSize == SIZE_MAX ? std::string("unavailable") : SSTR(observedSize))
           + " bytes; expected file number " + SSTR(fileNumber) + ", observed " + (observedFileNumber == UINT64_MAX ? std::string("unavailable") : SSTR(observedFileNumber))
           + "; error " + SSTR(error) + ")\n";
}

MMseqsNode::PolledFile::~PolledFile() {
    if (fd >= 0) {
        close(fd);
    }
}

void MMseqsNode::PolledFile::decideMode() {
    if (isModeKnown == false) {
        isOpenedPerRead = isRenamedOnPublish || FileUtil::needsDirectoryRefresh(file);
        isModeKnown = true;
    }
}

// size, checksum, content
void MMseqsNode::PolledFile::publish(const std::string &content) {
    const uint64_t header[2] = { content.size(), getRecordChecksum(content.data(), content.size()) };
    std::string record((const char *) header, sizeof(header));
    record += content;
    decideMode();
    if (isOpenedPerRead) {
        FileUtil::publishFile(file, record);
        return;
    }
    FileUtil::pwriteSynced(fd, file, O_WRONLY | O_CREAT, record.data(), record.size(), 0);
}

bool MMseqsNode::PolledFile::read(std::string &content) {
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
    if (header[0] > readSize - sizeof(header) || getRecordChecksum(buffer.data() + sizeof(header), header[0]) != header[1]) {
        if (FileUtil::hasFailedTooLong(invalidLineSince, invalidLineAttempts, 3600)) {
            Debug(Debug::ERROR) << "Cannot read " << file << ": it is still incomplete after " << invalidLineAttempts << " reads\n"
                                << "Run the same command again to redo this step\n";
            EXIT(EXIT_FAILURE);
        }
        return false;
    }
    invalidLineAttempts = 0;
    content.assign(buffer.data() + sizeof(header), header[0]);
    return true;
}

size_t MMseqsNode::PolledFile::read(char *data, size_t size, size_t offset) {
    time_t failedSince = 0;
    unsigned int attempts = 0;
    for (;;) {
        if (fd < 0) {
            decideMode();
            fd = FileUtil::openListedFile(file, O_RDONLY | O_CLOEXEC);
            int openError = (fd < 0) ? errno : 0;
            if (openError == ENOENT) {
                return 0;
            }
            if (fd < 0) {
                if (FileUtil::canRetryRead(file, openError, failedSince, attempts)) {
                    continue;
                }
                Debug(Debug::ERROR) << "Cannot open " << file << ": " << strerror(openError) << "\n";
                EXIT(EXIT_FAILURE);
            }
        }
        ssize_t readSize;
        {
            IoCall io("pread", file);
            do {
                readSize = pread(fd, data, size, offset);
            } while (readSize < 0 && errno == EINTR);
        }
        int readError = (readSize < 0) ? errno : 0;
        int closeError = 0;
        if (isOpenedPerRead || readError != 0) {
            IoCall io("close", file);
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
        if (FileUtil::canRetryRead(file, error, failedSince, attempts) == false) {
            Debug(Debug::ERROR) << "Cannot read " << file << ": " << strerror(error) << "\n";
            EXIT(EXIT_FAILURE);
        }
    }
}

void MMseqsNode::checkExchangeFile(const std::string &fileName, size_t size, uint64_t exchangeFileNumber, const char *stage, bool mayRewrite) {
    ExchangeFileHeader expected = { getExchangeFileMagic(), exchangeFileNumber };
    for (int attempt = 0;; attempt++) {
        size_t fileSize;
        int fd = FileUtil::openSharedFd(fileName, O_RDONLY, &fileSize);
        ExchangeFileHeader found = { 0, 0 };
        int readError = 0;
        size_t readSize;
        {
            IoCall io("pread", fileName);
            readSize = FileUtil::tryPreadAll(fd, (char *) &found, sizeof(found), 0, readError);
        }
        if (readSize == sizeof(found) && (size == SIZE_MAX || fileSize == size) && found.magic == expected.magic
            && found.exchangeFileNumber == expected.exchangeFileNumber) {
            close(fd);
            return;
        }
        std::string state = "found " + SSTR(fileSize) + " bytes, magic " + toHex(found.magic) + ", number " + SSTR(found.exchangeFileNumber) + " expected "
                            + ((size == SIZE_MAX) ? std::string() : SSTR(size) + " bytes, ") + "magic " + toHex(expected.magic) + ", number " + SSTR(expected.exchangeFileNumber);
        if (attempt > 0 || mayRewrite == false) {
            Debug(Debug::ERROR) << "File " << fileName << " is not complete " << stage << ": " << state << ". Run the same command again to redo this step\n";
            EXIT(EXIT_FAILURE);
        }
        Debug(Debug::WARNING) << "Cannot verify " << fileName << " " << stage << ": " << state << ". Writing its header again\n";
        // a partial page write can zero the rest of the page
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

static void announceExchangeFile(const std::string &fileName, uint64_t exchangeFileNumber, size_t size, const std::string &indexFile, const std::vector<uint64_t> &line,
                                 bool mayRewrite) {
    MMseqsNode::checkExchangeFile(fileName, size, exchangeFileNumber, "after closing it", mayRewrite);
    MMseqsNode::addSentExchangeBytes(size, size);
    // without an index file a barrier announces it
    if (indexFile.empty()) {
        return;
    }
    std::vector<uint64_t> words(line.begin(), line.end() - 1);
    words.push_back(MMseqsNode::getExchangeFileMagic());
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
        if (FileUtil::canRetryWrite(indexFile, error, failedSince, attempts) == false) {
            Debug(Debug::ERROR) << "Cannot write " << indexFile << ": " << strerror(error) << "\n";
            EXIT(EXIT_FAILURE);
        }
    }
}

void MMseqsNode::publishExchangeFile(FILE *file, const std::string &fileName, uint64_t exchangeFileNumber, size_t size, const std::string &indexFile, const std::vector<uint64_t> &line,
                                     bool mayRewrite) {
    FileUtil::closeSharedFile(file, fileName);
    announceExchangeFile(fileName, exchangeFileNumber, size, indexFile, line, mayRewrite);
}

size_t MMseqsNode::readExchangeIndexLines(PolledFile &index, size_t firstLine, size_t lineWords, std::vector<uint64_t> &lines) {
    size_t lineSize = lineWords * sizeof(uint64_t);
    size_t readSize = index.read((char *) lines.data(), lines.size() * sizeof(uint64_t), firstLine * lineSize);
    size_t lineCount = 0;
    while ((lineCount + 1) * lineSize <= readSize && lines[lineCount * lineWords] == firstLine + lineCount
           && lines[(lineCount + 1) * lineWords - 1] == getExchangeFileMagic()) {
        lineCount++;
    }
    if (lineCount > 0 || (lineCount + 1) * lineSize > readSize) {
        index.invalidLineAttempts = 0;
    } else if (FileUtil::hasFailedTooLong(index.invalidLineSince, index.invalidLineAttempts)) {
        Debug(Debug::ERROR) << "Cannot read " << index.file << ": line " << firstLine << " has number " << lines[0] << " and magic " << toHex(lines[lineWords - 1]) << " expected " << firstLine
                            << " and " << toHex(getExchangeFileMagic()) << "\n"
                            << "Run the same command again to redo this step\n";
        EXIT(EXIT_FAILURE);
    }
    return lineCount;
}

FILE *MMseqsNode::createExchangeFile(const std::string &fileName, uint64_t exchangeFileNumber) {
    FILE *file = S3Client::isEnabled() ? S3Client::createUpload(fileName) : FileUtil::openAndDelete(fileName.c_str(), "w");
    ExchangeFileHeader header = { getExchangeFileMagic(), exchangeFileNumber };
    if (fwrite(&header, sizeof(header), 1, file) != 1 || fflush(file) != 0) {
        Debug(Debug::ERROR) << "Cannot write " << fileName << ". Please check the free disk space\n";
        EXIT(EXIT_FAILURE);
    }
    return file;
}

void MMseqsNode::writeExchangeFile(const std::string &fileName, uint64_t exchangeFileNumber, const char *data, size_t size, const std::string &indexFile,
                                   const std::vector<uint64_t> &line, int threads) {
    FILE *file = FileUtil::openAndDelete(fileName.c_str(), "w");
    int writeError = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (size_t offset = getExchangeHeadSize(size); offset < size; offset += BatchReader::MAX_READ_REQUEST_SIZE) {
        size_t bytes = std::min(BatchReader::MAX_READ_REQUEST_SIZE, size - offset);
        int chunkError;
        if (FileUtil::tryPwriteAll(fileno(file), data + offset, bytes, EXCHANGE_FILE_HEADER_BYTES + offset, chunkError) < bytes) {
#pragma omp atomic write
            writeError = chunkError;
        }
    }
    finishExchangeFile(file, fileName, exchangeFileNumber, data, size, indexFile, line, writeError);
}

size_t MMseqsNode::getExchangeHeadSize(size_t size) {
    return std::min(size, Util::getPageSize() - EXCHANGE_FILE_HEADER_BYTES);
}

void MMseqsNode::finishExchangeFile(FILE *file, const std::string &fileName, uint64_t exchangeFileNumber, const char *data, size_t size, const std::string &indexFile,
                                    const std::vector<uint64_t> &line, int writeError) {
    // a reader that sees the header finds no hole
    ExchangeFileHeader header = { getExchangeFileMagic(), exchangeFileNumber };
    std::vector<char> page((const char *) &header, (const char *) &header + sizeof(header));
    size_t headSize = getExchangeHeadSize(size);
    page.insert(page.end(), data, data + headSize);
    if (writeError == 0) {
        IoCall io("pwrite", fileName);
        FileUtil::tryPwriteAll(fileno(file), page.data(), page.size(), 0, writeError);
    }
    int closeError = FileUtil::tryCloseSharedFile(file, fileName);
    writeError = (writeError != 0) ? writeError : closeError;
    // the kernel may have dropped the written pages
    if (writeError != 0) {
        time_t failedSince = 0;
        unsigned int attempts = 0;
        if (FileUtil::canRetryWrite(fileName, writeError, failedSince, attempts) == false) {
            Debug(Debug::ERROR) << "Cannot write " << fileName << ": " << strerror(writeError) << "\n";
            EXIT(EXIT_FAILURE);
        }
        int fd = -1;
        FileUtil::pwriteSynced(fd, fileName, O_WRONLY | O_CREAT | O_TRUNC, data + headSize, size - headSize, EXCHANGE_FILE_HEADER_BYTES + headSize);
        FileUtil::pwriteSynced(fd, fileName, O_WRONLY, page.data(), page.size(), 0);
        close(fd);
    }
    announceExchangeFile(fileName, exchangeFileNumber, EXCHANGE_FILE_HEADER_BYTES + size, indexFile, line, false);
}

int MMseqsNode::tryOpenExchangeFile(const std::string &file, size_t expectedSize, uint64_t expectedNumber,
                                    size_t &observedSize, uint64_t &observedNumber, int &lastError, int openFlags) {
    observedSize = SIZE_MAX;
    observedNumber = UINT64_MAX;
    lastError = 0;
    int fd = FileUtil::openListedFile(file, O_RDONLY | O_CLOEXEC | openFlags);
    if (fd < 0) {
        lastError = errno;
        return -1;
    }
    struct stat fileStat;
    int statResult;
    do {
        statResult = fstat(fd, &fileStat);
    } while (statResult < 0 && errno == EINTR);
    if (statResult == 0) {
        observedSize = static_cast<size_t>(fileStat.st_size);
        if (observedSize == expectedSize) {
            ExchangeFileHeader header;
            bool isRead;
            {
                IoCall io("pread", file);
                isRead = FileUtil::tryPreadAll(fd, (char *) &header, sizeof(header), 0, lastError) == sizeof(header);
            }
            if (isRead && header.magic == getExchangeFileMagic()) {
                observedNumber = header.exchangeFileNumber;
            }
            if (isRead && header.magic == getExchangeFileMagic() && header.exchangeFileNumber == expectedNumber) {
                return fd;
            }
        }
    } else {
        lastError = errno;
    }
    close(fd);
    return -1;
}

int MMseqsNode::waitForExchangeFile(const std::string &file, size_t size, uint64_t exchangeFileNumber) {
    Timer waited;
    time_t failedSince = 0;
    unsigned int attempts = 0;
    for (;;) {
        size_t observedSize;
        uint64_t observedNumber;
        int lastError;
        int fd = tryOpenExchangeFile(file, size, exchangeFileNumber, observedSize, observedNumber, lastError, O_RDWR);
        if (fd >= 0) {
            return fd;
        }
        if (lastError != 0 && lastError != ENOENT) {
            if (FileUtil::canRetryRead(file, lastError, failedSince, attempts)) {
                continue;
            }
            Debug(Debug::ERROR) << "Cannot open " << file << ": " << strerror(lastError) << "\n";
            EXIT(EXIT_FAILURE);
        }
        // its node announced it after closing it
        if (FileUtil::hasFailedTooLong(failedSince, attempts)) {
            Debug(Debug::ERROR) << "Cannot open " << file << " after " << static_cast<size_t>(waited.getTimediff()) << " s"
                                << describeExchangeFile(size, observedSize, exchangeFileNumber, observedNumber, lastError) << "Run the same command again to redo this step\n";
            EXIT(EXIT_FAILURE);
        }
        sleepInWait(waited);
    }
}

void MMseqsNode::removeOnceRead(const std::string &file) {
    publishRunFile(file + ".read." + SSTR(rank), "");
    if (isMaster()) {
        gatherRunFiles(file + ".read.");
        FileUtil::removeSharedFile(file);
    }
}

std::string MMseqsNode::barrier(const std::string &file, const std::string &content) {
    publishRunFile(file + "." + SSTR(rank), content);
    if (isMaster()) {
        publishRunFile(file, gatherRunFiles(file + "."));
    }
    return waitForRunFile(file);
}

void MMseqsNode::addPhaseValue(std::string &content, const std::string &name, const std::string &value) {
    content += name + "\t" + SSTR(rank) + "\t" + value + "\n";
}

void MMseqsNode::addPhaseTime(std::string &content, const std::string &phase, Timer &timer) {
    Debug(Debug::INFO) << "Time for " << phase << ": " << timer.lap() << "\n";
    addPhaseSeconds(content, phase, timer.getTimediff());
    timer.reset();
}

void MMseqsNode::addPhaseSeconds(std::string &content, const std::string &phase, double seconds) {
    char buffer[32];
    snprintf(buffer, sizeof(buffer), "%.3f s", seconds);
    addPhaseValue(content, "Time for " + phase, buffer);
}

void MMseqsNode::printPhaseValues(const std::string &values) {
    std::string lines;
    for (char *line = (char *) values.c_str(); *line != '\0'; line = Util::skipLine(line)) {
        const char *columns[3];
        Util::getFieldsOfLine(line, columns, 3);
        lines += "node " + SSTR(rank) + "\t";
        lines.append(columns[0], columns[1] - 1);
        lines += ": ";
        lines.append(columns[2], strchr(columns[2], '\n'));
        lines += '\n';
    }
    std::lock_guard<std::mutex> lock(nodeLogMutex);
    nodeLog += lines;
}

void MMseqsNode::writeNodeLog(const std::string &file) {
    publishRunFile(file + ".nodes.log." + SSTR(rank), nodeLog);
    nodeLog.clear();
    if (isMaster()) {
        FileUtil::publishFile(file + ".nodes.log", gatherRunFiles(file + ".nodes.log."));
    }
}

void MMseqsNode::printProgress(Progress &progress, size_t before, size_t after, size_t total) {
    size_t from = std::min(before, total) * 1000 / std::max(total, (size_t) 1);
    size_t to = std::min(after, total) * 1000 / std::max(total, (size_t) 1);
    if (from >= to) {
        return;
    }
    std::lock_guard<std::mutex> lock(progressMutex);
    double seconds = progress.timer.getTimediff();
    double lineSeconds = (to / 10 > progress.printedPermille / 10) ? PROGRESS_LINE_SECONDS : PROGRESS_STALL_SECONDS;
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

std::string MMseqsNode::formatBytes(size_t bytes) {
    if (bytes < 1024) {
        return SSTR(bytes) + "B";
    }
    const char units[] = "KMGTPE";
    double value = bytes / 1024.0;
    size_t unit = 0;
    // %.1f prints 1023.95 and up as 1024.0
    for (; value >= 1023.95 && unit + 1 < sizeof(units) - 1; unit++) {
        value /= 1024;
    }
    char buffer[32];
    snprintf(buffer, sizeof(buffer), "%.1f%c", value, units[unit]);
    return buffer;
}

MMseqsNode::WorkQueue::WorkQueue(const std::string &name, size_t itemCount) : name(name), itemCount(itemCount), nextRound(0), itemsLeft(count, 0), nextNode((rank + 1) % count) {
    for (size_t node = 0; node < count; node++) {
        if (node != rank) {
            itemsLeft[node] = getItemCount(node);
        }
    }
}

size_t MMseqsNode::WorkQueue::getItemCount(size_t node) const {
    return itemCount / count + (getItem(node, itemCount / count) < itemCount);
}

// dealt back and forth
size_t MMseqsNode::WorkQueue::getItem(size_t node, size_t round) const {
    return round * count + ((round % 2 == 0) ? node : count - 1 - node);
}

bool MMseqsNode::WorkQueue::takeItem(size_t item) {
    std::string file = name + "." + SSTR(item);
    int fd = open(file.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0666);
    if (fd < 0 && errno == EEXIST) {
        return false;
    }
    if (fd < 0 || write(fd, &rank, sizeof(rank)) != static_cast<ssize_t>(sizeof(rank)) || close(fd) != 0) {
        Debug(Debug::ERROR) << "Cannot create " << file << "\n";
        EXIT(EXIT_FAILURE);
    }
    return true;
}

size_t MMseqsNode::WorkQueue::takeNextItem() {
    for (; getItem(rank, nextRound) < itemCount; nextRound++) {
        if (takeItem(getItem(rank, nextRound))) {
            return getItem(rank, nextRound++);
        }
    }
    for (size_t emptyNodes = 0; emptyNodes < count;) {
        size_t node = nextNode;
        nextNode = (nextNode + 1) % count;
        if (itemsLeft[node] == 0) {
            emptyNodes++;
            continue;
        }
        emptyNodes = 0;
        itemsLeft[node]--;
        if (takeItem(getItem(node, itemsLeft[node]))) {
            return getItem(node, itemsLeft[node]);
        }
    }
    return itemCount;
}

void MMseqsNode::WorkQueue::removeTakenItemFiles() {
    for (size_t round = 0; getItem(rank, round) < itemCount; round++) {
        FileUtil::removeSharedFile(name + "." + SSTR(getItem(rank, round)));
    }
}

void MMseqsNode::reportUnusableLocalTmp(const std::string &problem) {
    Debug(Debug::WARNING) << problem << ". This part continues without --local-tmp\n";
}

std::string MMseqsNode::getLocalTmpProblem(const Parameters &par) {
    // ranks on one machine may create it at once
    if (FileUtil::makeDir(par.localTmp.c_str()) == false && FileUtil::directoryExists(par.localTmp.c_str()) == false) {
        Debug(Debug::ERROR) << "Cannot create local tmp dir " << par.localTmp << "\n";
        EXIT(EXIT_FAILURE);
    }
    int fd = open(par.localTmp.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    StorageKind storage = getStorageKind(fd);
    struct stat localStat, dbStat;
    bool isDbDevice = fstat(fd, &localStat) == 0 && stat(par.db1Index.c_str(), &dbStat) == 0 && localStat.st_dev == dbStat.st_dev;
    close(fd);
    if (storage != STORAGE_LOCAL_FLASH) {
        return std::string("it is on ") + getStorageName(storage) + ", not local flash";
    }
    return isDbDevice ? "it is on the device of the database" : "";
}

size_t MMseqsNode::getSmallestMemoryLimit(const std::string &file, size_t memoryLimit, int threads, const std::string &localDirectory, size_t *localNodes) {
    std::string localDevice;
    int fd = localDirectory.empty() ? -1 : open(localDirectory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    struct stat sb;
    if (fd >= 0 && getStorageKind(fd) == STORAGE_LOCAL_FLASH && fstat(fd, &sb) == 0) {
        char host[256] = "";
        gethostname(host, sizeof(host) - 1);
        localDevice = "\t" + std::string(host) + "\t" + SSTR(sb.st_dev) + "\n";
    }
    if (fd >= 0) {
        close(fd);
    }

    std::string nodeLimits = barrier(file, SSTR(memoryLimit) + ((threads > 0) ? "\t" + SSTR(threads) : "") + (localDevice.empty() ? "\n" : localDevice));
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
        sameDevice += localDevice.empty() == false && static_cast<size_t>(end - line) >= localDevice.size() && localDevice.compare(0, std::string::npos, end - localDevice.size(), localDevice.size()) == 0;
    }
    if (localNodes != NULL) {
        *localNodes = sameDevice;
    }
    return smallestLimit;
}

// column-major
size_t MMseqsNode::writeExchangeTable(int fd, const std::string &fileName, const std::vector<size_t> &flushOffsets, size_t columns, const std::vector<size_t> &tail, size_t tableOffset) {
    size_t flushCount = flushOffsets.size() / columns;
    std::vector<size_t> table(flushOffsets.size());
    for (size_t flush = 0; flush < flushCount; flush++) {
        for (size_t column = 0; column < columns; column++) {
            table[column * flushCount + flush] = flushOffsets[flush * columns + column];
        }
    }
    table.insert(table.end(), tail.begin(), tail.end());
    S3Client::write(fd, fileName.c_str(), (const char *) table.data(), table.size() * sizeof(size_t), tableOffset);
    return tableOffset + table.size() * sizeof(size_t);
}

void MMseqsNode::readExchangeTableColumns(int fd, const std::string &fileName, size_t tableOffset, size_t flushCount, size_t column, std::vector<size_t> &offsets) {
    offsets.resize(2 * flushCount);
    FileUtil::preadAll(fd, fileName.c_str(), (char *) offsets.data(), offsets.size() * sizeof(size_t), tableOffset + column * flushCount * sizeof(size_t));
}

size_t MMseqsNode::closeExchangeTableFile(FILE *file, const std::string &fileName, const std::vector<size_t> &flushOffsets, size_t columns, size_t tableOffset) {
    std::vector<size_t> tail(2);
    tail[0] = tableOffset;
    tail[1] = flushOffsets.size() / columns;
    size_t fileSize = writeExchangeTable(fileno(file), fileName, flushOffsets, columns, tail, tableOffset);
    FileUtil::closeSharedFile(file, fileName);
    return fileSize;
}

int MMseqsNode::openExchangeTableFile(const std::string &fileName, size_t &tableOffset, size_t &flushCount) {
    size_t size;
    int fd = FileUtil::openSharedFd(fileName, O_RDONLY, &size);
    uint64_t tail[2];
    FileUtil::preadAll(fd, fileName.c_str(), (char *) tail, sizeof(tail), size - sizeof(tail));
    tableOffset = tail[0];
    flushCount = tail[1];
    return fd;
}

std::string MMseqsNode::getSeedMemberRequestsFile(const std::string &db, size_t node) {
    return db + ".seed_member_requests." + SSTR(node);
}

// buffer offsets, own records [ownBegin, ownEnd) are not in the file
void MMseqsNode::addExchangeFlush(std::vector<size_t> &indexData, size_t &writtenSize, const std::vector<size_t> &nodeOffsets, size_t ownBegin, size_t ownEnd, size_t lineBegin, size_t lineEnd) {
    lineBegin = getExchangeFileOffset(lineBegin, ownBegin, ownEnd);
    lineEnd = getExchangeFileOffset(lineEnd, ownBegin, ownEnd);
    std::vector<size_t> offsets(count + 1);
    for (size_t node = 0; node <= count; node++) {
        offsets[node] = std::min(std::max(getExchangeFileOffset(nodeOffsets[node], ownBegin, ownEnd), lineBegin), lineEnd) - lineBegin;
        indexData.push_back(writtenSize + offsets[node]);
    }
    writtenSize += offsets[count];
    __sync_fetch_and_add(&sentExchangeSize, offsets[count]);
    __sync_fetch_and_add(&sentOtherNodeExchangeSize, offsets[count] - (offsets[rank + 1] - offsets[rank]));
}

void MMseqsNode::keepOwnExchangeRecords(const std::string &exchange, char *records, size_t size) {
    ownExchangeRecords[exchange].push_back(std::make_pair(records, size));
    __sync_fetch_and_add(&sentExchangeSize, size);
}

void MMseqsNode::addSentExchangeBytes(size_t size, size_t otherNodeSize) {
    __sync_fetch_and_add(&sentExchangeSize, size);
    __sync_fetch_and_add(&sentOtherNodeExchangeSize, otherNodeSize);
}

std::string MMseqsNode::closeExchange(FILE *file, const std::string &fileName, const std::string &indexFile, const std::vector<size_t> &indexData) {
    size_t flushCount = indexData.size() / (count + 1);
    size_t writtenSize = (flushCount > 0) ? indexData.back() : 0;
    writeExchangeTable(fileno(file), fileName, indexData, count + 1, std::vector<size_t>(), writtenSize);
    FileUtil::closeSharedFile(file, fileName);
    return barrier(indexFile, SSTR(writtenSize) + "\t" + SSTR(flushCount) + "\n");
}

void MMseqsNode::openExchange(const std::string &index, const std::string &prefix, std::vector<ExchangeReader> &readers, std::vector<FILE *> &files) {
    files.assign(count, NULL);
    std::vector<size_t> writtenSizes(count);
    std::vector<size_t> flushCounts(count);
    char *line = (char *) index.c_str();
    for (size_t node = 0; node < count; node++, line = Util::skipLine(line)) {
        const char *columns[2];
        Util::getWordsOfLine(line, columns, 2);
        writtenSizes[node] = Util::fast_atoi<size_t>(columns[0]);
        flushCounts[node] = Util::fast_atoi<size_t>(columns[1]);
    }

    std::vector<std::vector<size_t> > flushOffsets(count);
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t node = 0; node < count; node++) {
        if (flushCounts[node] == 0) {
            continue;
        }
        std::string file = prefix + "." + SSTR(node);
        // writable to punch holes
        files[node] = FileUtil::openSharedFile(file, "r+");
        readExchangeTableColumns(fileno(files[node]), file, writtenSizes[node], flushCounts[node], rank, flushOffsets[node]);
    }
    for (size_t node = 0; node < count; node++) {
        size_t nodeReaders = readers.size();
        for (size_t flush = 0; flush < flushCounts[node]; flush++) {
            size_t pos = flushOffsets[node][flush];
            size_t end = flushOffsets[node][flushCounts[node] + flush];
            if (pos < end) {
                ExchangeReader reader = { files[node], prefix + "." + SSTR(node), pos, end, std::vector<char>(), 0, 0, 0, 0, NULL, pos, std::vector<char>(), 0, 0, { 0, 0 } };
                readers.push_back(reader);
            }
        }
        if (files[node] != NULL && readers.size() == nodeReaders) {
            if (fclose(files[node]) != 0) {
                Debug(Debug::ERROR) << "Cannot close " << prefix << "." << node << "\n";
                EXIT(EXIT_FAILURE);
            }
            files[node] = NULL;
        }
    }

    std::map<std::string, std::vector<std::pair<char *, size_t> > >::iterator own = ownExchangeRecords.find(prefix);
    if (own != ownExchangeRecords.end()) {
        for (size_t i = 0; i < own->second.size(); i++) {
            ExchangeReader reader = { NULL, std::string(), 0, own->second[i].second, std::vector<char>(), 0, 0, 0, 0, own->second[i].first, 0, std::vector<char>(), 0, 0, { 0, 0 } };
            readers.push_back(reader);
        }
        ownExchangeRecords.erase(own);
    }
}

static size_t getUnreadSize(const MMseqsNode::ExchangeReader &reader) {
    return reader.end - reader.pos + reader.encodedEnd - reader.encodedPos;
}

static const char *getReaderData(const MMseqsNode::ExchangeReader &reader) {
    return (reader.ownRecords != NULL) ? reader.ownRecords : reader.buffer.data();
}

static const size_t EXCHANGE_BUFFER_SIZE = 1024 * 1024;

static void fillExchangeReader(MMseqsNode::ExchangeReader &reader, size_t size, size_t bufferSize, bool isEncoded = false) {
    if (reader.ownRecords != NULL) {
        reader.bufferEnd = std::max(reader.bufferEnd, std::min(reader.end, reader.bufferPos + std::max(size, bufferSize)));
        reader.pos = reader.bufferEnd;
        return;
    }
    if (reader.bufferEnd - reader.bufferPos >= size || getUnreadSize(reader) == 0) {
        return;
    }
    size_t unusedSize = isEncoded ? reader.encodedEnd - reader.encodedPos : reader.bufferEnd - reader.bufferPos;
    size_t punchEnd = (reader.pos - unusedSize) / FileUtil::PUNCH_HOLE_ALIGNMENT * FileUtil::PUNCH_HOLE_ALIGNMENT;
    if (punchEnd >= reader.punchEnd + 1024 * 1024 * 1024) {
        FileUtil::punchWholeBlocks(fileno(reader.file), reader.fileName, reader.punchEnd, punchEnd - reader.punchEnd);
        reader.punchEnd = punchEnd;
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

    std::vector<std::pair<size_t, size_t> > reads;
    while (dataEnd < data.size() && reader.pos < reader.end) {
        size_t readSize = std::min(std::min(data.size() - dataEnd, reader.end - reader.pos), BatchReader::MAX_READ_REQUEST_SIZE);
        reads.push_back(std::make_pair(reader.pos, dataEnd));
        reader.pos += readSize;
        dataEnd += readSize;
    }
    size_t readCount = reads.size();
    reads.push_back(std::make_pair(reader.pos, dataEnd));
#pragma omp parallel for schedule(dynamic, 1) if (omp_in_parallel() == 0)
    for (size_t i = 0; i < readCount; i++) {
        FileUtil::preadAll(fileno(reader.file), reader.fileName.c_str(), data.data() + reads[i].second, reads[i + 1].second - reads[i].second, reads[i].first);
    }
}

static char *putVarint(char *data, uint64_t value) {
    for (; value >= 128; value >>= 7) {
        *data++ = static_cast<char>(value | 128);
    }
    *data++ = static_cast<char>(value);
    return data;
}

// NULL if the varint goes past end
static const char *getVarint(const char *data, const char *end, uint64_t &value) {
    value = 0;
    for (unsigned int shift = 0; data < end; shift += 7) {
        unsigned char byte = static_cast<unsigned char>(*data++);
        value |= static_cast<uint64_t>(byte & 127) << shift;
        if (byte < 128) {
            return data;
        }
    }
    return NULL;
}

static void decodeExchangeReader(MMseqsNode::ExchangeReader &reader, size_t size, bool isClusterPair, bool byMember) {
    size_t headerSize = sizeof(ClusterPair) + (isClusterPair ? 0 : sizeof(unsigned int));
    if (reader.ownRecords != NULL || reader.bufferEnd - reader.bufferPos >= size || reader.encodedPos == reader.encodedEnd) {
        return;
    }
    const char *end = reader.encoded.data() + reader.encodedEnd;
    while (reader.bufferEnd - reader.bufferPos < size && reader.encodedPos < reader.encodedEnd) {
        const char *data = reader.encoded.data() + reader.encodedPos;
        ClusterPair previous = reader.previous;
        if (*data == 0) {
            previous.repKey = 0;
            previous.memberKey = 0;
            data++;
        }
        uint64_t keyDelta;
        uint64_t otherKeyDelta;
        uint64_t length = 0;
        if ((data = getVarint(data, end, keyDelta)) == NULL || (data = getVarint(data, end, otherKeyDelta)) == NULL
            || (isClusterPair == false && ((data = getVarint(data, end, length)) == NULL || static_cast<size_t>(end - data) < length))) {
            break;
        }
        DBKeyType previousKey = byMember ? previous.memberKey : previous.repKey;
        DBKeyType key = previousKey + keyDelta - 1;
        DBKeyType otherKey = ((key == previousKey) ? (byMember ? previous.repKey : previous.memberKey) : key) + ((otherKeyDelta >> 1) ^ (0 - (otherKeyDelta & 1)));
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
        reader.previous = pair;
        reader.encodedPos = data - reader.encoded.data();
    }
    if (reader.bufferEnd - reader.bufferPos < size && reader.encodedPos < reader.encodedEnd && reader.pos == reader.end) {
        Debug(Debug::ERROR) << "Cannot read " << reader.fileName << ": its last record is cut off\n";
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
            FileUtil::punchWholeBlocks(fileno(reader.file), reader.fileName, reader.punchEnd, reader.end - reader.punchEnd);
            std::vector<char>().swap(reader.buffer);
            std::vector<char>().swap(reader.encoded);
        }
        reader.bufferPos = 0;
        reader.bufferEnd = 0;
        reader.recordEnd = 0;
        reader.lastRecord = 0;
    }
}

size_t MMseqsNode::readExchangeRecordsUpTo(std::vector<ExchangeReader> &readers, size_t bufferMemory, size_t (*recordSize)(const char *, size_t),
                                           bool (*compare)(const ClusterPair &, const ClusterPair &), const ClusterPair &last,
                                           std::vector<char> &records, std::vector<size_t> *recordOffsets, const std::string &prefix) {
    size_t bufferSize = std::max(EXCHANGE_BUFFER_SIZE, bufferMemory / 2 / std::max((size_t) 1, readers.size()));
    size_t threads = static_cast<size_t>(Parameters::getInstance().threads);
    bool isClusterPair = recordSize == NULL;
    bool byMember = compare == ClusterPair::compareByMember;
    std::vector<char> needsRead(readers.size());
    for (size_t i = 0; i < readers.size(); i++) {
        const ExchangeReader &reader = readers[i];
        needsRead[i] = getUnreadSize(reader) > 0 && (reader.bufferEnd - reader.bufferPos < bufferSize / 2 || reader.recordEnd == reader.bufferPos);
    }

#pragma omp parallel for schedule(dynamic, 1) if (readers.size() >= threads)
    for (size_t i = 0; i < readers.size(); i++) {
        if (needsRead[i]) {
            fillExchangeReader(readers[i], bufferSize, bufferSize, true);
        }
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
            for (size_t size; isClusterPair == false && (size = recordSize(data + reader.recordEnd, reader.bufferEnd - reader.recordEnd)) > 0; reader.recordEnd += size) {
                reader.lastRecord = reader.recordEnd;
            }
            if (reader.recordEnd > reader.bufferPos || getUnreadSize(reader) == 0) {
                break;
            }
        }
        if (getUnreadSize(reader) == 0 && reader.recordEnd != reader.bufferEnd) {
            Debug(Debug::ERROR) << "Cannot read " << prefix << ": its last record is cut off\n";
            EXIT(EXIT_FAILURE);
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

    std::vector<size_t> readerEnds(readers.size());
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
        for (ClusterPair pair; isClusterPair == false && pos < reader.recordEnd; pos += recordSize(data + pos, reader.recordEnd - pos), recordCount++) {
            memcpy(&pair, data + pos, sizeof(ClusterPair));
            if (compare(lastRead, pair)) {
                break;
            }
        }
        readerEnds[i] = pos;
        readerByteOffsets[i + 1] = pos - reader.bufferPos;
        readerRecordOffsets[i + 1] = recordCount;
    }

    for (size_t i = 0; i < readers.size(); i++) {
        readerByteOffsets[i + 1] += readerByteOffsets[i];
        readerRecordOffsets[i + 1] += readerRecordOffsets[i];
    }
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
                pos += isClusterPair ? sizeof(ClusterPair) : recordSize(records.data() + pos, readerByteOffsets[i + 1] - pos);
            }
        }
        reader.bufferPos = readerEnds[i];
        releaseExchangeReader(reader);
    }
    return readerRecordOffsets.back();
}

static bool isLongerLength(const std::pair<size_t, size_t> &bin, size_t length) {
    return bin.first > length;
}

size_t MMseqsNode::readExchangeCompressionUnits(std::vector<ExchangeReader> &readers, const std::vector<std::vector<std::pair<size_t, size_t> > > &readerLengthOffsets, size_t bufferMemory, size_t maxCompressionUnitSize,
                                                size_t bufferBegin, size_t bufferEnd, char *buffer, std::vector<std::pair<size_t, size_t> > *compressionUnits, const std::string &prefix) {
    if (readers.empty()) {
        return SIZE_MAX;
    }
    size_t bufferSize = std::max(4 * sizeof(uint64_t) + maxCompressionUnitSize, bufferMemory / std::max((size_t) 1, readers.size()));
    size_t nextOffset = SIZE_MAX;
#pragma omp parallel reduction(min:nextOffset)
    {
        std::vector<std::pair<size_t, size_t> > threadUnits;
        ZSTD_DCtx *dctx = ZSTD_createDCtx();
        if (dctx == NULL) {
            Debug(Debug::ERROR) << "ZSTD_createDCtx() error\n";
            EXIT(EXIT_FAILURE);
        }
#pragma omp for schedule(dynamic, 1) nowait
        for (size_t i = 0; i < readers.size(); i++) {
            ExchangeReader &reader = readers[i];
            // consecutive units mostly share their length
            std::vector<std::pair<size_t, size_t> >::const_iterator lengthOffset = readerLengthOffsets[i].end();
            uint64_t compressionUnit[4];
            for (;;) {
                fillExchangeReader(reader, sizeof(compressionUnit), bufferSize);
                if (reader.bufferEnd - reader.bufferPos < sizeof(compressionUnit)) {
                    break;
                }
                memcpy(compressionUnit, getReaderData(reader) + reader.bufferPos, sizeof(compressionUnit));
                if (lengthOffset == readerLengthOffsets[i].end() || lengthOffset->first != compressionUnit[0]) {
                    lengthOffset = std::lower_bound(readerLengthOffsets[i].begin(), readerLengthOffsets[i].end(), compressionUnit[0], isLongerLength);
                }
                size_t offset = lengthOffset->second + compressionUnit[1];
                if (offset >= bufferEnd) {
                    nextOffset = std::min(nextOffset, offset);
                    break;
                }
                fillExchangeReader(reader, sizeof(compressionUnit) + compressionUnit[3], bufferSize);
                if (reader.bufferEnd - reader.bufferPos < sizeof(compressionUnit) + compressionUnit[3]) {
                    Debug(Debug::ERROR) << "Cannot read " << prefix << ": its last record is cut off\n";
                    EXIT(EXIT_FAILURE);
                }
                const char *data = getReaderData(reader) + reader.bufferPos + sizeof(compressionUnit);
                if (compressionUnit[3] == compressionUnit[2]) {
                    memcpy(buffer + (offset - bufferBegin), data, compressionUnit[2]);
                } else if (ZSTD_decompressDCtx(dctx, buffer + (offset - bufferBegin), compressionUnit[2], data, compressionUnit[3]) != compressionUnit[2]) {
                    Debug(Debug::ERROR) << "Cannot decompress a record of " << prefix << "\n";
                    EXIT(EXIT_FAILURE);
                }
                if (compressionUnits != NULL) {
                    threadUnits.push_back(std::make_pair(offset, compressionUnit[2]));
                }
                reader.bufferPos += sizeof(compressionUnit) + compressionUnit[3];
            }
            releaseExchangeReader(reader);
        }
        ZSTD_freeDCtx(dctx);
        if (compressionUnits != NULL) {
#pragma omp critical
            compressionUnits->insert(compressionUnits->end(), threadUnits.begin(), threadUnits.end());
        }
    }
    return nextOffset;
}

void MMseqsNode::closeExchangeFiles(std::vector<FILE *> &files, const std::string &prefix) {
    for (size_t node = 0; node < files.size(); node++) {
        if (files[node] != NULL && fclose(files[node]) != 0) {
            Debug(Debug::ERROR) << "Cannot close " << prefix << "." << node << "\n";
            EXIT(EXIT_FAILURE);
        }
    }
}

static const size_t BALANCE_BINS_PER_NODE = 1024;

static size_t getBinKey(size_t keyEnd, size_t bin) {
    size_t bins = BALANCE_BINS_PER_NODE * MMseqsNode::count;
    return keyEnd / bins * bin + keyEnd % bins * bin / bins;
}

static void addBinOffsets(const ClusterPair *pairs, size_t pairCount, bool (*compare)(const ClusterPair &, const ClusterPair &), size_t keyEnd, std::vector<size_t> &binOffsets) {
    size_t bins = BALANCE_BINS_PER_NODE * MMseqsNode::count;
    size_t flushBegin = binOffsets.size();
    binOffsets.resize(flushBegin + bins + 1);
#pragma omp parallel for schedule(static)
    for (size_t bin = 0; bin < bins; bin++) {
        DBKeyType binKey = static_cast<DBKeyType>(getBinKey(keyEnd, bin));
        ClusterPair binFirstPair = { binKey, binKey };
        binOffsets[flushBegin + bin] = std::lower_bound(pairs, pairs + pairCount, binFirstPair, compare) - pairs;
    }
    binOffsets[flushBegin + bins] = pairCount;
}

// 0 resets, else key delta + 1 and zigzag delta
void MMseqsNode::encodeExchangeRecords(const char *records, std::vector<size_t> &sliceOffsets, std::vector<size_t> &cuts, size_t skipBegin, size_t skipEnd,
                                       bool isClusterPair, bool (*compare)(const ClusterPair &, const ClusterPair &), std::vector<std::vector<char> > &sliceRecords) {
    bool byMember = compare == ClusterPair::compareByMember;
    size_t headerSize = sizeof(ClusterPair) + (isClusterPair ? 0 : sizeof(unsigned int));
    size_t slices = sliceOffsets.size() - 1;
    sliceRecords.resize(slices);
    std::vector<size_t> cutSliceOffsets(cuts.size(), 0);
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t slice = 0; slice < slices; slice++) {
        std::vector<char> &encoded = sliceRecords[slice];
        size_t encodedSize = 0;
        size_t cut = std::upper_bound(cuts.begin(), cuts.end(), sliceOffsets[slice]) - cuts.begin();
        ClusterPair previous = { 0, 0 };
        bool isDeltaReset = true;
        for (size_t pos = sliceOffsets[slice]; pos < sliceOffsets[slice + 1];) {
            for (; cut < cuts.size() && cuts[cut] <= pos; cut++) {
                cutSliceOffsets[cut] = encodedSize;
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
                previous.repKey = 0;
                previous.memberKey = 0;
                *data++ = 0;
                isDeltaReset = false;
            }
            DBKeyType key = byMember ? pair.memberKey : pair.repKey;
            DBKeyType otherKey = byMember ? pair.repKey : pair.memberKey;
            DBKeyType previousKey = byMember ? previous.memberKey : previous.repKey;
            uint64_t otherKeyDelta = static_cast<uint64_t>(otherKey) - ((key == previousKey) ? (byMember ? previous.repKey : previous.memberKey) : key);
            data = putVarint(data, static_cast<uint64_t>(key) - previousKey + 1);
            data = putVarint(data, (otherKeyDelta << 1) ^ (0 - (otherKeyDelta >> 63)));
            if (isClusterPair == false) {
                data = putVarint(data, length);
                memcpy(data, records + pos + headerSize, length);
                data += length;
            }
            encodedSize = data - encoded.data();
            previous = pair;
            pos += headerSize + length;
        }
        encoded.resize(encodedSize);
    }

    std::vector<size_t> recordSliceOffsets(sliceOffsets);
    sliceOffsets[0] = 0;
    for (size_t slice = 0; slice < slices; slice++) {
        sliceOffsets[slice + 1] = sliceOffsets[slice] + sliceRecords[slice].size();
    }
    for (size_t i = 0; i < cuts.size(); i++) {
        size_t slice = std::upper_bound(recordSliceOffsets.begin(), recordSliceOffsets.end(), cuts[i]) - recordSliceOffsets.begin() - 1;
        cuts[i] = sliceOffsets[slice] + ((recordSliceOffsets[slice] == cuts[i]) ? 0 : cutSliceOffsets[i]);
    }
}

// sliceOffsets become offsets in the file part
static void writeEncodedPairs(const ClusterPair *pairs, size_t pairCount, std::vector<size_t> &cuts, size_t skipBegin, size_t skipEnd, bool (*compare)(const ClusterPair &, const ClusterPair &),
                              FILE *file, const std::string &fileName, std::vector<size_t> &sliceOffsets) {
    int threads = Parameters::getInstance().threads;
    sliceOffsets.resize(threads + 1);
    for (int thread = 0; thread <= threads; thread++) {
        sliceOffsets[thread] = pairCount * thread / threads * sizeof(ClusterPair);
    }
    std::vector<std::vector<char> > sliceRecords;
    MMseqsNode::encodeExchangeRecords((const char *) pairs, sliceOffsets, cuts, skipBegin, skipEnd, true, compare, sliceRecords);
    for (int thread = 0; thread < threads; thread++) {
        if (fwrite(sliceRecords[thread].data(), 1, sliceRecords[thread].size(), file) != sliceRecords[thread].size()) {
            Debug(Debug::ERROR) << "Cannot write " << fileName << ". Please check the free disk space\n";
            EXIT(EXIT_FAILURE);
        }
    }
}

static size_t writePairs(ClusterPair *pairs, size_t pairCount, bool (*compare)(const ClusterPair &, const ClusterPair &), const std::vector<size_t> &nodeKeyOffsets,
                         FILE *file, const std::string &fileName, std::vector<size_t> &indexData, size_t &writtenSize, size_t ownPairLimit) {
    std::vector<size_t> nodeOffsets(MMseqsNode::count + 1, pairCount * sizeof(ClusterPair));
    for (size_t node = 0; node < MMseqsNode::count; node++) {
        ClusterPair nodeFirstPair = { static_cast<DBKeyType>(nodeKeyOffsets[node]), static_cast<DBKeyType>(nodeKeyOffsets[node]) };
        nodeOffsets[node] = (std::lower_bound(pairs, pairs + pairCount, nodeFirstPair, compare) - pairs) * sizeof(ClusterPair);
    }

    size_t ownBegin = nodeOffsets[MMseqsNode::rank] / sizeof(ClusterPair);
    size_t ownEnd = ownBegin + std::min(nodeOffsets[MMseqsNode::rank + 1] / sizeof(ClusterPair) - ownBegin, ownPairLimit);
    std::vector<size_t> sliceOffsets;
    writeEncodedPairs(pairs, pairCount, nodeOffsets, ownBegin * sizeof(ClusterPair), ownEnd * sizeof(ClusterPair), compare, file, fileName, sliceOffsets);
    if (ownBegin > 0) {
        memmove(pairs, pairs + ownBegin, (ownEnd - ownBegin) * sizeof(ClusterPair));
    }
    // one index line per thread group
    size_t threads = sliceOffsets.size() - 1;
    size_t lines = std::max((size_t) 1, threads / MMseqsNode::count);
    for (size_t line = 0; line < lines; line++) {
        MMseqsNode::addExchangeFlush(indexData, writtenSize, nodeOffsets, 0, 0, sliceOffsets[threads * line / lines], sliceOffsets[threads * (line + 1) / lines]);
    }
    return ownEnd - ownBegin;
}

MMseqsNode::ClusterPairWriter::ClusterPairWriter(const std::string &exchange, size_t pairCapacity, bool (*compare)(const ClusterPair &, const ClusterPair &), const std::vector<size_t> &nodeKeyOffsets,
                                                 std::vector<size_t> *balancedKeyOffsets)
    : exchange(exchange), fileName(exchange + "." + SSTR(rank)), file(FileUtil::openAndDelete(fileName.c_str(), "w")), pairs(static_cast<ClusterPair *>(malloc(pairCapacity * sizeof(ClusterPair)))),
      pairCapacity(pairCapacity), pairCount(0), compare(compare), nodeKeyOffsets(nodeKeyOffsets), balancedKeyOffsets(balancedKeyOffsets), writtenSize(0), keptPairCount(0) {
    Util::checkAllocation(pairs, "Can not allocate pairs memory in ClusterPairWriter");
}

MMseqsNode::ClusterPairWriter::~ClusterPairWriter() {
    free(pairs);
}

void MMseqsNode::ClusterPairWriter::flush() {
    SORT_PARALLEL(pairs, pairs + pairCount, compare);
    if (balancedKeyOffsets != NULL) {
        addBinOffsets(pairs, pairCount, compare, nodeKeyOffsets[count], binOffsets);
        // each bin decodes on its own
        std::vector<size_t> binCuts(binOffsets.end() - BALANCE_BINS_PER_NODE * count - 1, binOffsets.end());
        for (size_t bin = 0; bin < binCuts.size(); bin++) {
            binCuts[bin] *= sizeof(ClusterPair);
        }
        std::vector<size_t> sliceOffsets;
        writeEncodedPairs(pairs, pairCount, binCuts, 0, 0, compare, file, fileName, sliceOffsets);
        binByteOffsets.insert(binByteOffsets.end(), binCuts.begin(), binCuts.end());
        pairCount = 0;
        return;
    }

    size_t ownPairCount = writePairs(pairs, pairCount, compare, nodeKeyOffsets, file, fileName, indexData, writtenSize, pairCapacity - keptPairCount);
    if (ownPairCount > 0) {
        ClusterPair *ownPairs = static_cast<ClusterPair *>(malloc(ownPairCount * sizeof(ClusterPair)));
        Util::checkAllocation(ownPairs, "Can not allocate own pairs memory in ClusterPairWriter");
        memcpy(ownPairs, pairs, ownPairCount * sizeof(ClusterPair));
        keepOwnExchangeRecords(exchange, (char *) ownPairs, ownPairCount * sizeof(ClusterPair));
        keptPairCount += ownPairCount;
    }
    pairCount = 0;
}

std::string MMseqsNode::ClusterPairWriter::close(const uint64_t *singletonBits, size_t firstKey, size_t keyCount) {
    SORT_PARALLEL(pairs, pairs + pairCount, compare);
    if (balancedKeyOffsets != NULL) {
        addBinOffsets(pairs, pairCount, compare, nodeKeyOffsets[count], binOffsets);
        size_t bins = BALANCE_BINS_PER_NODE * count;
        size_t keyEnd = nodeKeyOffsets[count];
        std::vector<uint64_t> binLines(bins, 0);
#pragma omp parallel for schedule(static)
        for (size_t bin = 0; bin < bins; bin++) {
            for (size_t binOffset = bin; binOffset < binOffsets.size(); binOffset += bins + 1) {
                binLines[bin] += binOffsets[binOffset + 1] - binOffsets[binOffset];
            }
            size_t from = std::max(firstKey, getBinKey(keyEnd, bin));
            size_t to = std::min(firstKey + keyCount, getBinKey(keyEnd, bin + 1));
            if (singletonBits != NULL && from < to) {
                binLines[bin] += Util::countSetBits(singletonBits, from - firstKey, to - firstKey);
            }
        }

        std::string binFile = exchange + ".bins";
        publishRunFile(binFile + "." + SSTR(rank), std::string((const char *) binLines.data(), bins * sizeof(uint64_t)));
        std::vector<uint64_t> nodeBinOffsets(count + 1, bins);
        if (isMaster()) {
            std::string nodeBinLines = gatherRunFiles(binFile + ".");
            std::fill(binLines.begin(), binLines.end(), 0);
            for (size_t i = 0; i < count * bins; i++) {
                uint64_t lines;
                memcpy(&lines, nodeBinLines.data() + i * sizeof(uint64_t), sizeof(uint64_t));
                binLines[i % bins] += lines;
            }
            uint64_t totalLines = 0;
            for (size_t bin = 0; bin < bins; bin++) {
                totalLines += binLines[bin];
            }
            nodeBinOffsets[0] = 0;
            size_t bin = 0;
            uint64_t linesBefore = 0;
            for (size_t node = 1; node < count; node++) {
                while (linesBefore * count < totalLines * node) {
                    linesBefore += binLines[bin++];
                }
                nodeBinOffsets[node] = bin;
            }
            publishRunFile(binFile, std::string((const char *) nodeBinOffsets.data(), nodeBinOffsets.size() * sizeof(uint64_t)));
        }

        std::string cuts = waitForRunFile(binFile);
        removeOnceRead(binFile);
        memcpy(nodeBinOffsets.data(), cuts.data(), nodeBinOffsets.size() * sizeof(uint64_t));
        balancedKeyOffsets->resize(count + 1);
        for (size_t node = 0; node <= count; node++) {
            (*balancedKeyOffsets)[node] = getBinKey(keyEnd, nodeBinOffsets[node]);
        }

        std::vector<size_t> nodeOffsets(count + 1);
        size_t lines = std::max((size_t) 1, static_cast<size_t>(Parameters::getInstance().threads) / count);
        for (size_t flushBegin = 0; flushBegin < binByteOffsets.size(); flushBegin += bins + 1) {
            for (size_t node = 0; node <= count; node++) {
                nodeOffsets[node] = binByteOffsets[flushBegin + nodeBinOffsets[node]];
            }
            for (size_t line = 0; line < lines; line++) {
                addExchangeFlush(indexData, writtenSize, nodeOffsets, 0, 0, binByteOffsets[flushBegin + bins * line / lines], binByteOffsets[flushBegin + bins * (line + 1) / lines]);
            }
        }
        std::vector<size_t>().swap(binOffsets);
        std::vector<size_t>().swap(binByteOffsets);
    }

    size_t ownPairCount = 0;
    if (pairCount > 0) {
        ownPairCount = writePairs(pairs, pairCount, compare, (balancedKeyOffsets != NULL) ? *balancedKeyOffsets : nodeKeyOffsets, file, fileName, indexData, writtenSize, pairCapacity - keptPairCount);
        pairCount = 0;
    }
    if (ownPairCount > 0) {
        pairs = static_cast<ClusterPair *>(realloc(pairs, ownPairCount * sizeof(ClusterPair)));
        Util::checkAllocation(pairs, "Can not shrink pairs memory in ClusterPairWriter");
        keepOwnExchangeRecords(exchange, (char *) pairs, ownPairCount * sizeof(ClusterPair));
    } else {
        Util::releasePages(pairs, pairCapacity * sizeof(ClusterPair));
        free(pairs);
    }
    pairs = NULL;
    return closeExchange(file, fileName, exchange + ".index", indexData);
}

static const size_t CLUSTER_SPLIT_MEMORY_DIVISOR = 16;
static const size_t RECEIVED_MEMORY_DIVISOR = 64;

static void writeKeyBits(const std::string &bitsFile, const uint64_t *bits, size_t firstKey, size_t keyCount) {
    FILE *file = FileUtil::openAndDelete(bitsFile.c_str(), "w");
    uint64_t header[2] = { firstKey, keyCount };
    size_t words = (keyCount + 63) / 64;
    if (fwrite(header, sizeof(uint64_t), 2, file) != 2 || fwrite(bits, sizeof(uint64_t), words, file) != words) {
        Debug(Debug::ERROR) << "Cannot write " << bitsFile << ". Please check the free disk space\n";
        EXIT(EXIT_FAILURE);
    }
    FileUtil::closeSharedFile(file, bitsFile);
}

static bool readEntryKeys(DBReader<DBKeyType> &cluDb, DBReader<DBKeyType>::Index &entry, size_t memoryLimit, std::vector<char> &buffer, std::vector<DBKeyType> &keys) {
    buffer.resize(std::min(memoryLimit / CLUSTER_SPLIT_MEMORY_DIVISOR, BatchReader::MAX_INFLIGHT_READ_SIZE));
    // without the trailing '\0'
    size_t size = std::min(buffer.size() - 1, entry.length - 1);
    if (size == 0) {
        std::vector<char>().swap(buffer);
        return false;
    }
    cluDb.readData(entry.offset, size, buffer.data());
    size_t keySize = size;
    while (buffer[keySize - 1] != '\n') {
        keySize--;
    }
    buffer[keySize] = '\0';
    keys.clear();
    char keyBuffer[255];
    for (char *data = buffer.data(); *data != '\0'; data = Util::skipLine(data)) {
        Util::parseKey(data, keyBuffer);
        keys.push_back(Util::fast_atoi<DBKeyType>(keyBuffer));
    }
    entry.offset += keySize;
    entry.length -= keySize;
    return true;
}

// members with an entry have repKey DB_KEY_INVALID
static void sendMembersWithoutEntry(MMseqsNode::ClusterPairWriter &pairWriter, const ClusterPair *pairs, size_t pairCount, uint64_t *representativeBits, size_t firstKey) {
    for (size_t i = 0; i < pairCount; i++) {
        if (pairs[i].repKey != DB_KEY_INVALID) {
            pairWriter.add(pairs[i].repKey, pairs[i].memberKey);
            representativeBits[(pairs[i].memberKey - firstKey) / 64] &= ~(1ULL << ((pairs[i].memberKey - firstKey) % 64));
        }
    }
}

// empty if its first entry is larger than splitSize
size_t MMseqsNode::findSplitEnd(DBReader<DBKeyType> &cluDb, size_t splitBegin, size_t splitOffset, size_t splitSize, size_t splitEntries, size_t entryEnd) {
    size_t sizeEnd = (splitOffset + splitSize >= cluDb.getDataSize()) ? cluDb.getSize() : cluDb.findEntryByOffset(splitOffset + splitSize + 1) - 1;
    return std::min(std::min(sizeEnd, splitBegin + splitEntries), entryEnd);
}

std::string MMseqsNode::sendClusterPairs(const std::string &clu, bool withRepresentative, bool (*compare)(const ClusterPair &, const ClusterPair &), const std::vector<size_t> &nodeKeyOffsets,
                                         const std::string &exchange, const std::string &receivedIndex, const std::string &receivedPrefix,
                                         uint64_t *representativeBits, const std::vector<size_t> &cluKeyOffsets, size_t firstKey, size_t keyCount,
                                         std::vector<size_t> *balancedKeyOffsets) {
    std::vector<ExchangeReader> receivedReaders;
    std::vector<FILE *> receivedFiles;
    if (receivedPrefix.empty() == false) {
        openExchange(receivedIndex, receivedPrefix, receivedReaders, receivedFiles);
    }

    size_t memoryLimit = Util::computeMemory(Parameters::getInstance().splitMemoryLimit);
    ClusterPairWriter pairWriter(exchange, memoryLimit / 4 / sizeof(ClusterPair), compare, nodeKeyOffsets, balancedKeyOffsets);

    std::vector<DBKeyType> repKeys;
    std::vector<size_t> pairOffsets;
    std::vector<char> received;
    std::vector<char> entryBuffer;
    std::vector<DBKeyType> streamedKeys;
    for (size_t node = 0; node < count; node++) {
        if (cluKeyOffsets.empty() ? node != rank : std::max(firstKey, cluKeyOffsets[node]) >= std::min(firstKey + keyCount, cluKeyOffsets[node + 1])) {
            continue;
        }
        DBReader<DBKeyType> cluDb((clu + "." + SSTR(node)).c_str(), (clu + ".index." + SSTR(node)).c_str(), Parameters::getInstance().threads,
                                  DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_LINFINITY);
        cluDb.open(DBReader<DBKeyType>::NOSORT);
        size_t entryBegin = cluKeyOffsets.empty() ? 0 : cluDb.findEntryByKey(firstKey);
        size_t entryEnd = cluKeyOffsets.empty() ? cluDb.getSize() : cluDb.findEntryByKey(firstKey + keyCount);
        size_t splitSize = memoryLimit / CLUSTER_SPLIT_MEMORY_DIVISOR;
        size_t splitEntries = std::max((size_t) 1, memoryLimit / CLUSTER_SPLIT_MEMORY_DIVISOR / (2 * sizeof(uint64_t) + 2 * sizeof(size_t)));
        std::vector<DBKeyType> entryKeys;
        DBReader<DBKeyType>::Index streamedEntry;
        size_t splitOffset = (entryBegin < entryEnd) ? cluDb.getIndexEntry(entryBegin).offset : 0;
        for (size_t splitBegin = entryBegin, splitEnd = findSplitEnd(cluDb, entryBegin, splitOffset, splitSize, splitEntries, entryEnd), nextSplitEnd; splitBegin < entryEnd; splitBegin = splitEnd, splitEnd = nextSplitEnd) {
            bool isStreamed = splitEnd == splitBegin;
            if (isStreamed) {
                streamedEntry = cluDb.getIndexEntry(splitBegin);
                entryKeys.assign(1, streamedEntry.id);
                splitOffset += streamedEntry.length;
                splitEnd++;
            } else {
                cluDb.loadData(splitBegin, splitEnd);
                entryKeys.resize(splitEnd - splitBegin);
#pragma omp parallel for schedule(static) reduction(+:splitOffset)
                for (size_t i = splitBegin; i < splitEnd; i++) {
                    entryKeys[i - splitBegin] = cluDb.getDbKey(i);
                    splitOffset += cluDb.getEntryLen(i);
                }
            }

            nextSplitEnd = findSplitEnd(cluDb, splitEnd, splitOffset, splitSize, splitEntries, entryEnd);
            if (nextSplitEnd > splitEnd) {
                cluDb.prefetchData(splitEnd, nextSplitEnd);
            }
            repKeys = entryKeys;
            if (representativeBits != NULL) {
                for (size_t i = 0; i < entryKeys.size(); i++) {
                    representativeBits[(entryKeys[i] - firstKey) / 64] &= ~(1ULL << ((entryKeys[i] - firstKey) % 64));
                }
            }

            ClusterPair splitLast = { entryKeys.back(), entryKeys.back() };
            size_t receivedCount;
            while ((receivedCount = readExchangeRecordsUpTo(receivedReaders, memoryLimit / RECEIVED_MEMORY_DIVISOR, NULL, ClusterPair::compareByMember, splitLast, received, NULL, receivedPrefix)) > 0) {
                ClusterPair *receivedPairs = (ClusterPair *) received.data();
                SORT_PARALLEL(receivedPairs, receivedPairs + receivedCount, ClusterPair::compareByMember);
#pragma omp parallel for schedule(static)
                for (size_t i = 0; i < receivedCount; i++) {
                    DBKeyType memberKey = receivedPairs[i].memberKey;
                    size_t entry = std::lower_bound(entryKeys.begin(), entryKeys.end(), memberKey) - entryKeys.begin();
                    bool isEntry = entry < entryKeys.size() && entryKeys[entry] == memberKey;
                    if (isEntry == false && representativeBits == NULL) {
                        Debug(Debug::ERROR) << "Key " << memberKey << " of " << receivedPrefix << " is not an entry of " << clu << "." << rank << "\n";
                        EXIT(EXIT_FAILURE);
                    }
                    if (isEntry) {
                        repKeys[entry] = receivedPairs[i].repKey;
                        receivedPairs[i].repKey = DB_KEY_INVALID;
                    }
                }
                if (representativeBits != NULL) {
                    sendMembersWithoutEntry(pairWriter, receivedPairs, receivedCount, representativeBits, firstKey);
                }
            }
            if (isStreamed) {
                while (readEntryKeys(cluDb, streamedEntry, memoryLimit, entryBuffer, streamedKeys)) {
                    for (size_t i = 0; i < streamedKeys.size(); i++) {
                        if (withRepresentative || streamedKeys[i] != entryKeys[0]) {
                            pairWriter.add(repKeys[0], streamedKeys[i]);
                        }
                    }
                }
                continue;
            }

            pairOffsets.resize(splitEnd - splitBegin + 1);
            pairOffsets[0] = 0;
#pragma omp parallel
            {
                int thread_idx = 0;
#ifdef OPENMP
                thread_idx = omp_get_thread_num();
#endif
#pragma omp for schedule(dynamic, 100)
                for (size_t i = splitBegin; i < splitEnd; i++) {
                    pairOffsets[i - splitBegin + 1] = Util::countLines(cluDb.getData(i, thread_idx), cluDb.getEntryLen(i)) - (withRepresentative ? 0 : 1);
                }
            }
            for (size_t i = 1; i < pairOffsets.size(); i++) {
                pairOffsets[i] += pairOffsets[i - 1];
            }
            for (size_t firstEntry = splitBegin; firstEntry < splitEnd;) {
                size_t firstPair = pairOffsets[firstEntry - splitBegin];
                size_t endEntry = splitBegin + (std::upper_bound(pairOffsets.begin() + (firstEntry - splitBegin) + 1, pairOffsets.end(),
                                                                       firstPair + pairWriter.pairCapacity - pairWriter.pairCount) - pairOffsets.begin()) - 1;
                if (endEntry == firstEntry) {
                    pairWriter.flush();
                    continue;
                }
#pragma omp parallel
                {
                    int thread_idx = 0;
#ifdef OPENMP
                    thread_idx = omp_get_thread_num();
#endif
                    char keyBuffer[255];
#pragma omp for schedule(dynamic, 100)
                    for (size_t i = firstEntry; i < endEntry; i++) {
                        DBKeyType entryKey = cluDb.getDbKey(i);
                        char *data = cluDb.getData(i, thread_idx);
                        size_t pairOffset = pairWriter.pairCount + pairOffsets[i - splitBegin] - firstPair;
                        while (*data != '\0') {
                            Util::parseKey(data, keyBuffer);
                            DBKeyType key = Util::fast_atoi<DBKeyType>(keyBuffer);
                            if (withRepresentative || key != entryKey) {
                                pairWriter.pairs[pairOffset].repKey = repKeys[i - splitBegin];
                                pairWriter.pairs[pairOffset].memberKey = key;
                                pairOffset++;
                            }
                            data = Util::skipLine(data);
                        }
                    }
                }
                pairWriter.pairCount += pairOffsets[endEntry - splitBegin] - firstPair;
                firstEntry = endEntry;
            }
        }
        cluDb.close();
    }

    ClusterPair lastPair = { DB_KEY_INVALID, DB_KEY_INVALID };
    size_t receivedCount;
    while ((receivedCount = readExchangeRecordsUpTo(receivedReaders, memoryLimit / RECEIVED_MEMORY_DIVISOR, NULL, ClusterPair::compareByMember, lastPair, received, NULL, receivedPrefix)) > 0) {
        if (representativeBits == NULL) {
            Debug(Debug::ERROR) << "Key " << ((ClusterPair *) received.data())->memberKey << " of " << receivedPrefix << " is not an entry of " << clu << "." << rank << "\n";
            EXIT(EXIT_FAILURE);
        }
        sendMembersWithoutEntry(pairWriter, (ClusterPair *) received.data(), receivedCount, representativeBits, firstKey);
    }
    closeExchangeFiles(receivedFiles, receivedPrefix);
    if (balancedKeyOffsets != NULL && representativeBits != NULL) {
        writeKeyBits(exchange + ".bits." + SSTR(rank), representativeBits, firstKey, keyCount);
    }
    return pairWriter.close(representativeBits, firstKey, keyCount);
}

static void readKeyBits(int fd, const std::string &fileName, size_t fileOffset, size_t fileFirstKey, size_t from, size_t to, size_t firstKey, uint64_t *bits) {
    if (from >= to) {
        return;
    }
    size_t firstWord = (from - fileFirstKey) / 64;
    std::vector<uint64_t> fileBits((to - 1 - fileFirstKey) / 64 + 1 - firstWord);
    FileUtil::preadAll(fd, fileName.c_str(), (char *) fileBits.data(), fileBits.size() * sizeof(uint64_t), fileOffset + firstWord * sizeof(uint64_t));
    for (size_t word = 0; word < fileBits.size(); word++) {
        size_t wordKey = fileFirstKey + (firstWord + word) * 64;
        uint64_t value = fileBits[word];
        value &= (wordKey < from) ? ~0ULL << (from - wordKey) : ~0ULL;
        value &= (to - wordKey < 64) ? (1ULL << (to - wordKey)) - 1 : ~0ULL;
        if (wordKey < firstKey) {
            value >>= firstKey - wordKey;
        }
        size_t bit = (wordKey < firstKey) ? 0 : wordKey - firstKey;
        bits[bit / 64] |= value << (bit % 64);
        if (bit % 64 != 0) {
            bits[bit / 64 + 1] |= value >> (64 - bit % 64);
        }
    }
}

uint64_t *MMseqsNode::readRepresentativeBits(const std::string &db, const std::vector<size_t> &fileKeyOffsets, size_t firstKey, size_t keyCount) {
    size_t words = (keyCount + 63) / 64 + 1;
    uint64_t *bits = new(std::nothrow) uint64_t[words];
    Util::checkAllocation(bits, "Can not allocate representative bit memory");
    memset(bits, 0, words * sizeof(uint64_t));
    for (size_t node = 0; node + 1 < fileKeyOffsets.size(); node++) {
        size_t from = std::max(firstKey, fileKeyOffsets[node]);
        size_t to = std::min(firstKey + keyCount, fileKeyOffsets[node + 1]);
        if (from >= to) {
            continue;
        }
        std::string bitsFile = db + ".bits." + SSTR(node);
        FILE *file = FileUtil::openSharedFile(bitsFile, "r");
        uint64_t keyRange[2];
        FileUtil::preadAll(fileno(file), bitsFile.c_str(), (char *) keyRange, sizeof(keyRange), 0);
        if (keyRange[0] > from || keyRange[0] + keyRange[1] < to) {
            Debug(Debug::ERROR) << bitsFile << " does not hold the keys " << from << " to " << to << ". Run all steps on the same number of nodes\n";
            EXIT(EXIT_FAILURE);
        }
        readKeyBits(fileno(file), bitsFile, sizeof(keyRange), keyRange[0], from, to, firstKey, bits);
        if (fclose(file) != 0) {
            Debug(Debug::ERROR) << "Cannot close " << bitsFile << "\n";
            EXIT(EXIT_FAILURE);
        }
    }
    return bits;
}

void MMseqsNode::writeRepresentativeBits(const std::string &db, DBReader<DBKeyType> &seqDbr, const uint64_t *bits, size_t firstKey, size_t keyCount,
                                         const std::vector<size_t> &rangeSeedMemberCounts) {
    writeKeyBits(db + ".bits." + SSTR(rank), bits, firstKey, keyCount);
    // sixth column rep count, seventh seed member count
    const DBReader<DBKeyType>::Index *index = seqDbr.getIndex();
    std::string repIndex;
    for (size_t range = 0; range < seqDbr.getIndexSize(); range++) {
        if (seqDbr.getRangeDataFile(range) != rank) {
            continue;
        }
        size_t rangeEndKey = seqDbr.getRangeEndId(range);
        size_t repCount = Util::countSetBits(bits, index[range].id - firstKey, rangeEndKey - firstKey);
        repIndex += SSTR(index[range].id) + "\t" + SSTR(index[range].offset) + "\t" + SSTR(index[range].length) + "\t"
                  + SSTR(rangeEndKey - index[range].id) + "\t" + SSTR(rank) + "\t" + SSTR(repCount)
                  + (rangeSeedMemberCounts.empty() ? "" : "\t" + SSTR(rangeSeedMemberCounts[range])) + "\n";
    }
    publishRunFile(db + ".index." + SSTR(rank), repIndex);
}

void MMseqsNode::gatherRepresentativeIndex(const std::string &db) {
    if (isMaster()) {
        FileUtil::publishFile(db + ".index", gatherRunFiles(db + ".index."));
    }
}

std::vector<size_t> MMseqsNode::getClusterKeyOffsets(const std::string &barrierFile, const std::string &clu, size_t keyCount, const std::string &firstKeySource) {
    std::string cluIndex = firstKeySource.empty() ? clu + ".index." + SSTR(rank) : firstKeySource;
    FILE *handle = FileUtil::openSharedFile(cluIndex, "r");
    uint64_t firstPair[2];
    if (fread(firstPair, sizeof(uint64_t), 2, handle) != 2 || fclose(handle) != 0) {
        Debug(Debug::ERROR) << "Cannot read " << cluIndex << "\n";
        EXIT(EXIT_FAILURE);
    }
    std::string firstKeys = barrier(barrierFile, SSTR(firstPair[0]) + "\n");
    removeOnceRead(barrierFile);
    std::vector<size_t> offsets(count + 1, keyCount);
    char *line = (char *) firstKeys.c_str();
    for (size_t node = 0; node < count; node++, line = Util::skipLine(line)) {
        offsets[node] = Util::fast_atoi<size_t>(line);
    }
    for (size_t node = count; node > 0; node--) {
        offsets[node - 1] = std::min(offsets[node - 1], offsets[node]);
    }
    return offsets;
}

std::vector<size_t> MMseqsNode::getBalancedClusterKeyOffsets(const std::string &file, const std::string &clu, size_t keyCount) {
    if (isMaster()) {
        std::vector<size_t> partOffsets(count + 1, 0);
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t node = 0; node < count; node++) {
            DBReader<DBKeyType> cluDb((clu + "." + SSTR(node)).c_str(), (clu + ".index." + SSTR(node)).c_str(), 1, DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_LINFINITY);
            cluDb.open(DBReader<DBKeyType>::NOSORT);
            partOffsets[node + 1] = cluDb.getDataSize();
            cluDb.close();
        }
        for (size_t node = 0; node < count; node++) {
            partOffsets[node + 1] += partOffsets[node];
        }

        std::vector<size_t> splitFirstKeys(count, keyCount);
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t split = 1; split < count; split++) {
            size_t offset = partOffsets[count] * split / count;
            size_t node = std::upper_bound(partOffsets.begin(), partOffsets.end(), offset) - partOffsets.begin() - 1;
            if (node == count) {
                continue;
            }
            DBReader<DBKeyType> cluDb((clu + "." + SSTR(node)).c_str(), (clu + ".index." + SSTR(node)).c_str(), 1, DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_LINFINITY);
            cluDb.open(DBReader<DBKeyType>::NOSORT);
            size_t entry = cluDb.findEntryByOffset(offset - partOffsets[node]);
            splitFirstKeys[split] = (entry < cluDb.getSize()) ? static_cast<size_t>(cluDb.getIndexEntry(entry).id) : static_cast<size_t>(cluDb.getIndexEntry(cluDb.getSize() - 1).id) + 1;
            cluDb.close();
        }
        std::string firstKeys;
        for (size_t split = 1; split < count; split++) {
            firstKeys += SSTR(splitFirstKeys[split]) + "\n";
        }
        publishRunFile(file, firstKeys);
    }

    std::string firstKeys = waitForRunFile(file);
    removeOnceRead(file);
    std::vector<size_t> offsets(count + 1, keyCount);
    offsets[0] = 0;
    char *line = (char *) firstKeys.c_str();
    for (size_t node = 1; node < count; node++, line = Util::skipLine(line)) {
        offsets[node] = Util::fast_atoi<size_t>(line);
    }
    return offsets;
}

void MMseqsNode::readClusterKeys(const std::string &clu, const std::vector<size_t> &cluKeyOffsets, size_t keyBegin, size_t keyEnd, std::vector<DBKeyType> &keys) {
    keys.clear();
    size_t pairsPerRead = 1024 * 1024 / (2 * sizeof(uint64_t));
    for (size_t node = 0; node < count; node++) {
        size_t from = std::max(keyBegin, cluKeyOffsets[node]);
        size_t to = std::min(keyEnd, cluKeyOffsets[node + 1]);
        if (from >= to) {
            continue;
        }
        std::string cluData = clu + "." + SSTR(node);
        std::string cluIndex = clu + ".index." + SSTR(node);
        DBReader<DBKeyType> cluDb(cluData.c_str(), cluIndex.c_str(), 1, DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_LINFINITY);
        cluDb.open(DBReader<DBKeyType>::NOSORT);
        size_t entryBegin = cluDb.findEntryByKey(from);
        size_t entryEnd = cluDb.findEntryByKey(to);
        size_t nodeKeysBegin = keys.size();
        keys.resize(nodeKeysBegin + entryEnd - entryBegin);
#pragma omp parallel
        {
            std::vector<uint64_t> indexPairs(2 * pairsPerRead);
#pragma omp for schedule(dynamic, 1)
            for (size_t entry = entryBegin; entry < entryEnd; entry += pairsPerRead) {
                size_t pairCount = std::min(pairsPerRead, entryEnd - entry);
                cluDb.readIndexPairs(entry, entry + pairCount, indexPairs.data());
                for (size_t i = 0; i < pairCount; i++) {
                    keys[nodeKeysBegin + entry - entryBegin + i] = indexPairs[2 * i];
                }
            }
        }
        cluDb.close();
    }
}

void MMseqsNode::writeClusterThreadEntries(BatchWriter &batchWriter, FILE *dataFile, const std::string &dataFileName, FILE *indexFile, const std::string &indexFileName,
                                           std::vector<std::string> &threadData, std::vector<std::vector<uint64_t> > &threadEntries, size_t &dataSize, size_t &indexSize) {
    int threads = static_cast<int>(threadData.size());
    std::vector<size_t> threadDataOffsets(threads + 1);
    std::vector<size_t> threadEntryOffsets(threads + 1);
    threadDataOffsets[0] = dataSize;
    threadEntryOffsets[0] = indexSize;
    for (int thread = 0; thread < threads; thread++) {
        threadDataOffsets[thread + 1] = threadDataOffsets[thread] + threadData[thread].size();
        threadEntryOffsets[thread + 1] = threadEntryOffsets[thread] + threadEntries[thread].size() * sizeof(uint64_t);
    }
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int thread = 0; thread < threads; thread++) {
        std::vector<uint64_t> &entries = threadEntries[thread];
        for (size_t i = 1; i < entries.size(); i += 2) {
            entries[i] += threadDataOffsets[thread];
        }
        batchWriter.write(fileno(dataFile), dataFileName.c_str(), threadData[thread].data(), threadData[thread].size(), threadDataOffsets[thread]);
        batchWriter.write(fileno(indexFile), indexFileName.c_str(), (const char *) entries.data(), entries.size() * sizeof(uint64_t), threadEntryOffsets[thread]);
    }
    dataSize = threadDataOffsets[threads];
    indexSize = threadEntryOffsets[threads];
}

void MMseqsNode::closeClusterFiles(FILE *dataFile, const std::string &dataFileName, FILE *indexFile, const std::string &indexFileName, size_t dataSize, size_t indexSize) {
    uint64_t endEntry[2] = { static_cast<uint64_t>(DB_KEY_INVALID), static_cast<uint64_t>(dataSize) };
    FileUtil::pwriteAll(fileno(indexFile), indexFileName.c_str(), (const char *) endEntry, sizeof(endEntry), indexSize);
    if (dataFile != NULL) {
        FileUtil::closeSharedFile(dataFile, dataFileName);
    }
    FileUtil::closeSharedFile(indexFile, indexFileName);
}

static size_t findMergedPairCount(const ClusterPair *pairs, size_t pairCount, const ClusterPair *singletons, size_t singletonCount, size_t pos) {
    size_t low = (pos > singletonCount) ? pos - singletonCount : 0;
    size_t high = std::min(pos, pairCount);
    while (low < high) {
        size_t mid = low + (high - low) / 2;
        if (ClusterPair::compareByRep(pairs[mid], singletons[pos - mid - 1])) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    return low;
}

static DBKeyType getLastRepKey(const ClusterPair *pairs, const ClusterPair *singletons, size_t pairsBefore, size_t singletonsBefore) {
    bool isPair = singletonsBefore == 0 || (pairsBefore > 0 && ClusterPair::compareByRep(singletons[singletonsBefore - 1], pairs[pairsBefore - 1]));
    return isPair ? pairs[pairsBefore - 1].repKey : singletons[singletonsBefore - 1].repKey;
}

void MMseqsNode::writeClusterPairs(const std::string &index, const std::string &prefix, const std::string &clu, const uint64_t *singletonBits, size_t firstKey, size_t keyCount) {
    const Parameters &par = Parameters::getInstance();
    std::vector<ExchangeReader> repReaders;
    std::vector<FILE *> repFiles;
    openExchange(index, prefix, repReaders, repFiles);

    size_t memoryLimit = Util::computeMemory(par.splitMemoryLimit);
    std::string resultDb = clu + "." + SSTR(rank);
    std::string resultIndex = clu + ".index." + SSTR(rank);
    FILE *dataFile = FileUtil::openAndDelete(resultDb.c_str(), "w");
    FILE *indexFile = FileUtil::openAndDelete(resultIndex.c_str(), "w");
    size_t dataSize = 0;
    size_t indexSize = 0;
    BatchWriter batchWriter(memoryLimit / 16, par.threads, fileno(dataFile));

    std::vector<char> records;
    std::vector<ClusterPair> singletons;
    std::vector<size_t> threadSingletonOffsets(par.threads + 1, 0);
    std::vector<std::string> threadData(par.threads);
    std::vector<std::vector<uint64_t> > threadEntries(par.threads);
    DBKeyType previousRepKey = DB_KEY_INVALID;
    size_t splitKeys = std::max((size_t) 1, memoryLimit / 16 / sizeof(ClusterPair));
    size_t keyEnd = firstKey + keyCount;
    for (size_t splitBegin = firstKey; splitBegin < keyEnd; splitBegin += splitKeys) {
        size_t splitEnd = std::min(keyEnd, splitBegin + splitKeys);
        ClusterPair lastPair = { static_cast<DBKeyType>(splitEnd - 1), DB_KEY_INVALID };
        size_t nextSingletonKey = splitBegin;
        size_t pairCount;
        do {
            pairCount = readExchangeRecordsUpTo(repReaders, memoryLimit / 8, NULL, ClusterPair::compareByRep, lastPair, records, NULL, prefix);
            ClusterPair *pairs = (ClusterPair *) records.data();
            SORT_PARALLEL(pairs, pairs + pairCount, ClusterPair::compareByRep);
            singletons.clear();
            if (singletonBits != NULL) {
                size_t singletonEnd = (pairCount > 0) ? std::max(nextSingletonKey, (size_t) (pairs[pairCount - 1].repKey + 1)) : splitEnd;
                size_t bitBegin = nextSingletonKey - firstKey;
                size_t bitEnd = singletonEnd - firstKey;
                size_t wordBegin = bitBegin / 64;
                size_t wordCount = (bitEnd + 63) / 64 - wordBegin;
#pragma omp parallel for schedule(dynamic, 1)
                for (int thread = 0; thread < par.threads; thread++) {
                    threadSingletonOffsets[thread + 1] = Util::countSetBits(singletonBits, std::max(bitBegin, (wordBegin + wordCount * thread / par.threads) * 64),
                                                                            std::min(bitEnd, (wordBegin + wordCount * (thread + 1) / par.threads) * 64));
                }
                for (int thread = 0; thread < par.threads; thread++) {
                    threadSingletonOffsets[thread + 1] += threadSingletonOffsets[thread];
                }
                singletons.resize(threadSingletonOffsets[par.threads]);
#pragma omp parallel for schedule(dynamic, 1)
                for (int thread = 0; thread < par.threads; thread++) {
                    size_t singleton = threadSingletonOffsets[thread];
                    for (size_t word = wordBegin + wordCount * thread / par.threads; word < wordBegin + wordCount * (thread + 1) / par.threads; word++) {
                        uint64_t bits = singletonBits[word] & ((word == wordBegin) ? ~0ULL << (bitBegin % 64) : ~0ULL);
                        if (bitEnd - word * 64 < 64) {
                            bits &= (1ULL << (bitEnd - word * 64)) - 1;
                        }
                        for (; bits != 0; bits &= bits - 1) {
                            DBKeyType key = firstKey + word * 64 + __builtin_ctzll(bits);
                            singletons[singleton].repKey = key;
                            singletons[singleton].memberKey = key;
                            singleton++;
                        }
                    }
                }
                nextSingletonKey = std::max(nextSingletonKey, singletonEnd);
            }

            size_t singletonCount = singletons.size();
            size_t writeCount = pairCount + singletonCount;
            if (writeCount == 0) {
                break;
            }
#pragma omp parallel for schedule(dynamic, 1)
            for (int thread = 0; thread < par.threads; thread++) {
                std::string &data = threadData[thread];
                std::vector<uint64_t> &entries = threadEntries[thread];
                data.clear();
                entries.clear();
                char buffer[32];
                size_t begin = writeCount * thread / par.threads;
                size_t end = writeCount * (thread + 1) / par.threads;
                size_t pair = findMergedPairCount(pairs, pairCount, singletons.data(), singletonCount, begin);
                size_t singleton = begin - pair;
                size_t endPair = findMergedPairCount(pairs, pairCount, singletons.data(), singletonCount, end);
                size_t endSingleton = end - endPair;
                DBKeyType repKey = (begin > 0) ? getLastRepKey(pairs, singletons.data(), pair, singleton) : previousRepKey;
                while (pair < endPair || singleton < endSingleton) {
                    const ClusterPair &next = (singleton == endSingleton || (pair < endPair && ClusterPair::compareByRep(pairs[pair], singletons[singleton]))) ? pairs[pair++] : singletons[singleton++];
                    if (next.repKey != repKey) {
                        if (repKey != DB_KEY_INVALID) {
                            data.push_back('\0');
                        }
                        repKey = next.repKey;
                        entries.push_back(static_cast<uint64_t>(repKey));
                        entries.push_back(data.size());
                        char *tmpBuff = Itoa::u64toa_sse2(static_cast<uint64_t>(repKey), buffer);
                        *(tmpBuff - 1) = '\n';
                        data.append(buffer, tmpBuff - buffer);
                    }
                    if (next.memberKey != repKey) {
                        char *tmpBuff = Itoa::u64toa_sse2(static_cast<uint64_t>(next.memberKey), buffer);
                        *(tmpBuff - 1) = '\n';
                        data.append(buffer, tmpBuff - buffer);
                    }
                }
            }
            writeClusterThreadEntries(batchWriter, dataFile, resultDb, indexFile, resultIndex, threadData, threadEntries, dataSize, indexSize);
            previousRepKey = getLastRepKey(pairs, singletons.data(), pairCount, singletonCount);
        } while (pairCount > 0);
    }

    batchWriter.waitWrites();
    if (previousRepKey != DB_KEY_INVALID) {
        FileUtil::pwriteAll(fileno(dataFile), resultDb.c_str(), "\0", 1, dataSize);
        dataSize++;
    }
    closeClusterFiles(dataFile, resultDb, indexFile, resultIndex, dataSize, indexSize);
    closeExchangeFiles(repFiles, prefix);
}

void MMseqsNode::removeExchanges(const std::string &prefix, const std::string &lastExchange, const std::vector<std::string> &exchanges, std::string phaseValues) {
    addPhaseValue(phaseValues, "Data sent", formatBytes(sentExchangeSize) + ", " + formatBytes(sentOtherNodeExchangeSize) + " of it to other nodes");
    printPhaseValues(phaseValues);
    barrier(prefix + ".merged");
    FileUtil::removeSharedFile(lastExchange + "." + SSTR(rank));
    for (size_t i = 0; isMaster() && i < exchanges.size(); i++) {
        FileUtil::removeSharedFile(exchanges[i] + ".index");
    }
    removeOnceRead(prefix + ".merged");
}
