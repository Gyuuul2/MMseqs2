#include "kmermatcher.h"
#include "BatchReader.h"
#include "ByteParser.h"
#include "DBWriter.h"
#include "Debug.h"
#include "FastSort.h"
#include "LinfinityUtil.h"
#include "MMseqsNode.h"
#include "S3Client.h"
#include "Timer.h"
#include "simd.h"

#include <algorithm>
#include <fcntl.h>
#include <functional>
#include <numeric>
#include <queue>
#include <unistd.h>

static const unsigned int MAX_STEP_BITS = 64 - CHAR_BIT;

struct BitWriter {
    char *buffer = NULL;
    size_t bufferSize = 0;
    size_t bufferPos = 0;
    uint64_t bitBuffer = 0;
    unsigned int bitCount = 0;
};

struct BitReader {
    const char *buffer = NULL;
    size_t bufferSize = 0;
    size_t bufferPos = 0;
    uint64_t bitBuffer = 0;
    unsigned int bitCount = 0;
};

// bytes past bufferPos are rewritten later, buffers end with 8 spare bytes
static inline void putStepBits(BitWriter &writer, uint64_t value, unsigned int bits) {
    if (writer.bufferSize - writer.bufferPos < sizeof(uint64_t)) {
        Debug(Debug::ERROR) << "Cannot write more than " << writer.bufferSize << " bytes to a bit buffer\n";
        EXIT(EXIT_FAILURE);
    }
    uint64_t bitBuffer = writer.bitBuffer | ((value & ((1ULL << bits) - 1)) << writer.bitCount);
    unsigned int bitCount = writer.bitCount + bits;
    char *out = writer.buffer + writer.bufferPos;
    for (unsigned int i = 0; i < sizeof(uint64_t); i++) {
        out[i] = static_cast<char>(bitBuffer >> (CHAR_BIT * i));
    }
    unsigned int byteCount = bitCount / CHAR_BIT;
    writer.bufferPos += byteCount;
    writer.bitBuffer = bitBuffer >> (CHAR_BIT * byteCount);
    writer.bitCount = bitCount - CHAR_BIT * byteCount;
}

static inline void putBits(BitWriter &writer, uint64_t value, unsigned int width) {
    for (; width > MAX_STEP_BITS; width -= MAX_STEP_BITS) {
        putStepBits(writer, value, MAX_STEP_BITS);
        value >>= MAX_STEP_BITS;
    }
    putStepBits(writer, value, width);
}

static inline void loadBitBytes(BitReader &reader) {
    uint64_t word = 0;
    for (unsigned int i = 0; i < sizeof(uint64_t); i++) {
        word |= static_cast<uint64_t>(static_cast<unsigned char>(reader.buffer[reader.bufferPos + i])) << (CHAR_BIT * i);
    }
    unsigned int byteCount = (63 - reader.bitCount) / CHAR_BIT;
    reader.bitBuffer |= (word & ((1ULL << (CHAR_BIT * byteCount)) - 1)) << reader.bitCount;
    reader.bufferPos += byteCount;
    reader.bitCount += CHAR_BIT * byteCount;
}

static inline uint64_t getBits(BitReader &reader, unsigned int width) {
    uint64_t value = 0;
    for (unsigned int bitPos = 0; bitPos < width; bitPos += MAX_STEP_BITS) {
        unsigned int bits = std::min(width - bitPos, MAX_STEP_BITS);
        if (reader.bitCount < bits && reader.bufferSize - reader.bufferPos >= sizeof(uint64_t)) {
            loadBitBytes(reader);
        }
        for (; reader.bitCount < bits; reader.bitCount += CHAR_BIT) {
            if (reader.bufferPos == reader.bufferSize) {
                Debug(Debug::ERROR) << "Cannot read more than " << reader.bufferSize << " bytes from a bit buffer\n";
                EXIT(EXIT_FAILURE);
            }
            reader.bitBuffer |= static_cast<uint64_t>(static_cast<unsigned char>(reader.buffer[reader.bufferPos++])) << reader.bitCount;
        }
        value |= (reader.bitBuffer & ((1ULL << bits) - 1)) << bitPos;
        reader.bitBuffer >>= bits;
        reader.bitCount -= bits;
    }
    return value;
}

static inline uint64_t getUnary(BitReader &reader) {
    uint64_t zeros = 0;
    while (reader.bitBuffer == 0) {
        zeros += reader.bitCount;
        if (reader.bufferSize - reader.bufferPos >= sizeof(uint64_t)) {
            reader.bitCount = 0;
            loadBitBytes(reader);
            continue;
        }
        if (reader.bufferPos == reader.bufferSize) {
            Debug(Debug::ERROR) << "Cannot read more than " << reader.bufferSize << " bytes from a bit buffer\n";
            EXIT(EXIT_FAILURE);
        }
        reader.bitBuffer = static_cast<unsigned char>(reader.buffer[reader.bufferPos++]);
        reader.bitCount = CHAR_BIT;
    }
    unsigned int bit = __builtin_ctzll(reader.bitBuffer);
    reader.bitBuffer >>= bit + 1;
    reader.bitCount -= bit + 1;
    return zeros + bit;
}

// value >= 1
static inline void putEliasGamma(BitWriter &writer, size_t value) {
    unsigned int valueBits = MathUtil::getBitWidth(value) - 1;
    if (valueBits < 32) {
        putBits(writer, ((value ^ (1ULL << valueBits)) << (valueBits + 1)) | (1ULL << valueBits), 2 * valueBits + 1);
        return;
    }
    putBits(writer, 0, valueBits);
    putBits(writer, 1, 1);
    putBits(writer, value ^ (1ULL << valueBits), valueBits);
}

static inline size_t getEliasGamma(BitReader &reader) {
    unsigned int valueBits = getUnary(reader);
    return (1ULL << valueBits) | getBits(reader, valueBits);
}

static inline void putRice(BitWriter &writer, uint64_t value, unsigned int bits) {
    uint64_t quotient = value >> bits;
    if (quotient < 64 - bits) {
        putBits(writer, ((value & ((1ULL << bits) - 1)) << quotient << 1) | (1ULL << quotient), quotient + 1 + bits);
        return;
    }
    for (; quotient >= MAX_STEP_BITS; quotient -= MAX_STEP_BITS) {
        putStepBits(writer, 0, MAX_STEP_BITS);
    }
    putStepBits(writer, 1ULL << quotient, quotient + 1);
    putBits(writer, value, bits);
}

static inline uint64_t getRice(BitReader &reader, unsigned int bits) {
    uint64_t quotient = getUnary(reader);
    return (quotient << bits) | getBits(reader, bits);
}

static inline size_t closeBitWriter(BitWriter &writer) {
    putBits(writer, 0, CHAR_BIT - 1);
    return writer.bufferPos;
}

struct KeySplit {
    size_t firstKey;
    size_t endKey;
    size_t sendSplit;
    // SIZE_MAX if spilled or extracted again
    size_t recordOffset = SIZE_MAX;
    // page aligned bytes
    size_t packedSize = 0;
    // records in --local-tmp or -1
    int localFd = -1;
    size_t localOffset = 0;
    bool isReadAhead = false;
    // k-mer ranges, then whole sequence ranges
    std::vector<size_t> rangeOffsets;

    KeySplit(size_t firstKey, size_t endKey, size_t sendSplit)
        : firstKey(firstKey), endKey(endKey), sendSplit(sendSplit) {}
};

struct KmerExchange {
    std::string db;
    std::string pref;
    // a restart needs the same, empty without S3
    std::string settings;
    size_t hashRangeCount;
    size_t nodeHashRangeCount;
    size_t passHashRangeCount;
    // k-mers, whole sequences
    unsigned int kmerBits[2];
    // 0 for amino acids
    unsigned int strandBits;
    unsigned int posBits;
    // 0 without k-mer diagonals
    unsigned int diagonalBits;
    bool isNucleotide;
    unsigned int adjBits;
    size_t adjAlphabetSize;
    size_t maxRepCount;
    bool hasRepresentativeBits;
    bool hasSeedMembers = false;
    // set cover sorts the reps by number of pairs
    bool hasSizeClasses;
    std::vector<size_t> fileKeyOffsets;
    std::vector<size_t> sendSplitOffsets;
    std::vector<size_t> targetSplitOffsets;
    std::vector<size_t> partitionOffsets;
    // first and end key per range
    std::vector<size_t> coveredKeys;
    // split bounds in node and file order
    std::vector<size_t> keySplitKeys;
    std::vector<size_t> keySplitRepKeys;
    std::vector<size_t> keySplitNodes;
    std::vector<size_t> nodeKeySplitOffsets;
    // writes go to S3Client with --s3-tmp
    BatchWriter *batchWriter;
};

enum ExchangeType { EXCHANGE_CANDIDATES, EXCHANGE_REPS, EXCHANGE_PARTITION_COUNTS, EXCHANGE_TYPE_COUNT };
static const char *EXCHANGE_TYPE_NAMES[] = { "candidates", "reps", "partition_counts" };

// half of the largest ext4 file
static const size_t MAX_LOCAL_FILE_SIZE = static_cast<size_t>(8) << 40;

struct SequencePiece {
    size_t file;
    size_t offset;
    size_t size;
};

struct LocalTmp {
    std::string directory;
    // ranks on the device, 0 if unusable
    size_t nodeCount = 0;
    // sequence copies at original file offsets
    std::vector<int> sequenceFds;
    std::vector<std::string> sequenceNames;
    // packed records, packedSize is the end of the last file
    std::vector<int> recordFds = std::vector<int>(1, -1);
    std::string recordFileName;
    size_t packedSize = 0;
    // own columns kept on --local-tmp, at exchange file offsets
    std::vector<int> exchangeFds = std::vector<int>(EXCHANGE_TYPE_COUNT, -1);
    size_t exchangeLineCounts[EXCHANGE_TYPE_COUNT] = {};
};

struct ExchangeWriter {
    FILE *file;
    std::string name;
    uint64_t fileNumber;
    size_t columnCount;
    size_t size;
    std::vector<size_t> offsets;
    std::vector<size_t> checksums;
    // columns that this node reads itself
    LocalTmp *localTmp;
    size_t ownBegin;
    size_t ownEnd;
};

struct PrefFileWriter {
    // NULL if closed
    FILE *dataFile = NULL;
    std::string dataName;
    size_t dataSize;
    FILE *indexFile;
    std::string indexName;
    size_t indexSize;
};

struct ExchangeSource {
    std::string name;
    uint64_t fileNumber;
    size_t size;
    size_t tableOffset;
    size_t lineCount;
    // -1 while closed
    int fd;
    int localFd;
    size_t localLineCount;
};

struct SendSplit {
    size_t split = SIZE_MAX;
    // representatives from firstKey on, NULL for all sequences
    uint64_t *representativeBits = NULL;
    size_t firstKey;
    std::vector<SeedMember> members;
    char *data = NULL;
};

struct ExchangeRows {
    size_t keySplit = SIZE_MAX;
    char *data = NULL;
    size_t capacity = 0;
    // one part per node
    std::vector<size_t> nodeOffsets;
    std::vector<BatchReader::ReadRequest> readRequests;
    std::vector<size_t> checksums;
};

struct RepCandidate {
    unsigned int adjKey;
    DBKeyType key;
    // all group strands and the first position
    size_t strandsAndPos;
    // index before sorting
    size_t idx;

    bool operator<(const RepCandidate &other) const {
        return (adjKey != other.adjKey) ? adjKey < other.adjKey : key < other.key;
    }
};

struct CandidateRow {
    BitReader reader;
    size_t counts[2];
    size_t groupsLeft;
    unsigned int riceBits;
    std::vector<char> result;
    BitWriter writer;
};

typedef std::priority_queue<std::pair<uint64_t, size_t>, std::vector<std::pair<uint64_t, size_t> >, std::greater<std::pair<uint64_t, size_t> > > CandidateRowQueue;

struct PartitionRep {
    DBKeyType key;
    size_t targetSplit;
    size_t memberCount;

    static bool compareByKeyAndSplit(const PartitionRep &first, const PartitionRep &second) {
        return (first.key != second.key) ? first.key < second.key : first.targetSplit < second.targetSplit;
    }
};

// records for the pair writing
struct PackedRecords {
    char *data;
    // 8 bytes hold the group instead of the k-mer
    size_t recordSize;

    PackedKmerPosition operator[](size_t i) const {
        PackedKmerPosition record;
        record.value = (recordSize == sizeof(uint64_t)) ? ((const uint64_t *) data)[i] : ((const uint128 *) data)[i];
        return record;
    }
};

static inline uint64_t getKmer(const PackedKmerPosition &record) {
    return static_cast<uint64_t>(record.getKmer());
}

static inline uint64_t getFirstKmer(size_t hashRange, size_t hashRangeCount, unsigned int kmerBits) {
    uint128 kmer = ((static_cast<uint128>(hashRange) << 64) + hashRangeCount - 1) / hashRangeCount;
    return static_cast<uint64_t>(kmer >> (64 - kmerBits));
}

static inline unsigned int getRiceBits(unsigned int kmerBits, size_t hashRangeCount, size_t count) {
    uint64_t width = ((kmerBits == 64) ? ~0ULL : (1ULL << kmerBits)) / hashRangeCount;
    return MathUtil::getBitWidth(std::max(static_cast<uint64_t>(1), width / std::max(static_cast<size_t>(1), count))) - 1;
}

static bool isKmerRecord(const PackedKmerPosition &record) {
    return record.isWholeSequence() == false;
}

static bool compareToKmer(const PackedKmerPosition &record, uint64_t kmer) {
    return getKmer(record) < kmer;
}

static void closeDataFile(const KmerExchange &kmerExchange, FILE *file, const std::string &name) {
    kmerExchange.batchWriter->waitForWrites();
    S3Client::closeTmpFile(file, name);
}

static void closeExchangeSources(std::vector<ExchangeSource> &sources) {
    for (size_t node = 0; node < sources.size(); node++) {
        FileUtil::closeSharedFd(sources[node].fd, sources[node].name);
        sources[node].fd = -1;
    }
}

static void removeExchange(const KmerExchange &kmerExchange, const ExchangeSource &source) {
    std::vector<std::string> objectKeys;
    if (S3Client::isEnabled()) {
        S3Client::addSegmentObjectKeys(objectKeys, source.name, source.size);
    }
    kmerExchange.batchWriter->remove(source.name, objectKeys);
    if (source.localFd >= 0) {
        close(source.localFd);
    }
}

static bool reserveLocalTmp(LocalTmp &localTmp, int &fd, const std::string &name, size_t offset, size_t size) {
    if (localTmp.nodeCount == 0) {
        return false;
    }
    size_t freeSize = FileUtil::getAvailableSpace(localTmp.directory.c_str());
    if (fd < 0 && freeSize != SIZE_MAX) {
        fd = open(name.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        unlink(name.c_str());
    }
    const bool hasSpace = fd >= 0 && freeSize != SIZE_MAX && (2 * size + S3Client::getMaxStagingSize()) * localTmp.nodeCount <= freeSize;
    const int error = hasSpace ? FileUtil::tryReserve(fd, offset, size) : ENOSPC;
    static bool isWarned = false;
    // ext4 files end at 16 TiB, other files still fit
    if (error != 0 && error != EFBIG && isWarned == false) {
        Debug(Debug::WARNING) << "Node " << MMseqsNode::rank << ": --local-tmp " << localTmp.directory << " has no space for " << ByteParser::formatBytes(size)
                              << " more. Continuing with the data that fits\n";
        isWarned = true;
    }
    return error == 0;
}

static std::string getExchangeName(const KmerExchange &kmerExchange, ExchangeType type, size_t node) {
    return kmerExchange.pref + ".exchange." + EXCHANGE_TYPE_NAMES[type] + "." + SSTR(node);
}

static void createExchangeWriter(const KmerExchange &kmerExchange, ExchangeWriter &writer, ExchangeType type, size_t columnCount, LocalTmp &localTmp, size_t ownBegin, size_t ownEnd) {
    writer.name = getExchangeName(kmerExchange, type, MMseqsNode::rank);
    writer.fileNumber = (static_cast<uint64_t>(type) << 32) | MMseqsNode::rank;
    writer.file = MMseqsNode::createExchangeFile(writer.name, writer.fileNumber);
    writer.columnCount = columnCount;
    writer.size = MMseqsNode::EXCHANGE_FILE_HEADER_SIZE;
    writer.localTmp = &localTmp;
    writer.ownBegin = ownBegin;
    writer.ownEnd = ownEnd;
}

static void writeExchangeLine(const KmerExchange &kmerExchange, ExchangeWriter &writer, const std::vector<std::vector<char> > &columns) {
    const size_t first = writer.offsets.size();
    for (size_t i = 0; i < columns.size(); i++) {
        writer.offsets.push_back(writer.size);
        writer.size += columns[i].size();
    }
    writer.offsets.push_back(writer.size);
    writer.checksums.resize(writer.offsets.size(), 0);
    LocalTmp &localTmp = *writer.localTmp;
    const size_t type = writer.fileNumber >> 32;
    const size_t ownOffset = writer.offsets[first + writer.ownBegin];
    const size_t ownSize = writer.offsets[first + writer.ownEnd] - ownOffset;
    // keep own rows local until a line fails
    const bool isLocal = writer.ownEnd > writer.ownBegin && localTmp.exchangeLineCounts[type] == first / writer.columnCount
                         && (ownSize == 0 || reserveLocalTmp(localTmp, localTmp.exchangeFds[type], localTmp.directory + "/" + FileUtil::baseName(writer.name), ownOffset, ownSize));
    // a restarted run has no local rows
    const bool isForRestart = S3Client::isEnabled() && type == EXCHANGE_REPS;
    if (isLocal) {
        localTmp.exchangeLineCounts[type]++;
        if (isForRestart == false) {
            S3Client::addHole(fileno(writer.file), ownOffset, ownSize);
        }
    }
    // join small columns, each write locks
    const size_t joinSize = 1024 * 1024;
    const size_t MAYBE_UNUSED(columnsPerWrite) = columns.size() * joinSize / (writer.size - writer.offsets[first] + joinSize) + 1;
#pragma omp parallel
    {
        std::vector<char> joined;
        int joinedFd = -1;
        size_t joinedEnd = 0;
        // writes in file order complete the S3 segments soon
#pragma omp for schedule(dynamic, columnsPerWrite)
        for (size_t i = 0; i < columns.size(); i++) {
            int fd = (isLocal && i >= writer.ownBegin && i < writer.ownEnd) ? localTmp.exchangeFds[type] : fileno(writer.file);
            if (isForRestart && fd != fileno(writer.file)) {
                kmerExchange.batchWriter->write(fileno(writer.file), writer.name.c_str(), columns[i].data(), columns[i].size(), writer.offsets[first + i]);
            }
            if (fd != joinedFd || joinedEnd != writer.offsets[first + i] || joined.size() >= joinSize) {
                kmerExchange.batchWriter->write(joinedFd, writer.name.c_str(), joined.data(), joined.size(), joinedEnd - joined.size());
                joined.clear();
                joinedFd = fd;
            }
            writer.checksums[first + i] = MMseqsNode::getRecordChecksum(columns[i].data(), columns[i].size());
            joined.insert(joined.end(), columns[i].begin(), columns[i].end());
            joinedEnd = writer.offsets[first + i + 1];
        }
        kmerExchange.batchWriter->write(joinedFd, writer.name.c_str(), joined.data(), joined.size(), joinedEnd - joined.size());
    }
}

static std::string closeExchangeWriter(const KmerExchange &kmerExchange, ExchangeWriter &writer) {
    size_t size = MMseqsNode::writeExchangeTable(fileno(writer.file), writer.name, writer.offsets, writer.columnCount, std::vector<size_t>(), writer.size);
    size = MMseqsNode::writeExchangeTable(fileno(writer.file), writer.name, writer.checksums, writer.columnCount, std::vector<size_t>(), size);
    closeDataFile(kmerExchange, writer.file, writer.name);
    if (S3Client::isEnabled() == false) {
        MMseqsNode::checkExchangeFile(writer.name, size, writer.fileNumber, "after writing", true);
    }
    return SSTR(size) + "\t" + SSTR(writer.size) + "\t" + SSTR(writer.offsets.size() / writer.columnCount) + kmerExchange.settings + "\n";
}

static std::string getSeedMemberName(const KmerExchange &kmerExchange, size_t node) {
    return kmerExchange.pref + ".seed_members." + SSTR(node);
}

static void closePrefFile(const KmerExchange &kmerExchange, PrefFileWriter &prefFile) {
    if (prefFile.dataFile == NULL) {
        return;
    }
    // the next pairs do not wait for the last upload
    kmerExchange.batchWriter->close(prefFile.dataFile, prefFile.dataName);
    LinfinityUtil::closeClusterFiles(NULL, prefFile.dataName, prefFile.indexFile, prefFile.indexName, prefFile.dataSize, prefFile.indexSize);
    prefFile.dataFile = NULL;
}

static void readExchangeSources(KmerExchange &kmerExchange, const std::string &lines, ExchangeType type, std::vector<ExchangeSource> &sources, const LocalTmp &localTmp) {
    const std::string doneFile = kmerExchange.pref + "." + EXCHANGE_TYPE_NAMES[type] + ".done";
    // no lines if an earlier run finished the phase
    const std::string barrierLines = lines.empty() ? MMseqsNode::waitForRunFile(doneFile) : MMseqsNode::barrier(doneFile, lines);
    if (barrierLines.find(kmerExchange.settings + "\n") == std::string::npos) {
        Debug(Debug::ERROR) << "Cannot go on after " << doneFile << ": the earlier run had other settings, memory or number of nodes. Delete " << kmerExchange.pref << ".* to start again\n";
        EXIT(EXIT_FAILURE);
    }
    sources.resize(MMseqsNode::nodeCount);
    char *line = const_cast<char *>(barrierLines.c_str());
    for (size_t node = 0; node < sources.size(); node++) {
        const char *columns[3];
        Util::getWordsOfLine(line, columns, 3);
        sources[node].name = getExchangeName(kmerExchange, type, node);
        sources[node].fd = -1;
        sources[node].fileNumber = (static_cast<uint64_t>(type) << 32) | node;
        sources[node].size = Util::fast_atoi<size_t>(columns[0]);
        sources[node].tableOffset = Util::fast_atoi<size_t>(columns[1]);
        sources[node].lineCount = Util::fast_atoi<size_t>(columns[2]);
        sources[node].localFd = node == MMseqsNode::rank ? localTmp.exchangeFds[type] : -1;
        sources[node].localLineCount = node == MMseqsNode::rank ? localTmp.exchangeLineCounts[type] : 0;
        line = Util::skipLine(line);
        for (size_t i = 0; type == EXCHANGE_CANDIDATES && i < sources[node].lineCount; i++) {
            Util::getWordsOfLine(line, columns, 2);
            kmerExchange.keySplitKeys.push_back(Util::fast_atoi<size_t>(columns[0]));
            kmerExchange.keySplitKeys.push_back(Util::fast_atoi<size_t>(columns[1]));
            line = Util::skipLine(line);
        }
    }
}

static void readExchangeColumns(std::vector<ExchangeSource> &sources, size_t columnCount, size_t columnBegin, size_t columnEnd, std::vector<std::vector<size_t> > &offsets, std::vector<std::vector<size_t> > *checksums) {
    offsets.resize(sources.size());
    if (checksums != NULL) {
        checksums->resize(sources.size());
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t node = 0; node < sources.size(); node++) {
        ExchangeSource &source = sources[node];
        if (source.lineCount == 0 || columnBegin == columnEnd) {
            continue;
        }
        // files stay open for the next read
        if (source.fd == -1) {
            source.fd = S3Client::isEnabled() ? S3Client::OBJECT_FD : MMseqsNode::waitForExchangeFile(source.name, source.size, source.fileNumber);
        }
        MMseqsNode::readExchangeTableColumns(source.fd, source.name, source.tableOffset, source.lineCount, columnBegin, columnEnd, offsets[node]);
        if (checksums != NULL) {
            (*checksums)[node].resize(offsets[node].size());
            FileUtil::preadAll(source.fd, source.name.c_str(), (char *) (*checksums)[node].data(), offsets[node].size() * sizeof(size_t), source.tableOffset + (columnBegin + columnCount) * source.lineCount * sizeof(size_t));
        }
    }
}

// size of each column over all nodes
static std::vector<size_t> getColumnSizes(const std::vector<ExchangeSource> &sources, const std::vector<std::vector<size_t> > &offsets, size_t columnCount) {
    std::vector<size_t> columnSizes(columnCount);
#pragma omp parallel for schedule(static)
    for (size_t column = 0; column < columnCount; column++) {
        size_t size = 0;
        for (size_t node = 0; node < sources.size(); node++) {
            const size_t lineCount = sources[node].lineCount;
            for (size_t i = column * lineCount; i < (column + 1) * lineCount; i++) {
                size += offsets[node][lineCount + i] - offsets[node][i];
            }
        }
        columnSizes[column] = size;
    }
    return columnSizes;
}

// a column larger than passSize has its own pass
static std::vector<size_t> getPassOffsets(const std::vector<size_t> &columnSizes, size_t passSize, size_t maxColumns) {
    std::vector<size_t> passOffsets;
    size_t size = 0;
    for (size_t column = 0; column < columnSizes.size(); column++) {
        if (column == 0 || size + columnSizes[column] > passSize || column - passOffsets.back() == maxColumns) {
            passOffsets.push_back(column);
            size = 0;
        }
        size += columnSizes[column];
    }
    passOffsets.push_back(columnSizes.size());
    return passOffsets;
}

static void freeExchangeRows(ExchangeRows &rows) {
    Util::releasePages(rows.data, rows.capacity);
    delete[] rows.data;
    rows = ExchangeRows();
}

static void replaceMemory(char *&memory, size_t &memorySize, size_t size) {
    Util::releasePages(memory, memorySize);
    delete[] memory;
    memorySize = size;
    memory = new(std::nothrow) char[memorySize];
    Util::checkAllocation(memory, "Can not allocate memory in replaceMemory");
}

// the rows of all nodes follow each other
static void startReadingRows(const std::vector<ExchangeSource> &sources, const std::vector<std::vector<size_t> > &offsets, size_t columnBegin, size_t columnEnd, BatchReader &batchReader, ExchangeRows &rows) {
    size_t size = 0;
    rows.nodeOffsets.assign(1, 0);
    rows.readRequests.clear();
    for (size_t node = 0; node < sources.size(); node++) {
        const ExchangeSource &source = sources[node];
        for (size_t line = 0; line < source.lineCount; line++) {
            const size_t begin = offsets[node][columnBegin * source.lineCount + line];
            const size_t rowSize = offsets[node][columnEnd * source.lineCount + line] - begin;
            rows.readRequests.push_back({ (line < source.localLineCount) ? source.localFd : source.fd, source.name.c_str(), NULL, begin, rowSize, rowSize });
            size += rowSize;
        }
        rows.nodeOffsets.push_back(size);
    }
    // the reading threads touch the pages first, later rows can be a bit larger
    if (size > rows.capacity) {
        replaceMemory(rows.data, rows.capacity, size + size / 8);
    }
    for (size_t i = 0, offset = 0; i < rows.readRequests.size(); offset += rows.readRequests[i].size, i++) {
        rows.readRequests[i].destination = rows.data + offset;
    }
    batchReader.readAsync(rows.readRequests);
}

static void startKeySplitRows(const KmerExchange &kmerExchange, std::vector<ExchangeSource> &sources, size_t keySplit, BatchReader &batchReader, ExchangeRows *buffers) {
    ExchangeRows &rows = buffers[keySplit % 2];
    if (rows.keySplit == keySplit) {
        return;
    }
    std::vector<std::vector<size_t> > offsets;
    std::vector<std::vector<size_t> > checksums;
    readExchangeColumns(sources, kmerExchange.keySplitNodes.size() + 1, keySplit, keySplit + 1, offsets, &checksums);
    rows.keySplit = keySplit;
    rows.checksums.clear();
    for (size_t node = 0; node < sources.size(); node++) {
        rows.checksums.insert(rows.checksums.end(), checksums[node].begin(), checksums[node].begin() + sources[node].lineCount);
    }
    startReadingRows(sources, offsets, 0, 1, batchReader, rows);
    Util::releasePages(rows.data + rows.nodeOffsets.back(), rows.capacity - rows.nodeOffsets.back());
}

static ExchangeRows &readKeySplitRows(const KmerExchange &kmerExchange, std::vector<ExchangeSource> &sources, size_t keySplit, BatchReader &batchReader, ExchangeRows *buffers) {
    startKeySplitRows(kmerExchange, sources, keySplit, batchReader, buffers);
    batchReader.waitForReads();
    ExchangeRows &rows = buffers[keySplit % 2];
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < rows.readRequests.size(); i++) {
        const BatchReader::ReadRequest &request = rows.readRequests[i];
        MMseqsNode::checkRecordChecksum(request.destination, request.size, rows.checksums[i], request.fileName, request.fileOffset);
    }
    return rows;
}

struct RepCandidateList {
    const std::vector<RepCandidate> &candidates;

    size_t size() const { return candidates.size(); }
    unsigned int getAdjKey(size_t i) const { return candidates[i].adjKey; }
    size_t getPosition(size_t i) const { return i; }
    bool isBefore(size_t first, size_t second) const { return candidates[first].key < candidates[second].key; }
};

// one split per round, odd rounds in reverse
static size_t getSendSplit(size_t round) {
    return round * MMseqsNode::nodeCount + ((round % 2 == 0) ? MMseqsNode::rank : MMseqsNode::nodeCount - 1 - MMseqsNode::rank);
}

static void loadSendSplit(const KmerExchange &kmerExchange, size_t split, int threads, SendSplit &sendSplit) {
    delete[] sendSplit.data;
    delete[] sendSplit.representativeBits;
    sendSplit = SendSplit();
    sendSplit.split = split;
    sendSplit.firstKey = kmerExchange.sendSplitOffsets[split];
    if (kmerExchange.hasRepresentativeBits) {
        sendSplit.representativeBits = LinfinityUtil::readRepBits(kmerExchange.db, kmerExchange.fileKeyOffsets, sendSplit.firstKey, kmerExchange.sendSplitOffsets[split + 1] - sendSplit.firstKey);
    }
    if (kmerExchange.hasSeedMembers == false) {
        return;
    }
    std::vector<std::string> names(MMseqsNode::nodeCount);
    std::vector<int> fds(MMseqsNode::nodeCount);
    std::vector<std::vector<size_t> > offsets(MMseqsNode::nodeCount);
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t node = 0; node < MMseqsNode::nodeCount; node++) {
        names[node] = getSeedMemberName(kmerExchange, node);
        fds[node] = MMseqsNode::openExchangeTableFile(names[node], split, split + 1, offsets[node]);
    }
    std::vector<size_t> flushNodes;
    std::vector<size_t> entryOffsets;
    std::vector<size_t> memberOffsets(1, 0);
    for (size_t node = 0; node < MMseqsNode::nodeCount; node++) {
        const size_t flushCount = offsets[node].size() / 2;
        for (size_t flush = 0; flush < flushCount; flush++) {
            const size_t memberCount = (offsets[node][flushCount + flush] - offsets[node][flush]) / sizeof(ClusterMember);
            if (memberCount > 0) {
                flushNodes.push_back(node);
                entryOffsets.push_back(offsets[node][flush]);
                memberOffsets.push_back(memberOffsets.back() + memberCount);
            }
        }
    }
    std::vector<std::vector<ClusterMember> > seedEntries(flushNodes.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t flush = 0; flush < flushNodes.size(); flush++) {
        // the next data offset ends the last member
        seedEntries[flush].resize(memberOffsets[flush + 1] - memberOffsets[flush] + 1);
        FileUtil::preadAll(fds[flushNodes[flush]], names[flushNodes[flush]].c_str(), (char *) seedEntries[flush].data(), seedEntries[flush].size() * sizeof(ClusterMember), entryOffsets[flush]);
    }
    std::vector<size_t> dataOffsets(1, 0);
    for (size_t flush = 0; flush < flushNodes.size(); flush++) {
        dataOffsets.push_back(dataOffsets.back() + seedEntries[flush].back().offset - seedEntries[flush][0].offset);
    }
    sendSplit.data = new(std::nothrow) char[dataOffsets.back()];
    Util::checkAllocation(sendSplit.data, "Can not allocate data memory in loadSendSplit");
    std::vector<BatchReader::ReadRequest> readRequests;
    for (size_t flush = 0; flush < flushNodes.size(); flush++) {
        const size_t size = dataOffsets[flush + 1] - dataOffsets[flush];
        readRequests.push_back({ fds[flushNodes[flush]], names[flushNodes[flush]].c_str(), sendSplit.data + dataOffsets[flush], seedEntries[flush][0].offset, size, size });
    }
    BatchReader batchReader(threads, fds[0]);
    batchReader.readAsync(readRequests);
    sendSplit.members.resize(memberOffsets.back());
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t flush = 0; flush < flushNodes.size(); flush++) {
        const std::vector<ClusterMember> &entries = seedEntries[flush];
        for (size_t i = 0; i < memberOffsets[flush + 1] - memberOffsets[flush]; i++) {
            SeedMember &member = sendSplit.members[memberOffsets[flush] + i];
            member.memberId = dataOffsets[flush] + entries[i].offset - entries[0].offset;
            member.repKey = entries[i].repKey;
            // the entries have no representative length
            member.repLen = 0;
            member.seqData = sendSplit.data + member.memberId;
            member.seqLen = entries[i + 1].offset - entries[i].offset;
        }
    }
    SORT_PARALLEL(sendSplit.members.begin(), sendSplit.members.end(), SeedMember::compareByRep);
    batchReader.waitForReads();
    for (size_t node = 0; node < fds.size(); node++) {
        FileUtil::closeSharedFd(fds[node], names[node]);
    }
}

static size_t findSeedMember(const std::vector<SeedMember> &members, size_t repKey) {
    const SeedMember key = { 0, static_cast<DBKeyType>(repKey), 0, NULL, 0 };
    return std::lower_bound(members.begin(), members.end(), key, SeedMember::compareByRep) - members.begin();
}

static size_t getRecordCount(const Parameters &par, DBReader<DBKeyType> &seqDbr, const SendSplit &sendSplit, size_t firstKey, size_t endKey, float kmersPerSequenceScale) {
    const DBReader<DBKeyType>::Index *index = seqDbr.getIndex();
    size_t count = 0;
    for (size_t range = seqDbr.findIdRange(firstKey); range < seqDbr.getIndexSize() && index[range].id < endKey; range++) {
        size_t from = std::max(firstKey, static_cast<size_t>(index[range].id));
        size_t to = std::min(endKey, seqDbr.getRangeEndId(range));
        size_t repCount = (sendSplit.representativeBits == NULL) ? to - from : Util::countSetBits(sendSplit.representativeBits, from - sendSplit.firstKey, to - sendSplit.firstKey);
        count += repCount * computeSeqKmerCount(static_cast<int>(index[range].length - 2), par.kmerSize, par.kmersPerSequence, kmersPerSequenceScale);
    }
    const size_t firstMember = findSeedMember(sendSplit.members, firstKey);
    const size_t endMember = findSeedMember(sendSplit.members, endKey);
#pragma omp parallel for schedule(static) reduction(+:count)
    for (size_t i = firstMember; i < endMember; i++) {
        count += computeSeqKmerCount(static_cast<int>(sendSplit.members[i].seqLen), par.kmerSize, par.kmersPerSequence, kmersPerSequenceScale);
    }
    return count;
}

// the keys of a split are one piece of a data file, or two at a file end
static std::vector<SequencePiece> getSequencePieces(DBReader<DBKeyType> &seqDbr, size_t firstKey, size_t endKey) {
    const DBReader<DBKeyType>::Index *index = seqDbr.getIndex();
    std::vector<SequencePiece> pieces;
    for (size_t range = seqDbr.findIdRange(firstKey); range < seqDbr.getIndexSize() && index[range].id < endKey; range++) {
        const size_t file = seqDbr.getRangeDataFile(range);
        const size_t from = std::max(firstKey, static_cast<size_t>(index[range].id)) - index[range].id;
        const size_t to = std::min(endKey, seqDbr.getRangeEndId(range)) - index[range].id;
        if (pieces.empty() || pieces.back().file != file) {
            pieces.push_back({ file, index[range].offset + from * index[range].length, 0 });
        }
        pieces.back().size = index[range].offset + to * index[range].length - pieces.back().offset;
    }
    return pieces;
}

static void removeSequenceCopy(const LocalTmp &localTmp, const std::vector<SequencePiece> &pieces) {
    for (size_t i = 0; i < pieces.size(); i++) {
        if (localTmp.sequenceFds[pieces[i].file] >= 0) {
            FileUtil::punchHole(localTmp.sequenceFds[pieces[i].file], pieces[i].offset, pieces[i].size);
        }
    }
}

static bool reserveSequenceCopy(LocalTmp &localTmp, DBReader<DBKeyType> &seqDbr, size_t firstKey, size_t endKey) {
    std::vector<SequencePiece> pieces = getSequencePieces(seqDbr, firstKey, endKey);
    for (size_t i = 0; i < pieces.size(); i++) {
        if (reserveLocalTmp(localTmp, localTmp.sequenceFds[pieces[i].file], localTmp.sequenceNames[pieces[i].file], pieces[i].offset, pieces[i].size) == false) {
            pieces.resize(i);
            removeSequenceCopy(localTmp, pieces);
            return false;
        }
    }
    return true;
}

template <bool includeAdjacency>
static void extractKeySplit(Parameters &par, DBReader<DBKeyType> &seqDbr, BaseMatrix *subMat, const KmerExchange &kmerExchange, KeySplit &keySplit, KeySplit *nextKeySplit, SendSplit &sendSplit,
                            PackedKmerPosition *records, size_t capacity, size_t readChunkSize, size_t readAheadSize) {
    if (sendSplit.split != keySplit.sendSplit) {
        loadSendSplit(kmerExchange, keySplit.sendSplit, par.threads, sendSplit);
    }
    const size_t firstMember = findSeedMember(sendSplit.members, keySplit.firstKey);
    const size_t endMember = findSeedMember(sendSplit.members, keySplit.endKey);
    std::vector<size_t> readChunkOffsets = seqDbr.getSplitKeyOffsets(keySplit.firstKey, keySplit.endKey, keySplit.isReadAhead ? readAheadSize : readChunkSize, 0);
    keySplit.isReadAhead = false;
    std::vector<size_t> nextChunkOffsets(2, 0);
    if (nextKeySplit != NULL) {
        nextChunkOffsets = seqDbr.getSplitKeyOffsets(nextKeySplit->firstKey, nextKeySplit->endKey, readAheadSize, 0);
        nextKeySplit->isReadAhead = true;
    }
    KmerSource source = { sendSplit.representativeBits, sendSplit.firstKey, sendSplit.members.data() + firstMember, endMember - firstMember, nextChunkOffsets[0], nextChunkOffsets[1] };
    size_t count;
    if (kmerExchange.isNucleotide) {
        count = fillKmerPositionArray<Parameters::DBTYPE_NUCLEOTIDES, int, includeAdjacency, int, PackedKmerPosition>(records, capacity, seqDbr, par, subMat, true, 0, SIZE_MAX, NULL,
                                                                                                                     readChunkOffsets, source, false).first;
    } else {
        count = fillKmerPositionArray<Parameters::DBTYPE_AMINO_ACIDS, int, includeAdjacency, int, PackedKmerPosition>(records, capacity, seqDbr, par, subMat, true, 0, SIZE_MAX, NULL,
                                                                                                                     readChunkOffsets, source, false).first;
    }
    SORT_PARALLEL(records, records + count);

    const size_t hashRangeCount = kmerExchange.hashRangeCount;
    const size_t wholeBegin = std::partition_point(records, records + count, isKmerRecord) - records;
    keySplit.rangeOffsets.resize(2 * hashRangeCount + 1);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < 2 * hashRangeCount; i++) {
        uint64_t firstKmer = getFirstKmer(i % hashRangeCount, hashRangeCount, 64);
        const PackedKmerPosition *begin = records + ((i < hashRangeCount) ? 0 : wholeBegin);
        const PackedKmerPosition *end = records + ((i < hashRangeCount) ? wholeBegin : count);
        keySplit.rangeOffsets[i] = std::lower_bound(begin, end, firstKmer, compareToKmer) - records;
    }
    keySplit.rangeOffsets[2 * hashRangeCount] = count;
}

static void selectHashRangeReps(const KmerExchange &kmerExchange, size_t hashRange, const std::vector<std::pair<const char *, size_t> > &rows, std::vector<CandidateRow> &candidateRows, std::vector<char> &out,
                              std::vector<size_t> &outOffsets) {
    // rows that hold the group, their candidates
    std::vector<size_t> groupRows;
    std::vector<size_t> candidateOffsets;
    std::vector<RepCandidate> candidates;
    std::vector<size_t> reps;
    candidateRows.resize(rows.size());
    for (size_t row = 0; row < rows.size(); row++) {
        CandidateRow &candidateRow = candidateRows[row];
        candidateRow.counts[0] = 0;
        candidateRow.counts[1] = 0;
        if (rows[row].second == 0) {
            continue;
        }
        candidateRow.reader = { rows[row].first, rows[row].second };
        candidateRow.counts[0] = getEliasGamma(candidateRow.reader) - 1;
        candidateRow.counts[1] = getEliasGamma(candidateRow.reader) - 1;
        // candidate index or rep range key
        size_t repBits = 1 + std::max(kmerExchange.adjBits, MathUtil::getBitWidth(kmerExchange.keySplitRepKeys[2 * row + 1] - kmerExchange.keySplitRepKeys[2 * row] - 1) + kmerExchange.strandBits + kmerExchange.posBits);
        size_t size = (candidateRow.counts[0] * (2 * MathUtil::getBitWidth(kmerExchange.maxRepCount + 1) + kmerExchange.maxRepCount * repBits) + candidateRow.counts[1] * (3 + repBits)) / CHAR_BIT + 2 * sizeof(uint64_t);
        if (candidateRow.result.size() < size) {
            candidateRow.result.resize(size);
        }
        candidateRow.writer = { candidateRow.result.data(), candidateRow.result.size() };
    }

    // k-mer groups, then whole sequence groups
    for (int kind = 0; kind < 2; kind++) {
        CandidateRowQueue queue;
        for (size_t row = 0; row < candidateRows.size(); row++) {
            CandidateRow &candidateRow = candidateRows[row];
            candidateRow.groupsLeft = candidateRow.counts[kind];
            if (candidateRow.groupsLeft > 0) {
                candidateRow.riceBits = getRiceBits(kmerExchange.kmerBits[kind], kmerExchange.hashRangeCount, candidateRow.groupsLeft);
                const uint64_t kmer = getFirstKmer(hashRange, kmerExchange.hashRangeCount, kmerExchange.kmerBits[kind]) + getRice(candidateRow.reader, candidateRow.riceBits);
                queue.push(std::make_pair(kmer, row));
            }
        }
        while (queue.empty() == false) {
            const uint64_t kmer = queue.top().first;
            bool hasMultipleIds = false;
            groupRows.clear();
            candidates.clear();
            candidateOffsets.assign(1, 0);
            while (queue.empty() == false && queue.top().first == kmer) {
                const size_t row = queue.top().second;
                queue.pop();
                BitReader &reader = candidateRows[row].reader;
                hasMultipleIds = (getBits(reader, 1) != 0) || hasMultipleIds;
                size_t candidateCount = (kind == 0) ? getEliasGamma(reader) : 1;
                const size_t firstKey = kmerExchange.keySplitKeys[2 * row];
                const unsigned int splitIdBits = MathUtil::getBitWidth(kmerExchange.keySplitKeys[2 * row + 1] - firstKey - 1);
                for (size_t i = 0; i < candidateCount; i++) {
                    RepCandidate candidate;
                    candidate.adjKey = 0;
                    size_t adjCode = (kind == 0) ? getBits(reader, kmerExchange.adjBits) : 0;
                    for (unsigned int residue = 0; residue < 6; residue++) {
                        candidate.adjKey |= static_cast<unsigned int>(adjCode % kmerExchange.adjAlphabetSize) << (PackedKmerPosition::RESIDUE_BITS * residue);
                        adjCode /= kmerExchange.adjAlphabetSize;
                    }
                    candidate.key = firstKey + getBits(reader, splitIdBits);
                    candidate.strandsAndPos = getBits(reader, kmerExchange.strandBits + kmerExchange.posBits);
                    candidate.idx = candidates.size();
                    candidates.push_back(candidate);
                }
                groupRows.push_back(row);
                candidateOffsets.push_back(candidates.size());
            }
            reps.clear();
            if (groupRows.size() > 1 || hasMultipleIds) {
                SORT_SERIAL(candidates.begin(), candidates.end());
                selectGroupRepSeqs(reps, (kind == 0) ? kmerExchange.maxRepCount : 1, RepCandidateList{ candidates });
            }
            for (size_t i = 0; i < groupRows.size(); i++) {
                const size_t row = groupRows[i];
                CandidateRow &candidateRow = candidateRows[row];
                const size_t firstRep = kmerExchange.keySplitRepKeys[2 * row];
                const size_t endRep = kmerExchange.keySplitRepKeys[2 * row + 1];
                size_t resultCount = 0;
                for (size_t rep = 0; rep < reps.size(); rep++) {
                    DBKeyType key = candidates[reps[rep]].key;
                    resultCount += key >= firstRep && key < endRep;
                }
                putEliasGamma(candidateRow.writer, resultCount + 1);
                for (size_t rep = 0; rep < reps.size(); rep++) {
                    const RepCandidate &candidate = candidates[reps[rep]];
                    if (candidate.key < firstRep || candidate.key >= endRep) {
                        continue;
                    }
                    if (candidate.idx >= candidateOffsets[i] && candidate.idx < candidateOffsets[i + 1]) {
                        putBits(candidateRow.writer, 1, 1);
                        putBits(candidateRow.writer, candidate.idx - candidateOffsets[i], MathUtil::getBitWidth(candidateOffsets[i + 1] - candidateOffsets[i] - 1));
                    } else {
                        putBits(candidateRow.writer, 0, 1);
                        putBits(candidateRow.writer, candidate.key - firstRep, MathUtil::getBitWidth(endRep - firstRep - 1));
                        putBits(candidateRow.writer, candidate.strandsAndPos, kmerExchange.strandBits + kmerExchange.posBits);
                    }
                }
                if (--candidateRow.groupsLeft > 0) {
                    queue.push(std::make_pair(kmer + getRice(candidateRow.reader, candidateRow.riceBits) + 1, row));
                }
            }
        }
    }

    out.clear();
    outOffsets.clear();
    for (size_t row = 0; row < rows.size(); row++) {
        CandidateRow &candidateRow = candidateRows[row];
        outOffsets.push_back(out.size());
        if (candidateRow.counts[0] + candidateRow.counts[1] == 0) {
            continue;
        }
        uint64_t rowSize = closeBitWriter(candidateRow.writer);
        out.insert(out.end(), (const char *) &rowSize, (const char *) &rowSize + sizeof(rowSize));
        out.insert(out.end(), candidateRow.result.begin(), candidateRow.result.begin() + rowSize);
    }
    outOffsets.push_back(out.size());
}

static std::string writeHashRangeReps(const KmerExchange &kmerExchange, LocalTmp &localTmp, std::vector<ExchangeSource> &sources, size_t passSize, size_t threads) {
    const size_t keySplitCount = kmerExchange.keySplitNodes.size();
    const size_t firstHashRange = MMseqsNode::rank * kmerExchange.nodeHashRangeCount;
    std::vector<std::vector<size_t> > offsets;
    std::vector<std::vector<size_t> > checksums;
    readExchangeColumns(sources, kmerExchange.hashRangeCount + 1, firstHashRange, firstHashRange + kmerExchange.nodeHashRangeCount, offsets, &checksums);
    ExchangeWriter writer;
    createExchangeWriter(kmerExchange, writer, EXCHANGE_REPS, keySplitCount + 1, localTmp, kmerExchange.nodeKeySplitOffsets[MMseqsNode::rank], kmerExchange.nodeKeySplitOffsets[MMseqsNode::rank + 1]);
    const std::vector<size_t> hashRangeSizes = getColumnSizes(sources, offsets, kmerExchange.nodeHashRangeCount);
    const std::vector<size_t> passOffsets = getPassOffsets(hashRangeSizes, passSize, kmerExchange.passHashRangeCount);
    const size_t passCount = passOffsets.size() - 1;
    // read the next pass while processing this one
    ExchangeRows passRows[2];
    BatchReader batchReader(threads, fileno(writer.file));
    std::vector<std::vector<char> > results;
    std::vector<std::vector<size_t> > resultOffsets;
    std::vector<std::vector<char> > columns(keySplitCount);
    MMseqsNode::PrintedProgress progress;
    for (size_t readPass = 0; readPass <= passCount; readPass++) {
        batchReader.waitForReads();
        if (readPass < passCount) {
            startReadingRows(sources, offsets, passOffsets[readPass], passOffsets[readPass + 1], batchReader, passRows[readPass % 2]);
        }
        if (readPass == 0) {
            continue;
        }
        const size_t pass = readPass - 1;
        const size_t passBegin = passOffsets[pass];
        const size_t passEnd = passOffsets[pass + 1];
        results.resize(passEnd - passBegin);
        resultOffsets.resize(passEnd - passBegin);
        // large ranges first, few threads wait at the end
        std::vector<std::pair<size_t, size_t> > rangeOrder;
        for (size_t i = 0; i < passEnd - passBegin; i++) {
            rangeOrder.push_back(std::make_pair(hashRangeSizes[passBegin + i], i));
        }
        SORT_SERIAL(rangeOrder.rbegin(), rangeOrder.rend());
#pragma omp parallel
        {
            std::vector<std::pair<const char *, size_t> > rows(keySplitCount);
            std::vector<CandidateRow> candidateRows;
#pragma omp for schedule(dynamic, 1)
            for (size_t range = 0; range < rangeOrder.size(); range++) {
                const size_t i = rangeOrder[range].second;
                for (size_t keySplit = 0; keySplit < keySplitCount; keySplit++) {
                    size_t node = kmerExchange.keySplitNodes[keySplit];
                    size_t lineCount = sources[node].lineCount;
                    size_t line = keySplit - kmerExchange.nodeKeySplitOffsets[node];
                    size_t rowBegin = offsets[node][(passBegin + i) * lineCount + line];
                    const BatchReader::ReadRequest &request = passRows[pass % 2].readRequests[keySplit];
                    rows[keySplit].first = request.destination + (rowBegin - request.fileOffset);
                    rows[keySplit].second = offsets[node][(passBegin + i + 1) * lineCount + line] - rowBegin;
                    MMseqsNode::checkRecordChecksum(rows[keySplit].first, rows[keySplit].second, checksums[node][(passBegin + i) * lineCount + line], sources[node].name.c_str(), rowBegin);
                }
                selectHashRangeReps(kmerExchange, firstHashRange + passBegin + i, rows, candidateRows, results[i], resultOffsets[i]);
            }
        }
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t keySplit = 0; keySplit < keySplitCount; keySplit++) {
            std::vector<char> &column = columns[keySplit];
            column.clear();
            for (size_t i = 0; i < passEnd - passBegin; i++) {
                column.insert(column.end(), results[i].begin() + resultOffsets[i][keySplit], results[i].begin() + resultOffsets[i][keySplit + 1]);
            }
        }
        writeExchangeLine(kmerExchange, writer, columns);
        MMseqsNode::printProgress(progress, passBegin, passEnd, kmerExchange.nodeHashRangeCount);
    }
    freeExchangeRows(passRows[0]);
    freeExchangeRows(passRows[1]);
    closeExchangeSources(sources);
    return closeExchangeWriter(kmerExchange, writer);
}

// all strands of the first id per adjKey
template <typename Records>
static void findCandidateStrands(const Records &records, size_t begin, size_t end, bool hasAdjKey, std::vector<std::pair<DBKeyType, unsigned int> > &candidateStrands) {
    candidateStrands.clear();
    for (size_t i = begin; i < end; i++) {
        if (i == begin || (hasAdjKey && records[i].getAdjKey() != records[i - 1].getAdjKey())) {
            candidateStrands.push_back(std::make_pair(records[i].getId(), 0u));
        }
    }
    SORT_SERIAL(candidateStrands.begin(), candidateStrands.end());
    candidateStrands.erase(std::unique(candidateStrands.begin(), candidateStrands.end()), candidateStrands.end());
    for (size_t i = begin; i < end; i++) {
        std::vector<std::pair<DBKeyType, unsigned int> >::iterator it = std::lower_bound(candidateStrands.begin(), candidateStrands.end(), std::make_pair(records[i].getId(), 0u));
        if (it != candidateStrands.end() && it->first == records[i].getId()) {
            it->second |= records[i].getStrands();
        }
    }
}

static inline size_t getCandidateStrands(const std::vector<std::pair<DBKeyType, unsigned int> > &candidateStrands, DBKeyType id) {
    return std::lower_bound(candidateStrands.begin(), candidateStrands.end(), std::make_pair(id, 0u))->second;
}

static void writeCandidateColumns(const KmerExchange &kmerExchange, const KeySplit &keySplit, const PackedKmerPosition *records, std::vector<std::vector<char> > &columns) {
    const size_t hashRangeCount = kmerExchange.hashRangeCount;
    const unsigned int splitIdBits = MathUtil::getBitWidth(keySplit.endKey - keySplit.firstKey - 1);
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t hashRange = 0; hashRange < hashRangeCount; hashRange++) {
        std::vector<char> &column = columns[hashRange];
        column.clear();
        size_t groupCounts[2] = { 0, 0 };
        unsigned int riceBits[2];
        size_t size = 64;
        for (int kind = 0; kind < 2; kind++) {
            const size_t *offsets = &keySplit.rangeOffsets[kind * hashRangeCount + hashRange];
            for (size_t i = offsets[0]; i < offsets[1]; i++) {
                groupCounts[kind] += i == offsets[0] || getKmer(records[i]) != getKmer(records[i - 1]);
            }
            riceBits[kind] = getRiceBits(kmerExchange.kmerBits[kind], hashRangeCount, groupCounts[kind]);
            size += (offsets[1] - offsets[0]) * (riceBits[kind] + 12 + kmerExchange.adjBits + splitIdBits + kmerExchange.strandBits + kmerExchange.posBits) / CHAR_BIT + 1;
        }
        if (groupCounts[0] + groupCounts[1] == 0) {
            continue;
        }
        // the column keeps only the written bytes
        std::vector<char> buffer(size);
        BitWriter writer = { buffer.data(), buffer.size() };
        putEliasGamma(writer, groupCounts[0] + 1);
        putEliasGamma(writer, groupCounts[1] + 1);
        std::vector<std::pair<DBKeyType, unsigned int> > candidateStrands;
        for (int kind = 0; kind < 2; kind++) {
            const size_t *offsets = &keySplit.rangeOffsets[kind * hashRangeCount + hashRange];
            uint64_t minKmer = getFirstKmer(hashRange, hashRangeCount, kmerExchange.kmerBits[kind]);
            for (size_t i = offsets[0]; i < offsets[1];) {
                uint64_t kmer = getKmer(records[i]);
                size_t groupEnd = i + 1;
                // one candidate per adjKey
                size_t candidateCount = 1;
                bool hasMultipleIds = false;
                for (; groupEnd < offsets[1] && getKmer(records[groupEnd]) == kmer; groupEnd++) {
                    candidateCount += kind == 0 && records[groupEnd].getAdjKey() != records[groupEnd - 1].getAdjKey();
                    hasMultipleIds = hasMultipleIds || records[groupEnd].getId() != records[i].getId();
                }
                uint64_t value = kmer >> (64 - kmerExchange.kmerBits[kind]);
                putRice(writer, value - minKmer, riceBits[kind]);
                minKmer = value + 1;
                putBits(writer, hasMultipleIds, 1);
                if (kind == 0) {
                    putEliasGamma(writer, candidateCount);
                }
                if (kmerExchange.isNucleotide && kmerExchange.diagonalBits == 0) {
                    findCandidateStrands(records, i, groupEnd, kind == 0, candidateStrands);
                }
                for (size_t j = i; j < groupEnd; j++) {
                    if (j > i && (kind == 1 || records[j].getAdjKey() == records[j - 1].getAdjKey())) {
                        continue;
                    }
                    if (kind == 0) {
                        size_t adjCode = 0;
                        for (int residue = 5; residue >= 0; residue--) {
                            adjCode = adjCode * kmerExchange.adjAlphabetSize + PackedKmerPosition::getAdjacentSeq(records[j].getAdjKey(), residue);
                        }
                        putBits(writer, adjCode, kmerExchange.adjBits);
                    }
                    putBits(writer, records[j].getId(), splitIdBits);
                    size_t strandsAndPos = records[j].getIdStrandsAndPos();
                    if (kmerExchange.isNucleotide && kmerExchange.diagonalBits == 0) {
                        strandsAndPos |= getCandidateStrands(candidateStrands, records[j].getId()) << kmerExchange.posBits;
                    }
                    putBits(writer, strandsAndPos, kmerExchange.strandBits + kmerExchange.posBits);
                }
                i = groupEnd;
            }
        }
        column.assign(buffer.data(), buffer.data() + closeBitWriter(writer));
    }
}

static void packRecords(KeySplit &keySplit, PackedKmerPosition *records, size_t recordSize) {
    const std::vector<size_t> &offsets = keySplit.rangeOffsets;
    const size_t rangeCount = offsets.size() - 1;
    keySplit.packedSize = MathUtil::roundUp(offsets[rangeCount] * recordSize, Util::getPageSize());
    if (recordSize != sizeof(uint64_t)) {
        return;
    }
    // ranges without overlap are packed in parallel
    for (size_t first = 0; first < rangeCount;) {
        size_t end = first + 1;
        while (end < rangeCount && offsets[end + 1] <= 2 * offsets[first]) {
            end++;
        }
#pragma omp parallel for schedule(dynamic, 1) if (end - first > 1)
        for (size_t i = first; i < end; i++) {
            uint64_t group = 0;
            uint64_t prevKmer = 0;
            for (size_t j = offsets[i]; j < offsets[i + 1]; j++) {
                const PackedKmerPosition record = records[j];
                group += getKmer(record) != prevKmer;
                prevKmer = getKmer(record);
                const uint64_t packed = (group << PackedKmerPosition::kmerShift) | (static_cast<uint64_t>(record.value) & ((1ULL << PackedKmerPosition::kmerShift) - 1));
                memcpy((char *) records + j * sizeof(packed), &packed, sizeof(packed));
            }
        }
        first = end;
    }
}

struct EntryBatch {
    size_t partition;
    size_t pairOffset;
    size_t repCount;
    size_t entrySize;
    // rep steps and member counts
    std::vector<char> reps;
};

struct PairKeys {
    size_t firstRep;
    size_t firstMember;
    unsigned int memberBits;
};

// a pair of up to 80 bits
struct __attribute__((__packed__)) PackedPair {
    uint64_t lower;
    uint16_t upper;

    explicit PackedPair(uint128 pair) : lower(static_cast<uint64_t>(pair)), upper(static_cast<uint16_t>(pair >> 64)) {}

    operator uint128() const {
        return (static_cast<uint128>(upper) << 64) | lower;
    }

    bool operator<(const PackedPair &other) const {
        return (upper != other.upper) ? upper < other.upper : lower < other.lower;
    }
};

template <typename Pair>
static inline Pair getPair(size_t rep, size_t member, const PairKeys &keys) {
    return static_cast<Pair>((static_cast<uint128>(rep - keys.firstRep) << keys.memberBits) | (member - keys.firstMember));
}

static inline size_t getRep(uint128 pair, const PairKeys &keys) {
    return keys.firstRep + static_cast<size_t>(pair >> keys.memberBits);
}

static inline size_t getMember(uint128 pair, const PairKeys &keys) {
    return keys.firstMember + (static_cast<uint64_t>(pair) & ((1ULL << keys.memberBits) - 1));
}

struct CompareRepToKey {
    const PairKeys &keys;

    template <typename Pair>
    bool operator()(const Pair &pair, size_t key) const {
        return getRep(pair, keys) < key;
    }
};

template <typename Pair>
static void addPairs(std::vector<Pair> &buffer, Pair *pairs, size_t pairCapacity, size_t &pairCount) {
    size_t pos = __sync_fetch_and_add(&pairCount, buffer.size());
    if (pos < pairCapacity) {
        memcpy(pairs + pos, buffer.data(), std::min(buffer.size(), pairCapacity - pos) * sizeof(Pair));
    }
    buffer.clear();
}

static inline unsigned int getMemberBits(const KmerExchange &kmerExchange, const KeySplit &keySplit) {
    return MathUtil::getBitWidth(keySplit.endKey - keySplit.firstKey - 1) + kmerExchange.strandBits + kmerExchange.diagonalBits;
}

template <typename Pair>
static void writeKeySplitPairs(const KmerExchange &kmerExchange, DBReader<DBKeyType> &seqDbr, const KeySplit &keySplit, size_t fileIdx, const PackedRecords &packedRecords,
                               const ExchangeRows &results, char *&pairMemory, size_t &pairMemorySize, size_t maxPairMemorySize,
                               std::vector<std::vector<char> > &partitionColumns,
                               std::vector<EntryBatch> &batches, PrefFileWriter &prefFile, PrefFileWriter &prevFile) {
    const size_t minPairMemorySize = pairMemorySize;
    const size_t hashRangeCount = kmerExchange.hashRangeCount;
    const size_t partitionCount = kmerExchange.partitionOffsets.size() - 1;
    const size_t firstRep = kmerExchange.keySplitRepKeys[2 * results.keySplit];
    const size_t endRep = kmerExchange.keySplitRepKeys[2 * results.keySplit + 1];
    const unsigned int repKeyBits = MathUtil::getBitWidth(endRep - firstRep - 1);
    const size_t targetSplit = std::upper_bound(kmerExchange.targetSplitOffsets.begin(), kmerExchange.targetSplitOffsets.end(), keySplit.firstKey) - kmerExchange.targetSplitOffsets.begin() - 1;
    const DBReader<DBKeyType>::Index *index = seqDbr.getIndex();
    const unsigned int memberShift = kmerExchange.strandBits + kmerExchange.diagonalBits;
    const size_t strandsAndPosMask = (static_cast<size_t>(1) << (kmerExchange.strandBits + kmerExchange.posBits)) - 1;
    const size_t posMask = (static_cast<size_t>(1) << kmerExchange.posBits) - 1;
    const size_t diagonalMask = (static_cast<size_t>(1) << kmerExchange.diagonalBits) - 1;
    const PairKeys keys = { firstRep, keySplit.firstKey << memberShift, getMemberBits(kmerExchange, keySplit) };
    const CompareRepToKey compareRepToKey = { keys };
    std::vector<std::vector<char> > entries(8 * Parameters::getInstance().threads);

    // a row starts with its size
    std::vector<size_t> resultOffsets(hashRangeCount);
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t node = 0; node < MMseqsNode::nodeCount; node++) {
        size_t resultOffset = results.nodeOffsets[node];
        for (size_t hashRange = node * kmerExchange.nodeHashRangeCount; hashRange < (node + 1) * kmerExchange.nodeHashRangeCount; hashRange++) {
            const size_t *kmerOffsets = &keySplit.rangeOffsets[hashRange];
            const size_t *wholeOffsets = &keySplit.rangeOffsets[hashRangeCount + hashRange];
            if (kmerOffsets[0] < kmerOffsets[1] || wholeOffsets[0] < wholeOffsets[1]) {
                uint64_t rowSize;
                memcpy(&rowSize, results.data + resultOffset, sizeof(rowSize));
                resultOffsets[hashRange] = resultOffset + sizeof(rowSize);
                resultOffset += sizeof(rowSize) + rowSize;
            }
        }
    }

    prefFile.dataName = kmerExchange.pref + "." + SSTR(fileIdx);
    prefFile.indexName = kmerExchange.pref + ".index." + SSTR(fileIdx);
    prefFile.dataFile = S3Client::createTmpFile(prefFile.dataName);
    prefFile.indexFile = FileUtil::openAndDelete(prefFile.indexName.c_str(), "w");
    // a partition ends with a zero
    const std::vector<char> partitionEnds(partitionCount, '\0');
    size_t dataSize = 0;
    size_t partition = 0;
    std::vector<uint64_t> indexEntries = { kmerExchange.partitionOffsets[0], 0 };
    // last rep of the open partition
    size_t prevRep = kmerExchange.partitionOffsets[0];
    for (size_t i = 0; i < partitionColumns.size(); i++) {
        partitionColumns[i].clear();
    }
    // the next range of reps is last
    std::vector<size_t> repEnds(1, endRep);
    // first a sample of one hash range per thread, range 0 has poly-A
    size_t hashRangeStep = std::max(static_cast<size_t>(1), hashRangeCount / Parameters::getInstance().threads);
    for (size_t repBegin = firstRep; repBegin < endRep;) {
        const size_t repEnd = repEnds.back();
        Pair *pairs = (Pair *) pairMemory;
        const size_t pairCapacity = std::min(pairMemorySize, maxPairMemorySize) / sizeof(Pair);
        size_t pairCount = 0;
#pragma omp parallel
        {
            std::vector<Pair> buffer;
            std::vector<RepCandidate> candidates;
            std::vector<std::pair<DBKeyType, unsigned int> > candidateStrands;
            if (hashRangeStep == 1) {
#pragma omp single nowait
                closePrefFile(kmerExchange, prevFile);
            }
#pragma omp for schedule(dynamic, 1) nowait
            for (size_t hashRange = hashRangeStep / 2; hashRange < hashRangeCount; hashRange += hashRangeStep) {
                BitReader reader = { results.data + resultOffsets[hashRange], results.nodeOffsets[hashRange / kmerExchange.nodeHashRangeCount + 1] - resultOffsets[hashRange] };
                for (int kind = 0; kind < 2; kind++) {
                    const size_t end = keySplit.rangeOffsets[kind * hashRangeCount + hashRange + 1];
                    for (size_t i = keySplit.rangeOffsets[kind * hashRangeCount + hashRange]; i < end;) {
                        uint64_t kmer = getKmer(packedRecords[i]);
                        const size_t repCount = getEliasGamma(reader) - 1;
                        candidates.clear();
                        size_t groupEnd = i;
                        for (; groupEnd < end && getKmer(packedRecords[groupEnd]) == kmer; groupEnd++) {
                            if (repCount > 0 && (groupEnd == i || (kind == 0 && packedRecords[groupEnd].getAdjKey() != packedRecords[groupEnd - 1].getAdjKey()))) {
                                RepCandidate candidate;
                                candidate.key = keySplit.firstKey + packedRecords[groupEnd].getId();
                                candidate.strandsAndPos = packedRecords[groupEnd].getIdStrandsAndPos() & strandsAndPosMask;
                                candidates.push_back(candidate);
                            }
                        }
                        if (repCount > 0 && kmerExchange.isNucleotide && kmerExchange.diagonalBits == 0) {
                            findCandidateStrands(packedRecords, i, groupEnd, kind == 0, candidateStrands);
                            for (size_t candidate = 0; candidate < candidates.size(); candidate++) {
                                candidates[candidate].strandsAndPos |= getCandidateStrands(candidateStrands, candidates[candidate].key - keySplit.firstKey) << kmerExchange.posBits;
                            }
                        }
                        for (size_t result = 0; result < repCount; result++) {
                            RepCandidate rep;
                            if (getBits(reader, 1)) {
                                rep = candidates[getBits(reader, MathUtil::getBitWidth(candidates.size() - 1))];
                            } else {
                                rep.key = firstRep + getBits(reader, repKeyBits);
                                rep.strandsAndPos = getBits(reader, kmerExchange.strandBits + kmerExchange.posBits);
                            }
                            const DBKeyType repKey = rep.key;
                            if (repKey < repBegin || repKey >= repEnd) {
                                continue;
                            }
                            size_t range = seqDbr.findIdRange(repKey);
                            const int repLen = static_cast<int>(index[range].length - 2);
                            const unsigned int repStrands = static_cast<unsigned int>(rep.strandsAndPos >> kmerExchange.posBits);
                            const int repPos = static_cast<int>(rep.strandsAndPos & posMask);
                            size_t memberRange = SIZE_MAX;
                            for (size_t j = i; j < groupEnd; j++) {
                                DBKeyType key = keySplit.firstKey + packedRecords[j].getId();
                                if (key == repKey || key < kmerExchange.coveredKeys[2 * range] || key >= kmerExchange.coveredKeys[2 * range + 1]) {
                                    continue;
                                }
                                size_t member = key;
                                if (kmerExchange.isNucleotide) {
                                    unsigned int strands = getStrandMask(repStrands, packedRecords[j].getStrands());
                                    member = (static_cast<size_t>(key) << memberShift) | strands;
                                    if (kmerExchange.diagonalBits > 0) {
                                        int memberLen = static_cast<int>(seqDbr.getSeqLenFromRange(memberRange, key));
                                        int memberPos = static_cast<int>(packedRecords[j].getPos());
                                        int diagonal = (packedRecords[j].getStrands() == REVERSE_STRAND) ? (repLen - 1 - repPos) - (memberLen - 1 - memberPos) : repPos - memberPos;
                                        member |= (static_cast<size_t>(diagonal) & diagonalMask) << STRAND_BITS;
                                    }
                                }
                                buffer.push_back(getPair<Pair>(repKey, member, keys));
                                if (buffer.size() == 65536) {
                                    addPairs(buffer, pairs, pairCapacity, pairCount);
                                }
                            }
                        }
                        i = groupEnd;
                    }
                }
            }
            addPairs(buffer, pairs, pairCapacity, pairCount);
        }
        // pairs past the capacity were not copied
        const size_t copiedPairs = std::min(pairCount, pairCapacity);
        SORT_PARALLEL(pairs, pairs + copiedPairs);
        if (hashRangeStep > 1 || pairCount > pairCapacity) {
            if (repEnd - repBegin > 1) {
                // every range gets an equal share of the copied pairs
                const size_t ranges = pairCount * hashRangeStep / pairCapacity + 1;
                for (size_t range = ranges - 1; range > 0; range--) {
                    const size_t rep = std::max(getRep(pairs[range * copiedPairs / ranges], keys), repBegin + 1);
                    if (rep < repEnds.back()) {
                        repEnds.push_back(rep);
                    }
                }
            } else if (hashRangeStep == 1) {
                // one rep is kept whole
                if (pairCount * sizeof(Pair) > maxPairMemorySize) {
                    Debug(Debug::ERROR) << "Not enough memory to write the candidate pairs. Raise --split-memory-limit or use more nodes\n";
                    EXIT(EXIT_FAILURE);
                }
                replaceMemory(pairMemory, pairMemorySize, pairCount * sizeof(Pair));
            }
            hashRangeStep = 1;
            continue;
        }
        const size_t firstPartition = std::upper_bound(kmerExchange.partitionOffsets.begin(), kmerExchange.partitionOffsets.end(), repBegin) - kmerExchange.partitionOffsets.begin() - 1;
        const size_t endPartition = std::lower_bound(kmerExchange.partitionOffsets.begin(), kmerExchange.partitionOffsets.end(), repEnd) - kmerExchange.partitionOffsets.begin();
        std::vector<size_t> pairOffsets(endPartition - firstPartition + 1, 0);
#pragma omp parallel for schedule(static)
        for (size_t i = firstPartition; i < endPartition; i++) {
            pairOffsets[i + 1 - firstPartition] = std::lower_bound(pairs, pairs + pairCount, kmerExchange.partitionOffsets[i + 1], compareRepToKey) - pairs;
        }
        // batches keep reps whole within one partition, small ones are written together
        const size_t batchPairs = 256 * 1024;
        size_t batchCount = 0;
        size_t joinedPairs = 0;
        std::vector<size_t> joinedOffsets;
        for (size_t i = firstPartition; i < endPartition; i++) {
            size_t pos = pairOffsets[i - firstPartition];
            const size_t pairEnd = pairOffsets[i + 1 - firstPartition];
            while (pos < pairEnd) {
                if (batchCount == batches.size()) {
                    batches.resize(batchCount + 1);
                }
                if (joinedOffsets.empty() || pos - joinedPairs >= batchPairs) {
                    joinedOffsets.push_back(batchCount);
                    joinedPairs = pos;
                }
                batches[batchCount].partition = i;
                batches[batchCount].pairOffset = pos;
                batchCount++;
                pos = std::min(pairEnd, pos + batchPairs);
                while (pos < pairEnd && getRep(pairs[pos], keys) == getRep(pairs[pos - 1], keys)) {
                    pos++;
                }
            }
        }
        const size_t joinedCount = joinedOffsets.size();
        joinedOffsets.push_back(batchCount);
        // encode and write a few joined batches per thread at a time
        for (size_t windowBegin = 0; windowBegin < joinedCount; windowBegin += entries.size()) {
            const size_t windowEnd = std::min(joinedCount, windowBegin + entries.size());
#pragma omp parallel for schedule(dynamic, 1)
            for (size_t joined = windowBegin; joined < windowEnd; joined++) {
                std::vector<char> entry;
                entry.swap(entries[joined - windowBegin]);
                entry.clear();
                for (size_t i = joinedOffsets[joined]; i < joinedOffsets[joined + 1]; i++) {
                    EntryBatch &batch = batches[i];
                    std::vector<char> batchReps;
                    batchReps.swap(batch.reps);
                    entry.resize(entry.size() + batch.partition - ((i > 0) ? batches[i - 1].partition : partition), '\0');
                    const size_t entryBegin = entry.size();
                    const size_t batchEnd = (i + 1 < batchCount) ? batches[i + 1].pairOffset : pairCount;
                    size_t partitionRep = kmerExchange.partitionOffsets[batch.partition];
                    size_t entryRep = (i == 0 && batch.partition == partition) ? prevRep : partitionRep;
                    if (i > 0 && batches[i - 1].partition == batch.partition) {
                        partitionRep = getRep(pairs[batch.pairOffset - 1], keys);
                        entryRep = partitionRep;
                    }
                    batchReps.clear();
                    size_t repCount = 0;
                    for (size_t pair = batch.pairOffset; pair < batchEnd;) {
                        const size_t rep = getRep(pairs[pair], keys);
                        Util::putVarint(entry, rep - entryRep);
                        size_t prevMember = keySplit.firstKey - 1;
                        size_t memberCount = 0;
                        while (pair < batchEnd && getRep(pairs[pair], keys) == rep) {
                            // one pair per rep and member, two groups can hold the same pair
                            const size_t memberKey = getMember(pairs[pair], keys) >> memberShift;
                            size_t member = getMember(pairs[pair], keys);
                            size_t bestCount = 0;
                            long bestDiagonal = 0;
                            while (pair < batchEnd && getRep(pairs[pair], keys) == rep && (getMember(pairs[pair], keys) >> memberShift) == memberKey) {
                                if (kmerExchange.diagonalBits == 0) {
                                    member |= getMember(pairs[pair], keys);
                                    pair++;
                                    continue;
                                }
                                // copies of one diagonal
                                size_t diagonalEnd = pair;
                                size_t reverseCount = 0;
                                while (diagonalEnd < batchEnd && getRep(pairs[diagonalEnd], keys) == rep && (getMember(pairs[diagonalEnd], keys) >> STRAND_BITS) == (getMember(pairs[pair], keys) >> STRAND_BITS)) {
                                    reverseCount += (getMember(pairs[diagonalEnd], keys) & REVERSE_STRAND) != 0;
                                    diagonalEnd++;
                                }
                                long diagonal = static_cast<long>((getMember(pairs[pair], keys) >> STRAND_BITS) << (64 - kmerExchange.diagonalBits)) >> (64 - kmerExchange.diagonalBits);
                                if (diagonalEnd - pair > bestCount || (diagonalEnd - pair == bestCount && diagonal > bestDiagonal)) {
                                    bestCount = diagonalEnd - pair;
                                    bestDiagonal = diagonal;
                                    member = ((getMember(pairs[pair], keys) >> STRAND_BITS) << STRAND_BITS) | ((2 * reverseCount > bestCount) ? REVERSE_STRAND : FORWARD_STRAND);
                                }
                                pair = diagonalEnd;
                            }
                            memberCount++;
                            Util::putVarint(entry, member - (prevMember << memberShift));
                            prevMember = memberKey;
                        }
                        entry.push_back('\0');
                        if (kmerExchange.hasSizeClasses) {
                            Util::putVarint(batchReps, rep - partitionRep);
                            Util::putVarint(batchReps, memberCount);
                        }
                        entryRep = rep;
                        partitionRep = rep;
                        repCount++;
                    }
                    batch.repCount = repCount;
                    batch.entrySize = entry.size() - entryBegin;
                    batch.reps.swap(batchReps);
                }
                entries[joined - windowBegin].swap(entry);
            }
            size_t nextJoined = windowBegin;
#pragma omp parallel for schedule(dynamic, 1)
            for (size_t task = windowBegin; task < windowEnd; task++) {
                BatchWriter::CopyRequest copyRequest;
                // S3 segments fill in file order
#pragma omp critical
                {
                    const size_t joined = nextJoined++;
                    const std::vector<char> &entry = entries[joined - windowBegin];
                    copyRequest = kmerExchange.batchWriter->reserve(fileno(prefFile.dataFile), prefFile.dataName.c_str(), entry.data(), entry.size(), dataSize);
                    for (size_t i = joinedOffsets[joined]; i < joinedOffsets[joined + 1]; i++) {
                        for (; partition < batches[i].partition; partition++) {
                            dataSize++;
                            indexEntries.push_back(kmerExchange.partitionOffsets[partition + 1]);
                            indexEntries.push_back(dataSize);
                        }
                        dataSize += batches[i].entrySize;
                    }
                }
                kmerExchange.batchWriter->copy(copyRequest);
            }
        }
        if (kmerExchange.hasSizeClasses) {
#pragma omp parallel for schedule(dynamic, 1)
            for (size_t i = 0; i < batchCount; i++) {
                // the first batch adds the partition row
                if (i > 0 && batches[i - 1].partition == batches[i].partition) {
                    continue;
                }
                size_t repCount = 0;
                size_t end = i;
                for (; end < batchCount && batches[end].partition == batches[i].partition; end++) {
                    repCount += batches[end].repCount;
                }
                std::vector<char> &partitionColumn = partitionColumns[batches[i].partition];
                Util::putVarint(partitionColumn, targetSplit);
                Util::putVarint(partitionColumn, repCount);
                for (size_t j = i; j < end; j++) {
                    partitionColumn.insert(partitionColumn.end(), batches[j].reps.begin(), batches[j].reps.end());
                }
            }
        }
        if (pairCount > 0) {
            prevRep = getRep(pairs[pairCount - 1], keys);
        }
        if (pairMemorySize > minPairMemorySize) {
            replaceMemory(pairMemory, pairMemorySize, minPairMemorySize);
        }
        repBegin = repEnd;
        repEnds.pop_back();
    }
    kmerExchange.batchWriter->write(fileno(prefFile.dataFile), prefFile.dataName.c_str(), partitionEnds.data(), partitionCount - partition, dataSize);
    for (; partition < partitionCount; partition++) {
        dataSize++;
        if (partition + 1 < partitionCount) {
            indexEntries.push_back(kmerExchange.partitionOffsets[partition + 1]);
            indexEntries.push_back(dataSize);
        }
    }
    prefFile.dataSize = dataSize;
    prefFile.indexSize = indexEntries.size() * sizeof(uint64_t);
    FileUtil::pwriteAll(fileno(prefFile.indexFile), prefFile.indexName.c_str(), (const char *) indexEntries.data(), prefFile.indexSize, 0);
}

// first request from memberKey on in a flush
static size_t findSeedMemberRequest(int fd, const std::string &name, size_t begin, size_t end, size_t memberKey) {
    while (begin < end) {
        const size_t middle = begin + (end - begin) / sizeof(ClusterPair) / 2 * sizeof(ClusterPair);
        ClusterPair request;
        FileUtil::preadAll(fd, name.c_str(), (char *) &request, sizeof(ClusterPair), middle);
        if (request.memberKey < memberKey) {
            begin = middle + sizeof(ClusterPair);
        } else {
            end = middle;
        }
    }
    return begin;
}

static void sendSeedMembers(const KmerExchange &kmerExchange, DBReader<DBKeyType> &seqDbr, LocalTmp &localTmp, size_t memoryLimit, int threads) {
    const size_t roundCount = (kmerExchange.sendSplitOffsets.size() - 1) / MMseqsNode::nodeCount;
    std::vector<int> fds(MMseqsNode::nodeCount);
    std::vector<std::vector<size_t> > offsets(MMseqsNode::nodeCount);
    std::vector<size_t> requestOffsets(MMseqsNode::nodeCount + 1, 0);
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t node = 0; node < MMseqsNode::nodeCount; node++) {
        std::string name = LinfinityUtil::getSeedMemberRequestsFileName(kmerExchange.db, node);
        size_t tableOffset;
        std::vector<size_t> flushBegins;
        fds[node] = MMseqsNode::openExchangeTableFile(name, 0, 0, flushBegins, &tableOffset);
        const size_t flushCount = flushBegins.size();
        // request begins, then ends, per split and flush
        const size_t partCount = roundCount * flushCount;
        offsets[node].resize(2 * partCount);
        for (size_t part = 0; part < partCount; part++) {
            const size_t *splitKeys = kmerExchange.sendSplitOffsets.data() + getSendSplit(part / flushCount);
            const size_t flush = part % flushCount;
            const size_t flushEnd = (flush + 1 < flushCount) ? flushBegins[flush + 1] : tableOffset;
            offsets[node][part] = findSeedMemberRequest(fds[node], name, flushBegins[flush], flushEnd, splitKeys[0]);
            offsets[node][partCount + part] = findSeedMemberRequest(fds[node], name, offsets[node][part], flushEnd, splitKeys[1]);
            requestOffsets[node + 1] += (offsets[node][partCount + part] - offsets[node][part]) / sizeof(ClusterPair);
        }
    }
    std::partial_sum(requestOffsets.begin(), requestOffsets.end(), requestOffsets.begin());
    const size_t requestCount = requestOffsets.back();
    ClusterPair *requests = new(std::nothrow) ClusterPair[requestCount];
    Util::checkAllocation(requests, "Can not allocate requests memory in sendSeedMembers");
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t node = 0; node < MMseqsNode::nodeCount; node++) {
        std::string name = LinfinityUtil::getSeedMemberRequestsFileName(kmerExchange.db, node);
        const size_t partCount = offsets[node].size() / 2;
        ClusterPair *nodeRequests = requests + requestOffsets[node];
        for (size_t part = 0; part < partCount; part++) {
            const size_t size = offsets[node][partCount + part] - offsets[node][part];
            FileUtil::preadAll(fds[node], name.c_str(), (char *) nodeRequests, size, offsets[node][part]);
            nodeRequests += size / sizeof(ClusterPair);
        }
        FileUtil::closeSharedFd(fds[node], name);
    }
    SORT_PARALLEL(requests, requests + requestCount, ClusterPair::compareByMember);

    std::string name = getSeedMemberName(kmerExchange, MMseqsNode::rank);
    FILE *file = S3Client::createFile(name);
    // write one batch while the next one is read
    BatchWriter batchWriter(memoryLimit / 16, threads, fileno(file));
    std::vector<size_t> flushOffsets;
    size_t fileSize = 0;
    // whole splits avoid many small reads
    std::vector<std::pair<size_t, size_t> > loads;
    // leave the same space for later data
    bool hasSendSplits = localTmp.nodeCount > 0
                         && (2 * seqDbr.getDataSize() / MMseqsNode::nodeCount + S3Client::getMaxStagingSize()) * localTmp.nodeCount <= FileUtil::getAvailableSpace(localTmp.directory.c_str());
    for (size_t round = 0; round < roundCount; round++) {
        const size_t *splitKeys = kmerExchange.sendSplitOffsets.data() + getSendSplit(round);
        const std::vector<size_t> loadKeyOffsets = seqDbr.getSplitKeyOffsets(splitKeys[0], splitKeys[1], memoryLimit / 16, 0);
        for (size_t i = 0; splitKeys[0] < splitKeys[1] && i + 1 < loadKeyOffsets.size(); i++) {
            hasSendSplits = hasSendSplits && reserveSequenceCopy(localTmp, seqDbr, loadKeyOffsets[i], loadKeyOffsets[i + 1]);
            loads.push_back(std::make_pair(loadKeyOffsets[i], loadKeyOffsets[i + 1]));
        }
    }
    MMseqsNode::PrintedProgress progress;
    for (size_t load = 0, begin = 0; load < loads.size(); load++) {
        seqDbr.loadData(loads[load].first, loads[load].second);
        if (load + 1 < loads.size()) {
            seqDbr.prefetchData(loads[load + 1].first, loads[load + 1].second);
        }
        // only a full copy replaces the database reads
        hasSendSplits = hasSendSplits && seqDbr.writeLoadedData(localTmp.sequenceFds) == 0;
        const ClusterPair loadEnd = { 0, static_cast<DBKeyType>(loads[load].second) };
        const size_t end = std::lower_bound(requests + begin, requests + requestCount, loadEnd, ClusterPair::compareByMember) - requests;
        LinfinityUtil::writeMemberSequences(seqDbr, requests + begin, end - begin, kmerExchange.sendSplitOffsets, batchWriter, file, name, flushOffsets, fileSize);
        begin = end;
        MMseqsNode::printProgress(progress, load, load + 1, loads.size());
    }
    delete[] requests;
    seqDbr.releaseDataPages();
    batchWriter.waitForWrites();
    MMseqsNode::closeExchangeTableFile(file, name, flushOffsets, kmerExchange.sendSplitOffsets.size(), fileSize);
    if (hasSendSplits) {
        seqDbr.setLocalCopyFiles(localTmp.sequenceFds, &localTmp.sequenceNames);
    }
}

static void writeSizeClasses(const KmerExchange &kmerExchange, std::vector<ExchangeSource> &sources, size_t firstPartition, size_t endPartition, size_t passSize, size_t threads) {
    const size_t targetSplitCount = kmerExchange.targetSplitOffsets.size() - 1;
    std::vector<std::vector<size_t> > offsets;
    std::vector<std::vector<size_t> > checksums;
    readExchangeColumns(sources, kmerExchange.partitionOffsets.size(), firstPartition, endPartition, offsets, &checksums);
    std::vector<std::string> dataNames(targetSplitCount);
    std::vector<FILE *> dataFiles(targetSplitCount);
    std::vector<size_t> dataSizes(targetSplitCount, 0);
    std::vector<std::vector<uint64_t> > indexEntries(targetSplitCount);
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t split = 0; split < targetSplitCount; split++) {
        dataNames[split] = kmerExchange.pref + "." + SSTR(kmerExchange.keySplitNodes.size() + MMseqsNode::rank * targetSplitCount + split);
        dataFiles[split] = S3Client::createTmpFile(dataNames[split]);
    }

    BatchReader batchReader(threads, sources[MMseqsNode::rank].fd);
    const std::vector<size_t> passOffsets = getPassOffsets(getColumnSizes(sources, offsets, endPartition - firstPartition), passSize, SIZE_MAX);
    const size_t passCount = passOffsets.size() - 1;
    ExchangeRows passRows[2];
    for (size_t readPass = 0; readPass <= passCount; readPass++) {
        batchReader.waitForReads();
        // the next partitions are read while these are sorted
        if (readPass < passCount) {
            startReadingRows(sources, offsets, passOffsets[readPass], passOffsets[readPass + 1], batchReader, passRows[readPass % 2]);
        }
        if (readPass == 0) {
            continue;
        }
        const std::vector<BatchReader::ReadRequest> &readRequests = passRows[(readPass - 1) % 2].readRequests;
        const size_t passBegin = firstPartition + passOffsets[readPass - 1];
        const size_t partitionCount = passOffsets[readPass] - passOffsets[readPass - 1];

        std::vector<std::vector<char> > entries(partitionCount * targetSplitCount);
#pragma omp parallel
        {
            std::vector<PartitionRep> reps;
            std::vector<size_t> prevReps;
            // neighbours are in the same pages
#pragma omp for schedule(dynamic, partitionCount / (4 * threads) + 1)
            for (size_t i = 0; i < partitionCount; i++) {
                const size_t firstKey = kmerExchange.partitionOffsets[passBegin + i];
                reps.clear();
                for (size_t node = 0, row = 0; node < sources.size(); node++) {
                    const size_t lineCount = sources[node].lineCount;
                    const size_t column = passBegin - firstPartition + i;
                    for (size_t line = 0; line < lineCount; line++, row++) {
                        const size_t rowBegin = offsets[node][column * lineCount + line];
                        const char *pos = readRequests[row].destination + (rowBegin - readRequests[row].fileOffset);
                        const char *end = pos + (offsets[node][(column + 1) * lineCount + line] - rowBegin);
                        MMseqsNode::checkRecordChecksum(pos, end - pos, checksums[node][column * lineCount + line], sources[node].name.c_str(), rowBegin);
                        while (pos < end) {
                            PartitionRep rep;
                            rep.targetSplit = Util::getVarint(pos);
                            rep.key = firstKey;
                            for (size_t repCount = Util::getVarint(pos); repCount > 0; repCount--) {
                                rep.key += Util::getVarint(pos);
                                rep.memberCount = Util::getVarint(pos);
                                reps.push_back(rep);
                            }
                        }
                    }
                }
                SORT_SERIAL(reps.begin(), reps.end(), PartitionRep::compareByKeyAndSplit);
                prevReps.assign(targetSplitCount, firstKey);
                for (size_t begin = 0; begin < reps.size();) {
                    size_t end = begin;
                    size_t memberCount = 0;
                    for (; end < reps.size() && reps[end].key == reps[begin].key; end++) {
                        memberCount += reps[end].memberCount;
                    }
                    for (size_t rep = begin; rep < end; rep++) {
                        if (rep > begin && reps[rep].targetSplit == reps[rep - 1].targetSplit) {
                            continue;
                        }
                        std::vector<char> &entry = entries[i * targetSplitCount + reps[rep].targetSplit];
                        Util::putVarint(entry, reps[rep].key - prevReps[reps[rep].targetSplit]);
                        Util::putVarint(entry, MathUtil::getBitWidth(memberCount) - 1);
                        prevReps[reps[rep].targetSplit] = reps[rep].key;
                    }
                    begin = end;
                }
                for (size_t split = 0; split < targetSplitCount; split++) {
                    entries[i * targetSplitCount + split].push_back('\0');
                }
            }
        }

#pragma omp parallel for schedule(dynamic, 1)
        for (size_t split = 0; split < targetSplitCount; split++) {
            std::vector<char> splitData;
            for (size_t i = 0; i < partitionCount; i++) {
                const std::vector<char> &entry = entries[i * targetSplitCount + split];
                indexEntries[split].push_back(kmerExchange.partitionOffsets[passBegin + i]);
                indexEntries[split].push_back(dataSizes[split] + splitData.size());
                splitData.insert(splitData.end(), entry.begin(), entry.end());
            }
            kmerExchange.batchWriter->write(fileno(dataFiles[split]), dataNames[split].c_str(), splitData.data(), splitData.size(), dataSizes[split]);
            dataSizes[split] += splitData.size();
        }
    }

    freeExchangeRows(passRows[0]);
    freeExchangeRows(passRows[1]);
    closeExchangeSources(sources);
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t split = 0; split < targetSplitCount; split++) {
        std::string indexName = kmerExchange.pref + ".index." + SSTR(kmerExchange.keySplitNodes.size() + MMseqsNode::rank * targetSplitCount + split);
        FILE *indexFile = FileUtil::openAndDelete(indexName.c_str(), "w");
        FileUtil::pwriteAll(fileno(indexFile), indexName.c_str(), (const char *) indexEntries[split].data(), indexEntries[split].size() * sizeof(uint64_t), 0);
        closeDataFile(kmerExchange, dataFiles[split], dataNames[split]);
        LinfinityUtil::closeClusterFiles(NULL, dataNames[split], indexFile, indexName, dataSizes[split], indexEntries[split].size() * sizeof(uint64_t));
    }
}

static void printPhase(const KmerExchange &kmerExchange, size_t phase, const char *description) {
    Debug(Debug::INFO) << "K-mer matching phase " << phase + kmerExchange.hasSeedMembers << " of " << 3 + kmerExchange.hasSizeClasses + kmerExchange.hasSeedMembers << ": " << description << "\n";
}

template <bool includeAdjacency>
void kmermatcherLinfinity(Parameters &par, DBReader<DBKeyType> &seqDbr, BaseMatrix *subMat, size_t memoryLimit, float kmersPerSequenceScale) {
    Timer timer;
    const size_t nodeCount = MMseqsNode::nodeCount;
    const size_t rank = MMseqsNode::rank;
    const size_t threads = par.threads;
    const DBReader<DBKeyType>::Index *index = seqDbr.getIndex();
    const size_t rangeCount = seqDbr.getIndexSize();
    const size_t firstKey = index[0].id;
    const size_t endKey = seqDbr.getRangeEndId(rangeCount - 1);

    // creates the folder
    const std::string localTmpReason = par.localTmp.empty() ? "" : LinfinityUtil::checkLocalTmp(par.localTmp, par.db1Index);

    KmerExchange kmerExchange;
    kmerExchange.db = par.db1;
    kmerExchange.pref = par.db2;
    kmerExchange.fileKeyOffsets = seqDbr.getFileKeyOffsets(nodeCount);
    size_t representativeCount = 0;
    size_t totalKmers = 0;
    size_t seedMemberSize = 0;
    std::vector<size_t> costOffsets(rangeCount + 1, 0);
    for (size_t range = 0; range < rangeCount; range++) {
        size_t seedMemberCount = seqDbr.getRangeSeedMemberCount(range);
        kmerExchange.hasSeedMembers = kmerExchange.hasSeedMembers || seedMemberCount > 0;
        size_t kmers = computeSeqKmerCount(static_cast<int>(index[range].length - 2), par.kmerSize, par.kmersPerSequence, kmersPerSequenceScale)
                       * (seqDbr.getRangeRepresentativeCount(range) + seedMemberCount);
        representativeCount += seqDbr.getRangeRepresentativeCount(range);
        totalKmers += kmers;
        seedMemberSize += seedMemberCount * (index[range].length + sizeof(SeedMember) + sizeof(ClusterMember));
        costOffsets[range + 1] = costOffsets[range] + 12 * kmers + (seqDbr.getRangeEndId(range) - index[range].id + seedMemberCount) * index[range].length;
    }
    kmerExchange.hasRepresentativeBits = representativeCount < endKey - firstKey;

    LocalTmp localTmp;
    localTmp.directory = par.localTmp;
    const size_t smallestMemoryLimit = MMseqsNode::getSmallestMemoryLimit(kmerExchange.pref + ".memory", memoryLimit, par.threads, par.localTmp, &localTmp.nodeCount);

    // equal cost splits whose seed members fit in memory
    const size_t minRoundCount = (nodeCount == 1) ? 1 : 8;
    const size_t roundCount = std::max(minRoundCount, seedMemberSize / nodeCount / (smallestMemoryLimit / 16) + 1);
    const size_t sendSplitCount = roundCount * nodeCount;
    kmerExchange.sendSplitOffsets.assign(sendSplitCount + 1, endKey);
    kmerExchange.sendSplitOffsets[0] = firstKey;
    for (size_t split = 1, range = 0; split < sendSplitCount; split++) {
        size_t cost = static_cast<size_t>(static_cast<uint128>(costOffsets[rangeCount]) * split / sendSplitCount);
        while (range + 1 < rangeCount && costOffsets[range + 1] <= cost) {
            range++;
        }
        size_t rangeCost = costOffsets[range + 1] - costOffsets[range];
        size_t rangeKeys = seqDbr.getRangeEndId(range) - index[range].id;
        kmerExchange.sendSplitOffsets[split] = index[range].id + ((rangeCost == 0) ? 0 : static_cast<size_t>((static_cast<uint128>(cost - costOffsets[range]) * rangeKeys + rangeCost - 1) / rangeCost));
    }

    kmerExchange.targetSplitOffsets = LinfinityUtil::setupTargetSplits(par.db1, seqDbr, smallestMemoryLimit);
    const size_t targetSplitCount = kmerExchange.targetSplitOffsets.size() - 1;

    // keys a rep of a range can cover
    kmerExchange.coveredKeys.resize(2 * rangeCount);
    for (size_t range = 0, first = 0, last = 0; range < rangeCount; range++) {
        float repLen = static_cast<float>(index[range].length - 2);
        while (first < range && Util::canBeCovered(par.covThr, par.covMode, repLen, static_cast<float>(index[first].length - 2)) == false) {
            first++;
        }
        last = std::max(last, range);
        while (last + 1 < rangeCount && Util::canBeCovered(par.covThr, par.covMode, repLen, static_cast<float>(index[last + 1].length - 2))) {
            last++;
        }
        kmerExchange.coveredKeys[2 * range] = index[first].id;
        kmerExchange.coveredKeys[2 * range + 1] = seqDbr.getRangeEndId(last);
    }

    kmerExchange.isNucleotide = Parameters::isEqualDbtype(seqDbr.getDbtype(), Parameters::DBTYPE_NUCLEOTIDES);
    const bool hasDiagonal = kmerExchange.isNucleotide && par.diagonalMode == Parameters::DIAGONAL_MODE_KMER;
    // seed members have no k-mer positions
    kmerExchange.hasSeedMembers = kmerExchange.hasSeedMembers && hasDiagonal == false;
    kmerExchange.hasSizeClasses = par.clusteringMode == Parameters::SET_COVER;
    if (localTmpReason.empty() == false) {
        LinfinityUtil::reportUnusableLocalTmp("Cannot keep k-mer data in --local-tmp " + par.localTmp + ": " + localTmpReason);
        localTmp.nodeCount = 0;
    }
    localTmp.sequenceFds.assign(seqDbr.getDataFileCnt(), -1);
    for (size_t file = 0; file < seqDbr.getDataFileCnt(); file++) {
        localTmp.sequenceNames.push_back(par.localTmp + "/" + FileUtil::baseName(kmerExchange.pref) + ".sequences." + SSTR(rank) + "." + SSTR(file));
    }
    localTmp.recordFileName = par.localTmp + "/" + FileUtil::baseName(kmerExchange.pref) + ".records." + SSTR(rank);

    const size_t passCount = std::max(static_cast<size_t>(4), (totalKmers * sizeof(PackedKmerPosition) / nodeCount + smallestMemoryLimit / 3 - 1) / (smallestMemoryLimit / 3));
    size_t firstPhase = 1;
    if (S3Client::isEnabled()) {
        kmerExchange.settings = "\t" + SSTR(nodeCount) + "\t" + SSTR(roundCount) + "\t" + SSTR(passCount) + "\t" + SSTR(targetSplitCount) + "\t" + SSTR(totalKmers) + "\t" + par.createParameterString(par.kmermatcher);
        if (MMseqsNode::isMaster() && MMseqsNode::republishRunFile(kmerExchange.pref + ".reps.done") && MMseqsNode::republishRunFile(kmerExchange.pref + ".candidates.done")) {
            firstPhase = MMseqsNode::republishRunFile(kmerExchange.pref + ".partition_counts.done") ? 4 : 3;
        }
        // the line of the master comes first
        firstPhase = Util::fast_atoi<size_t>(MMseqsNode::barrier(kmerExchange.pref + ".first_phase", SSTR(firstPhase) + "\n").c_str());
        if (firstPhase > 1) {
            printPhase(kmerExchange, std::min(firstPhase, static_cast<size_t>(3) + kmerExchange.hasSizeClasses), "go on after the finished phases of an earlier run");
        }
    }
    if (kmerExchange.hasSeedMembers && firstPhase == 1) {
        printPhase(kmerExchange, 0, "send the seed members of the representatives");
        sendSeedMembers(kmerExchange, seqDbr, localTmp, memoryLimit, par.threads);
        MMseqsNode::barrier(kmerExchange.pref + ".seed_members.done");
        MMseqsNode::printPhaseTime("sending seed members", timer);
    }

    kmerExchange.passHashRangeCount = 4 * threads;
    kmerExchange.nodeHashRangeCount = passCount * kmerExchange.passHashRangeCount;
    kmerExchange.hashRangeCount = nodeCount * kmerExchange.nodeHashRangeCount;
    const size_t hashRangeCount = kmerExchange.hashRangeCount;
    // each thread holds one partition in memory, more rounds need no more partitions
    const size_t splitPartitionCount = std::max(static_cast<size_t>(1), minRoundCount * passCount * threads / roundCount);
    for (size_t split = 0; split < sendSplitCount; split++) {
        size_t splitKeys = kmerExchange.sendSplitOffsets[split + 1] - kmerExchange.sendSplitOffsets[split];
        for (size_t i = 0; i < splitPartitionCount; i++) {
            kmerExchange.partitionOffsets.push_back(kmerExchange.sendSplitOffsets[split] + (i * splitKeys + splitPartitionCount - 1) / splitPartitionCount);
        }
    }
    kmerExchange.partitionOffsets.push_back(endKey);
    const size_t partitionCount = kmerExchange.partitionOffsets.size() - 1;

    kmerExchange.strandBits = kmerExchange.isNucleotide ? STRAND_BITS : 0;
    kmerExchange.posBits = hasDiagonal ? MathUtil::getBitWidth(seqDbr.getMaxSeqLen()) : 0;
    kmerExchange.diagonalBits = hasDiagonal ? getDiagonalBits(seqDbr.getMaxSeqLen()) : 0;
    if (hasDiagonal && MathUtil::getBitWidth(endKey) + kmerExchange.diagonalBits + kmerExchange.strandBits >= 64) {
        Debug(Debug::ERROR) << "Cannot store the k-mer diagonals of " << endKey << " sequences. Use --diagonal-mode " << Parameters::DIAGONAL_MODE_UNGAPPED << "\n";
        EXIT(EXIT_FAILURE);
    }
    const unsigned int kmerBits = getKmerBits(subMat, par, seqDbr.getDbtype());
    const unsigned int adjKeyBits = (includeAdjacency ? 6 : 0) * PackedKmerPosition::RESIDUE_BITS;
    kmerExchange.kmerBits[0] = kmerBits;
    kmerExchange.kmerBits[1] = 64;
    // records without a position fit 8 bytes
    const unsigned int idBits = std::min(MathUtil::getBitWidth(endKey), 127 - std::max((hasDiagonal ? kmerBits : 64) + adjKeyBits, 64u) - kmerExchange.strandBits - kmerExchange.posBits);
    kmerExchange.adjAlphabetSize = adjSubMat->alphabetSize;
    kmerExchange.adjBits = includeAdjacency ? MathUtil::getBitWidth(MathUtil::ipow<size_t>(kmerExchange.adjAlphabetSize, 6) - 1) : 0;
    kmerExchange.maxRepCount = 1 + (includeAdjacency ? par.adjIteration : 0);
    PackedKmerPosition::setFieldBits(kmerExchange.posBits, kmerExchange.strandBits, idBits, 0, adjKeyBits, 64 - kmerBits, seqDbr.getMaxSeqLen());
    const size_t packedRecordSize = (PackedKmerPosition::kmerShift < 64) ? sizeof(uint64_t) : sizeof(PackedKmerPosition);

    // kept records first, then one key split of up to a third of the memory
    const size_t recordLimit = memoryLimit / 2 / sizeof(PackedKmerPosition);
    // seed members can be longer than their rep
    size_t maxSplitKmers = 1;
    size_t maxTotalKmers = 0;
    for (size_t split = 0; split < sendSplitCount; split++) {
        const size_t splitBegin = kmerExchange.sendSplitOffsets[split];
        const size_t splitEnd = kmerExchange.sendSplitOffsets[split + 1];
        size_t splitKmers = 0;
        for (size_t range = (splitBegin < splitEnd) ? seqDbr.findIdRange(splitBegin) : rangeCount; range < rangeCount && index[range].id < splitEnd; range++) {
            const size_t keys = std::min(splitEnd, seqDbr.getRangeEndId(range)) - std::max(splitBegin, static_cast<size_t>(index[range].id));
            const size_t longestRange = seqDbr.findIdRange(kmerExchange.coveredKeys[2 * range]);
            splitKmers += std::min(keys, seqDbr.getRangeRepresentativeCount(range))
                          * computeSeqKmerCount(static_cast<int>(index[range].length - 2), par.kmerSize, par.kmersPerSequence, kmersPerSequenceScale)
                          + seqDbr.getRangeSeedMemberCount(range)
                          * computeSeqKmerCount(static_cast<int>(index[longestRange].length - 2), par.kmerSize, par.kmersPerSequence, kmersPerSequenceScale);
        }
        maxSplitKmers = std::max(maxSplitKmers, splitKmers);
        maxTotalKmers += splitKmers;
    }
    const size_t maxRecordCount = std::max(static_cast<size_t>(1), std::min(memoryLimit / 3 / sizeof(PackedKmerPosition), maxSplitKmers));
    // key splits start at a page for O_DIRECT
    const size_t pageRecordCount = Util::getPageSize() / sizeof(PackedKmerPosition);
    const size_t recordCapacity = MathUtil::roundUp(std::min(recordLimit, maxTotalKmers + maxRecordCount), pageRecordCount);
    const size_t maxKeyCount = (static_cast<size_t>(1) << idBits) - 1;
    // the two read buffers share a twelfth of the memory
    const size_t readAheadSize = memoryLimit / 24;
    // four requests per S3 connection
    const size_t readChunkSize = std::min(4 * par.threads * BatchReader::MAX_READ_REQUEST_SIZE, readAheadSize);
    PackedKmerPosition *records = (PackedKmerPosition *) mem_align(Util::getPageSize(), recordCapacity * sizeof(PackedKmerPosition));
    size_t keptEnd = 0;

    MMseqsNode::PrintedProgress progress;
    std::vector<KeySplit> keySplits;
    SendSplit sendSplit;
    std::vector<ExchangeSource> candidateSources;
    if (firstPhase == 1) {
        printPhase(kmerExchange, 1, ("extract the k-mers of " + SSTR(representativeCount) + " representatives and send the representative candidates of each k-mer").c_str());
        std::vector<std::vector<char> > columns(hashRangeCount);
        std::string keySplitLines;
        ExchangeWriter candidateWriter;
        createExchangeWriter(kmerExchange, candidateWriter, EXCHANGE_CANDIDATES, hashRangeCount + 1, localTmp, rank * kmerExchange.nodeHashRangeCount, (rank + 1) * kmerExchange.nodeHashRangeCount);
        kmerExchange.batchWriter = new BatchWriter(memoryLimit / 16, par.threads, fileno(candidateWriter.file));
        for (size_t round = 0; round < roundCount; round++) {
            const size_t split = getSendSplit(round);
            loadSendSplit(kmerExchange, split, par.threads, sendSplit);
            const size_t firstKeySplit = keySplits.size();
            size_t targetSplit = 0;
            for (size_t key = kmerExchange.sendSplitOffsets[split]; key < kmerExchange.sendSplitOffsets[split + 1];) {
                while (kmerExchange.targetSplitOffsets[targetSplit + 1] <= key) {
                    targetSplit++;
                }
                size_t end = std::min(std::min(kmerExchange.sendSplitOffsets[split + 1], kmerExchange.targetSplitOffsets[targetSplit + 1]), key + maxKeyCount);
                const size_t recordCount = getRecordCount(par, seqDbr, sendSplit, key, end, kmersPerSequenceScale);
                if (recordCount > maxRecordCount) {
                    size_t fittingEnd = key;
                    while (end - fittingEnd > 1) {
                        size_t middle = fittingEnd + (end - fittingEnd) / 2;
                        if (getRecordCount(par, seqDbr, sendSplit, key, middle, kmersPerSequenceScale) <= maxRecordCount) {
                            fittingEnd = middle;
                        } else {
                            end = middle;
                        }
                    }
                    if (fittingEnd == key) {
                        Debug(Debug::ERROR) << "Cannot hold the k-mers of sequence " << key << " in memory. Raise --split-memory-limit\n";
                        EXIT(EXIT_FAILURE);
                    }
                    end = fittingEnd;
                }
                if (recordCount > 0) {
                    keySplits.push_back(KeySplit(key, end, split));
                }
                key = end;
            }
            for (size_t i = firstKeySplit; i < keySplits.size(); i++) {
                KeySplit &keySplit = keySplits[i];
                PackedKmerPosition *keySplitRecords = records + keptEnd;
                extractKeySplit<includeAdjacency>(par, seqDbr, subMat, kmerExchange, keySplit, (i + 1 < keySplits.size()) ? &keySplits[i + 1] : NULL, sendSplit, keySplitRecords, recordCapacity - keptEnd, readChunkSize, readAheadSize);
                writeCandidateColumns(kmerExchange, keySplit, keySplitRecords, columns);
                packRecords(keySplit, keySplitRecords, packedRecordSize);
                // spilled records take the place of the sequences
                removeSequenceCopy(localTmp, getSequencePieces(seqDbr, keySplit.firstKey, keySplit.endKey));
                const size_t recordEnd = keptEnd + keySplit.packedSize / sizeof(PackedKmerPosition);
                if (recordEnd + maxRecordCount <= recordCapacity) {
                    keySplit.recordOffset = keptEnd;
                    keptEnd = recordEnd;
                } else {
                    // spill the records if possible
                    if (localTmp.packedSize + keySplit.packedSize > MAX_LOCAL_FILE_SIZE) {
                        localTmp.recordFds.push_back(-1);
                        localTmp.packedSize = 0;
                    }
                    int &recordFd = localTmp.recordFds.back();
                    if (reserveLocalTmp(localTmp, recordFd, localTmp.recordFileName, localTmp.packedSize, keySplit.packedSize)) {
                        // buffered writes to one file wait for each other
                        FileUtil::setDirectIo(recordFd, true);
                        keySplit.localFd = recordFd;
                        keySplit.localOffset = localTmp.packedSize;
                        const size_t chunkSize = 64 * 1024 * 1024;
#pragma omp parallel for schedule(dynamic, 1)
                        for (size_t pos = 0; pos < keySplit.packedSize; pos += chunkSize) {
                            FileUtil::pwriteAll(recordFd, localTmp.recordFileName.c_str(), (char *) keySplitRecords + pos, std::min(chunkSize, keySplit.packedSize - pos), keySplit.localOffset + pos);
                        }
                        localTmp.packedSize += keySplit.packedSize;
                    }
                }
                writeExchangeLine(kmerExchange, candidateWriter, columns);
                keySplitLines += SSTR(keySplit.firstKey) + "\t" + SSTR(keySplit.endKey) + "\n";
                const size_t roundSplits = keySplits.size() - firstKeySplit;
                const size_t sentSplits = round * roundSplits + i - firstKeySplit;
                MMseqsNode::printProgress(progress, sentSplits, sentSplits + 1, roundCount * roundSplits);
            }
            MMseqsNode::printProgress(progress, round, round + 1, roundCount);
        }
        seqDbr.setLocalCopyFiles(std::vector<int>(), NULL);
        seqDbr.releaseDataPages();
        // the next phase needs the kept records only
        Util::releasePages(records + keptEnd, (recordCapacity - keptEnd) * sizeof(PackedKmerPosition));
        readExchangeSources(kmerExchange, closeExchangeWriter(kmerExchange, candidateWriter) + keySplitLines, EXCHANGE_CANDIDATES, candidateSources, localTmp);
        MMseqsNode::printPhaseTime("sending candidates", timer);
    } else {
        kmerExchange.batchWriter = new BatchWriter(memoryLimit / 16, par.threads, S3Client::OBJECT_FD);
        readExchangeSources(kmerExchange, "", EXCHANGE_CANDIDATES, candidateSources, localTmp);
    }

    for (size_t node = 0; node < nodeCount; node++) {
        kmerExchange.nodeKeySplitOffsets.push_back(kmerExchange.keySplitNodes.size());
        kmerExchange.keySplitNodes.insert(kmerExchange.keySplitNodes.end(), candidateSources[node].lineCount, node);
    }
    kmerExchange.nodeKeySplitOffsets.push_back(kmerExchange.keySplitNodes.size());
    const size_t keySplitCount = kmerExchange.keySplitNodes.size();
    const size_t firstKeySplit = kmerExchange.nodeKeySplitOffsets[rank];
    // key splits of an earlier run
    for (size_t i = firstKeySplit + keySplits.size(); i < kmerExchange.nodeKeySplitOffsets[rank + 1]; i++) {
        const size_t firstKey = kmerExchange.keySplitKeys[2 * i];
        const size_t split = std::upper_bound(kmerExchange.sendSplitOffsets.begin(), kmerExchange.sendSplitOffsets.end(), firstKey) - kmerExchange.sendSplitOffsets.begin() - 1;
        keySplits.push_back(KeySplit(firstKey, kmerExchange.keySplitKeys[2 * i + 1], split));
    }
    // pref files in first key order
    std::vector<std::pair<size_t, size_t> > keySplitOrder;
    for (size_t keySplit = 0; keySplit < keySplitCount; keySplit++) {
        keySplitOrder.push_back(std::make_pair(kmerExchange.keySplitKeys[2 * keySplit], keySplit));
        size_t firstRange = 0;
        while (kmerExchange.coveredKeys[2 * firstRange + 1] <= kmerExchange.keySplitKeys[2 * keySplit]) {
            firstRange++;
        }
        size_t lastRange = rangeCount - 1;
        while (kmerExchange.coveredKeys[2 * lastRange] >= kmerExchange.keySplitKeys[2 * keySplit + 1]) {
            lastRange--;
        }
        kmerExchange.keySplitRepKeys.push_back(index[firstRange].id);
        kmerExchange.keySplitRepKeys.push_back(seqDbr.getRangeEndId(lastRange));
    }
    SORT_SERIAL(keySplitOrder.begin(), keySplitOrder.end());
    std::vector<size_t> fileIdxs(keySplitCount);
    for (size_t i = 0; i < keySplitCount; i++) {
        fileIdxs[keySplitOrder[i].second] = i;
    }

    std::vector<ExchangeSource> repSources;
    if (firstPhase == 1) {
        printPhase(kmerExchange, 2, "pick the representatives of each k-mer");
        readExchangeSources(kmerExchange, writeHashRangeReps(kmerExchange, localTmp, candidateSources, memoryLimit / 16, threads), EXCHANGE_REPS, repSources, localTmp);
        removeExchange(kmerExchange, candidateSources[rank]);
        MMseqsNode::printPhaseTime("picking representatives", timer);
    } else {
        readExchangeSources(kmerExchange, "", EXCHANGE_REPS, repSources, localTmp);
    }

    std::vector<ExchangeSource> partitionSources;
    if (firstPhase <= 3) {
        printPhase(kmerExchange, 3, "write the candidate pairs");
        progress = MMseqsNode::PrintedProgress();
        size_t pairMemorySize = std::max(static_cast<size_t>(1), std::min(maxRecordCount * kmerExchange.maxRepCount, memoryLimit / 4 / sizeof(uint128))) * sizeof(uint128);
        char *pairMemory = new(std::nothrow) char[pairMemorySize];
        Util::checkAllocation(pairMemory, "Can not allocate pairs memory in kmermatcherLinfinity");
        ExchangeRows reps[2];
        std::vector<std::vector<char> > partitionColumns(kmerExchange.hasSizeClasses ? partitionCount : 0);
        std::vector<EntryBatch> batches;
        // the names stay until the files are closed
        PrefFileWriter prefFiles[3];
        ExchangeWriter partitionWriter;
        createExchangeWriter(kmerExchange, partitionWriter, EXCHANGE_PARTITION_COUNTS, partitionColumns.size() + 1, localTmp, 0, 0);
        BatchReader recordReader(threads, localTmp.recordFds[0]);
        BatchReader repReader(threads, fileno(partitionWriter.file));
        // the writer and the seed members take a 16th each
        const size_t usedMemorySize = recordCapacity * sizeof(PackedKmerPosition) + (1 + kmerExchange.hasSeedMembers) * (memoryLimit / 16);
        const size_t freeMemorySize = memoryLimit - std::min(memoryLimit, usedMemorySize);
        for (size_t i = 0; i < keySplits.size(); i++) {
            KeySplit &keySplit = keySplits[i];
            const size_t keySplitIdx = firstKeySplit + i;
            const PackedRecords packedRecords = { (char *) (records + ((keySplit.recordOffset == SIZE_MAX) ? keptEnd : keySplit.recordOffset)), packedRecordSize };
            if (keySplit.recordOffset == SIZE_MAX && keySplit.localFd >= 0) {
                recordReader.readAsync({ { keySplit.localFd, localTmp.recordFileName.c_str(), packedRecords.data, keySplit.localOffset, keySplit.packedSize, keySplit.packedSize } });
            } else if (keySplit.recordOffset == SIZE_MAX) {
                // the reps arrive during the extraction
                startKeySplitRows(kmerExchange, repSources, keySplitIdx, repReader, reps);
                // the read buffers and rows take a part of the pair memory
                const size_t readMemorySize = 2 * readAheadSize + reps[0].capacity + reps[1].capacity;
                const size_t keptPairMemorySize = std::min(pairMemorySize, freeMemorySize - std::min(freeMemorySize, readMemorySize));
                Util::releasePages(pairMemory + keptPairMemorySize, pairMemorySize - keptPairMemorySize);
                extractKeySplit<includeAdjacency>(par, seqDbr, subMat, kmerExchange, keySplit, NULL, sendSplit, records + keptEnd, recordCapacity - keptEnd, readChunkSize, readAheadSize);
                seqDbr.releaseDataPages();
                packRecords(keySplit, records + keptEnd, packedRecordSize);
            }
            const ExchangeRows &keySplitReps = readKeySplitRows(kmerExchange, repSources, keySplitIdx, repReader, reps);
            recordReader.waitForReads();
            // many reps leave less memory for the pairs
            size_t maxPairMemorySize = std::max(memoryLimit / 16, freeMemorySize - std::min(freeMemorySize, keySplitReps.nodeOffsets.back()));
            ExchangeRows &nextReps = reps[(keySplitIdx + 1) % 2];
            // the next reps take about as much memory
            if (i + 1 < keySplits.size() && pairMemorySize + keySplitReps.nodeOffsets.back() <= maxPairMemorySize) {
                startKeySplitRows(kmerExchange, repSources, keySplitIdx + 1, repReader, reps);
                maxPairMemorySize = std::max(memoryLimit / 16, maxPairMemorySize - std::min(maxPairMemorySize, nextReps.nodeOffsets.back()));
            } else {
                freeExchangeRows(nextReps);
            }
            if (pairMemorySize > maxPairMemorySize) {
                Util::releasePages(pairMemory + maxPairMemorySize, pairMemorySize - maxPairMemorySize);
            }
            if (i + 1 < keySplits.size() && keySplits[i + 1].localFd >= 0 && keySplit.packedSize + keySplits[i + 1].packedSize <= (recordCapacity - keptEnd) * sizeof(PackedKmerPosition)) {
                // read the next spilled records during the pair writing
                KeySplit &next = keySplits[i + 1];
                next.recordOffset = (packedRecords.data == (char *) (records + keptEnd)) ? recordCapacity - next.packedSize / sizeof(PackedKmerPosition) : keptEnd;
                recordReader.readAsync({ { next.localFd, localTmp.recordFileName.c_str(), (char *) (records + next.recordOffset), next.localOffset, next.packedSize, next.packedSize } });
            }
            const unsigned int pairBits = MathUtil::getBitWidth(kmerExchange.keySplitRepKeys[2 * keySplitIdx + 1] - kmerExchange.keySplitRepKeys[2 * keySplitIdx] - 1) + getMemberBits(kmerExchange, keySplit);
            if (pairBits <= 64) {
                writeKeySplitPairs<uint64_t>(kmerExchange, seqDbr, keySplit, fileIdxs[keySplitIdx], packedRecords, keySplitReps, pairMemory, pairMemorySize, maxPairMemorySize, partitionColumns, batches, prefFiles[i % 3], prefFiles[(i + 2) % 3]);
            } else if (pairBits <= 80) {
                writeKeySplitPairs<PackedPair>(kmerExchange, seqDbr, keySplit, fileIdxs[keySplitIdx], packedRecords, keySplitReps, pairMemory, pairMemorySize, maxPairMemorySize, partitionColumns, batches, prefFiles[i % 3], prefFiles[(i + 2) % 3]);
            } else {
                writeKeySplitPairs<uint128>(kmerExchange, seqDbr, keySplit, fileIdxs[keySplitIdx], packedRecords, keySplitReps, pairMemory, pairMemorySize, maxPairMemorySize, partitionColumns, batches, prefFiles[i % 3], prefFiles[(i + 2) % 3]);
            }
            if (keySplit.localFd < 0 && keySplit.recordOffset != SIZE_MAX) {
                Util::releasePages(packedRecords.data, keySplit.packedSize);
            }
            writeExchangeLine(kmerExchange, partitionWriter, partitionColumns);
            // the next reps reuse the memory
            if (nextReps.keySplit != keySplitIdx + 1) {
                std::swap(reps[0], reps[1]);
            }
            MMseqsNode::printProgress(progress, i, i + 1, keySplits.size());
        }
        for (size_t i = 0; i < ARRAY_SIZE(prefFiles); i++) {
            closePrefFile(kmerExchange, prefFiles[i]);
        }
        for (size_t i = 0; i < 2; i++) {
            freeExchangeRows(reps[i]);
        }
        Util::releasePages(pairMemory, pairMemorySize);
        delete[] pairMemory;
        Util::releasePages(records, recordCapacity * sizeof(PackedKmerPosition));
        free(records);
        delete[] sendSplit.representativeBits;
        delete[] sendSplit.data;
        seqDbr.releaseDataPages();
        closeExchangeSources(repSources);
        // the last files need the space
        localTmp.sequenceFds.insert(localTmp.sequenceFds.end(), localTmp.recordFds.begin(), localTmp.recordFds.end());
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < localTmp.sequenceFds.size(); i++) {
            if (localTmp.sequenceFds[i] >= 0) {
                close(localTmp.sequenceFds[i]);
            }
        }
        readExchangeSources(kmerExchange, closeExchangeWriter(kmerExchange, partitionWriter), EXCHANGE_PARTITION_COUNTS, partitionSources, localTmp);
        removeExchange(kmerExchange, repSources[rank]);
        MMseqsNode::printPhaseTime("writing candidate pairs", timer);
    } else {
        free(records);
        readExchangeSources(kmerExchange, "", EXCHANGE_PARTITION_COUNTS, partitionSources, localTmp);
    }

    // empty without size classes
    std::vector<size_t> nodePartitionOffsets;
    if (kmerExchange.hasSizeClasses) {
        printPhase(kmerExchange, 4, "sort the representatives by number of candidate pairs");

        // sum partition sizes by rank
        const size_t firstSizePartition = rank * partitionCount / nodeCount;
        const size_t endSizePartition = (rank + 1) * partitionCount / nodeCount;
        std::string sizes;
        {
            std::vector<std::vector<size_t> > offsets;
            readExchangeColumns(partitionSources, partitionCount + 1, firstSizePartition, endSizePartition, offsets, NULL);
            const std::vector<size_t> nodeSizes = getColumnSizes(partitionSources, offsets, endSizePartition - firstSizePartition);
            sizes.assign((const char *) nodeSizes.data(), nodeSizes.size() * sizeof(size_t));
        }
        sizes = MMseqsNode::barrier(kmerExchange.pref + ".partition_sizes", sizes);
        std::vector<size_t> partitionSizes(partitionCount);
        memcpy(partitionSizes.data(), sizes.data(), partitionCount * sizeof(size_t));
        const size_t totalSize = std::accumulate(partitionSizes.begin(), partitionSizes.end(), static_cast<size_t>(0));
        nodePartitionOffsets.assign(nodeCount + 1, partitionCount);
        for (size_t node = 0, partition = 0, sizeBefore = 0; node < nodeCount; node++) {
            while (partition < partitionCount && sizeBefore + partitionSizes[partition] / 2 < node * ((totalSize + nodeCount - 1) / nodeCount)) {
                sizeBefore += partitionSizes[partition];
                partition++;
            }
            nodePartitionOffsets[node] = partition;
        }
        writeSizeClasses(kmerExchange, partitionSources, nodePartitionOffsets[rank], nodePartitionOffsets[rank + 1], memoryLimit / 16, threads);
        MMseqsNode::barrier(kmerExchange.pref + ".size_classes");
    }
    // a restart in this phase reads the objects again
    if (S3Client::isEnabled() == false) {
        removeExchange(kmerExchange, partitionSources[rank]);
    }
    if (kmerExchange.hasSeedMembers) {
        kmerExchange.batchWriter->remove(getSeedMemberName(kmerExchange, rank), std::vector<std::string>());
    }
    // lin8clust removes the remaining S3 objects while align2clust runs
    S3Client::stopRemoving();
    delete kmerExchange.batchWriter;
    MMseqsNode::printPhaseTime(kmerExchange.hasSizeClasses ? "sorting representatives" : "finishing the pair files", timer);

    // every node has read all barriers
    MMseqsNode::printPeakMemory(kmerExchange.pref + ".merged");
    if (MMseqsNode::isMaster()) {
        std::string partitions = "key_splits\t" + SSTR(keySplitCount) + "\n";
        for (size_t split = 0; split <= targetSplitCount; split++) {
            partitions += SSTR(kmerExchange.targetSplitOffsets[split]) + ((split < targetSplitCount) ? "\t" : "\n");
        }
        for (size_t i = 0; i < keySplitCount; i++) {
            partitions += SSTR(keySplitOrder[i].first) + "\t";
        }
        partitions += SSTR(endKey) + "\n";
        for (size_t node = 0; node < nodePartitionOffsets.size(); node++) {
            partitions += SSTR(nodePartitionOffsets[node]) + "\t";
        }
        partitions += "\n";
        for (size_t partition = 0; partition < partitionCount; partition++) {
            partitions += SSTR(kmerExchange.partitionOffsets[partition]) + "\t";
        }
        FileUtil::publishFile(kmerExchange.pref + ".partitions", partitions);
        DBWriter::writeDbtypeFile(kmerExchange.pref.c_str(), DBReader<DBKeyType>::setExtendedDbtype(Parameters::DBTYPE_PREFILTER_RES, Parameters::DBTYPE_EXTENDED_LINFINITY), false);
        // no restart without the reps file
        const char *barriers[] = { ".reps.done", ".memory", ".first_phase", ".seed_members.done", ".candidates.done", ".partition_counts.done", ".partition_sizes", ".size_classes" };
        for (size_t i = 0; i < ARRAY_SIZE(barriers); i++) {
            FileUtil::remove((kmerExchange.pref + barriers[i]).c_str());
        }
    }
}

template void kmermatcherLinfinity<true>(Parameters &, DBReader<DBKeyType> &, BaseMatrix *, size_t, float);
template void kmermatcherLinfinity<false>(Parameters &, DBReader<DBKeyType> &, BaseMatrix *, size_t, float);
