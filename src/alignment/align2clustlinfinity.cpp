#include "align2clust.h"
#include "ByteParser.h"
#include "DBWriter.h"
#include "FastSort.h"
#include "FileUtil.h"
#include "LinfinityUtil.h"
#include "S3Client.h"
#include "Timer.h"
#include "kmermatcher.h"

#include <algorithm>
#include <deque>
#include <numeric>
#include <queue>
#include <unistd.h>

#ifdef OPENMP
#include <omp.h>
#endif

static const size_t PAIR_LINE_WORDS = 7;
static const int THREADS_PER_FETCH = 16;
// the last requests of a read overlap with the next reads
static const size_t SEGMENT_READERS = 4;
// one index sample per 4 KB
static const size_t CLUSTER_SAMPLE_PAIRS = 256;
// about 16 MiB, 37 bytes per member
static const size_t CHECK_SLICE_MEMBERS = 450000;
static const int STEP_FETCH = 1;
static const int STEP_PACK = 2;
static const int STEP_WRITE = 4;
static const int STEP_CLUSTER = 8;
static const int STEP_COPY = 16;
static const int STEP_READ_ASSIGNED = 32;
static const int STEP_RECEIVE = 64;
static const int STEP_COUNT = 7;
static const size_t CHUNK_WORDS = 16384;
static const int CLUSTER_ROUNDS = 16;
static const uint64_t CENTER_BIT = 1ULL << 63;

struct LocalBlock {
    size_t block;
    size_t file;
    size_t offset;
    size_t size;

    bool operator<(size_t otherBlock) const {
        return block < otherBlock;
    }
};

struct AssignedKeys {
    uint64_t *bits;

    bool operator()(DBKeyType key) const {
        return (__atomic_load_n(&bits[key / 64], __ATOMIC_RELAXED) >> (key % 64)) & 1;
    }

    // true if the key was not assigned before
    bool assign(DBKeyType key) {
        return ((__sync_fetch_and_or(&bits[key / 64], 1ULL << (key % 64)) >> (key % 64)) & 1) == 0;
    }
};

struct PairFileReader {
    MMseqsNode::ProgressFile index;
    size_t count = 0;
    uint64_t order = 0;
    bool isLast = false;
    // assigned files that the writer has read, in assigned files the end of a step
    uint64_t readFiles = 0;
};

struct AcceptedLog {
    PairFileReader reader;
    // rep, member count, members
    std::vector<uint64_t> words;
    size_t pos = 0;
};

// whole records, CENTER_BIT marks cluster centers
struct AcceptedChunk {
    uint64_t *words;
    size_t size;
};

struct PrefFile {
    DBReader<DBKeyType> *reader;
    size_t firstPartition;
    size_t partitionEnd;
    DBKeyType firstKey;
    bool isSizeClassFile;
};

// the prefilter files of one batch, the alignment and the rep lists read different batches
struct PrefReader {
    size_t batch = 0;
    std::vector<PrefFile> files;
    std::vector<size_t> partitionSizes;
    // partitions of this batch
    size_t firstPartition = 0;
    size_t partitionEnd = 0;
    size_t nextPartition = 0;
    size_t loadedPartitionEnd = 0;
    size_t bufferSize = 0;
    bool isRepList = false;
};

struct PrefRecord {
    DBKeyType rep;
    unsigned int sizeClass;
    size_t targetOffset;
    size_t targetCount;

    static bool compareByRep(const PrefRecord &first, const PrefRecord &second) {
        return first.rep < second.rep;
    }

    static bool compareByTargetCount(const PrefRecord &first, const PrefRecord &second) {
        return first.targetCount > second.targetCount || (first.targetCount == second.targetCount && first.rep < second.rep);
    }
};

// misses stay valid until the next loadData
struct PinnedEntries {
    std::vector<const char *> data;
    std::vector<size_t> blocks;
    std::vector<size_t> misses;
};

struct Fetch {
    enum State { FREE, BUILT, REQUESTED, READY };
    int state = FREE;
    size_t number = 0;
    uint64_t orderBase = 0;
    // SIZE_MAX if the records are not deferred
    size_t firstDeferredRecord = SIZE_MAX;
    size_t firstDeferredTarget = 0;
    // rep key, target count, targets
    std::vector<uint64_t> records;
    std::vector<size_t> recordOffsets;
    std::vector<DBKeyType> keys;
    // first key index of every 2^keyShift key values
    std::vector<size_t> keyTable;
    size_t keyShift = 0;
    std::vector<size_t> offsets;
    std::vector<char> isAssigned;
    char *data = NULL;
    size_t capacity = 0;
    std::vector<std::vector<size_t> > nodeKeys;
    std::vector<size_t> receivedKeys;
    std::vector<size_t> nextParts;
    size_t request = SIZE_MAX;
    size_t missingNodes = 0;

    size_t find(DBKeyType key) const {
        size_t i = key >> keyShift;
        return std::lower_bound(keys.begin() + keyTable[i], keys.begin() + keyTable[i + 1], key) - keys.begin();
    }
};

// member checks of a fetch in round 2
struct FetchMemberCheck {
    Fetch *fetch = NULL;
    std::vector<ClusterPair> pairs;
    Fetch memberFetches[2];
    bool isDone = false;
};

struct SentRequest {
    std::vector<size_t> offsets;
    bool isReceived;
};

struct ServedPart {
    size_t requestNode;
    size_t request;
    size_t number;
    size_t file;
    size_t fileSize;
    size_t offset;
    size_t size;
    size_t keyCount;
};

struct ServedRequest {
    size_t number;
    size_t size;
    size_t sectionBegin;
    size_t sectionEnd;
    bool isLoaded;
    std::vector<DBKeyType> keys;
    size_t nextKey;
    size_t nextPart;
};

struct NodeRequests {
    MMseqsNode::ProgressFile progress;
    double nextRead = 0;
    size_t nextRequest = 0;
    size_t receivedCount = 0;
    bool isDone = false;
    std::deque<ServedRequest> requests;
    std::vector<ServedPart> parts;
    time_t failedSince = 0;
    unsigned int failedAttempts = 0;
    // sequences that the node serves
    MMseqsNode::ProgressFile servedProgress;
    size_t waitingKeys = 0;
    double nextServedRead = 0;
    time_t servedFailedSince = 0;
    unsigned int servedFailedAttempts = 0;
};

struct ReceivedPart {
    unsigned int node;
    Fetch *fetch;
    std::string file;
    int fd;
    size_t fileOffset;
    size_t size;
    size_t keyCount;
    size_t dataOffset;
};

// reps for one node and batch that a thread packs
struct RepColumn {
    size_t node;
    size_t batch;
    const char *list;
    const char *listEnd;
    DBKeyType listKey;
    char *data;
    size_t size;
    DBKeyType firstKey;
    DBKeyType lastKey;
};

// one file per node, offsets by split and flush
struct ExchangeTableFiles {
    std::vector<std::string> names;
    std::vector<int> fds;
    std::vector<std::vector<size_t> > offsets;
    BatchReader *reader;

    ExchangeTableFiles(const std::string &name, size_t firstNode, size_t nodeCount, size_t splitBegin, size_t splitEnd, int threads)
        : names(nodeCount), fds(nodeCount), offsets(nodeCount) {
#pragma omp taskloop grainsize(1) shared(name)
        for (size_t node = 0; node < nodeCount; node++) {
            names[node] = name + "." + SSTR(firstNode + node);
            fds[node] = MMseqsNode::openExchangeTableFile(names[node], splitBegin, splitEnd, offsets[node]);
        }
        reader = new BatchReader(threads, fds[0]);
    }

    ~ExchangeTableFiles() {
        delete reader;
        for (size_t node = 0; node < fds.size(); node++) {
            FileUtil::closeSharedFd(fds[node], names[node]);
        }
    }
};

// listed reps of one target split
struct RepLists {
    std::vector<char> data;
    // per batch and node
    std::vector<size_t> offsets;
    // first keys of the blocks per part
    std::vector<std::vector<DBKeyType> > partKeys;
};

// packed reps of one node in key order
struct RepSegment {
    size_t batch;
    DBKeyType firstKey;
    DBKeyType lastKey;
    size_t node;
    size_t number;
    size_t size;
    char *data;
    // the current rep
    const char *entry;
    DBKeyType key;

    bool operator<(const RepSegment &other) const {
        return batch < other.batch || (batch == other.batch && firstKey < other.firstKey);
    }
};

// packed reps of some batches, one file per sending node
struct RepGroup {
    size_t firstBatch = 0;
    size_t batchEnd = 0;
    std::string name;
    std::vector<std::string> segmentFiles;
    std::vector<int> segmentFds;
    size_t writtenSegments = 0;
    std::string segmentIndex;
};

// a batch ends where the next one begins
struct BatchBegin {
    size_t record;
    size_t target;
};

struct ServedBuffer {
    char *data = NULL;
    size_t size;
    std::vector<ServedPart> parts;
};

struct Candidate {
    DBKeyType repKey;
    DBKeyType targetKey;
    size_t targetIdx;
    // members in each of the two member fetches
    size_t fetchedBegin[2];
    size_t fetchedEnd[2];
    // mean over the members
    size_t memberCells;
    bool isPassing;
};

struct ClusterIndex {
    DBReader<DBKeyType> *reader = NULL;
    std::vector<uint64_t> sampledKeys;
};

struct RepMapper {
    const Fetch *fetch;

    void operator()(Sequence &rep, BlockAligner &aligner, DBKeyType repKey) const {
        size_t idx = fetch->find(repKey);
        rep.mapSequence(repKey, repKey, fetch->data + fetch->offsets[idx], fetch->offsets[idx + 1] - fetch->offsets[idx] - 2);
        aligner.initQuery(&rep);
    }
};

struct ThreadAligners {
    Aligners aligners;
    UngappedBatch ungappedLanes;
    std::vector<ClusterPair> pairs;
    std::vector<SwipeSeed> swipeSeeds;
    // batches with targets in the SWIPE lanes
    std::vector<size_t> laneBatches;
    std::vector<size_t> repMemberCheckOffsets;
    std::vector<DBKeyType> repKeys;
    std::vector<size_t> checkCandidates;
    // map a rep once per thread and fetch
    DBKeyType mappedRep;
    size_t mappedFetch;
    bool isYielding;

    ThreadAligners(const Parameters &par, AlignmentScoring &scoring, size_t maxSeqLen)
        : aligners(par, scoring, maxSeqLen, NULL),
          ungappedLanes(par, scoring, aligners.blockAligner, aligners.query, maxSeqLen), mappedRep(DB_KEY_INVALID), mappedFetch(0), isYielding(false) {}
};

struct ClusterSet {
    // member count and rep
    uint128 order;
    // rep, member count, members
    uint64_t *words;

    bool operator<(const ClusterSet &other) const {
        return order < other.order;
    }
};

// order is that of the largest set
struct SetBlock {
    uint128 order;
    size_t offset;
    size_t size;

    bool operator<(const SetBlock &other) const {
        return order < other.order;
    }
};

struct SetClass {
    std::vector<AcceptedChunk> chunks;
    size_t wordCount = 0;
    std::priority_queue<SetBlock> blocks;
    int fd = -1;
    size_t fileWordCount = 0;
};

struct NodeState {
    NodeState(Parameters &par, DBReader<DBKeyType> &seqDbr, AlignmentScoring &scoring) : par(par), seqDbr(seqDbr), scoring(scoring) {}
    Parameters &par;
    DBReader<DBKeyType> &seqDbr;
    AlignmentScoring &scoring;
    std::string clu;
    size_t dbSize;
    size_t paddedSize;
    unsigned int classCount;
    uint64_t endOrder;
    unsigned int firstAlignNode;
    unsigned int alignNodes;
    unsigned int targetBits;
    // members and centers
    AssignedKeys assigned;
    // only members, the same bits with one batch
    AssignedKeys covered;
    // target ranges that fit in the block cache
    std::vector<size_t> targetKeyOffsets;
    // bytes on this node in every target range
    std::vector<size_t> memberSizes;
    size_t blockCacheSize = 0;
    // every target range is aligned in two batches, the batches for targets after their reps come first
    size_t batchCount = 1;
    // reps of these batches are sent together
    size_t groupBatches = 1;
    RepGroup group;
    // listed and sent while the batches of group are aligned
    RepGroup nextGroup;
    // other nodes can still read its segments
    RepGroup lastGroup;
    enum GroupState { WAITING, QUEUED, SENDING, SENT };
    int nextGroupState = SENT;
    DBReader<DBKeyType> *sendDbr = NULL;
    size_t exchangeSize = 0;
    size_t segmentSize = 0;
    size_t segmentsPerRead = 0;
    std::vector<BatchReader *> segmentReaders;
    std::vector<size_t> segmentReadEnds;
    size_t nextSegmentReader = 0;
    std::vector<RepSegment> repSegments;
    size_t firstSegment = 0;
    size_t readSegments = 0;
    size_t requestedSegments = 0;
    char *segmentData = NULL;
    std::vector<char *> freeSegments;
    size_t notifyCount = 0;
    enum StepState { STEP_IDLE, STEP_DUE, STEP_RUNNING };
    int stepStates[STEP_COUNT] = {};
    unsigned int stepWaits[STEP_COUNT] = {};
    double stepTimes[STEP_COUNT] = {};
    // the steps of this node
    int steps;
    size_t waitingTasks = 0;
    // fetch and serve tasks not started yet
    size_t waitingFetchTasks = 0;
    size_t waitingSendTasks = 0;

    // target splits
    std::vector<size_t> splitKeyOffsets;
    std::vector<unsigned int> splitNodes;

    // prefilter partitions
    std::vector<size_t> keySplitKeys;
    std::vector<size_t> nodePartitions;
    std::vector<size_t> partitionFirstKeys;
    PrefReader pref;
    // nodes on the device of --local-tmp
    size_t localNodeCount;
    std::vector<int> classFds;
    std::vector<std::string> classFileNames;
    std::vector<size_t> classSizes;
    BatchReader *classReader = NULL;
    // read ahead words of class nextClass - 1
    std::vector<uint64_t> classWords;
    size_t classOffset;
    unsigned int nextClass = 0;
    std::vector<PrefRecord> prefRecords;
    std::vector<uint64_t> prefTargets;
    uint64_t prefOrderBase = 0;
    size_t nextPrefRecord = 0;
    bool isPrefRead = false;
    // pref records with only the unassigned targets, for buildFetch
    std::vector<PrefRecord> filteredRecords;
    std::vector<uint64_t> filteredTargets;
    std::vector<unsigned int> filteredSizes;
    size_t nextFilteredRecord = 0;
    size_t nextFilteredTarget = 0;
    size_t filterRecordCount;
    // 2 with a second SWIPE pass per class
    size_t swipePassCount = 1;
    bool isRecordDeferred = false;
    // the clustering still reads the records before deferredBegin
    PrefRecord *deferredRecords = NULL;
    size_t maxDeferredRecords = 0;
    size_t deferredBegin = 0;
    size_t deferredCount = 0;
    // UINT64_MAX for a rejected target
    uint64_t *deferredTargets = NULL;
    size_t maxDeferredTargets = 0;
    size_t deferredTargetCount = 0;
    std::vector<std::pair<DBKeyType, DBKeyType> > repToRecord;

    std::vector<Fetch> fetches;
    std::vector<FetchMemberCheck> fetchMemberChecks;
    size_t startedMemberChecks = 0;
    size_t loggedMemberChecks = 0;
    size_t fetchSize;
    size_t maxFetchSize;
    size_t minFetchTargets;
    size_t builtFetches = 0;
    bool isAligningDone = false;
    // --local-tmp copy
    std::string localDir;
    std::vector<std::string> localCopies;
    std::vector<std::string> dataFiles;
    std::vector<LocalBlock> localBlocks;
    size_t copiedBlocks = 0;
    std::vector<int> sourceFds;
    std::vector<int> copyFds;
    std::vector<int> directCopyFds;
    std::vector<char> copyBuffer;
    // S3 blocks in the copy
    size_t copyLimit = 0;
    size_t copySize = 0;
    bool isCopyPartial = false;
    size_t maxBlockSize = 0;
    // later fetches need no lower own keys
    size_t firstFetchKey = 0;
    // lowest block that can be freed
    size_t firstCopiedBlock = 0;

    // requests of this node
    size_t requestCount = 0;
    // requests before this one are received
    size_t receivedCount = 0;
    std::deque<SentRequest> sentRequests;
    std::vector<char> partData;

    // served sequences
    NodeRequests *nodeRequests;
    ServedBuffer servedBuffers[2];
    std::vector<char> servedStaged;
    std::vector<size_t> servedLengths;
    size_t servedFileSize;
    size_t packedFiles = 0;
    std::vector<size_t> filePartCounts;
    // of received files, scheduleSteps deletes them
    std::vector<std::string> finishedObjectKeys;
    size_t removingTasks = 0;
    bool isServedProgressChanged = false;
    size_t nextRequestNode = 0;
    bool isServingDone = false;

    // accepted pairs of this node
    std::string acceptedName;
    std::vector<uint64_t> queuedWords;
    uint64_t queuedOrder = 0;
    bool isQueuedLast = false;
    size_t acceptedFiles = 0;
    std::vector<uint64_t> acceptedWords;
    std::vector<uint64_t> writingWords;
    size_t acceptedCountPos;
    uint64_t alignedOrder = 0;
    Timer acceptedTimer;
    std::vector<ClusterPair> donePairs;
    std::vector<char> isBatchDone;
    size_t loggedBatches;
    bool isWritingAccepted = false;

    // clustering
    AcceptedLog *logs;
    std::string assignedName;
    size_t assignedFiles = 0;
    size_t removedAssignedFiles = 0;
    // the assigned files stay until the end
    bool isRestartable = false;
    PairFileReader assignedReader;
    std::vector<uint64_t> assignedWords;
    bool isAssignedRead = false;
    uint64_t clusteredOrder = 0;
    bool isClusteringDone = false;
    size_t maxFilePairs;
    // clustering of at most stepCapacity accepted words
    size_t stepCapacity = 0;
    ClusterPair *stepPairs = NULL;
    size_t stepPairCount = 0;
    // lowest rep or set order per key hash
    uint64_t *firstReps = NULL;
    unsigned int slotBits;
    size_t clusteredMembers = 0;
    std::vector<SetClass> setClasses;
    unsigned int setClassIdx;
    size_t setsMemory = 0;
    size_t setsMemoryLimit;
    size_t maxSetSize = SIZE_MAX;
    std::string setsName;
    MMseqsNode::ClusterPairWriter *pairWriter;
    MMseqsNode::PrintedProgress progress;

    // round 2
    std::vector<size_t> cluKeyOffsets;
    std::vector<ClusterIndex> cluIndexes;
    // written by createseqfiledb
    bool hasMemberFiles = false;
    ClusterMember *loadedMembers = NULL;
    size_t loadedMemberCount = 0;
    char *loadedMemberData = NULL;
    size_t loadedMemberDataSize = 0;
    size_t loadedRange = 0;
    Timer progressTimer;
    double progressSeconds;

    bool isProgressDue(double &nextRead) {
        double now = progressTimer.getTimediff();
        if (now < nextRead) {
            return false;
        }
        nextRead = now + progressSeconds;
        return true;
    }

    std::vector<ThreadAligners *> threadAligners;

    size_t servedBufferSize() const {
        return 2 * servedFileSize + 2 * seqDbr.getMaxSeqLen() + 4096;
    }

    unsigned int getSplitNode(DBKeyType key) const {
        return splitNodes[std::upper_bound(splitKeyOffsets.begin(), splitKeyOffsets.end(), static_cast<size_t>(key)) - splitKeyOffsets.begin() - 1];
    }

    size_t getTargetRange(size_t batch) const {
        return batch % (targetKeyOffsets.size() - 1);
    }

    bool isBatchTarget(DBKeyType key, size_t batch) const {
        const size_t targetRange = getTargetRange(batch);
        return key >= targetKeyOffsets[targetRange] && key < targetKeyOffsets[targetRange + 1];
    }
};

static const char PACK_ALPHABET[] = "\0\nABCDEFGHIJKLMNOPQRSTUVWXYZ*-";
static const unsigned char RAW_ENTRY = 31;
static unsigned char packCodes[256];

static size_t getPackedSize(size_t len) {
    return (5 * len + 7) / 8;
}

static bool packEntry(const char *entry, size_t len, char *packed) {
    for (size_t i = 0; i < len; i += 8) {
        size_t group = std::min(static_cast<size_t>(8), len - i);
        uint64_t word = 0;
        for (size_t j = 0; j < group; j++) {
            unsigned char code = packCodes[static_cast<unsigned char>(entry[i + j])];
            if (code == RAW_ENTRY) {
                return false;
            }
            word |= static_cast<uint64_t>(code) << (5 * j);
        }
        if (group == 8) {
            memcpy(packed, &word, 5);
        } else {
            memcpy(packed, &word, getPackedSize(group));
        }
        packed += getPackedSize(group);
    }
    return true;
}

static void unpackEntry(const char *packed, size_t len, char *entry) {
    for (size_t i = 0; i < len; i += 8) {
        size_t group = std::min(static_cast<size_t>(8), len - i);
        uint64_t word = 0;
        if (group == 8) {
            memcpy(&word, packed, 5);
        } else {
            memcpy(&word, packed, getPackedSize(group));
        }
        packed += getPackedSize(group);
        for (size_t j = 0; j < group; j++) {
            entry[i + j] = PACK_ALPHABET[(word >> (5 * j)) & 31];
        }
    }
}

// under the reader lock, for sorted keys
static void pinEntries(NodeState &s, const std::vector<DBKeyType> &keys, PinnedEntries &entries) {
    DBReader<DBKeyType>::LoadedBufferCursor cursor;
    entries.data.resize(keys.size());
    entries.blocks.clear();
    entries.misses.clear();
    for (size_t i = 0; i < keys.size(); i++) {
        entries.data[i] = s.seqDbr.getDataFromLoadedBuffer(keys[i], cursor);
        if (cursor.cachedBlock == NULL) {
            entries.misses.push_back(i);
        } else if (entries.blocks.empty() || entries.blocks.back() != cursor.block) {
            s.seqDbr.pinBlock(cursor.block);
            entries.blocks.push_back(cursor.block);
        }
    }
}

static void unpinEntries(NodeState &s, const PinnedEntries &entries) {
    for (size_t i = 0; i < entries.blocks.size(); i++) {
        s.seqDbr.unpinBlock(entries.blocks[i]);
    }
}

// a full copy frees its lowest blocks
static void copyObjectBlocks(NodeState &s, DBReader<DBKeyType> &dbr, size_t batch, const std::vector<size_t> &objectBlocks) {
    if (objectBlocks.empty() || s.copyLimit == 0) {
        return;
    }
    // the last batches need the higher blocks
    const bool freesBlocks = s.batchCount == 1 || batch >= s.batchCount / 2;
    std::vector<size_t> newBlocks;
    for (size_t i = 0; i < objectBlocks.size(); i++) {
        if (s.getSplitNode(s.seqDbr.getBlockIdOffsets()[objectBlocks[i]]) != MMseqsNode::rank || s.seqDbr.isLocalBlock(objectBlocks[i])) {
            continue;
        }
        // a partial copy leaves out the blocks in memory
        if (s.isCopyPartial && s.seqDbr.isCachedBlock(objectBlocks[i])) {
            continue;
        }
        size_t pos = std::lower_bound(s.localBlocks.begin(), s.localBlocks.end(), objectBlocks[i]) - s.localBlocks.begin();
        size_t size = s.localBlocks[pos].size;
        const size_t freeEnd = (s.batchCount == 1) ? s.localBlocks.size() : pos;
        for (; freesBlocks && s.firstCopiedBlock < freeEnd && s.copySize + size > s.copyLimit; s.firstCopiedBlock++) {
            const LocalBlock &lowest = s.localBlocks[s.firstCopiedBlock];
            if (s.seqDbr.isLocalBlock(lowest.block)) {
                s.seqDbr.setLocalBlock(lowest.block, false);
                FileUtil::punchHole(s.copyFds[lowest.file], lowest.offset, lowest.size);
                s.copySize -= lowest.size;
            }
        }
        if (s.copySize + size > s.copyLimit) {
            continue;
        }
        s.copySize += size;
        newBlocks.push_back(pos);
    }
    std::vector<int> writeErrors(newBlocks.size(), 0);
    size_t pageSize = Util::getPageSize();
    __sync_fetch_and_add(&s.waitingFetchTasks, newBlocks.size());
    // no other queued task runs under the lock
#pragma omp task if (0) shared(s, dbr, newBlocks, writeErrors)
#pragma omp taskloop grainsize(1) shared(s, dbr, newBlocks, writeErrors)
    for (size_t i = 0; i < newBlocks.size(); i++) {
        __sync_fetch_and_sub(&s.waitingFetchTasks, 1);
        const LocalBlock &localBlock = s.localBlocks[newBlocks[i]];
        DBReader<DBKeyType>::LoadedBufferCursor cursor;
        const char *data = dbr.getDataFromLoadedBuffer(dbr.getBlockIdOffsets()[localBlock.block], cursor);
        // buffered writes to one file wait for each other
        size_t end = localBlock.offset + localBlock.size;
        size_t pageBegin = std::min(MathUtil::roundUp(localBlock.offset, pageSize), end);
        size_t pageEnd = std::max(end / pageSize * pageSize, pageBegin);
        const size_t offsets[] = { localBlock.offset, pageBegin, pageEnd, end };
        for (size_t part = 0; part < 3 && writeErrors[i] == 0; part++) {
            int fd = (part == 1) ? s.directCopyFds[localBlock.file] : s.copyFds[localBlock.file];
            FileUtil::tryPwriteAll(fd, data + (offsets[part] - localBlock.offset), offsets[part + 1] - offsets[part], offsets[part], writeErrors[i]);
        }
    }
    for (size_t i = 0; i < newBlocks.size(); i++) {
        const LocalBlock &localBlock = s.localBlocks[newBlocks[i]];
        if (writeErrors[i] == 0) {
            s.seqDbr.setLocalBlock(localBlock.block, true);
            s.firstCopiedBlock = std::min(s.firstCopiedBlock, newBlocks[i]);
            continue;
        }
        s.copySize -= localBlock.size;
        // blocks beyond the file size limit stay in S3
        if (writeErrors[i] != EFBIG && s.copyLimit > 0) {
            Debug(Debug::WARNING) << "Cannot write to " << s.localDir << ": " << strerror(writeErrors[i]) << ", the copy ends there\n";
            s.copyLimit = 0;
        }
    }
}

// later keys wait for the next loadData
static void limitObjectBlocks(NodeState &s, std::vector<DBKeyType> &keys, std::vector<size_t> &objectBlocks) {
    size_t loadSize = s.fetchSize;
    if (s.batchCount > 1) {
        // one block per thread if the cache has room
        const size_t neededSize = s.par.threads * s.maxBlockSize;
        loadSize = std::max(loadSize, std::min(neededSize, s.seqDbr.freeBlockCache(s.firstFetchKey, neededSize)));
    }
    objectBlocks.clear();
    size_t blockIdEnd = 0;
    for (size_t i = 0; s.maxBlockSize > 0 && i < keys.size(); i++) {
        if (keys[i] < blockIdEnd) {
            continue;
        }
        size_t block = s.seqDbr.getIdBlock(keys[i]);
        blockIdEnd = s.seqDbr.getBlockIdOffsets()[block + 1];
        // with several batches the cache also keeps the local blocks
        if ((s.batchCount == 1 && s.seqDbr.isLocalBlock(block)) || s.seqDbr.isCachedBlock(block)) {
            continue;
        }
        if (objectBlocks.empty() == false && (objectBlocks.size() + 1) * s.maxBlockSize > loadSize) {
            keys.resize(i);
            break;
        }
        objectBlocks.push_back(block);
    }
}

// the next load overwrites the entries without a cached block
static void copyMisses(NodeState &s, const std::vector<DBKeyType> &keys, const std::vector<char *> &copies, PinnedEntries &entries) {
    size_t count = entries.misses.size();
    size_t batches = std::min(static_cast<size_t>(s.par.threads), count / 1024 + 1);
    __sync_fetch_and_add(&s.waitingFetchTasks, batches);
#pragma omp task if (0) shared(s, keys, copies, entries)
#pragma omp taskloop grainsize(1) shared(s, keys, copies, entries)
    for (size_t batch = 0; batch < batches; batch++) {
        __sync_fetch_and_sub(&s.waitingFetchTasks, 1);
        size_t range = SIZE_MAX;
        for (size_t i = count * batch / batches; i < count * (batch + 1) / batches; i++) {
            size_t miss = entries.misses[i];
            memcpy(copies[i], entries.data[miss], s.seqDbr.getSeqLenFromRange(range, keys[miss]) + 2);
            entries.data[miss] = copies[i];
        }
    }
}

static void writePairFile(const std::string &name, size_t &count, const char *data, size_t size, uint64_t order, bool isLast, uint64_t readFiles) {
    std::vector<uint64_t> line = { count, size, order, isLast, readFiles, 0, 0 };
    MMseqsNode::writeExchangeFile(name + "." + SSTR(count), count, data, size, name, line);
    count++;
}

static bool readPairFile(PairFileReader &reader, std::vector<uint64_t> &words, bool removeFile) {
    std::vector<uint64_t> line(PAIR_LINE_WORDS);
    if (reader.isLast || MMseqsNode::readExchangeIndexLines(reader.index, reader.count, PAIR_LINE_WORDS, line) == 0) {
        return false;
    }
    std::string file = reader.index.file + "." + SSTR(reader.count);
    int fd = MMseqsNode::waitForExchangeFile(file, MMseqsNode::EXCHANGE_FILE_HEADER_SIZE + line[1], reader.count, line[5]);
    size_t begin = words.size();
    words.resize(begin + line[1] / sizeof(uint64_t));
    char *data = reinterpret_cast<char *>(words.data() + begin);
    const size_t partSize = 1024 * 1024;
    // a restart reads all files of the earlier run
#pragma omp taskloop grainsize(1) shared(line, file)
    for (size_t pos = 0; pos < line[1]; pos += partSize) {
        FileUtil::preadAll(fd, file.c_str(), data + pos, std::min(partSize, line[1] - pos), MMseqsNode::EXCHANGE_FILE_HEADER_SIZE + pos);
    }
    close(fd);
    if (removeFile) {
        FileUtil::remove(file.c_str());
    }
    reader.order = line[2];
    reader.isLast = line[3];
    reader.readFiles = line[4];
    __atomic_store_n(&reader.count, reader.count + 1, __ATOMIC_RELAXED);
    return true;
}

static const char *parseNumbers(const char *line, std::vector<size_t> &numbers) {
    numbers.clear();
    while (*line != '\n' && *line != '\0') {
        numbers.push_back(Util::fast_atoi<size_t>(line));
        line += Util::skipNoneWhitespace(line);
        line += Util::skipWhitespace(line);
    }
    return (*line == '\n') ? line + 1 : line;
}

static void openPrefPartitions(NodeState &s) {
    std::string partitions = FileUtil::readFile(s.par.db2 + ".partitions");
    const char *line = Util::skipLine(const_cast<char *>(partitions.c_str()));
    line = parseNumbers(line, s.splitKeyOffsets);
    line = parseNumbers(line, s.keySplitKeys);
    line = parseNumbers(line, s.nodePartitions);
    if (s.classCount > 1 && s.nodePartitions.empty()) {
        Debug(Debug::ERROR) << "Cannot run set cover on " << s.par.db2 << ". Rerun kmermatcher with --cluster-mode " << Parameters::SET_COVER << "\n";
        EXIT(EXIT_FAILURE);
    }
    parseNumbers(line, s.partitionFirstKeys);

    // every round starts one node later
    for (size_t split = 0; split + 1 < s.splitKeyOffsets.size(); split++) {
        s.splitNodes.push_back(s.firstAlignNode + (split + split / s.alignNodes) % s.alignNodes);
    }
}

// files of the target splits of this batch
static void openPrefFiles(const NodeState &s, PrefReader &pref) {
    const Parameters &par = s.par;
    const size_t targetRange = s.getTargetRange(pref.batch);
    const bool isTargetBeforeRep = pref.batch >= s.targetKeyOffsets.size() - 1;
    pref.firstPartition = isTargetBeforeRep ? std::upper_bound(s.partitionFirstKeys.begin(), s.partitionFirstKeys.end(), s.targetKeyOffsets[targetRange]) - s.partitionFirstKeys.begin() - 1 : 0;
    pref.partitionEnd = isTargetBeforeRep ? s.partitionFirstKeys.size() : std::lower_bound(s.partitionFirstKeys.begin(), s.partitionFirstKeys.end(), s.targetKeyOffsets[targetRange + 1]) - s.partitionFirstKeys.begin();
    pref.nextPartition = pref.firstPartition;
    pref.loadedPartitionEnd = pref.firstPartition;

    unsigned int flags = DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_LINFINITY
                         | (S3Client::isEnabled() ? DBReader<DBKeyType>::USE_S3 : 0);
    size_t splitCount = s.splitNodes.size();
    size_t keySplitCount = s.keySplitKeys.size() - 1;
    for (size_t node = 0; s.classCount > 1 && node + 1 < s.nodePartitions.size(); node++) {
        for (size_t split = 0; split < splitCount; split++) {
            if (s.splitNodes[split] == MMseqsNode::rank && s.isBatchTarget(s.splitKeyOffsets[split], pref.batch)
                && std::max(s.nodePartitions[node], pref.firstPartition) < std::min(s.nodePartitions[node + 1], pref.partitionEnd)) {
                PrefFile file = { NULL, s.nodePartitions[node], s.nodePartitions[node + 1], static_cast<DBKeyType>(s.splitKeyOffsets[split]), true };
                size_t number = keySplitCount + node * splitCount + split;
                file.reader = new DBReader<DBKeyType>((par.db2 + "." + SSTR(number)).c_str(), (par.db2 + ".index." + SSTR(number)).c_str(), par.threads, flags);
                pref.files.push_back(file);
            }
        }
    }
    for (size_t keySplit = 0; keySplit < keySplitCount; keySplit++) {
        if (s.getSplitNode(s.keySplitKeys[keySplit]) == MMseqsNode::rank && s.isBatchTarget(s.keySplitKeys[keySplit], pref.batch)) {
            PrefFile file = { NULL, 0, s.partitionFirstKeys.size(), static_cast<DBKeyType>(s.keySplitKeys[keySplit]), false };
            file.reader = new DBReader<DBKeyType>((par.db2 + "." + SSTR(keySplit)).c_str(), (par.db2 + ".index." + SSTR(keySplit)).c_str(), par.threads, flags);
            pref.files.push_back(file);
        }
    }
    // only pairs of targets of this node
    pref.partitionSizes.assign(s.partitionFirstKeys.size(), 0);
    std::vector<uint64_t> indexPairs;
    for (size_t i = 0; i < pref.files.size(); i++) {
        const PrefFile &file = pref.files[i];
        file.reader->open(DBReader<DBKeyType>::NOSORT);
        size_t count = file.partitionEnd - file.firstPartition;
        indexPairs.resize(2 * (count + 1));
        file.reader->readIndexPairs(0, count + 1, indexPairs.data());
        for (size_t j = 0; j < count; j++) {
            pref.partitionSizes[file.firstPartition + j] += indexPairs[2 * j + 3] - indexPairs[2 * j + 1];
        }
    }
}

static void closePrefFiles(PrefReader &pref) {
    for (size_t i = 0; i < pref.files.size(); i++) {
        pref.files[i].reader->close();
        delete pref.files[i].reader;
    }
    pref.files.clear();
}

static void readPrefPartition(const NodeState &s, const PrefReader &pref, size_t partition, std::vector<PrefRecord> &records, std::vector<uint64_t> &targets) {
    std::vector<PrefRecord> partitionRecords;
    std::vector<uint64_t> partitionTargets;
    const bool isTargetBeforeRep = pref.batch >= s.targetKeyOffsets.size() - 1;
    for (size_t i = 0; i < pref.files.size(); i++) {
        const PrefFile &file = pref.files[i];
        if (partition < file.firstPartition || partition >= file.partitionEnd) {
            continue;
        }
        size_t id = partition - file.firstPartition;
        const char *data = file.reader->getData(id, 0);
        const char *dataEnd = data + file.reader->getEntryLen(id) - 1;
        DBKeyType rep = s.partitionFirstKeys[partition];
        while (data < dataEnd) {
            rep += Util::getVarint(data);
            PrefRecord record = { rep, 0, partitionTargets.size(), 0 };
            // own reps of this target range are in memory
            const bool isLeftOut = s.covered(rep) || (pref.isRepList && s.isBatchTarget(rep, pref.batch) && s.getSplitNode(rep) == MMseqsNode::rank);
            if (file.isSizeClassFile) {
                record.sizeClass = static_cast<unsigned int>(Util::getVarint(data));
            } else {
                uint64_t previous = static_cast<uint64_t>(file.firstKey) - 1;
                data += isLeftOut ? strlen(data) : 0;
                // leave out assigned keys before the sort
                while (*data != '\0') {
                    uint64_t target = (previous << s.targetBits) + Util::getVarint(data);
                    previous = target >> s.targetBits;
                    if (s.assigned(previous) == false && (s.batchCount == 1 || (previous < rep) == isTargetBeforeRep)) {
                        partitionTargets.push_back(target);
                        // a list needs one target per rep
                        data += pref.isRepList ? strlen(data) : 0;
                    }
                }
                data++;
            }
            record.targetCount = partitionTargets.size() - record.targetOffset;
            // the size class counts without targets too
            if (isLeftOut == false && (s.classCount > 1 || record.targetCount > 0)) {
                partitionRecords.push_back(record);
            }
        }
    }
    std::stable_sort(partitionRecords.begin(), partitionRecords.end(), PrefRecord::compareByRep);
    for (size_t i = 0; i < partitionRecords.size(); i++) {
        if (i == 0 || partitionRecords[i].rep != partitionRecords[i - 1].rep) {
            records.push_back({ partitionRecords[i].rep, 0, targets.size(), 0 });
        }
        PrefRecord &record = records.back();
        record.sizeClass = std::max(record.sizeClass, partitionRecords[i].sizeClass);
        record.targetCount += partitionRecords[i].targetCount;
        targets.insert(targets.end(), partitionTargets.begin() + partitionRecords[i].targetOffset, partitionTargets.begin() + partitionRecords[i].targetOffset + partitionRecords[i].targetCount);
    }
}

static void appendPrefRecords(std::vector<PrefRecord> &records, std::vector<uint64_t> &targets, std::vector<PrefRecord> &partRecords, const std::vector<uint64_t> &partTargets) {
    for (size_t i = 0; i < partRecords.size(); i++) {
        partRecords[i].targetOffset += targets.size();
    }
    records.insert(records.end(), partRecords.begin(), partRecords.end());
    targets.insert(targets.end(), partTargets.begin(), partTargets.end());
}

static size_t getPrefReadEnd(const PrefReader &pref, size_t begin, size_t maxSize) {
    size_t end = begin;
    for (size_t size = 0; end < pref.partitionEnd && (end == begin || size + pref.partitionSizes[end] <= maxSize); end++) {
        size += pref.partitionSizes[end];
    }
    return end;
}

static void loadPrefFiles(const PrefReader &pref, size_t begin, size_t end, bool isPrefetch) {
    for (size_t i = 0; i < pref.files.size(); i++) {
        const PrefFile &file = pref.files[i];
        size_t first = std::max(begin, file.firstPartition);
        size_t last = std::min(end, file.partitionEnd);
        if (first < last && isPrefetch) {
            file.reader->prefetchData(first - file.firstPartition, last - file.firstPartition);
        } else if (first < last) {
            file.reader->loadData(first - file.firstPartition, last - file.firstPartition);
        }
    }
}

// returns false after the last partition of the batch
static bool readPrefPartitions(NodeState &s, PrefReader &pref, std::vector<std::vector<PrefRecord> > &records, std::vector<std::vector<uint64_t> > &targets) {
    if (pref.nextPartition == pref.partitionEnd) {
        return false;
    }
    size_t begin = pref.nextPartition;
    if (begin == pref.loadedPartitionEnd) {
        const size_t readSize = pref.bufferSize / 2;
        pref.loadedPartitionEnd = getPrefReadEnd(pref, begin, readSize);
        // read the next partitions while these are aligned
        if (begin == pref.firstPartition) {
            loadPrefFiles(pref, begin, pref.loadedPartitionEnd, true);
        }
        loadPrefFiles(pref, begin, pref.loadedPartitionEnd, false);
        if (pref.loadedPartitionEnd < pref.partitionEnd) {
            loadPrefFiles(pref, pref.loadedPartitionEnd, getPrefReadEnd(pref, pref.loadedPartitionEnd, readSize), true);
        }
    }
    // a byte can need two words
    size_t end = std::min(pref.loadedPartitionEnd, getPrefReadEnd(pref, begin, pref.bufferSize / 2 / sizeof(uint64_t)));

    records.assign(end - begin, std::vector<PrefRecord>());
    targets.assign(end - begin, std::vector<uint64_t>());
    size_t nextPartition = begin;
    size_t tasks = std::min(static_cast<size_t>(s.par.threads), end - begin);
    size_t &waitingTasks = pref.isRepList ? s.waitingSendTasks : s.waitingFetchTasks;
    __sync_fetch_and_add(&waitingTasks, tasks);
#pragma omp taskgroup
    for (size_t task = 0; task < tasks; task++) {
#pragma omp task shared(s, pref, records, targets, nextPartition, waitingTasks)
        {
            __sync_fetch_and_sub(&waitingTasks, 1);
            for (size_t partition = __sync_fetch_and_add(&nextPartition, 1); partition < end; partition = __sync_fetch_and_add(&nextPartition, 1)) {
                readPrefPartition(s, pref, partition, records[partition - begin], targets[partition - begin]);
            }
        }
    }
    pref.nextPartition = end;
    return true;
}

static void prefetchClassWords(NodeState &s) {
    while (s.nextClass > 0 && s.classOffset == s.classSizes[s.nextClass - 1]) {
        s.nextClass--;
        s.classOffset = 0;
    }
    if (s.nextClass == 0) {
        return;
    }
    unsigned int sizeClass = s.nextClass - 1;
    size_t size = std::min(s.pref.bufferSize / sizeof(uint64_t), (s.classSizes[sizeClass] - s.classOffset) / sizeof(uint64_t));
    s.classWords.resize(std::max(size, static_cast<size_t>(2)));
    BatchReader::ReadRequest request = { s.classFds[sizeClass], s.classFileNames[sizeClass].c_str(), reinterpret_cast<char *>(s.classWords.data()), s.classOffset,
                                         s.classWords.size() * sizeof(uint64_t), s.classWords.size() * sizeof(uint64_t) };
    s.classReader->readAsync(std::vector<BatchReader::ReadRequest>(1, request));
}

static void splitPrefBySizeClass(NodeState &s) {
    s.classFds.resize(s.classCount);
    s.classFileNames.resize(s.classCount);
    s.classSizes.assign(s.classCount, 0);
    size_t prefSize = 0;
    for (size_t i = 0; i < s.pref.files.size(); i++) {
        prefSize += s.pref.files[i].reader->getDataSize();
    }
    std::string name = s.clu + "_size_classes_" + SSTR(MMseqsNode::rank);
    // a prefilter byte becomes at most one word
    if (s.localNodeCount == 1 && prefSize * sizeof(uint64_t) <= FileUtil::getAvailableSpace(s.par.localTmp.c_str())) {
        name = s.par.localTmp + "/" + FileUtil::baseName(name);
    }
    for (unsigned int sizeClass = 0; sizeClass < s.classCount; sizeClass++) {
        s.classFileNames[sizeClass] = name + "." + SSTR(sizeClass);
        s.classFds[sizeClass] = FileUtil::createTmpFd(s.classFileNames[sizeClass]);
    }
    // write one part while the next one is decoded
    BatchWriter writer(s.pref.bufferSize, s.par.threads, s.classFds[0]);
    std::vector<std::vector<PrefRecord> > records;
    std::vector<std::vector<uint64_t> > targets;
    while (readPrefPartitions(s, s.pref, records, targets)) {
        const size_t partitionCount = records.size();
        std::vector<std::vector<uint64_t> > words(s.classCount * partitionCount);
#pragma omp taskloop num_tasks(8 * s.par.threads) shared(s, records, targets, words)
        for (size_t partition = 0; partition < partitionCount; partition++) {
            for (size_t i = 0; i < records[partition].size(); i++) {
                const PrefRecord &record = records[partition][i];
                std::vector<uint64_t> &classWords = words[std::min(record.sizeClass, s.classCount - 1) * partitionCount + partition];
                const uint64_t *recordTargets = targets[partition].data() + record.targetOffset;
                classWords.push_back(record.rep);
                classWords.push_back(record.targetCount);
                classWords.insert(classWords.end(), recordTargets, recordTargets + record.targetCount);
            }
        }
        std::vector<size_t> offsets;
        for (size_t i = 0; i < words.size(); i++) {
            offsets.push_back(s.classSizes[i / partitionCount]);
            s.classSizes[i / partitionCount] += words[i].size() * sizeof(uint64_t);
        }
#pragma omp taskloop num_tasks(8 * s.par.threads) shared(s, writer, words, offsets)
        for (size_t i = 0; i < words.size(); i++) {
            size_t sizeClass = i / partitionCount;
            writer.write(s.classFds[sizeClass], s.classFileNames[sizeClass].c_str(), reinterpret_cast<const char *>(words[i].data()), words[i].size() * sizeof(uint64_t), offsets[i]);
        }
    }
    writer.waitForWrites();
    // the size class files replace the prefilter files
    closePrefFiles(s.pref);
    s.nextClass = s.classCount;
    s.classOffset = 0;
    s.classReader = new BatchReader(s.par.threads, s.classFds[0]);
    prefetchClassWords(s);
}

static bool isRepExchangeNext(const NodeState &s) {
    return s.batchCount > 1 && s.pref.batch + 1 < s.batchCount && (s.segmentReaders.empty() || s.getTargetRange(s.pref.batch + 1) % s.groupBatches == 0)
           && s.pref.nextPartition == s.pref.partitionEnd && s.nextPrefRecord == s.prefRecords.size();
}

// delta coded rep keys, by batch and split
static void writeRepLists(NodeState &s, const std::string &name) {
    const size_t splitCount = s.splitNodes.size();
    PrefReader pref;
    pref.isRepList = true;
    // the memory for the packed reps is not in use yet
    pref.bufferSize = s.exchangeSize / 4;
    FILE *file = S3Client::createFile(name);
    BatchWriter writer(pref.bufferSize, s.par.threads, fileno(file));
    std::vector<std::vector<PrefRecord> > records;
    std::vector<std::vector<uint64_t> > targets;
    std::vector<size_t> splitOffsets;
    size_t listSize = 0;
    for (pref.batch = s.nextGroup.firstBatch; pref.batch < s.nextGroup.batchEnd; pref.batch++) {
        openPrefFiles(s, pref);
        const size_t firstOffset = splitOffsets.size();
        splitOffsets.resize(firstOffset + splitCount + 1, 0);
        DBKeyType lastRep = 0;
        while (readPrefPartitions(s, pref, records, targets)) {
            const size_t partitionCount = records.size();
            std::vector<DBKeyType> previousReps;
            for (size_t partition = 0; partition < partitionCount; partition++) {
                previousReps.push_back(lastRep);
                lastRep = records[partition].empty() ? lastRep : records[partition].back().rep;
            }
            // one list per task, a partition has few reps
            const size_t tasks = std::min(static_cast<size_t>(s.par.threads), partitionCount);
            std::vector<std::vector<char> > lists(tasks);
#pragma omp taskloop grainsize(1) shared(s, records, previousReps, lists, splitOffsets)
            for (size_t task = 0; task < tasks; task++) {
                std::vector<char> list;
                for (size_t partition = task * partitionCount / tasks; partition < (task + 1) * partitionCount / tasks; partition++) {
                    size_t previous = previousReps[partition];
                    for (size_t i = 0; i < records[partition].size();) {
                        // every split starts at its first key
                        const size_t split = std::upper_bound(s.splitKeyOffsets.begin(), s.splitKeyOffsets.end(), static_cast<size_t>(records[partition][i].rep)) - s.splitKeyOffsets.begin() - 1;
                        const size_t size = list.size();
                        previous = std::max(previous, s.splitKeyOffsets[split]);
                        for (; i < records[partition].size() && records[partition][i].rep < s.splitKeyOffsets[split + 1]; i++) {
                            Util::putVarint(list, records[partition][i].rep - previous);
                            previous = records[partition][i].rep;
                        }
                        __sync_fetch_and_add(&splitOffsets[firstOffset + split + 1], list.size() - size);
                    }
                }
                lists[task].swap(list);
            }
            std::vector<size_t> offsets;
            for (size_t task = 0; task < tasks; task++) {
                offsets.push_back(listSize);
                listSize += lists[task].size();
            }
#pragma omp taskloop grainsize(1) shared(writer, file, name, lists, offsets)
            for (size_t task = 0; task < tasks; task++) {
                writer.write(fileno(file), name.c_str(), lists[task].data(), lists[task].size(), offsets[task]);
            }
        }
        closePrefFiles(pref);
    }
    std::partial_sum(splitOffsets.begin(), splitOffsets.end(), splitOffsets.begin());
    writer.waitForWrites();
    MMseqsNode::closeExchangeTableFile(file, name, splitOffsets, splitCount + 1, listSize);
}

static void writeRepSegment(NodeState &s, BatchWriter &writer, RepColumn &column) {
    RepGroup &group = s.nextGroup;
    const size_t number = __sync_fetch_and_add(&group.writtenSegments, 1);
    writer.write(group.segmentFds[MMseqsNode::rank], group.segmentFiles[MMseqsNode::rank].c_str(), column.data, column.size, number * S3Client::SEGMENT_SIZE);
#pragma omp critical (served)
    group.segmentIndex += SSTR(column.node) + "\t" + SSTR(column.batch) + "\t" + SSTR(column.firstKey) + "\t" + SSTR(column.lastKey) + "\t" + SSTR(MMseqsNode::rank) + "\t"
                      + SSTR(number) + "\t" + SSTR(column.size) + "\n";
    column.size = 0;
}

// packs the listed reps of the loaded blocks
static void packReps(NodeState &s, BatchWriter &writer, RepColumn &column, size_t keyEnd) {
    DBReader<DBKeyType>::LoadedBufferCursor cursor;
    size_t range = SIZE_MAX;
    while (column.list < column.listEnd) {
        const char *list = column.list;
        const DBKeyType rep = column.listKey + Util::getVarint(list);
        if (rep >= keyEnd) {
            break;
        }
        column.list = list;
        column.listKey = rep;
        const size_t len = s.seqDbr.getSeqLenFromRange(range, rep) + 2;
        // key, raw mark and sequence
        if (column.size + 11 + len > s.segmentSize) {
            writeRepSegment(s, writer, column);
        }
        if (column.size == 0) {
            column.firstKey = rep;
        } else {
            column.size += Util::putVarint(column.data + column.size, rep - column.lastKey);
        }
        column.lastKey = rep;
        const char *entry = s.sendDbr->getDataFromLoadedBuffer(rep, cursor);
        char *packed = column.data + column.size;
        if (packEntry(entry, len, packed)) {
            column.size += getPackedSize(len);
        } else {
            packed[0] = RAW_ENTRY;
            memcpy(packed + 1, entry, len);
            column.size += len + 1;
        }
    }
}

static void readRepLists(NodeState &s, const ExchangeTableFiles &files, size_t split, size_t partBlocks, RepLists &lists) {
    const std::vector<size_t> &blockIdOffsets = s.seqDbr.getBlockIdOffsets();
    const size_t batches = files.offsets[0].size() / (s.splitNodes.size() + 1);
    lists.offsets.assign(1, 0);
    lists.partKeys.clear();
    std::vector<BatchReader::ReadRequest> readRequests;
    for (size_t i = 0; i < batches * s.alignNodes; i++) {
        const size_t node = i % s.alignNodes;
        const size_t *offset = files.offsets[node].data() + split * batches + i / s.alignNodes;
        const size_t size = offset[batches] - offset[0];
        lists.offsets.push_back(lists.offsets.back() + size);
        if (size > 0) {
            readRequests.push_back({ files.fds[node], files.names[node].c_str(), NULL, offset[0], size, size });
        }
    }
    lists.data.resize(std::max(lists.data.size(), lists.offsets.back()));
    for (size_t i = 0, offset = 0; i < readRequests.size(); offset += readRequests[i++].size) {
        readRequests[i].destination = lists.data.data() + offset;
    }
    files.reader->readSync(readRequests);

    // leave out blocks without listed reps
    const size_t firstBlock = s.seqDbr.getIdBlock(s.splitKeyOffsets[split]);
    std::vector<char> isListed(s.seqDbr.getIdBlock(s.splitKeyOffsets[split + 1] - 1) - firstBlock + 1, 0);
#pragma omp taskloop grainsize(1) shared(s, lists, isListed, blockIdOffsets)
    for (size_t i = 0; i < batches * s.alignNodes; i++) {
        size_t rep = s.splitKeyOffsets[split];
        size_t block = firstBlock;
        for (const char *list = lists.data.data() + lists.offsets[i]; list < lists.data.data() + lists.offsets[i + 1];) {
            rep += Util::getVarint(list);
            while (rep >= blockIdOffsets[block + 1]) {
                block++;
            }
            // all lists mark the same blocks
            if (__atomic_load_n(&isListed[block - firstBlock], __ATOMIC_RELAXED) == 0) {
                __atomic_store_n(&isListed[block - firstBlock], 1, __ATOMIC_RELAXED);
            }
        }
    }
    for (size_t block = 0; block < isListed.size(); block++) {
        if (isListed[block]) {
            if (lists.partKeys.empty() || lists.partKeys.back().size() == partBlocks) {
                lists.partKeys.push_back(std::vector<DBKeyType>());
            }
            lists.partKeys.back().push_back(blockIdOffsets[firstBlock + block]);
        }
    }
}

// every node reads its own reps once in key order
static void sendReps(NodeState &s, const std::string &listName, bool copyBlocks) {
    RepGroup &group = s.nextGroup;
    const size_t batches = group.batchEnd - group.firstBatch;
    ExchangeTableFiles files(listName, s.firstAlignNode, s.alignNodes, 0, s.splitNodes.size(), s.par.threads);
    FILE *file = S3Client::isEnabled() ? NULL : FileUtil::openAndDelete(group.segmentFiles[MMseqsNode::rank].c_str(), "w");
    group.segmentFds.assign(MMseqsNode::nodeCount, (file == NULL) ? S3Client::OBJECT_FD : fileno(file));
    // a write buffer holds a segment, the memory to join writes stays unused
    const size_t writers = std::max(static_cast<size_t>(2), s.exchangeSize / 4 / s.segmentSize);
    BatchWriter writer(2 * writers * s.segmentSize, writers, group.segmentFds[MMseqsNode::rank]);
    std::vector<RepColumn> columns(batches * s.alignNodes);
    char *columnData = static_cast<char *>(malloc(columns.size() * s.segmentSize));
    Util::checkAllocation(columnData, "Can not allocate representative memory in Align2Clust");
    for (size_t i = 0; i < columns.size(); i++) {
        columns[i].node = s.firstAlignNode + i % s.alignNodes;
        columns[i].batch = group.firstBatch + i / s.alignNodes;
        columns[i].data = columnData + i * s.segmentSize;
        columns[i].size = 0;
    }

    // one part is packed while the next one is read
    const size_t blockSize = BatchReader::MAX_READ_REQUEST_SIZE + s.seqDbr.getMaxSeqLen() + 2 * Util::getPageSize();
    const size_t partBlocks = std::max(static_cast<size_t>(1), std::min(static_cast<size_t>(8 * s.par.threads), s.exchangeSize / 8 / blockSize));
    // reads the blocks copied so far from --local-tmp
#pragma omp critical (reader)
    for (size_t i = 0; i < s.localBlocks.size(); i++) {
        s.sendDbr->setLocalBlock(s.localBlocks[i].block, s.seqDbr.isLocalBlock(s.localBlocks[i].block));
    }
    s.sendDbr->setBlockCacheSize(2 * partBlocks * blockSize);
    std::vector<size_t> ownSplits;
    for (size_t split = 0; split < s.splitNodes.size(); split++) {
        if (s.splitNodes[split] == MMseqsNode::rank) {
            ownSplits.push_back(split);
        }
    }
    RepLists lists[2];
    bool isPrefetched = false;
    for (size_t i = 0; i < ownSplits.size(); i++) {
        RepLists &splitLists = lists[i % 2];
        RepLists &nextLists = lists[(i + 1) % 2];
        const std::vector<std::vector<DBKeyType> > &partKeys = splitLists.partKeys;
        const bool hasNext = i + 1 < ownSplits.size();
        if (i == 0) {
            readRepLists(s, files, ownSplits[i], partBlocks, splitLists);
        }
        // else the next lists are read during the first part
        if (hasNext && partKeys.size() < 2) {
            readRepLists(s, files, ownSplits[i + 1], partBlocks, nextLists);
        }
        for (size_t column = 0; column < columns.size(); column++) {
            columns[column].list = splitLists.data.data() + splitLists.offsets[column];
            columns[column].listEnd = splitLists.data.data() + splitLists.offsets[column + 1];
            columns[column].listKey = s.splitKeyOffsets[ownSplits[i]];
        }
        for (size_t part = 0; part < partKeys.size(); part++) {
            const bool isLast = part + 1 == partKeys.size();
            const std::vector<DBKeyType> *nextKeys = isLast ? NULL : &partKeys[part + 1];
            if (isLast && hasNext && nextLists.partKeys.empty() == false) {
                nextKeys = &nextLists.partKeys[0];
            }
            if (isPrefetched == false) {
                s.sendDbr->prefetchData(partKeys[part].front(), partKeys[part].back() + 1, &partKeys[part], partKeys[part].front());
            }
            const std::vector<size_t> readBlocks = s.sendDbr->cachePrefetchedBlocks();
            if (nextKeys != NULL) {
                s.sendDbr->prefetchData(nextKeys->front(), nextKeys->back() + 1, nextKeys, partKeys[part].front());
            }
            isPrefetched = nextKeys != NULL;
            const size_t keyEnd = isLast ? s.dbSize : partKeys[part + 1].front();
#pragma omp taskgroup
            {
                if (copyBlocks) {
#pragma omp task shared(s, group, readBlocks)
#pragma omp critical (reader)
                    copyObjectBlocks(s, *s.sendDbr, group.firstBatch, readBlocks);
                }
                // aligning threads yield to these tasks
                __sync_fetch_and_add(&s.waitingSendTasks, columns.size());
                for (size_t column = 0; column < columns.size(); column++) {
#pragma omp task firstprivate(column) shared(s, columns, writer)
                    {
                        __sync_fetch_and_sub(&s.waitingSendTasks, 1);
                        packReps(s, writer, columns[column], keyEnd);
                    }
                }
                if (hasNext && part == 0 && isLast == false) {
                    readRepLists(s, files, ownSplits[i + 1], partBlocks, nextLists);
                }
            }
            __sync_fetch_and_add(&s.notifyCount, 1);
        }
    }
#pragma omp taskloop grainsize(1) shared(s, columns, writer)
    for (size_t i = 0; i < columns.size(); i++) {
        if (columns[i].size > 0) {
            writeRepSegment(s, writer, columns[i]);
        }
    }
    writer.waitForWrites();
    free(columnData);
    s.sendDbr->clearBlockCache();
    s.sendDbr->setBlockCacheSize(0);
    if (file != NULL) {
        FileUtil::closeSharedFile(file, group.segmentFiles[MMseqsNode::rank]);
    }
}

static void closeRepSegments(NodeState &s) {
    for (size_t i = 0; i < s.segmentReaders.size(); i++) {
        delete s.segmentReaders[i];
    }
    s.segmentReaders.clear();
    for (size_t node = s.firstAlignNode; node < s.group.segmentFds.size(); node++) {
        FileUtil::closeSharedFd(s.group.segmentFds[node], s.group.segmentFiles[node]);
    }
}

// after all nodes have read the segments
static void removeRepSegments(NodeState &s, const RepGroup &group) {
    if (group.segmentFiles.empty()) {
        return;
    }
    if (S3Client::isEnabled()) {
#pragma omp critical (served)
        S3Client::addSegmentObjectKeys(s.finishedObjectKeys, group.segmentFiles[MMseqsNode::rank], group.writtenSegments * S3Client::SEGMENT_SIZE);
    } else {
        FileUtil::remove(group.segmentFiles[MMseqsNode::rank].c_str());
    }
    if (MMseqsNode::rank == s.firstAlignNode) {
        FileUtil::remove((group.name + ".index").c_str());
    }
}

// one thread frees only a few GB per second
static void releaseInTasks(void *memory, size_t size) {
    const size_t partSize = BatchReader::MAX_READ_REQUEST_SIZE;
#pragma omp taskloop grainsize(1)
    for (size_t pos = 0; pos < size; pos += partSize) {
        Util::releasePages(static_cast<char *>(memory) + pos, std::min(partSize, size - pos));
    }
}

static void waitForNotify(NodeState &s, size_t notifyCount, unsigned int waits);

// every node lists the reps its targets need, the owners send them
static void sendGroup(NodeState &s, bool hasRunningFetch) {
    RepGroup &group = s.nextGroup;
    const std::string listName = s.clu + "_rep_lists." + SSTR(group.firstBatch);
    writeRepLists(s, listName + "." + SSTR(MMseqsNode::rank));
    // a node lists this group after the batches of the last one
    MMseqsNode::barrier(listName + ".index", "", s.firstAlignNode);
    removeRepSegments(s, s.lastGroup);
    group.name = s.clu + "_reps." + SSTR(group.firstBatch);
    for (size_t node = 0; node < MMseqsNode::nodeCount; node++) {
        group.segmentFiles.push_back(group.name + "." + SSTR(node));
    }
    // copying blocks for targets before their reps could free blocks of a running fetch
    sendReps(s, listName, hasRunningFetch == false || group.firstBatch < s.batchCount / 2);
    group.segmentIndex = MMseqsNode::barrier(group.name + ".index", group.segmentIndex, s.firstAlignNode);
    __atomic_store_n(&s.nextGroupState, NodeState::SENT, __ATOMIC_RELEASE);
    __sync_fetch_and_add(&s.notifyCount, 1);
    S3Client::removeFile(listName + "." + SSTR(MMseqsNode::rank));
    if (MMseqsNode::rank == s.firstAlignNode) {
        FileUtil::remove((listName + ".index").c_str());
    }
}

static void startGroup(NodeState &s, size_t firstBatch) {
    const size_t targetRangeCount = s.targetKeyOffsets.size() - 1;
    s.nextGroup = RepGroup();
    s.nextGroup.firstBatch = firstBatch;
    // a restart can begin inside a group, no group follows the last batch
    s.nextGroup.batchEnd = std::min(firstBatch + s.groupBatches - s.getTargetRange(firstBatch) % s.groupBatches, (firstBatch / targetRangeCount + 1) * targetRangeCount);
    if (firstBatch < s.batchCount) {
        __atomic_store_n(&s.nextGroupState, NodeState::WAITING, __ATOMIC_RELEASE);
    }
}

// the next group was listed and sent during the last batches. No fetch is in use
static void exchangeReps(NodeState &s) {
    // the first group of a run is sent before it is aligned
    if (s.segmentReaders.empty()) {
        startGroup(s, s.pref.batch);
    }
    // the other nodes wait for these reps in their sending task
    if (__sync_bool_compare_and_swap(&s.nextGroupState, NodeState::WAITING, NodeState::SENDING)
        || __sync_bool_compare_and_swap(&s.nextGroupState, NodeState::QUEUED, NodeState::SENDING)) {
        sendGroup(s, false);
    }
    while (__atomic_load_n(&s.nextGroupState, __ATOMIC_ACQUIRE) != NodeState::SENT) {
        waitForNotify(s, __sync_fetch_and_add(&s.notifyCount, 0), 0);
    }
    closeRepSegments(s);
    s.lastGroup = s.group;
    s.group = s.nextGroup;
    // the targets of the last batch
#pragma omp critical (reader)
    s.seqDbr.clearBlockCache();

    s.repSegments.clear();
    std::vector<size_t> row;
    for (const char *line = s.group.segmentIndex.c_str(); *line != '\0';) {
        line = parseNumbers(line, row);
        if (row[0] == MMseqsNode::rank) {
            s.repSegments.push_back({ row[1], static_cast<DBKeyType>(row[2]), static_cast<DBKeyType>(row[3]), row[4], row[5], row[6], NULL, NULL, 0 });
        }
    }
    SORT_SERIAL(s.repSegments.begin(), s.repSegments.end());
    s.firstSegment = 0;
    s.readSegments = 0;
    s.requestedSegments = 0;
    s.freeSegments.clear();
    for (size_t i = 0; i < s.alignNodes + SEGMENT_READERS * s.segmentsPerRead; i++) {
        s.freeSegments.push_back(s.segmentData + i * s.segmentSize);
    }
    for (size_t node = s.firstAlignNode; S3Client::isEnabled() == false && node < MMseqsNode::nodeCount; node++) {
        s.group.segmentFds[node] = FileUtil::openSharedFd(s.group.segmentFiles[node], O_RDONLY);
    }
    for (size_t i = 0; i < SEGMENT_READERS; i++) {
        s.segmentReaders.push_back(new BatchReader(s.par.threads / SEGMENT_READERS, s.group.segmentFds.back()));
    }
    s.segmentReadEnds.assign(SEGMENT_READERS, 0);
    s.nextSegmentReader = 0;
    startGroup(s, s.group.batchEnd);
}

static bool isDeferredPass(const NodeState &s, uint64_t order) {
    return s.swipePassCount > 1 && order / s.paddedSize % 2 == 1;
}

static bool isDeferredPassNext(const NodeState &s) {
    return s.nextPrefRecord == s.prefRecords.size() && s.deferredBegin < s.deferredCount && s.deferredRecords[s.deferredBegin].sizeClass >= s.nextClass;
}

static bool isFetchInFlight(NodeState &s) {
    bool isInFlight = false;
#pragma omp critical (fetch)
    for (size_t i = 0; i < s.fetches.size(); i++) {
        isInFlight = isInFlight || s.fetches[i].state != Fetch::FREE;
    }
    return isInFlight;
}

static bool readNextPrefRecords(NodeState &s) {
    s.nextPrefRecord = 0;
    s.prefRecords.clear();
    s.prefTargets.clear();
    if (s.classCount == 1) {
        std::vector<std::vector<PrefRecord> > records;
        std::vector<std::vector<uint64_t> > targets;
        if (readPrefPartitions(s, s.pref, records, targets) == false) {
            if (s.pref.batch + 1 == s.batchCount) {
                return false;
            }
            const bool isExchangeNext = isRepExchangeNext(s);
            closePrefFiles(s.pref);
            s.pref.batch++;
            if (isExchangeNext) {
                exchangeReps(s);
            }
            openPrefFiles(s, s.pref);
            return true;
        }
        for (size_t partition = 0; partition < records.size(); partition++) {
            appendPrefRecords(s.prefRecords, s.prefTargets, records[partition], targets[partition]);
            std::vector<uint64_t>().swap(targets[partition]);
        }
        s.prefOrderBase = s.pref.batch * s.paddedSize;
        return true;
    }
    if (isDeferredPassNext(s)) {
        // remove the rejected targets and sort by target count
        size_t kept = s.deferredBegin;
        for (size_t i = s.deferredBegin; i < s.deferredCount; i++) {
            PrefRecord record = s.deferredRecords[i];
            uint64_t *targets = s.deferredTargets + record.targetOffset;
            record.targetCount = std::remove(targets, targets + record.targetCount, UINT64_MAX) - targets;
            if (record.targetCount > 0) {
                s.deferredRecords[kept++] = record;
            }
        }
        s.deferredCount = kept;
        s.deferredTargetCount = 0;
        SORT_SERIAL(s.deferredRecords + s.deferredBegin, s.deferredRecords + s.deferredCount, PrefRecord::compareByTargetCount);
        s.repToRecord.clear();
        for (; s.deferredBegin < s.deferredCount; s.deferredBegin++) {
            PrefRecord record = s.deferredRecords[s.deferredBegin];
            const uint64_t *targets = s.deferredTargets + record.targetOffset;
            record.targetOffset = s.prefTargets.size();
            s.prefTargets.insert(s.prefTargets.end(), targets, targets + record.targetCount);
            s.prefRecords.push_back(record);
            s.repToRecord.push_back(std::make_pair(record.rep, static_cast<DBKeyType>(s.deferredBegin)));
        }
        SORT_SERIAL(s.repToRecord.begin(), s.repToRecord.end());
        if (s.prefRecords.empty() == false) {
            s.prefOrderBase += s.paddedSize;
            return true;
        }
    }
    if (s.nextClass == 0) {
        return false;
    }
    unsigned int sizeClass = s.nextClass - 1;
    s.prefOrderBase = static_cast<uint64_t>(s.swipePassCount * (s.classCount - 1 - sizeClass)) * s.paddedSize;
    s.classReader->waitForReads();
    // records of rep, target count, targets
    s.prefTargets.swap(s.classWords);
    size_t words = s.prefTargets.size();
    if (2 + s.prefTargets[1] > words) {
        s.prefTargets.resize(2 + s.prefTargets[1]);
        BatchReader::ReadRequest request = { s.classFds[sizeClass], s.classFileNames[sizeClass].c_str(), reinterpret_cast<char *>(s.prefTargets.data() + words),
                                             s.classOffset + words * sizeof(uint64_t), (s.prefTargets.size() - words) * sizeof(uint64_t), (s.prefTargets.size() - words) * sizeof(uint64_t) };
        s.classReader->readSync(std::vector<BatchReader::ReadRequest>(1, request));
        words = s.prefTargets.size();
    }
    size_t pos = 0;
    while (pos + 2 <= words && pos + 2 + s.prefTargets[pos + 1] <= words) {
        s.prefRecords.push_back({ static_cast<DBKeyType>(s.prefTargets[pos]), sizeClass, pos + 2, static_cast<size_t>(s.prefTargets[pos + 1]) });
        pos += 2 + s.prefTargets[pos + 1];
    }
    s.classOffset += pos * sizeof(uint64_t);
    prefetchClassWords(s);
    return true;
}

static void publishRequestProgress(NodeState &s, bool isLast) {
    std::string content = SSTR(s.requestCount) + "\t" + SSTR(s.receivedCount) + "\t" + SSTR(isLast ? 1 : 0) + "\n";
    for (size_t i = 0; i < s.sentRequests.size(); i++) {
        const SentRequest &request = s.sentRequests[i];
        content += SSTR(s.receivedCount + i) + "\t" + SSTR(request.offsets.back());
        for (size_t node = 0; node < request.offsets.size(); node++) {
            content += "\t" + SSTR(request.offsets[node]);
        }
        content += "\n";
    }
    s.nodeRequests[MMseqsNode::rank].progress.publish(content);
}

// all keys of the fetch are here
static void finishFetch(NodeState &s, Fetch &fetch) {
    if (fetch.request != SIZE_MAX) {
        FileUtil::remove((s.clu + "_sequence_requests/" + SSTR(MMseqsNode::rank) + "." + SSTR(fetch.request)).c_str());
#pragma omp critical (request)
        {
            s.sentRequests[fetch.request - s.receivedCount].isReceived = true;
            while (s.sentRequests.empty() == false && s.sentRequests.front().isReceived) {
                s.sentRequests.pop_front();
                s.receivedCount++;
            }
            if (s.receivedCount > fetch.request) {
                publishRequestProgress(s, false);
            }
        }
    }
#pragma omp critical (fetch)
    fetch.state = Fetch::READY;
    __sync_fetch_and_add(&s.notifyCount, 1);
}

static void requestFetch(NodeState &s, Fetch &fetch) {
    SORT_SERIAL(fetch.keys.begin(), fetch.keys.end());
    fetch.keys.erase(std::unique(fetch.keys.begin(), fetch.keys.end()), fetch.keys.end());
    size_t keyCount = fetch.keys.size();
    fetch.offsets.resize(keyCount + 1);
    fetch.isAssigned.assign(keyCount, 0);
    // the last list has own reps from the segments
    fetch.nodeKeys.resize(MMseqsNode::nodeCount + 1);
    fetch.receivedKeys.assign(MMseqsNode::nodeCount, 0);
    fetch.nextParts.assign(MMseqsNode::nodeCount, 0);
    for (size_t node = 0; node < fetch.nodeKeys.size(); node++) {
        fetch.nodeKeys[node].clear();
    }
    fetch.keyTable.clear();
    fetch.keyShift = 0;
    while ((fetch.keys.back() >> fetch.keyShift) > keyCount / 8) {
        fetch.keyShift++;
    }
    const size_t batch = fetch.orderBase / s.paddedSize;
    const size_t targetRange = s.getTargetRange(batch);
    size_t size = 0;
    size_t range = SIZE_MAX;
    for (size_t i = 0; i < keyCount; i++) {
        while (fetch.keyTable.size() <= fetch.keys[i] >> fetch.keyShift) {
            fetch.keyTable.push_back(i);
        }
        fetch.offsets[i] = size;
        size += s.seqDbr.getSeqLenFromRange(range, fetch.keys[i]) + 2;
        unsigned int node = s.getSplitNode(fetch.keys[i]);
        fetch.nodeKeys[(node == MMseqsNode::rank && s.isBatchTarget(fetch.keys[i], batch) == false) ? MMseqsNode::nodeCount : node].push_back(i);
    }
    fetch.keyTable.push_back(keyCount);
    fetch.offsets[keyCount] = size;
    if (size > fetch.capacity) {
        free(fetch.data);
        fetch.data = static_cast<char *>(malloc(size));
        Util::checkAllocation(fetch.data, "Can not allocate sequence memory in Align2Clust");
        fetch.capacity = size;
    }

    std::vector<char> payload;
    SentRequest request = {};
    // own keys and the segments count as one missing node
    fetch.missingNodes = (s.batchCount == 1) ? 1 : 2;
    for (size_t node = 0; s.batchCount == 1 && node < MMseqsNode::nodeCount; node++) {
        request.offsets.push_back(payload.size());
        if (node == MMseqsNode::rank || fetch.nodeKeys[node].empty()) {
            continue;
        }
        DBKeyType previous = 0;
        for (size_t i = 0; i < fetch.nodeKeys[node].size(); i++) {
            DBKeyType key = fetch.keys[fetch.nodeKeys[node][i]];
            Util::putVarint(payload, key - previous);
            previous = key;
        }
        fetch.missingNodes++;
        __sync_fetch_and_add(&s.nodeRequests[node].waitingKeys, fetch.nodeKeys[node].size());
    }
    request.offsets.push_back(payload.size());
    fetch.request = SIZE_MAX;
    if (payload.empty() == false) {
#pragma omp critical (request)
        {
#pragma omp critical (fetch)
            {
                fetch.request = s.requestCount++;
                fetch.state = Fetch::REQUESTED;
            }
            MMseqsNode::writeExchangeFile(s.clu + "_sequence_requests/" + SSTR(MMseqsNode::rank) + "." + SSTR(fetch.request), fetch.request, payload.data(), payload.size(), "",
                                          std::vector<uint64_t>());
            s.sentRequests.push_back(std::move(request));
            publishRequestProgress(s, false);
        }
        __sync_fetch_and_add(&s.notifyCount, 1);
    } else if (s.batchCount > 1) {
#pragma omp critical (fetch)
        fetch.state = Fetch::REQUESTED;
        __sync_fetch_and_add(&s.notifyCount, 1);
    }

    const std::vector<size_t> &own = fetch.nodeKeys[MMseqsNode::rank];
    std::vector<DBKeyType> loadKeys;
    PinnedEntries loaded;
    std::vector<char *> copies;
    std::vector<size_t> objectBlocks;
    for (size_t begin = 0, end = 0; begin < own.size(); begin = end) {
        loadKeys.clear();
        for (size_t loadSize = 0; end < own.size() && (end == begin || loadSize < s.fetchSize); end++) {
            loadSize += fetch.offsets[own[end] + 1] - fetch.offsets[own[end]] + 2 * Util::getPageSize();
            loadKeys.push_back(fetch.keys[own[end]]);
        }
#pragma omp critical (reader)
        {
            if (s.hasMemberFiles) {
                // room for the members of this and the next target range
                s.seqDbr.setBlockCacheSize(s.blockCacheSize - std::max(s.memberSizes[s.loadedRange], s.memberSizes[targetRange]));
            }
            // a member fetch has no records
            if (fetch.recordOffsets.empty() == false) {
                s.firstFetchKey = (s.batchCount == 1) ? fetch.keys[own.front()] : s.targetKeyOffsets[targetRange];
            }
            limitObjectBlocks(s, loadKeys, objectBlocks);
            end = begin + loadKeys.size();
            s.seqDbr.loadData(loadKeys, s.firstFetchKey);
            pinEntries(s, loadKeys, loaded);
            copies.resize(loaded.misses.size());
            for (size_t i = 0; i < copies.size(); i++) {
                copies[i] = fetch.data + fetch.offsets[own[begin + loaded.misses[i]]];
            }
            copyMisses(s, loadKeys, copies, loaded);
            copyObjectBlocks(s, s.seqDbr, batch, objectBlocks);
        }
        size_t count = end - begin;
        size_t chunks = std::min(static_cast<size_t>(s.par.threads), count / 1024 + 1);
        __sync_fetch_and_add(&s.waitingFetchTasks, chunks);
#pragma omp taskloop grainsize(1) shared(s, fetch, own, loaded)
        for (size_t chunk = 0; chunk < chunks; chunk++) {
            __sync_fetch_and_sub(&s.waitingFetchTasks, 1);
            for (size_t i = count * chunk / chunks; i < count * (chunk + 1) / chunks; i++) {
                size_t idx = own[begin + i];
                if (loaded.data[i] != fetch.data + fetch.offsets[idx]) {
                    memcpy(fetch.data + fetch.offsets[idx], loaded.data[i], fetch.offsets[idx + 1] - fetch.offsets[idx]);
                }
            }
        }
        unpinEntries(s, loaded);
    }

    if (__sync_sub_and_fetch(&fetch.missingNodes, 1) == 0) {
        finishFetch(s, fetch);
    }
}

static void filterRecords(NodeState &s, size_t begin, size_t end, std::vector<PrefRecord> &records, std::vector<uint64_t> &targets, std::vector<unsigned int> &sizes) {
    size_t range = SIZE_MAX;
    for (size_t i = begin; i < end; i++) {
        const PrefRecord &record = s.prefRecords[i];
        if (s.covered(record.rep)) {
            continue;
        }
        PrefRecord filtered = { record.rep, record.sizeClass, targets.size(), 0 };
        for (size_t j = 0; j < record.targetCount; j++) {
            uint64_t target = s.prefTargets[record.targetOffset + j];
            DBKeyType key = target >> s.targetBits;
            if (s.assigned(key) == false) {
                targets.push_back(target);
                sizes.push_back(static_cast<unsigned int>(s.seqDbr.getSeqLenFromRange(range, key) + 2));
            }
        }
        filtered.targetCount = targets.size() - filtered.targetOffset;
        if (filtered.targetCount > 0) {
            records.push_back(filtered);
        }
    }
}

static size_t filterPrefRecords(NodeState &s, size_t count) {
    size_t begin = s.nextPrefRecord;
    size_t end = std::min(s.prefRecords.size(), begin + count);
    size_t firstTarget = s.prefRecords[begin].targetOffset;
    size_t targetCount = s.prefRecords[end - 1].targetOffset + s.prefRecords[end - 1].targetCount - firstTarget;
    size_t parts = std::min(static_cast<size_t>(s.par.threads), targetCount / 1024 + 1);
    std::vector<size_t> partBegins(parts + 1, end);
    for (size_t i = begin, part = 0; i < end && part < parts; i++) {
        if (s.prefRecords[i].targetOffset - firstTarget >= targetCount * part / parts) {
            partBegins[part++] = i;
        }
    }
    std::vector<std::vector<PrefRecord> > records(parts);
    std::vector<std::vector<uint64_t> > targets(parts);
    std::vector<std::vector<unsigned int> > sizes(parts);
    __sync_fetch_and_add(&s.waitingFetchTasks, parts);
#pragma omp taskloop grainsize(1) shared(s, partBegins, records, targets, sizes)
    for (size_t part = 0; part < parts; part++) {
        __sync_fetch_and_sub(&s.waitingFetchTasks, 1);
        filterRecords(s, partBegins[part], partBegins[part + 1], records[part], targets[part], sizes[part]);
    }
    s.filteredRecords.clear();
    s.filteredTargets.clear();
    s.filteredSizes.clear();
    for (size_t part = 0; part < parts; part++) {
        appendPrefRecords(s.filteredRecords, s.filteredTargets, records[part], targets[part]);
        s.filteredSizes.insert(s.filteredSizes.end(), sizes[part].begin(), sizes[part].end());
    }
    s.nextFilteredRecord = 0;
    s.nextFilteredTarget = 0;
    s.nextPrefRecord = end;
    return end - begin;
}

static bool buildFetch(NodeState &s, Fetch &fetch, bool &isPrefRead) {
    fetch.records.clear();
    fetch.recordOffsets.clear();
    fetch.keys.clear();
    fetch.firstDeferredRecord = SIZE_MAX;
    size_t size = 0;
    size_t range = SIZE_MAX;
    size_t blockRecords = 0;
    while (isPrefRead == false) {
        if (s.nextFilteredRecord == s.filteredRecords.size()) {
            // deferred targets are known after the first pass
            if ((isDeferredPassNext(s) || isRepExchangeNext(s)) && (fetch.recordOffsets.empty() == false || isFetchInFlight(s))) {
                break;
            }
            if (s.nextPrefRecord == s.prefRecords.size()) {
                isPrefRead = readNextPrefRecords(s) == false;
                continue;
            }
            // double the block once a fetch empties it
            if (blockRecords == s.filterRecordCount) {
                s.filterRecordCount *= 2;
            }
            blockRecords = filterPrefRecords(s, s.filterRecordCount);
            continue;
        }
        if (fetch.recordOffsets.empty() == false && s.prefOrderBase != fetch.orderBase) {
            break;
        }
        const PrefRecord &record = s.filteredRecords[s.nextFilteredRecord];
        if (s.covered(record.rep)) {
            s.nextFilteredRecord++;
            s.nextFilteredTarget = 0;
            continue;
        }
        // a cut record keeps its decision
        size_t firstTarget = s.nextFilteredTarget;
        if (firstTarget == 0) {
            s.isRecordDeferred = isDeferredPass(s, s.prefOrderBase) == false && s.deferredCount < s.maxDeferredRecords
                                 && record.targetCount <= s.maxDeferredTargets - s.deferredTargetCount;
        }
        if (fetch.recordOffsets.empty() == false && (fetch.firstDeferredRecord != SIZE_MAX) != s.isRecordDeferred) {
            break;
        }
        size_t recordOffset = fetch.records.size();
        size_t recordSize = s.seqDbr.getSeqLenFromRange(range, record.rep) + 2;
        fetch.records.push_back(record.rep);
        fetch.records.push_back(0);
        for (; s.nextFilteredTarget < record.targetCount; s.nextFilteredTarget++) {
            uint64_t target = s.filteredTargets[record.targetOffset + s.nextFilteredTarget];
            size_t targetSize = s.filteredSizes[record.targetOffset + s.nextFilteredTarget];
            size_t sizeLimit = (fetch.keys.size() < s.minFetchTargets) ? s.maxFetchSize : s.fetchSize;
            if (size + recordSize + targetSize > sizeLimit && (fetch.recordOffsets.empty() == false || fetch.records.size() > recordOffset + 2)) {
                break;
            }
            recordSize += targetSize;
            fetch.records.push_back(target);
            fetch.keys.push_back(target >> s.targetBits);
        }
        if (fetch.records.size() == recordOffset + 2) {
            fetch.records.resize(recordOffset);
        } else {
            if (s.isRecordDeferred && firstTarget == 0) {
                s.deferredRecords[s.deferredCount++] = { record.rep, record.sizeClass, s.deferredTargetCount, record.targetCount };
                std::fill_n(s.deferredTargets + s.deferredTargetCount, record.targetCount, UINT64_MAX);
                s.deferredTargetCount += record.targetCount;
            }
            if (s.isRecordDeferred && fetch.recordOffsets.empty()) {
                fetch.firstDeferredRecord = s.deferredCount - 1;
                fetch.firstDeferredTarget = firstTarget;
            }
            fetch.orderBase = s.prefOrderBase;
            fetch.records[recordOffset + 1] = fetch.records.size() - recordOffset - 2;
            fetch.recordOffsets.push_back(recordOffset);
            fetch.keys.push_back(record.rep);
            size += recordSize;
        }
        if (s.nextFilteredTarget < record.targetCount) {
            break;
        }
        s.nextFilteredRecord++;
        s.nextFilteredTarget = 0;
    }
    return fetch.recordOffsets.empty() == false;
}

static bool readAssigned(NodeState &s) {
    s.assignedWords.clear();
    if (readPairFile(s.assignedReader, s.assignedWords, false) == false) {
        return false;
    }
    size_t keyCount = s.assignedWords[0];
    std::vector<std::vector<ClusterPair> > ownPairs(keyCount / CHUNK_WORDS + 1);
    size_t nextPart = 0;
    size_t tasks = std::min(static_cast<size_t>(s.par.threads), ownPairs.size());
    __sync_fetch_and_add(&s.waitingFetchTasks, tasks);
#pragma omp taskgroup
    for (size_t task = 0; task < tasks; task++) {
#pragma omp task shared(s, ownPairs, nextPart)
        {
            __sync_fetch_and_sub(&s.waitingFetchTasks, 1);
            for (size_t part = __sync_fetch_and_add(&nextPart, 1); part < ownPairs.size(); part = __sync_fetch_and_add(&nextPart, 1)) {
                const char *data = reinterpret_cast<const char *>(s.assignedWords.data()) + s.assignedWords[1 + part];
                std::vector<ClusterPair> pairs;
                DBKeyType key = 0;
                for (size_t i = part * CHUNK_WORDS; i < std::min(keyCount, (part + 1) * CHUNK_WORDS); i++) {
                    key += Util::getVarint(data);
                    DBKeyType repKey = key - Util::getVarint(data);
                    s.assigned.assign(key);
                    if (repKey == key) {
                        continue;
                    }
                    s.covered.assign(key);
                    if (s.getSplitNode(key) == MMseqsNode::rank) {
                        pairs.push_back({ repKey, key });
                    }
                }
                ownPairs[part].swap(pairs);
            }
        }
    }
    for (size_t part = 0; part < ownPairs.size(); part++) {
        for (size_t i = 0; i < ownPairs[part].size(); i++) {
            s.pairWriter->add(ownPairs[part][i].repKey, ownPairs[part][i].memberKey);
        }
    }
    if (s.assignedReader.isLast) {
        __atomic_store_n(&s.isAssignedRead, true, __ATOMIC_RELEASE);
    }
    return true;
}

static void writeAssigned(NodeState &s, ClusterPair *pairs, size_t pairCount, bool isLast) {
    SORT_PARALLEL(pairs, pairs + pairCount, ClusterPair::compareByMember);
    // each part starts with a whole key
    std::vector<std::vector<char> > parts(pairCount / CHUNK_WORDS + 1);
#pragma omp parallel for schedule(static)
    for (size_t part = 0; part < parts.size(); part++) {
        for (size_t i = part * CHUNK_WORDS; i < std::min(pairCount, (part + 1) * CHUNK_WORDS); i++) {
            Util::putVarint(parts[part], pairs[i].memberKey - ((i > part * CHUNK_WORDS) ? pairs[i - 1].memberKey : 0));
            Util::putVarint(parts[part], pairs[i].memberKey - pairs[i].repKey);
        }
    }
    std::vector<uint64_t> header = { pairCount, (2 + parts.size()) * sizeof(uint64_t) };
    for (size_t part = 0; part < parts.size(); part++) {
        header.push_back(header.back() + parts[part].size());
    }
    size_t words = (header.back() + sizeof(uint64_t) - 1) / sizeof(uint64_t);
    uint64_t *data = new(std::nothrow) uint64_t[words];
    Util::checkAllocation(data, "Can not allocate assigned segment memory in Align2Clust");
    data[words - 1] = 0;
    std::copy(header.begin(), header.end(), data);
#pragma omp parallel for schedule(static)
    for (size_t part = 0; part < parts.size(); part++) {
        std::copy(parts[part].begin(), parts[part].end(), reinterpret_cast<char *>(data) + header[1 + part]);
    }
    // a restart needs all files of a step
    const bool isStepEnd = pairs + pairCount == s.stepPairs + s.stepPairCount;
    writePairFile(s.assignedName, s.assignedFiles, reinterpret_cast<const char *>(data), words * sizeof(uint64_t), s.clusteredOrder, isLast, isStepEnd);
    delete[] data;
}

// takes over the complete steps of an earlier run, returns the order they reach
static uint64_t reuseAssigned(NodeState &s) {
    const std::string index = FileUtil::readFile(s.assignedName);
    std::vector<uint64_t> lines(index.size() / sizeof(uint64_t));
    memcpy(lines.data(), index.data(), lines.size() * sizeof(uint64_t));
    // stop at a line of another run
    size_t count = 0;
    uint64_t order = 0;
    for (uint64_t *line = lines.data(); (count + 1) * PAIR_LINE_WORDS <= lines.size() && line[0] == count && line[6] == lines[6]; line += PAIR_LINE_WORDS) {
        count++;
        s.assignedFiles = line[4] ? count : s.assignedFiles;
        order = line[4] ? line[2] : order;
        // this run writes the end again
        line[3] = 0;
    }
    // also a file without a line
    for (size_t file = s.assignedFiles; file <= count; file++) {
        FileUtil::remove((s.assignedName + "." + SSTR(file)).c_str());
    }
    lines.resize(s.assignedFiles * PAIR_LINE_WORDS);
    MMseqsNode::republishExchangeIndex(s.assignedName, PAIR_LINE_WORDS, lines);
    return order;
}

static void writeStepPairs(NodeState &s, bool isLast) {
    for (size_t i = 0; i < s.stepPairCount && MMseqsNode::nodeCount == 1; i++) {
        if (s.stepPairs[i].memberKey != s.stepPairs[i].repKey) {
            s.pairWriter->add(s.stepPairs[i].repKey, s.stepPairs[i].memberKey);
        }
    }
    for (size_t begin = 0; MMseqsNode::nodeCount > 1 && (begin < s.stepPairCount || (begin == 0 && isLast)); begin += s.maxFilePairs) {
        size_t count = std::min(s.maxFilePairs, s.stepPairCount - begin);
        writeAssigned(s, s.stepPairs + begin, count, isLast && begin + count == s.stepPairCount);
    }
    s.stepPairCount = 0;
}

static uint64_t &getFirstRep(const NodeState &s, uint64_t key) {
    return s.firstReps[(key * 0x9E3779B97F4A7C15ULL) >> (64 - s.slotBits)];
}

static void reserveKey(const NodeState &s, uint64_t key, uint64_t order) {
    uint64_t &firstRep = getFirstRep(s, key);
    uint64_t first = __atomic_load_n(&firstRep, __ATOMIC_RELAXED);
    while (order < first && __atomic_compare_exchange_n(&firstRep, &first, order, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED) == false) {
    }
}

static size_t assignMember(NodeState &s, DBKeyType rep, DBKeyType member, std::vector<ClusterPair> &pairs) {
    if (s.assigned.assign(member) == false) {
        return 0;
    }
    s.covered.assign(member);
    pairs.push_back({ rep, member });
    if (s.assigned(rep) == false && s.assigned.assign(rep)) {
        pairs.push_back({ rep, rep });
    }
    return 1;
}

static void addStepPairs(NodeState &s, const std::vector<ClusterPair> &pairs) {
    std::copy(pairs.begin(), pairs.end(), s.stepPairs + __sync_fetch_and_add(&s.stepPairCount, pairs.size()));
}

// drops assigned pairs and reserves the other keys
static void reserveKeys(const NodeState &s, AcceptedChunk &chunk) {
    uint64_t *words = chunk.words;
    size_t kept = 0;
    for (size_t pos = 0, end = 0; pos < chunk.size; pos = end) {
        end = pos + 2 + words[pos + 1];
        uint64_t header = words[pos];
        uint64_t order = header & ~CENTER_BIT;
        uint64_t rep = order % s.paddedSize;
        size_t count = 0;
        for (size_t i = pos + 2; i < end && (header != order || s.covered(rep) == false); i++) {
            if (s.assigned(words[i]) == false) {
                reserveKey(s, words[i], order);
                words[kept + 2 + count++] = words[i];
            }
        }
        if (count > 0) {
            reserveKey(s, rep, order);
            words[kept] = header;
            words[kept + 1] = count;
            kept += 2 + count;
        }
    }
    chunk.size = kept;
}

// splits the records below doneOrder into chunks
static size_t splitLogs(NodeState &s, uint64_t doneOrder, std::vector<AcceptedChunk> &chunks) {
    size_t words = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+:words)
    for (unsigned int node = s.firstAlignNode; node < MMseqsNode::nodeCount; node++) {
        AcceptedLog &log = s.logs[node];
        for (size_t begin = log.pos; begin < log.words.size() && log.words[begin] < doneOrder; begin = log.pos) {
            while (log.pos < log.words.size() && log.words[log.pos] < doneOrder && log.pos - begin < CHUNK_WORDS) {
                log.pos += 2 + log.words[log.pos + 1];
            }
            AcceptedChunk chunk = { log.words.data() + begin, log.pos - begin };
            words += chunk.size;
#pragma omp critical (chunks)
            chunks.push_back(chunk);
        }
    }
    return words;
}

static void allocateStep(NodeState &s, size_t words) {
    if (words > s.stepCapacity) {
        delete[] s.stepPairs;
        delete[] s.firstReps;
        s.stepCapacity = std::max(words, s.maxFilePairs / 2);
        s.stepPairs = new(std::nothrow) ClusterPair[s.stepCapacity];
        size_t slotCount = static_cast<size_t>(1) << MathUtil::getBitWidth(s.stepCapacity);
        s.firstReps = new(std::nothrow) uint64_t[slotCount];
        Util::checkAllocation(s.stepPairs, "Can not allocate step pair memory in Align2Clust");
        Util::checkAllocation(s.firstReps, "Can not allocate first representative memory in Align2Clust");
    }
}

static void clearFirstReps(NodeState &s, size_t words) {
    s.slotBits = MathUtil::getBitWidth(words);
#pragma omp parallel for schedule(static)
    for (size_t slot = 0; slot < static_cast<size_t>(1) << s.slotBits; slot++) {
        s.firstReps[slot] = UINT64_MAX;
    }
}

// deterministic reservations, same result as serial greedy
static void clusterReps(NodeState &s, uint64_t doneOrder) {
    std::vector<AcceptedChunk> chunks;
    size_t words = splitLogs(s, doneOrder, chunks);
    allocateStep(s, words);
    size_t memberCount = 0;
    for (int round = 0; words > 0 && round < CLUSTER_ROUNDS; round++) {
        clearFirstReps(s, words);
        words = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+:words)
        for (size_t i = 0; i < chunks.size(); i++) {
            reserveKeys(s, chunks[i]);
            words += chunks[i].size;
        }
        // a rep that reserved itself takes its members
#pragma omp parallel for schedule(dynamic, 1) reduction(+:memberCount)
        for (size_t i = 0; i < chunks.size(); i++) {
            std::vector<ClusterPair> pairs;
            for (uint64_t *record = chunks[i].words; record < chunks[i].words + chunks[i].size; record += 2 + record[1]) {
                uint64_t order = record[0] & ~CENTER_BIT;
                uint64_t rep = order % s.paddedSize;
                bool isCenter = getFirstRep(s, rep) == order;
                record[0] = isCenter ? order | CENTER_BIT : record[0];
                for (size_t j = 0; j < record[1] && isCenter; j++) {
                    if (getFirstRep(s, record[2 + j]) == order) {
                        memberCount += assignMember(s, rep, record[2 + j], pairs);
                    }
                }
            }
            addStepPairs(s, pairs);
        }
    }

    // finish long chains of reps serially
    std::vector<std::pair<uint64_t, uint64_t *> > records;
    for (size_t i = 0; i < chunks.size(); i++) {
        for (uint64_t *record = chunks[i].words; record < chunks[i].words + chunks[i].size; record += 2 + record[1]) {
            records.push_back(std::make_pair(record[0] & ~CENTER_BIT, record));
        }
    }
    SORT_SERIAL(records.begin(), records.end());
    std::vector<ClusterPair> pairs;
    bool isFree = false;
    for (size_t i = 0; i < records.size(); i++) {
        uint64_t order = records[i].first;
        uint64_t rep = order % s.paddedSize;
        const uint64_t *record = records[i].second;
        if (i == 0 || order != records[i - 1].first) {
            isFree = order != record[0] || s.covered(rep) == false;
        }
        for (size_t j = 0; j < record[1] && isFree; j++) {
            memberCount += assignMember(s, rep, record[2 + j], pairs);
        }
    }
    addStepPairs(s, pairs);
    s.clusteredMembers += memberCount;
}

static uint128 getSetOrder(const uint64_t *set) {
    return static_cast<uint128>(set[1]) << 64 | set[0];
}

// order by rep or by set size
static ClusterSet *sortRecords(const std::vector<AcceptedChunk> &chunks, size_t words, bool isByRep, size_t &count) {
    // a record has at least one member
    ClusterSet *records = new(std::nothrow) ClusterSet[words / 3];
    Util::checkAllocation(records, "Can not allocate set record memory in Align2Clust");
    count = 0;
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < chunks.size(); i++) {
        std::vector<ClusterSet> chunkRecords;
        for (uint64_t *record = chunks[i].words; record < chunks[i].words + chunks[i].size; record += 2 + record[1]) {
            chunkRecords.push_back({ isByRep ? record[0] : getSetOrder(record), record });
        }
        std::copy(chunkRecords.begin(), chunkRecords.end(), records + __sync_fetch_and_add(&count, chunkRecords.size()));
    }
    SORT_PARALLEL(records, records + count);
    return records;
}

// moves sets of one size class to it
static void addSets(NodeState &s, std::vector<uint64_t> &sets) {
    if (sets.empty()) {
        return;
    }
    AcceptedChunk chunk = { new(std::nothrow) uint64_t[sets.size()], sets.size() };
    Util::checkAllocation(chunk.words, "Can not allocate set memory in Align2Clust");
    std::copy(sets.begin(), sets.end(), chunk.words);
    SetClass &setClass = s.setClasses[MathUtil::getBitWidth(sets[1])];
    sets.clear();
#pragma omp critical (chunks)
    {
        setClass.chunks.push_back(chunk);
        setClass.wordCount += chunk.size;
        s.setsMemory += chunk.size * sizeof(uint64_t);
    }
}

static void freeSets(std::vector<AcceptedChunk> &chunks) {
    for (size_t i = 0; i < chunks.size(); i++) {
        delete[] chunks[i].words;
    }
}

// false if empty or below minOrder
static bool trimSet(NodeState &s, uint64_t *set, uint128 minOrder, std::vector<std::vector<uint64_t> > &classSets) {
    size_t count = 0;
    bool isRepAssigned = s.assigned(set[0]);
    for (size_t i = 0; i < set[1] && isRepAssigned == false; i++) {
        if (s.assigned(set[2 + i]) == false) {
            set[2 + count++] = set[2 + i];
        }
    }
    set[1] = count;
    if (count == 0 || getSetOrder(set) >= minOrder) {
        return count > 0;
    }
    std::vector<uint64_t> &sets = classSets[MathUtil::getBitWidth(count)];
    sets.insert(sets.end(), set, set + 2 + count);
    if (sets.size() >= CHUNK_WORDS) {
        addSets(s, sets);
    }
    return false;
}

// writes the largest class in sorted blocks
static void writeSetBlocks(NodeState &s) {
    unsigned int largest = 0;
    for (unsigned int i = 1; i < s.setClasses.size(); i++) {
        largest = (s.setClasses[i].wordCount > s.setClasses[largest].wordCount) ? i : largest;
    }
    SetClass &setClass = s.setClasses[largest];
    std::string name = s.setsName + "." + SSTR(largest);
    if (setClass.fd < 0) {
        setClass.fd = FileUtil::createTmpFd(name);
    }
    size_t setCount;
    ClusterSet *sets = sortRecords(setClass.chunks, setClass.wordCount, false, setCount);
    // about CHUNK_WORDS words per block
    size_t blockSets = std::max(CHUNK_WORDS >> largest, static_cast<size_t>(1));
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t begin = 0; begin < setCount; begin += blockSets) {
        size_t end = std::min(setCount, begin + blockSets);
        std::vector<uint64_t> words;
        for (size_t i = begin; i < end; i++) {
            words.insert(words.end(), sets[i].words, sets[i].words + 2 + sets[i].words[1]);
        }
        SetBlock block = { sets[end - 1].order, __sync_fetch_and_add(&setClass.fileWordCount, words.size()), words.size() };
        FileUtil::pwriteAll(setClass.fd, name.c_str(), reinterpret_cast<const char *>(words.data()), words.size() * sizeof(uint64_t), block.offset * sizeof(uint64_t));
#pragma omp critical (chunks)
        setClass.blocks.push(block);
    }
    delete[] sets;
    freeSets(setClass.chunks);
    setClass.chunks.clear();
    s.setsMemory -= setClass.wordCount * sizeof(uint64_t);
    setClass.wordCount = 0;
}

// deferred passes log the record index
static DBKeyType getLogKey(const NodeState &s, const Fetch &fetch, DBKeyType rep) {
    if (isDeferredPass(s, fetch.orderBase) == false) {
        return rep;
    }
    return std::lower_bound(s.repToRecord.begin(), s.repToRecord.end(), std::make_pair(rep, static_cast<DBKeyType>(0)))->second;
}

// joins the unassigned members of each rep
static void buildSets(NodeState &s, uint64_t doneOrder) {
    std::vector<AcceptedChunk> chunks;
    size_t words = splitLogs(s, doneOrder, chunks);
    size_t recordCount;
    ClusterSet *records = sortRecords(chunks, words, true, recordCount);
#pragma omp parallel
    {
        std::vector<std::vector<uint64_t> > classSets(s.setClasses.size());
        std::vector<uint64_t> set;
#pragma omp for schedule(dynamic, 1000)
        for (size_t i = 0; i < recordCount; i++) {
            if (i > 0 && records[i].order == records[i - 1].order) {
                continue;
            }
            uint64_t order = records[i].words[0];
            uint64_t rep = isDeferredPass(s, order) ? s.deferredRecords[order % s.paddedSize].rep : order % s.paddedSize;
            set.assign(2, rep);
            for (size_t j = i; j < recordCount && records[j].order == records[i].order; j++) {
                set.insert(set.end(), records[j].words + 2, records[j].words + 2 + records[j].words[1]);
            }
            set[1] = set.size() - 2;
            trimSet(s, set.data(), ~static_cast<uint128>(0), classSets);
        }
        for (size_t i = 0; i < classSets.size(); i++) {
            addSets(s, classSets[i]);
        }
    }
    delete[] records;
}

// smaller for larger sets, ties by rep
static uint64_t getClassOrder(const NodeState &s, const uint64_t *set) {
    return ((static_cast<uint64_t>(1) << s.setClassIdx) - 1 - set[1]) << MathUtil::getBitWidth(s.dbSize) | (s.dbSize - set[0]);
}

// same result as one set after the other
static void clusterSets(NodeState &s, size_t minSetSize) {
    SetClass &setClass = s.setClasses[s.setClassIdx];
    std::string name = s.setsName + "." + SSTR(s.setClassIdx);
    uint128 minOrder = static_cast<uint128>(std::max(static_cast<size_t>(1) << (s.setClassIdx - 1), minSetSize)) << 64;
    std::vector<SetBlock> blocks;
    for (size_t words = 0; setClass.blocks.empty() == false && setClass.blocks.top().order >= minOrder && words <= s.setsMemoryLimit / 4 / sizeof(uint64_t); words += blocks.back().size) {
        blocks.push_back(setClass.blocks.top());
        setClass.blocks.pop();
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < blocks.size(); i++) {
        std::vector<uint64_t> sets(blocks[i].size);
        FileUtil::preadAll(setClass.fd, name.c_str(), reinterpret_cast<char *>(sets.data()), sets.size() * sizeof(uint64_t), blocks[i].offset * sizeof(uint64_t));
        addSets(s, sets);
    }
    if (setClass.blocks.empty() == false) {
        minOrder = std::max(minOrder, setClass.blocks.top().order);
    }
    size_t words = setClass.wordCount;
    allocateStep(s, words);
    std::vector<AcceptedChunk> chunks;
    chunks.swap(setClass.chunks);
    s.setsMemory -= words * sizeof(uint64_t);
    setClass.wordCount = 0;

    size_t memberCount = 0;
    // on one node the step has one thread
    int rounds = (MMseqsNode::nodeCount > 1 && s.setClassIdx - 1 + MathUtil::getBitWidth(s.dbSize) < 64) ? CLUSTER_ROUNDS : 0;
    for (int round = 0; words > 0 && round < rounds; round++) {
        clearFirstReps(s, words);
        words = 0;
#pragma omp parallel reduction(+:words)
        {
            std::vector<std::vector<uint64_t> > classSets(s.setClasses.size());
#pragma omp for schedule(dynamic, 1)
            for (size_t i = 0; i < chunks.size(); i++) {
                size_t kept = 0;
                for (size_t pos = 0, end = 0; pos < chunks[i].size; pos = end) {
                    uint64_t *set = chunks[i].words + pos;
                    end = pos + 2 + set[1];
                    if (trimSet(s, set, minOrder, classSets)) {
                        uint64_t order = getClassOrder(s, set);
                        reserveKey(s, set[0], order);
                        for (size_t j = 0; j < set[1]; j++) {
                            reserveKey(s, set[2 + j], order);
                        }
                        size_t size = 2 + set[1];
                        if (kept < pos) {
                            std::copy(set, set + size, chunks[i].words + kept);
                        }
                        kept += size;
                    }
                }
                chunks[i].size = kept;
                words += kept;
            }
            for (size_t i = 0; i < classSets.size(); i++) {
                addSets(s, classSets[i]);
            }
        }
        // take sets that reserved all their keys
#pragma omp parallel for schedule(dynamic, 1) reduction(+:memberCount)
        for (size_t i = 0; i < chunks.size(); i++) {
            std::vector<ClusterPair> pairs;
            for (const uint64_t *set = chunks[i].words; set < chunks[i].words + chunks[i].size; set += 2 + set[1]) {
                uint64_t order = getClassOrder(s, set);
                bool isLargest = getFirstRep(s, set[0]) == order;
                for (size_t j = 0; j < set[1] && isLargest; j++) {
                    isLargest = getFirstRep(s, set[2 + j]) == order;
                }
                for (size_t j = 0; j < set[1] && isLargest; j++) {
                    memberCount += assignMember(s, set[0], set[2 + j], pairs);
                }
            }
            addStepPairs(s, pairs);
        }
    }

    // finish the remaining sets serially
    size_t setCount;
    ClusterSet *sets = sortRecords(chunks, words, false, setCount);
    std::priority_queue<ClusterSet> trimmedSets;
    std::vector<std::vector<uint64_t> > classSets(s.setClasses.size());
    while (setCount > 0 || trimmedSets.empty() == false) {
        ClusterSet set = (setCount > 0) ? sets[setCount - 1] : trimmedSets.top();
        if (trimmedSets.empty() == false && (setCount == 0 || set < trimmedSets.top())) {
            set = trimmedSets.top();
            trimmedSets.pop();
        } else {
            setCount--;
        }
        if (trimSet(s, set.words, minOrder, classSets) == false) {
            continue;
        }
        if (getSetOrder(set.words) < set.order) {
            set.order = getSetOrder(set.words);
            trimmedSets.push(set);
            continue;
        }
        std::vector<ClusterPair> pairs;
        for (size_t i = 0; i < set.words[1]; i++) {
            memberCount += assignMember(s, set.words[0], set.words[2 + i], pairs);
        }
        addStepPairs(s, pairs);
    }
    for (size_t i = 0; i < classSets.size(); i++) {
        addSets(s, classSets[i]);
    }
    delete[] sets;
    freeSets(chunks);
    s.clusteredMembers += memberCount;
    writeStepPairs(s, false);
}

static bool clusterAccepted(NodeState &s) {
    if (s.isClusteringDone) {
        return false;
    }
    bool hasRead = false;
    uint64_t doneOrder = s.endOrder;
    size_t readFiles = SIZE_MAX;
#pragma omp parallel for schedule(dynamic, 1) if (s.alignNodes > 1) reduction(||:hasRead) reduction(min:doneOrder, readFiles)
    for (unsigned int node = s.firstAlignNode; node < MMseqsNode::nodeCount; node++) {
        AcceptedLog &log = s.logs[node];
        if (MMseqsNode::nodeCount == 1) {
#pragma omp critical (fetch)
            {
                hasRead = s.queuedWords.empty() == false || s.queuedOrder != log.reader.order || s.isQueuedLast != log.reader.isLast;
                log.words.insert(log.words.end(), s.queuedWords.begin(), s.queuedWords.end());
                s.queuedWords.clear();
                log.reader.order = s.queuedOrder;
                log.reader.isLast = s.isQueuedLast;
            }
        }
        while ((log.words.size() - log.pos < s.maxFilePairs / s.alignNodes || log.words[log.pos] == log.reader.order) && MMseqsNode::nodeCount > 1
               && readPairFile(log.reader, log.words, true)) {
            hasRead = true;
        }
        doneOrder = std::min(doneOrder, log.reader.order);
        // limit the step unless one rep is larger
        size_t maxWords = s.maxFilePairs / 2 / s.alignNodes;
        if (s.classCount == 1 && log.words.size() - log.pos > maxWords) {
            size_t pos = log.pos;
            while (pos < log.words.size() && (pos + 2 + log.words[pos + 1] - log.pos <= maxWords || log.words[pos] == log.words[log.pos])) {
                pos += 2 + log.words[pos + 1];
            }
            doneOrder = (pos < log.words.size()) ? std::min(doneOrder, log.words[pos]) : doneOrder;
        }
        readFiles = std::min(readFiles, static_cast<size_t>(log.reader.readFiles));
    }
    for (; s.isRestartable == false && s.removedAssignedFiles < std::min(readFiles, s.assignedFiles); s.removedAssignedFiles++) {
        FileUtil::remove((s.assignedName + "." + SSTR(s.removedAssignedFiles)).c_str());
    }

    bool isSetCover = s.classCount > 1;
    size_t clusteredBefore = s.clusteredMembers;
    if (isSetCover) {
        buildSets(s, doneOrder);
    } else {
        clusterReps(s, doneOrder);
    }
    for (unsigned int node = s.firstAlignNode; node < MMseqsNode::nodeCount; node++) {
        AcceptedLog &log = s.logs[node];
        if (log.pos * 2 >= log.words.size()) {
            log.words.erase(log.words.begin(), log.words.begin() + log.pos);
            log.pos = 0;
        }
    }

    size_t maxSetSize = (isSetCover == false || doneOrder == s.endOrder) ? 0 : (static_cast<size_t>(1) << (s.classCount - doneOrder / s.paddedSize / s.swipePassCount));
    if (doneOrder < s.endOrder && isDeferredPass(s, doneOrder)) {
        // deferred records are sorted by target count
        const PrefRecord &record = s.deferredRecords[doneOrder % s.paddedSize];
        maxSetSize = std::max(static_cast<size_t>(1) << record.sizeClass, record.targetCount + 1);
    }
    // largest set first, ties by rep key
    while (isSetCover) {
        if (s.setsMemory > s.setsMemoryLimit) {
            writeSetBlocks(s);
            continue;
        }
        if (s.setClassIdx == 0 || (static_cast<size_t>(1) << (s.setClassIdx - 1)) < maxSetSize) {
            break;
        }
        SetClass &setClass = s.setClasses[s.setClassIdx];
        if (setClass.chunks.empty() == false || setClass.blocks.empty() == false) {
            clusterSets(s, maxSetSize);
            continue;
        }
        if (setClass.fd >= 0) {
            close(setClass.fd);
        }
        setClass = SetClass();
        s.setClassIdx--;
    }
    // sets that no unfinished set can exceed
    if (s.swipePassCount > 1 && s.setClassIdx > 0 && maxSetSize < std::min(s.maxSetSize, static_cast<size_t>(1) << s.setClassIdx)) {
        clusterSets(s, maxSetSize);
    }
    s.maxSetSize = maxSetSize;

    bool isLast = doneOrder == s.endOrder && (isSetCover == false || s.setClassIdx == 0);
    for (unsigned int node = s.firstAlignNode; node < MMseqsNode::nodeCount; node++) {
        isLast = isLast && s.logs[node].reader.isLast && s.logs[node].words.empty();
    }
    if (hasRead == false && s.clusteredMembers == clusteredBefore && isLast == false && doneOrder == s.clusteredOrder) {
        return false;
    }
    MMseqsNode::printProgress(s.progress, s.clusteredOrder, doneOrder, s.endOrder);
    s.clusteredOrder = doneOrder;
    writeStepPairs(s, isLast);
    if (isLast) {
        __atomic_store_n(&s.isClusteringDone, true, __ATOMIC_RELEASE);
    }
    return true;
}

static void publishServedProgress(NodeState &s) {
    std::string content;
    for (unsigned int node = s.firstAlignNode; node < MMseqsNode::nodeCount; node++) {
        const std::vector<ServedPart> &parts = s.nodeRequests[node].parts;
        for (size_t i = 0; i < parts.size(); i++) {
            const ServedPart &part = parts[i];
            content += SSTR(part.requestNode) + "\t" + SSTR(part.request) + "\t" + SSTR(part.number) + "\t" + SSTR(part.file) + "\t" + SSTR(part.fileSize) + "\t"
                       + SSTR(part.offset) + "\t" + SSTR(part.size) + "\t" + SSTR(part.keyCount) + "\n";
        }
    }
    s.nodeRequests[MMseqsNode::rank].servedProgress.publish(content);
    s.isServedProgressChanged = false;
}

static int tryOpenSequenceFile(const std::string &file, size_t size, uint64_t number, time_t &failedSince, unsigned int &failedAttempts) {
    size_t observedSize;
    uint64_t observedFileNumber;
    int error;
    int fd = MMseqsNode::tryOpenExchangeFile(file, MMseqsNode::EXCHANGE_FILE_HEADER_SIZE + size, number, observedSize, observedFileNumber, error);
    if (fd >= 0) {
        failedAttempts = 0;
    } else if ((error != 0 && error != ENOENT && FileUtil::isTransientError(error) == false) || FileUtil::hasFailedTooLong(failedSince, failedAttempts)) {
        Debug(Debug::ERROR) << "Cannot open " << file
                            << MMseqsNode::describeExchangeFile(MMseqsNode::EXCHANGE_FILE_HEADER_SIZE + size, observedSize, number, observedFileNumber, error) << "\n";
        EXIT(EXIT_FAILURE);
    }
    return fd;
}

static bool packServedFile(NodeState &s) {
    if (s.isServingDone) {
        return false;
    }
    std::vector<ServedPart> finishedFiles;
    std::vector<std::string> objectKeys;
    std::string content;
    bool isDone = true;
    size_t waitingFiles;
    for (unsigned int node = s.firstAlignNode; node < MMseqsNode::nodeCount; node++) {
        NodeRequests &nodeRequests = s.nodeRequests[node];
        if (node == MMseqsNode::rank || nodeRequests.isDone) {
            continue;
        }
        isDone = false;
        if (s.isProgressDue(nodeRequests.nextRead) == false || nodeRequests.progress.read(content) == false || content.empty()) {
            continue;
        }
        const char *line = content.c_str();
        std::vector<size_t> row;
        line = parseNumbers(line, row);
        size_t requestCount = row[0];
        size_t receivedCount = row[1];
        bool isLast = row[2] != 0;
        while (*line != '\0') {
            line = parseNumbers(line, row);
            if (row[0] >= nodeRequests.nextRequest) {
                nodeRequests.requests.push_back({ row[0], row[1], row[2 + MMseqsNode::rank], row[3 + MMseqsNode::rank], false, std::vector<DBKeyType>(), 0, 0 });
                nodeRequests.nextRequest = row[0] + 1;
            }
        }
        if (receivedCount > nodeRequests.receivedCount) {
#pragma omp critical (served)
            {
                size_t kept = 0;
                for (size_t i = 0; i < nodeRequests.parts.size(); i++) {
                    if (nodeRequests.parts[i].request >= receivedCount) {
                        nodeRequests.parts[kept++] = nodeRequests.parts[i];
                    } else if (--s.filePartCounts[nodeRequests.parts[i].file] == 0) {
                        finishedFiles.push_back(nodeRequests.parts[i]);
                    }
                }
                s.isServedProgressChanged = s.isServedProgressChanged || kept < nodeRequests.parts.size();
                nodeRequests.parts.resize(kept);
            }
            nodeRequests.receivedCount = receivedCount;
            while (nodeRequests.requests.empty() == false && nodeRequests.requests.front().number < receivedCount) {
                nodeRequests.requests.pop_front();
            }
        }
        nodeRequests.isDone = isLast && receivedCount == requestCount;
    }
    for (size_t i = 0; i < finishedFiles.size(); i++) {
        std::string file = s.clu + "_served_sequences/" + SSTR(MMseqsNode::rank) + "." + SSTR(finishedFiles[i].file);
        if (S3Client::isEnabled()) {
            S3Client::addSegmentObjectKeys(objectKeys, file, finishedFiles[i].fileSize);
        } else {
            FileUtil::remove(file.c_str());
        }
    }
#pragma omp critical (served)
    {
        s.finishedObjectKeys.insert(s.finishedObjectKeys.end(), objectKeys.begin(), objectKeys.end());
        waitingFiles = s.packedFiles - s.filePartCounts.size();
        if (waitingFiles == 0 && s.isServedProgressChanged) {
            publishServedProgress(s);
        }
    }
    if (isDone) {
        if (waitingFiles == 0) {
            __atomic_store_n(&s.isServingDone, true, __ATOMIC_RELEASE);
            __sync_fetch_and_add(&s.notifyCount, 1);
        }
        return false;
    }
    if (waitingFiles == 2) {
        return false;
    }

    ServedBuffer &buffer = s.servedBuffers[s.packedFiles % 2];
    buffer.size = 0;
    buffer.parts.clear();
    size_t entrySize = 0;
    std::vector<DBKeyType> keys;
    std::vector<DBKeyType> loadKeys;
    PinnedEntries loaded;
    std::vector<size_t> objectBlocks;
    std::vector<char *> copies;
    std::vector<size_t> packedOffsets;
    std::vector<std::vector<size_t> > rawEntries;
    bool isFull = false;
    const size_t firstRequestNode = s.nextRequestNode;
    for (unsigned int i = 0; i < s.alignNodes && isFull == false && entrySize < s.servedFileSize; i++) {
        unsigned int node = s.firstAlignNode + (firstRequestNode + i) % s.alignNodes;
        NodeRequests &nodeRequests = s.nodeRequests[node];
        while (nodeRequests.requests.empty() == false && nodeRequests.requests.front().isLoaded && nodeRequests.requests.front().nextKey == nodeRequests.requests.front().keys.size()) {
            nodeRequests.requests.pop_front();
        }
        for (size_t r = 0; r < nodeRequests.requests.size() && entrySize < s.servedFileSize; r++) {
            ServedRequest &request = nodeRequests.requests[r];
            if (request.isLoaded == false) {
                request.isLoaded = true;
                if (request.sectionBegin < request.sectionEnd) {
                    std::string file = s.clu + "_sequence_requests/" + SSTR(node) + "." + SSTR(request.number);
                    int fd = tryOpenSequenceFile(file, request.size, request.number, nodeRequests.failedSince, nodeRequests.failedAttempts);
                    if (fd < 0) {
                        request.isLoaded = false;
                        break;
                    }
                    std::vector<char> section(request.sectionEnd - request.sectionBegin);
                    FileUtil::preadAll(fd, file.c_str(), section.data(), section.size(), MMseqsNode::EXCHANGE_FILE_HEADER_SIZE + request.sectionBegin);
                    close(fd);
                    DBKeyType key = 0;
                    for (const char *data = section.data(); data < section.data() + section.size();) {
                        key += Util::getVarint(data);
                        request.keys.push_back(key);
                    }
                }
                if (request.keys.empty()) {
                    continue;
                }
            }

            // the next files take the rest
            size_t requestedKeys = std::min(request.keys.size() - request.nextKey, s.servedFileSize / 64 + 1);
            size_t lengthChunks = std::min(static_cast<size_t>(s.par.threads), requestedKeys / 1024 + 1);
            s.servedLengths.resize(requestedKeys);
            __sync_fetch_and_add(&s.waitingFetchTasks, lengthChunks);
#pragma omp taskloop grainsize(1) shared(s, request)
            for (size_t chunk = 0; chunk < lengthChunks; chunk++) {
                __sync_fetch_and_sub(&s.waitingFetchTasks, 1);
                size_t range = SIZE_MAX;
                for (size_t i = requestedKeys * chunk / lengthChunks; i < requestedKeys * (chunk + 1) / lengthChunks; i++) {
                    DBKeyType key = request.keys[request.nextKey + i];
                    s.servedLengths[i] = s.covered(key) ? 0 : s.seqDbr.getSeqLenFromRange(range, key) + 2;
                }
            }

            keys.clear();
            packedOffsets.assign(1, 0);
            char *bitmap = buffer.data + buffer.size;
            size_t partSize = 0;
            size_t partKeys = 0;
            for (; partKeys < requestedKeys && entrySize + partSize < s.servedFileSize; partKeys++) {
                size_t len = s.servedLengths[partKeys];
                size_t packedSize = getPackedSize(len);
                // every entry may need its raw size too
                if (buffer.size + partKeys / 8 + 1 + packedOffsets.back() + partSize + packedSize + len > s.servedBufferSize()) {
                    break;
                }
                if (partKeys % 8 == 0) {
                    bitmap[partKeys / 8] = static_cast<char>(0xFF);
                }
                if (len > 0) {
                    bitmap[partKeys / 8] &= ~(1 << (partKeys % 8));
                    partSize += len;
                    keys.push_back(request.keys[request.nextKey + partKeys]);
                    packedOffsets.push_back(packedOffsets.back() + packedSize);
                }
            }
            if (partKeys == 0) {
                isFull = true;
                break;
            }
            ServedPart part = { node, request.number, request.nextPart++, s.packedFiles, 0, buffer.size, 0, partKeys };
            char *packed = bitmap + (partKeys + 7) / 8 + packedOffsets.back();
            size_t range = SIZE_MAX;
            for (size_t begin = 0, end = 0; begin < keys.size(); begin = end) {
                loadKeys.clear();
                for (size_t loadSize = 0; end < keys.size() && (end == begin || loadSize < s.fetchSize); end++) {
                    loadSize += s.seqDbr.getSeqLenFromRange(range, keys[end]) + 2 + 2 * Util::getPageSize();
                    loadKeys.push_back(keys[end]);
                }
#pragma omp critical (reader)
                {
                    limitObjectBlocks(s, loadKeys, objectBlocks);
                    end = begin + loadKeys.size();
                    s.seqDbr.loadData(loadKeys, 0);
                    pinEntries(s, loadKeys, loaded);
                    size_t stagedSize = 0;
                    for (size_t i = 0; i < loaded.misses.size(); i++) {
                        stagedSize += s.seqDbr.getSeqLenFromRange(range, loadKeys[loaded.misses[i]]) + 2;
                    }
                    s.servedStaged.resize(std::max(s.servedStaged.size(), stagedSize));
                    copies.resize(loaded.misses.size());
                    for (size_t i = 0, offset = 0; i < copies.size(); i++) {
                        copies[i] = s.servedStaged.data() + offset;
                        offset += s.seqDbr.getSeqLenFromRange(range, loadKeys[loaded.misses[i]]) + 2;
                    }
                    copyMisses(s, loadKeys, copies, loaded);
                    copyObjectBlocks(s, s.seqDbr, s.pref.batch, objectBlocks);
                }
                size_t count = end - begin;
                size_t chunks = std::min(static_cast<size_t>(s.par.threads), count / 1024 + 1);
                rawEntries.assign(chunks, std::vector<size_t>());
                __sync_fetch_and_add(&s.waitingFetchTasks, chunks);
#pragma omp taskloop grainsize(1) shared(s, keys, loaded, packedOffsets, bitmap, rawEntries)
                for (size_t chunk = 0; chunk < chunks; chunk++) {
                    __sync_fetch_and_sub(&s.waitingFetchTasks, 1);
                    char *packedEntries = bitmap + (partKeys + 7) / 8;
                    size_t chunkRange = SIZE_MAX;
                    for (size_t i = begin + count * chunk / chunks; i < begin + count * (chunk + 1) / chunks; i++) {
                        size_t len = s.seqDbr.getSeqLenFromRange(chunkRange, keys[i]) + 2;
                        if (packEntry(loaded.data[i - begin], len, packedEntries + packedOffsets[i]) == false) {
                            packedEntries[packedOffsets[i]] = RAW_ENTRY;
                            rawEntries[chunk].push_back(i);
                        }
                    }
                }
                for (size_t chunk = 0; chunk < chunks; chunk++) {
                    for (size_t i = 0; i < rawEntries[chunk].size(); i++) {
                        size_t len = s.seqDbr.getSeqLenFromRange(range, keys[rawEntries[chunk][i]]) + 2;
                        memcpy(packed, loaded.data[rawEntries[chunk][i] - begin], len);
                        packed += len;
                    }
                }
                unpinEntries(s, loaded);
            }
            request.nextKey += partKeys;
            part.size = packed - bitmap;
            buffer.size += part.size;
            buffer.parts.push_back(part);
            entrySize += partSize;
            if (request.nextKey < request.keys.size()) {
                s.nextRequestNode = (node - s.firstAlignNode + 1) % s.alignNodes;
                break;
            }
        }
    }
    if (buffer.parts.empty()) {
        return false;
    }
    for (size_t i = 0; i < buffer.parts.size(); i++) {
        buffer.parts[i].fileSize = buffer.size;
    }
    __sync_fetch_and_add(&s.packedFiles, 1);
    __sync_fetch_and_add(&s.notifyCount, 1);
    return true;
}

static bool writeServedFile(NodeState &s) {
    const size_t file = s.filePartCounts.size();
    if (file == __sync_fetch_and_add(&s.packedFiles, 0)) {
        return false;
    }
    ServedBuffer &buffer = s.servedBuffers[file % 2];
    std::string fileName = s.clu + "_served_sequences/" + SSTR(MMseqsNode::rank) + "." + SSTR(file);
    if (S3Client::isEnabled()) {
        size_t segments = (buffer.size + S3Client::SEGMENT_SIZE - 1) / S3Client::SEGMENT_SIZE;
        __sync_fetch_and_add(&s.waitingFetchTasks, segments);
#pragma omp taskloop grainsize(1) shared(s, buffer, fileName)
        for (size_t segment = 0; segment < segments; segment++) {
            __sync_fetch_and_sub(&s.waitingFetchTasks, 1);
            const size_t offset = segment * S3Client::SEGMENT_SIZE;
            S3Client::writeSegment(fileName, buffer.data + offset, std::min(S3Client::SEGMENT_SIZE, buffer.size - offset), segment);
        }
    } else {
        MMseqsNode::writeExchangeFile(fileName, file, buffer.data, buffer.size, "", std::vector<uint64_t>());
    }
#pragma omp critical (served)
    {
        for (size_t i = 0; i < buffer.parts.size(); i++) {
            s.nodeRequests[buffer.parts[i].requestNode].parts.push_back(buffer.parts[i]);
        }
        s.filePartCounts.push_back(buffer.parts.size());
        publishServedProgress(s);
    }
    __sync_fetch_and_add(&s.notifyCount, 1);
    return true;
}

static Fetch *findRequestFetch(NodeState &s, size_t request, unsigned int node) {
    Fetch *fetch = NULL;
#pragma omp critical (fetch)
    {
        for (size_t i = 0; i < 2 * s.fetchMemberChecks.size(); i++) {
            Fetch &memberFetch = s.fetchMemberChecks[i / 2].memberFetches[i % 2];
            if (memberFetch.state == Fetch::REQUESTED && memberFetch.request == request) {
                fetch = &memberFetch;
            }
        }
        for (size_t i = 0; i < s.fetches.size(); i++) {
            if (s.fetches[i].state == Fetch::REQUESTED && s.fetches[i].request == request) {
                fetch = &s.fetches[i];
            }
        }
        // the fetch stays requested until its parts arrive
        if (fetch != NULL && fetch->receivedKeys[node] == fetch->nodeKeys[node].size()) {
            fetch = NULL;
        }
    }
    return fetch;
}

static bool receiveSequences(NodeState &s) {
    std::string content;
    std::vector<size_t> row;
    std::vector<size_t> packedOffsets;
    std::vector<std::vector<size_t> > rawEntries;
    // ready parts up to one fetch size
    std::vector<ReceivedPart> parts;
    size_t partsSize = 0;
    // objects have no exchange header
    const bool isInS3 = S3Client::isEnabled();
    for (unsigned int node = s.firstAlignNode; node < MMseqsNode::nodeCount; node++) {
        NodeRequests &served = s.nodeRequests[node];
        if (__sync_fetch_and_add(&served.waitingKeys, 0) == 0 || s.isProgressDue(served.nextServedRead) == false || served.servedProgress.read(content) == false) {
            continue;
        }
        for (const char *line = content.c_str(); *line != '\0';) {
            line = parseNumbers(line, row);
            const ServedPart part = { row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7] };
            if (part.requestNode != MMseqsNode::rank) {
                continue;
            }
            Fetch *fetch = findRequestFetch(s, part.request, node);
            if (fetch == NULL || part.number != fetch->nextParts[node]) {
                continue;
            }
            if (parts.empty() == false && partsSize + part.size > s.fetchSize) {
                break;
            }
            std::string file = s.clu + "_served_sequences/" + SSTR(node) + "." + SSTR(part.file);
            int fd = isInS3 ? S3Client::OBJECT_FD : tryOpenSequenceFile(file, part.fileSize, part.file, served.servedFailedSince, served.servedFailedAttempts);
            if (fd == -1) {
                break;
            }
            parts.push_back({ node, fetch, file, fd, (isInS3 ? 0 : MMseqsNode::EXCHANGE_FILE_HEADER_SIZE) + part.offset, part.size, part.keyCount, partsSize });
            fetch->nextParts[node]++;
            partsSize += part.size;
        }
    }
    if (parts.empty()) {
        return false;
    }

    // read the parts in request size pieces at once
    s.partData.resize(std::max(s.partData.size(), partsSize));
    std::vector<size_t> pieceOffsets(1, 0);
    for (size_t i = 0; i < parts.size(); i++) {
        pieceOffsets.push_back(pieceOffsets.back() + (parts[i].size + BatchReader::MAX_READ_REQUEST_SIZE - 1) / BatchReader::MAX_READ_REQUEST_SIZE);
    }
    __sync_fetch_and_add(&s.waitingFetchTasks, pieceOffsets.back());
#pragma omp taskloop grainsize(1) shared(s, parts, pieceOffsets)
    for (size_t piece = 0; piece < pieceOffsets.back(); piece++) {
        __sync_fetch_and_sub(&s.waitingFetchTasks, 1);
        size_t i = std::upper_bound(pieceOffsets.begin(), pieceOffsets.end(), piece) - pieceOffsets.begin() - 1;
        const ReceivedPart &part = parts[i];
        size_t offset = (piece - pieceOffsets[i]) * BatchReader::MAX_READ_REQUEST_SIZE;
        FileUtil::preadAll(part.fd, part.file.c_str(), s.partData.data() + part.dataOffset + offset, std::min(BatchReader::MAX_READ_REQUEST_SIZE, part.size - offset), part.fileOffset + offset);
    }

    for (size_t p = 0; p < parts.size(); p++) {
        close(parts[p].fd);
        unsigned int node = parts[p].node;
        Fetch *fetch = parts[p].fetch;
        const size_t *keys = fetch->nodeKeys[node].data() + fetch->receivedKeys[node];
        size_t keyCount = parts[p].keyCount;
        const char *bitmap = s.partData.data() + parts[p].dataOffset;
        const char *packed = bitmap + (keyCount + 7) / 8;
        packedOffsets.assign(keyCount + 1, 0);
        for (size_t k = 0; k < keyCount; k++) {
            bool isAssigned = (bitmap[k / 8] >> (k % 8)) & 1;
            packedOffsets[k + 1] = packedOffsets[k] + (isAssigned ? 0 : getPackedSize(fetch->offsets[keys[k] + 1] - fetch->offsets[keys[k]]));
        }
        size_t batches = std::min(static_cast<size_t>(s.par.threads), keyCount / 1024 + 1);
        rawEntries.assign(batches, std::vector<size_t>());
        __sync_fetch_and_add(&s.waitingFetchTasks, batches);
#pragma omp taskloop grainsize(1) shared(s, fetch, keys, bitmap, packed, packedOffsets, rawEntries)
        for (size_t batch = 0; batch < batches; batch++) {
            __sync_fetch_and_sub(&s.waitingFetchTasks, 1);
            for (size_t k = keyCount * batch / batches; k < keyCount * (batch + 1) / batches; k++) {
                size_t idx = keys[k];
                if ((bitmap[k / 8] >> (k % 8)) & 1) {
                    fetch->isAssigned[idx] = 1;
                } else if ((packed[packedOffsets[k]] & 31) == RAW_ENTRY) {
                    rawEntries[batch].push_back(k);
                } else {
                    unpackEntry(packed + packedOffsets[k], fetch->offsets[idx + 1] - fetch->offsets[idx], fetch->data + fetch->offsets[idx]);
                }
            }
        }
        const char *raw = packed + packedOffsets[keyCount];
        for (size_t batch = 0; batch < batches; batch++) {
            for (size_t i = 0; i < rawEntries[batch].size(); i++) {
                size_t idx = keys[rawEntries[batch][i]];
                memcpy(fetch->data + fetch->offsets[idx], raw, fetch->offsets[idx + 1] - fetch->offsets[idx]);
                raw += fetch->offsets[idx + 1] - fetch->offsets[idx];
            }
        }
        fetch->receivedKeys[node] += keyCount;
        __sync_fetch_and_sub(&s.nodeRequests[node].waitingKeys, keyCount);
        if (fetch->receivedKeys[node] == fetch->nodeKeys[node].size() && __sync_sub_and_fetch(&fetch->missingNodes, 1) == 0) {
            finishFetch(s, *fetch);
        }
    }
    return true;
}

static size_t unpackReps(NodeState &s, Fetch &fetch, RepSegment &segment) {
    const std::vector<size_t> &keys = fetch.nodeKeys[(segment.node == MMseqsNode::rank) ? MMseqsNode::nodeCount : segment.node];
    const size_t firstKey = std::lower_bound(fetch.keys.begin(), fetch.keys.end(), segment.firstKey) - fetch.keys.begin();
    const size_t begin = std::lower_bound(keys.begin(), keys.end(), firstKey) - keys.begin();
    size_t end = begin;
    size_t range = SIZE_MAX;
    for (; end < keys.size() && fetch.keys[keys[end]] <= segment.lastKey; end++) {
        const DBKeyType rep = fetch.keys[keys[end]];
        // the next fetch can need the current rep again
        while (segment.key < rep) {
            const size_t len = s.seqDbr.getSeqLenFromRange(range, segment.key) + 2;
            segment.entry += ((*segment.entry & 31) == RAW_ENTRY) ? len + 1 : getPackedSize(len);
            segment.key += Util::getVarint(segment.entry);
        }
        if (segment.key != rep) {
            break;
        }
        char *data = fetch.data + fetch.offsets[keys[end]];
        const size_t len = fetch.offsets[keys[end] + 1] - fetch.offsets[keys[end]];
        if ((*segment.entry & 31) == RAW_ENTRY) {
            memcpy(data, segment.entry + 1, len);
        } else {
            unpackEntry(segment.entry, len, data);
        }
    }
    return end - begin;
}

// the fetches take the reps in key order
static bool receiveReps(NodeState &s) {
    Fetch *fetch = NULL;
#pragma omp critical (fetch)
    for (size_t i = 0; i < s.fetches.size(); i++) {
        if (s.fetches[i].state == Fetch::REQUESTED && s.fetches[i].number == s.receivedCount) {
            fetch = &s.fetches[i];
        }
    }
    if (fetch == NULL) {
        return false;
    }
    size_t missingKeys = fetch->keys.size() - fetch->nodeKeys[MMseqsNode::rank].size();
    RepSegment last = {};
    last.batch = fetch->orderBase / s.paddedSize;
    last.firstKey = fetch->records[fetch->recordOffsets.back()];
    const size_t segmentEnd = std::upper_bound(s.repSegments.begin(), s.repSegments.end(), last) - s.repSegments.begin();
    for (size_t begin = s.firstSegment, end = begin; begin < segmentEnd; begin = end) {
        // read the next segments while these are unpacked
        while (begin == s.readSegments) {
            std::vector<BatchReader::ReadRequest> readRequests;
            for (; readRequests.size() < s.segmentsPerRead && s.requestedSegments < s.repSegments.size() && s.freeSegments.empty() == false; s.requestedSegments++) {
                RepSegment &segment = s.repSegments[s.requestedSegments];
                segment.data = s.freeSegments.back();
                segment.entry = segment.data;
                segment.key = segment.firstKey;
                s.freeSegments.pop_back();
                readRequests.push_back({ s.group.segmentFds[segment.node], s.group.segmentFiles[segment.node].c_str(), segment.data, segment.number * S3Client::SEGMENT_SIZE, segment.size, segment.size });
            }
            // waits for the segments this reader has read before
            s.segmentReaders[s.nextSegmentReader]->readAsync(readRequests);
            s.readSegments = s.segmentReadEnds[s.nextSegmentReader];
            s.segmentReadEnds[s.nextSegmentReader] = s.requestedSegments;
            s.nextSegmentReader = (s.nextSegmentReader + 1) % SEGMENT_READERS;
        }
        end = std::min(segmentEnd, s.readSegments);
        __sync_fetch_and_add(&s.waitingFetchTasks, end - begin);
#pragma omp taskloop grainsize(1) shared(s, fetch, last, missingKeys)
        for (size_t i = begin; i < end; i++) {
            __sync_fetch_and_sub(&s.waitingFetchTasks, 1);
            if (s.repSegments[i].data != NULL && s.repSegments[i].batch == last.batch) {
                __sync_fetch_and_sub(&missingKeys, unpackReps(s, *fetch, s.repSegments[i]));
            }
        }
        for (size_t i = begin; i < end; i++) {
            RepSegment &segment = s.repSegments[i];
            if (segment.data != NULL && (segment.batch < last.batch || segment.lastKey < last.firstKey)) {
                s.freeSegments.push_back(segment.data);
                segment.data = NULL;
            }
        }
        while (s.firstSegment < end && s.repSegments[s.firstSegment].data == NULL) {
            s.firstSegment++;
        }
    }
    if (missingKeys > 0) {
        Debug(Debug::ERROR) << "Cannot find " << missingKeys << " representatives in " << s.group.name << "\n";
        EXIT(EXIT_FAILURE);
    }
    s.receivedCount++;
    if (__sync_sub_and_fetch(&fetch->missingNodes, 1) == 0) {
        finishFetch(s, *fetch);
    }
    return true;
}

static Fetch *buildNextFetch(NodeState &s) {
    bool isPrefRead;
    Fetch *fetch = NULL;
#pragma omp critical (fetch)
    {
        isPrefRead = s.isPrefRead;
        for (size_t i = 0; i < s.fetches.size() && isPrefRead == false; i++) {
            if (s.fetches[i].state == Fetch::FREE) {
                fetch = &s.fetches[i];
            }
        }
    }
    if (fetch == NULL) {
        return NULL;
    }
    bool isBuilt = buildFetch(s, *fetch, isPrefRead);
    fetch->number = s.builtFetches;
#pragma omp critical (fetch)
    {
        fetch->state = isBuilt ? Fetch::BUILT : Fetch::FREE;
        s.builtFetches += isBuilt;
        s.isPrefRead = isPrefRead;
    }
    if (isBuilt == false && isPrefRead) {
        __sync_fetch_and_add(&s.notifyCount, 1);
    }
    return isBuilt ? fetch : NULL;
}

static void openLocalCopies(NodeState &s, const std::string &localDb) {
    if (FileUtil::directoryExists(s.localDir.c_str()) == false && FileUtil::makeDir(s.localDir.c_str()) == false) {
        Debug(Debug::ERROR) << "Cannot create " << s.localDir << "\n";
        EXIT(EXIT_FAILURE);
    }
    for (size_t i = 0; i < s.dataFiles.size(); i++) {
        s.localCopies.push_back(localDb + s.dataFiles[i].substr(s.par.db1.size()));
        size_t fileSize;
        s.sourceFds.push_back(S3Client::openFile(s.dataFiles[i], O_RDONLY, &fileSize));
        s.copyFds.push_back(FileUtil::openFd(s.localCopies[i], O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC));
        int failed = (s.copyFds[i] < 0) ? -1 : ftruncate(s.copyFds[i], fileSize);
        // retry below the file size limit
        for (size_t size = fileSize / 2; failed != 0 && errno == EFBIG; size /= 2) {
            failed = ftruncate(s.copyFds[i], size);
        }
        if (failed != 0) {
            Debug(Debug::ERROR) << "Cannot create " << s.localCopies[i] << " for " << s.dataFiles[i] << " with " << fileSize << " bytes: " << strerror(errno) << "\n";
            EXIT(EXIT_FAILURE);
        }
        int directFd = -1;
#ifdef O_DIRECT
        directFd = FileUtil::openFd(s.localCopies[i], O_WRONLY | O_CLOEXEC | O_DIRECT);
#endif
        s.directCopyFds.push_back((directFd < 0) ? s.copyFds[i] : directFd);
    }
    s.seqDbr.openLocalDataFiles(localDb);
    if (s.sendDbr != NULL) {
        s.sendDbr->openLocalDataFiles(localDb);
    }
    // a killed run leaves no copy
    for (size_t i = 0; i < s.localCopies.size(); i++) {
        FileUtil::remove(s.localCopies[i].c_str());
    }
    rmdir(s.localDir.c_str());
}

static void reserveLocalBlocks(NodeState &s) {
    const Parameters &par = s.par;
    const bool isInS3 = S3Client::isEnabled();
    std::string reason = LinfinityUtil::checkLocalTmp(par.localTmp, par.db1Index);
    if (reason.empty()) {
        const std::vector<size_t> &blockIdOffsets = s.seqDbr.getBlockIdOffsets();
        const DBReader<DBKeyType>::Index *index = s.seqDbr.getIndex();
        s.dataFiles = FileUtil::findDatafiles(par.db1.c_str());
        size_t maxSize = 0;
        size_t ownSize = 0;
        for (size_t block = 0; block + 1 < blockIdOffsets.size(); block++) {
            if (s.getSplitNode(blockIdOffsets[block]) != MMseqsNode::rank) {
                continue;
            }
            size_t firstRange = s.seqDbr.findIdRange(blockIdOffsets[block]);
            size_t lastRange = s.seqDbr.findIdRange(blockIdOffsets[block + 1] - 1);
            size_t begin = index[firstRange].offset + (blockIdOffsets[block] - index[firstRange].id) * index[firstRange].length;
            size_t end = index[lastRange].offset + (blockIdOffsets[block + 1] - index[lastRange].id) * index[lastRange].length;
            LocalBlock localBlock = { block, s.seqDbr.getRangeDataFile(firstRange), begin, end - begin };
            s.localBlocks.push_back(localBlock);
            maxSize = std::max(maxSize, localBlock.size);
            ownSize += localBlock.size;
        }
        // the cache holds whole pages
        size_t paddedSize = ownSize + (isInS3 ? 2 * Util::getPageSize() * s.localBlocks.size() : 0);
        if (s.batchCount == 1 && paddedSize <= s.blockCacheSize) {
            s.localBlocks.clear();
            return;
        }
        s.localDir = par.localTmp + "/" + FileUtil::baseName(s.clu) + ".sequences." + SSTR(MMseqsNode::rank);
        std::string localDb = s.localDir + "/" + FileUtil::baseName(par.db1);
        size_t freeSize = FileUtil::getAvailableSpace(par.localTmp.c_str());
        freeSize = (freeSize == SIZE_MAX) ? 0 : freeSize;
        size_t localSize = 0;
        size_t count = 0;
        openLocalCopies(s, localDb);
        if (isInS3) {
            // the uploads of the cluster pairs need space, too
            freeSize = freeSize / std::max(s.localNodeCount, static_cast<size_t>(1));
            s.copyLimit = freeSize - std::min(freeSize, S3Client::getMaxStagingSize() + s.maxFilePairs * sizeof(ClusterPair));
            s.maxBlockSize = maxSize;
            count = s.localBlocks.size();
            localSize = std::min(ownSize, s.copyLimit);
            s.isCopyPartial = s.batchCount == 1 && localSize < ownSize;
            if (localSize < ownSize) {
                Debug(Debug::WARNING) << "Node " << MMseqsNode::rank << ": --local-tmp " << par.localTmp << " has space for " << ByteParser::formatBytes(localSize) << " of the "
                                      << ByteParser::formatBytes(ownSize) << " of sequences of this node. S3 sends the others again when they do not fit in memory\n";
            }
        } else {
            for (size_t i = 0; i < s.localBlocks.size() && s.localBlocks[i].size <= freeSize - localSize; i++) {
                const LocalBlock block = s.localBlocks[i];
                int reserveError = FileUtil::tryReserve(s.copyFds[block.file], block.offset, block.size);
                if (reserveError == EFBIG) {
                    continue;
                }
                if (reserveError != 0) {
                    Debug(Debug::WARNING) << "Cannot reserve " << s.localCopies[block.file] << " at offset " << block.offset << ": " << strerror(reserveError)
                                          << ", the copy ends there\n";
                    FileUtil::punchHole(s.copyFds[block.file], block.offset, block.size);
                    break;
                }
                localSize += block.size;
                s.localBlocks[count++] = block;
            }
        }
        s.localBlocks.resize(count);
        // several batches read whole blocks from every source
        s.seqDbr.setLocalBlockCacheSize((s.batchCount > 1) ? SIZE_MAX : s.blockCacheSize - std::min(s.blockCacheSize, ownSize - localSize));
        if (count == 0) {
            reason = "no block of the sequences fits";
        } else {
            s.copyBuffer.resize(maxSize);
        }
    }
    if (reason.empty() == false) {
        LinfinityUtil::reportUnusableLocalTmp("Cannot copy the sequences of this node to --local-tmp " + par.localTmp + ": " + reason);
    }
}

static bool copyLocalBlock(NodeState &s) {
    if (s.copiedBlocks == s.localBlocks.size()) {
        return false;
    }
    const LocalBlock &localBlock = s.localBlocks[s.copiedBlocks];
    const std::vector<DBKeyType> firstKey(1, s.seqDbr.getBlockIdOffsets()[localBlock.block]);
    PinnedEntries cached;
#pragma omp critical (reader)
    pinEntries(s, firstKey, cached);
    const char *data = cached.data[0];
    if (cached.blocks.empty()) {
        FileUtil::preadAll(s.sourceFds[localBlock.file], s.dataFiles[localBlock.file].c_str(), s.copyBuffer.data(), localBlock.size, localBlock.offset);
        data = s.copyBuffer.data();
    }
    int error;
    FileUtil::tryPwriteAll(s.copyFds[localBlock.file], data, localBlock.size, localBlock.offset, error);
    unpinEntries(s, cached);
    if (error != 0) {
        Debug(Debug::WARNING) << "Cannot write " << s.localCopies[localBlock.file] << " at offset " << localBlock.offset << ": " << strerror(error) << ", the copy ends there\n";
#pragma omp critical (reader)
        s.localBlocks.resize(s.copiedBlocks);
        return false;
    }
#pragma omp critical (reader)
    s.seqDbr.setLocalBlock(localBlock.block, true);
    s.copiedBlocks++;
    return true;
}

static bool runDueSteps(NodeState &s, bool isIdle) {
    bool isBusy = false;
    for (int i = 0; i < STEP_COUNT; i++) {
        int step = 1 << i;
        // with many threads only idle ones build fetches
        if (((step == STEP_COPY || (step == STEP_FETCH && s.par.threads >= THREADS_PER_FETCH)) && isIdle == false) || __atomic_load_n(&s.stepStates[i], __ATOMIC_RELAXED) != NodeState::STEP_DUE
            || __sync_bool_compare_and_swap(&s.stepStates[i], NodeState::STEP_DUE, NodeState::STEP_RUNNING) == false) {
            continue;
        }
        size_t notifyCount = __sync_fetch_and_add(&s.notifyCount, 0);
        Fetch *fetch = NULL;
        bool isStepBusy = false;
        if (step == STEP_FETCH) {
            fetch = buildNextFetch(s);
            isStepBusy = fetch != NULL;
        } else if (step == STEP_PACK) {
            isStepBusy = packServedFile(s);
        } else if (step == STEP_WRITE) {
            isStepBusy = writeServedFile(s);
        } else if (step == STEP_CLUSTER) {
            isStepBusy = clusterAccepted(s);
        } else if (step == STEP_COPY) {
            isStepBusy = copyLocalBlock(s);
        } else if (step == STEP_READ_ASSIGNED) {
            isStepBusy = readAssigned(s);
        } else if (step == STEP_RECEIVE) {
            isStepBusy = (s.batchCount == 1) ? receiveSequences(s) : receiveReps(s);
        }
        s.stepWaits[i] = isStepBusy ? 0 : s.stepWaits[i] + 1;
        s.stepTimes[i] = s.progressTimer.getTimediff();
        // stay due after a notify
        bool isNotified = notifyCount != __sync_fetch_and_add(&s.notifyCount, 0);
        __atomic_store_n(&s.stepStates[i], (isStepBusy || isNotified) ? NodeState::STEP_DUE : NodeState::STEP_IDLE, __ATOMIC_SEQ_CST);
        if (fetch != NULL) {
            __sync_fetch_and_add(&s.notifyCount, 1);
            requestFetch(s, *fetch);
        }
        isBusy = isBusy || isStepBusy;
    }
    return isBusy;
}

static void wakeSteps(NodeState &s, bool isNotified) {
    double now = s.progressTimer.getTimediff();
    for (int i = 0; i < STEP_COUNT; i++) {
        if ((s.steps & (1 << i)) != 0 && __atomic_load_n(&s.stepStates[i], __ATOMIC_ACQUIRE) == NodeState::STEP_IDLE
            && (isNotified || now >= s.stepTimes[i] + 0.01 * (1u << std::min(s.stepWaits[i], 4u)))) {
            __sync_bool_compare_and_swap(&s.stepStates[i], NodeState::STEP_IDLE, NodeState::STEP_DUE);
        }
    }
}

static bool areStepsDone(NodeState &s) {
    return ((s.steps & STEP_FETCH) == 0 || (__atomic_load_n(&s.isAligningDone, __ATOMIC_ACQUIRE) && (MMseqsNode::nodeCount == 1 || __atomic_load_n(&s.isAssignedRead, __ATOMIC_ACQUIRE))))
           && ((s.steps & (STEP_PACK | STEP_WRITE)) == 0 || __atomic_load_n(&s.isServingDone, __ATOMIC_ACQUIRE))
           && ((s.steps & STEP_CLUSTER) == 0 || __atomic_load_n(&s.isClusteringDone, __ATOMIC_ACQUIRE));
}

static void waitForNotify(NodeState &s, size_t notifyCount, unsigned int waits) {
    unsigned int waitTime = 10000u << std::min(waits, 4u);
    for (unsigned int slept = 0, sleepTime = 500; slept < waitTime && notifyCount == __sync_fetch_and_add(&s.notifyCount, 0); slept += sleepTime) {
        sleepTime = std::min(2 * sleepTime, waitTime - slept);
        usleep(sleepTime);
    }
}

static void clusterOnMaster(NodeState &s) {
    MMseqsNode::WaitWarning warning;
    unsigned int waits = 0;
    while (areStepsDone(s) == false) {
        size_t notifyCount = __sync_fetch_and_add(&s.notifyCount, 0);
        if (clusterAccepted(s)) {
            waits = 0;
            warning = MMseqsNode::WaitWarning();
            continue;
        }
        waitForNotify(s, notifyCount, waits++);
        warning.check("accepted pairs of the aligning nodes");
    }
}

// only useful while waiting for other nodes
static bool hasMemberCheckTasks(const NodeState &s) {
    return MMseqsNode::nodeCount > 1 && s.par.threads > 1;
}

static void writeAccepted(NodeState &s, std::vector<uint64_t> &words, uint64_t doneOrder, bool isLast) {
    if (MMseqsNode::nodeCount == 1) {
#pragma omp critical (fetch)
        {
            s.queuedWords.insert(s.queuedWords.end(), words.begin(), words.end());
            s.queuedOrder = doneOrder;
            s.isQueuedLast = isLast;
        }
        __sync_fetch_and_add(&s.notifyCount, 1);
    } else {
        writePairFile(s.acceptedName, s.acceptedFiles, reinterpret_cast<const char *>(words.data()), words.size() * sizeof(uint64_t), doneOrder, isLast, __atomic_load_n(&s.assignedReader.count, __ATOMIC_RELAXED));
    }
    words.clear();
    s.acceptedTimer.reset();
}

static bool isAcceptedDue(NodeState &s) {
    return MMseqsNode::nodeCount == 1 || s.acceptedWords.size() >= 512 * 1024 || s.acceptedTimer.getTimediff() >= std::max(0.25, s.progressSeconds);
}

// one write in flight, the alignment goes on
static void startAcceptedWrite(NodeState &s, bool isIdle) {
    bool isWriting;
#pragma omp critical (accepted)
    {
        isWriting = s.isWritingAccepted == false && (isIdle ? s.acceptedWords.empty() == false : isAcceptedDue(s));
        s.isWritingAccepted = s.isWritingAccepted || isWriting;
    }
    if (isWriting == false) {
        return;
    }
    s.writingWords.swap(s.acceptedWords);
    uint64_t doneOrder = s.alignedOrder;
    __sync_fetch_and_add(&s.waitingFetchTasks, 1);
    // one node hands the words over in memory
#pragma omp task if (MMseqsNode::nodeCount > 1 && s.par.threads > 1) firstprivate(doneOrder) shared(s)
    {
        __sync_fetch_and_sub(&s.waitingFetchTasks, 1);
        writeAccepted(s, s.writingWords, doneOrder, false);
#pragma omp critical (accepted)
        s.isWritingAccepted = false;
        __sync_fetch_and_add(&s.notifyCount, 1);
    }
}

static void logSortedPairs(NodeState &s, const Fetch &fetch, std::vector<ClusterPair> &pairs, size_t begin, DBKeyType nextRep) {
    for (size_t i = begin; i < pairs.size(); i++) {
        // keep each target once
        if (i > begin && pairs[i].repKey == pairs[i - 1].repKey && pairs[i].memberKey == pairs[i - 1].memberKey) {
            continue;
        }
        uint64_t rep = fetch.orderBase + pairs[i].repKey;
        if (s.acceptedWords.empty() || rep != s.acceptedWords[s.acceptedCountPos - 1]) {
            s.acceptedWords.push_back(rep);
            s.acceptedWords.push_back(0);
            s.acceptedCountPos = s.acceptedWords.size() - 1;
        }
        s.acceptedWords.push_back(pairs[i].memberKey);
        s.acceptedWords[s.acceptedCountPos]++;
    }
    pairs.resize(begin);
    s.alignedOrder = fetch.orderBase + nextRep;
}

static void logAccepted(NodeState &s, const Fetch &fetch, const std::vector<BatchBegin> &batches) {
    size_t fetchBatches = batches.size() - 1;
    while (s.loggedBatches < fetchBatches && s.isBatchDone[s.loggedBatches]) {
        s.loggedBatches++;
    }
    bool isFetchDone = s.loggedBatches == fetchBatches;
    DBKeyType nextRep = getLogKey(s, fetch, fetch.records[fetch.recordOffsets[isFetchDone ? fetch.recordOffsets.size() - 1 : batches[s.loggedBatches].record]]);
    // waiting pairs first, sort only the logged ones
    size_t waiting = 0;
    for (size_t i = 0; i < s.donePairs.size() && isFetchDone == false; i++) {
        if (s.donePairs[i].repKey >= nextRep) {
            std::swap(s.donePairs[waiting], s.donePairs[i]);
            waiting++;
        }
    }
    SORT_SERIAL(s.donePairs.begin() + waiting, s.donePairs.end(), ClusterPair::compareByRep);
    logSortedPairs(s, fetch, s.donePairs, waiting, nextRep);
}

static bool alignRecords(NodeState &s, const Fetch &fetch, const BatchBegin &begin, const BatchBegin &end, ThreadAligners &t) {
    const Parameters &par = s.par;
    const bool hasDiagonal = s.scoring.isNucleotide && par.diagonalMode == Parameters::DIAGONAL_MODE_KMER;
    bool hasFlushed = false;
    for (size_t r = begin.record; r < end.record + (end.target > 0); r++) {
        const uint64_t *record = fetch.records.data() + fetch.recordOffsets[r];
        DBKeyType repKey = record[0];
        size_t firstTarget = (r == begin.record) ? begin.target : 0;
        size_t targetCount = (r == end.record) ? end.target : static_cast<size_t>(record[1]);
        const uint64_t *targets = record + 2;
        size_t repIdx = fetch.find(repKey);
        if (s.covered(repKey) || fetch.isAssigned[repIdx]) {
            continue;
        }
        int repLen = fetch.offsets[repIdx + 1] - fetch.offsets[repIdx] - 2;
        bool isRepMapped = false;
        PrefRecord *deferred = (fetch.firstDeferredRecord == SIZE_MAX) ? NULL : s.deferredRecords + fetch.firstDeferredRecord + r;
        uint64_t *deferredTargets = (deferred == NULL) ? NULL : s.deferredTargets + deferred->targetOffset + ((r == 0) ? fetch.firstDeferredTarget : 0);
        bool hasSeeds = false;
        for (size_t targetIdx = firstTarget; targetIdx < targetCount && s.covered(repKey) == false; targetIdx++) {
            DBKeyType targetKey = targets[targetIdx] >> s.targetBits;
            if (s.assigned(targetKey)) {
                continue;
            }
            size_t idx = fetch.find(targetKey);
            if (fetch.isAssigned[idx]) {
                continue;
            }
            int targetLen = fetch.offsets[idx + 1] - fetch.offsets[idx] - 2;
            // sign extend the bits above the strands
            int diagonal = hasDiagonal ? static_cast<int64_t>(targets[targetIdx] << (64 - s.targetBits)) >> (64 - s.targetBits + STRAND_BITS) : 0;
            if (Util::canBeCovered(par.covThr, par.covMode, static_cast<float>(repLen), static_cast<float>(targetLen)) == false
                || (hasDiagonal && Util::canBeCoveredOnDiagonal(Parameters::CLUST_LINEAR_DIAG_COV_SCALE * par.covThr, par.covMode, repLen, targetLen, diagonal) == false)) {
                continue;
            }
            if (isRepMapped == false) {
                if (t.mappedRep != repKey || t.mappedFetch != fetch.number) {
                    t.aligners.query.mapSequence(repKey, repKey, fetch.data + fetch.offsets[repIdx], repLen);
                    t.aligners.blockAligner.initQuery(&t.aligners.query);
                    t.mappedRep = repKey;
                    t.mappedFetch = fetch.number;
                }
                t.aligners.swipeTargets.startRep(repKey);
                t.ungappedLanes.clear(firstTarget);
                isRepMapped = true;
            }
            if (t.aligners.swipeTargets.targets.size() >= SwipeExtender::LANES * SwipeExtender::LANES) {
                alignTargetsSwipe(par, t.aligners.swipeTargets, s.covered, t.pairs);
                hasFlushed = true;
            }
            // ungapped align the next targets
            if (s.scoring.isNucleotide == false && targetIdx >= t.ungappedLanes.end) {
                for (t.ungappedLanes.clear(targetIdx); t.ungappedLanes.end < targetCount && t.ungappedLanes.count < BlockAligner::UNGAPPED_LANES; t.ungappedLanes.end++) {
                    DBKeyType laneKey = targets[t.ungappedLanes.end] >> s.targetBits;
                    if (s.assigned(laneKey)) {
                        continue;
                    }
                    size_t laneIdx = fetch.find(laneKey);
                    if (fetch.isAssigned[laneIdx]) {
                        continue;
                    }
                    t.ungappedLanes.add(t.ungappedLanes.end, laneKey, laneKey, fetch.data + fetch.offsets[laneIdx], fetch.offsets[laneIdx + 1] - fetch.offsets[laneIdx] - 2, 0);
                }
                t.ungappedLanes.align();
            }
            const BlockAligner::UngappedAln_res *ungappedResult = NULL;
            Sequence *laneTarget = t.ungappedLanes.find(targetIdx, diagonal, ungappedResult);
            if (laneTarget == NULL) {
                laneTarget = t.ungappedLanes.mapSkipped(t.aligners.target, targetKey, targetKey, fetch.data + fetch.offsets[idx], targetLen);
                if (laneTarget == NULL) {
                    continue;
                }
            }
            bool alignForward = s.scoring.isNucleotide == false || (targets[targetIdx] & FORWARD_STRAND);
            bool alignReverse = s.scoring.isNucleotide && (targets[targetIdx] & REVERSE_STRAND);
            bool isAccepted = alignTargetStrands(par, t.aligners, *laneTarget, diagonal, alignForward, alignReverse, NULL, targetKey, NULL,
                                                 (deferred != NULL) ? &t.swipeSeeds : NULL, ungappedResult);
            if (deferred != NULL) {
                if (isAccepted || t.swipeSeeds.empty() == false) {
                    deferredTargets[targetIdx] = targets[targetIdx];
                }
                hasSeeds = hasSeeds || t.swipeSeeds.empty() == false;
                t.swipeSeeds.clear();
            } else if (isAccepted) {
                t.pairs.push_back({ repKey, targetKey });
            }
        }
        // a record without seeds is done
        if (deferred != NULL && hasSeeds == false && targetCount - firstTarget == deferred->targetCount) {
            for (size_t i = firstTarget; i < targetCount; i++) {
                if (deferredTargets[i] != UINT64_MAX) {
                    t.pairs.push_back({ repKey, static_cast<DBKeyType>(deferredTargets[i] >> s.targetBits) });
                }
            }
            deferred->targetCount = 0;
        }
    }
    return hasFlushed;
}

static ThreadAligners &getThreadAligners(NodeState &s) {
    unsigned int thread_idx = 0;
#ifdef OPENMP
    thread_idx = static_cast<unsigned int>(omp_get_thread_num());
#endif
    if (s.threadAligners[thread_idx] == NULL) {
        s.threadAligners[thread_idx] = new ThreadAligners(s.par, s.scoring, s.seqDbr.getMaxSeqLen());
    }
    return *s.threadAligners[thread_idx];
}

static void waitForFetch(NodeState &s, Fetch &fetch) {
    MMseqsNode::WaitWarning warning;
    for (;;) {
        size_t notifyCount = __sync_fetch_and_add(&s.notifyCount, 0);
        int state;
#pragma omp critical (fetch)
        state = fetch.state;
        if (state == Fetch::READY) {
            return;
        }
        // this may run on the thread of scheduleSteps
        wakeSteps(s, false);
        if (runDueSteps(s, true) == false) {
            waitForNotify(s, notifyCount, 0);
        }
        warning.check("sequences from the other nodes");
    }
}

static void finishBatches(NodeState &s, const Fetch &fetch, const std::vector<BatchBegin> &batches, ThreadAligners &t) {
    std::vector<uint64_t> words;
    uint64_t doneOrder = 0;
    bool isWriting = false;
    if (isDeferredPass(s, fetch.orderBase)) {
        for (size_t i = 0; i < t.pairs.size(); i++) {
            t.pairs[i].repKey = getLogKey(s, fetch, t.pairs[i].repKey);
        }
    }
#pragma omp critical (accepted)
    {
        s.donePairs.insert(s.donePairs.end(), t.pairs.begin(), t.pairs.end());
        for (size_t i = 0; i < t.laneBatches.size(); i++) {
            s.isBatchDone[t.laneBatches[i]] = 1;
        }
        if (s.fetchMemberChecks.empty() && s.isWritingAccepted == false) {
            bool hasLogged = s.isBatchDone[s.loggedBatches];
            if (hasLogged) {
                logAccepted(s, fetch, batches);
            }
            isWriting = (hasLogged || s.acceptedWords.empty() == false) && isAcceptedDue(s);
            if (isWriting) {
                s.isWritingAccepted = true;
                words.swap(s.acceptedWords);
                doneOrder = s.alignedOrder;
            }
        }
    }
    t.pairs.clear();
    t.laneBatches.clear();
    if (isWriting) {
        writeAccepted(s, words, doneOrder, false);
#pragma omp critical (accepted)
        s.isWritingAccepted = false;
    }
}

static void alignBatches(NodeState &s, const Fetch &fetch, const std::vector<BatchBegin> &batches, size_t &nextBatch) {
    const size_t lanes = SwipeExtender::LANES;
    size_t fetchBatches = batches.size() - 1;
    ThreadAligners &t = getThreadAligners(s);
    // a nested call does not yield again
    bool canYield = t.isYielding == false;
    for (size_t i = __sync_fetch_and_add(&nextBatch, 1); i < fetchBatches; i = __sync_fetch_and_add(&nextBatch, 1)) {
        runDueSteps(s, false);
        bool hasFlushed = alignRecords(s, fetch, batches[i], batches[i + 1], t);
        bool isNearEnd = t.laneBatches.size() + 1 >= (fetchBatches - i) / (2 * static_cast<size_t>(s.par.threads));
        // waiting fetch tasks go before full lanes
        size_t minTargets = (canYield && __atomic_load_n(&s.waitingFetchTasks, __ATOMIC_RELAXED) > 0) ? 1 : (isNearEnd ? 4 : lanes) * lanes;
        if (t.aligners.swipeTargets.targets.size() >= minTargets) {
            alignTargetsSwipe(s.par, t.aligners.swipeTargets, s.covered, t.pairs);
        }
        if (t.aligners.swipeTargets.targets.empty()) {
            t.laneBatches.push_back(i);
            finishBatches(s, fetch, batches, t);
            // yield to waiting tasks, continue in a new task
            if (canYield && (__atomic_load_n(&s.waitingFetchTasks, __ATOMIC_RELAXED) > 0
                             || (s.par.threads >= THREADS_PER_FETCH && __atomic_load_n(&s.waitingTasks, __ATOMIC_RELAXED) + __atomic_load_n(&s.waitingSendTasks, __ATOMIC_RELAXED) > 0))) {
                t.isYielding = true;
#pragma omp task shared(s, fetch, batches, nextBatch)
                alignBatches(s, fetch, batches, nextBatch);
                t.isYielding = false;
                return;
            }
        } else {
            if (hasFlushed) {
                finishBatches(s, fetch, batches, t);
            }
            t.laneBatches.push_back(i);
        }
    }
    if (t.aligners.swipeTargets.targets.empty() == false) {
        alignTargetsSwipe(s.par, t.aligners.swipeTargets, s.covered, t.pairs);
        finishBatches(s, fetch, batches, t);
    }
}

// read small gaps too, cheaper than another read
static size_t findReadEnd(const std::vector<std::pair<size_t, size_t> > &pieces, size_t begin) {
    const size_t maxGap = 4 * Util::getPageSize();
    size_t end = begin + 1;
    while (end < pieces.size() && pieces[end].first <= pieces[end - 1].second + maxGap && pieces[end].second - pieces[begin].first <= BatchReader::MAX_READ_REQUEST_SIZE) {
        end++;
    }
    return end;
}

static ClusterIndex &openClusterIndex(NodeState &s, size_t cluFile) {
    ClusterIndex &index = s.cluIndexes[cluFile];
    if (index.reader == NULL) {
        index.reader = new DBReader<DBKeyType>((s.par.filterCluDBFile + "." + SSTR(cluFile)).c_str(), (s.par.filterCluDBFile + ".index." + SSTR(cluFile)).c_str(), s.par.threads,
                                               DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_LINFINITY);
        index.reader->open(DBReader<DBKeyType>::NOSORT);
        std::string samples = MMseqsNode::waitForRunFile(s.clu + ".cluster_samples." + SSTR(cluFile));
        index.sampledKeys.resize(samples.size() / sizeof(uint64_t));
        memcpy(index.sampledKeys.data(), samples.data(), samples.size());
    }
    return index;
}

// single clusters are too small for S3
static void copyClusterFiles(NodeState &s) {
    const size_t pageSize = Util::getPageSize();
    // use the memory of one fetch
    const size_t chunkSize = std::max(pageSize, std::min(BatchReader::MAX_READ_REQUEST_SIZE, s.fetchSize / s.par.threads / pageSize * pageSize));
    std::vector<const char *> names;
    std::vector<size_t> sizes;
    std::vector<int> sourceFds;
    std::vector<int> copyFds;
    for (size_t cluFile = 0; cluFile + 1 < s.cluKeyOffsets.size(); cluFile++) {
        DBReader<DBKeyType> *reader = openClusterIndex(s, cluFile).reader;
        names.push_back(reader->getDataFileName());
        names.push_back(reader->getIndexFileName());
        sizes.push_back(reader->getDataSize());
        sizes.push_back((reader->getSize() + 1) * 2 * sizeof(uint64_t));
        std::vector<int> &readerFds = reader->getBufferedFds();
        sourceFds.insert(sourceFds.end(), readerFds.begin(), readerFds.end());
        for (size_t i = copyFds.size(); i < names.size(); i++) {
            int fd = FileUtil::createTmpFd(s.par.localTmp + "/" + FileUtil::baseName(names[i]));
            int error = FileUtil::tryReserve(fd, 0, sizes[i] / pageSize * pageSize + pageSize);
            if (error != 0) {
                Debug(Debug::ERROR) << "Cannot reserve " << sizes[i] << " bytes in --local-tmp " << s.par.localTmp << " for " << names[i] << ": " << strerror(error) << "\n";
                EXIT(EXIT_FAILURE);
            }
            // keep the copy out of the page cache
            FileUtil::setDirectIo(fd, true);
            copyFds.push_back(fd);
            readerFds[i % 2] = fd;
        }
    }
#pragma omp parallel
    {
        char *buffer = static_cast<char *>(mem_align(pageSize, chunkSize));
        for (size_t first = 0; first < names.size(); first++) {
            // the nodes start with different files
            size_t i = (first + 2 * MMseqsNode::rank) % names.size();
#pragma omp for schedule(dynamic, 1) nowait
            for (size_t offset = 0; offset < sizes[i]; offset += chunkSize) {
                size_t size = std::min(chunkSize, sizes[i] - offset);
                FileUtil::preadAll(sourceFds[i], names[i], buffer, size, offset);
                FileUtil::pwriteAll(copyFds[i], names[i], buffer, MathUtil::roundUp(size, pageSize), offset);
            }
        }
        free(buffer);
    }
    // only the index stays in the page cache
    for (size_t i = 1; i < copyFds.size(); i += 2) {
        FileUtil::setDirectIo(copyFds[i], false);
    }
}

static size_t readClusterMembers(NodeState &s, const std::vector<DBKeyType> &targets, size_t begin, std::vector<size_t> &memberOffsets, std::vector<DBKeyType> &members) {
    const size_t pairSize = 2 * sizeof(uint64_t);
    // the local copy is read with O_DIRECT
    const size_t alignment = S3Client::isEnabled() ? Util::getPageSize() : 1;
    // limit the read buffers to fetchSize
    const size_t maxTasks = std::min(static_cast<size_t>(s.par.threads), std::max(static_cast<size_t>(1), s.fetchSize / BatchReader::MAX_READ_REQUEST_SIZE));
    const size_t chunkTargets = std::max(static_cast<size_t>(1), std::min(static_cast<size_t>(4096), (targets.size() - begin) / (8 * maxTasks)));
    std::vector<size_t> chunkFiles;
    std::vector<size_t> chunkOffsets(1, begin);
    while (chunkOffsets.back() < targets.size()) {
        size_t first = chunkOffsets.back();
        size_t cluFile = std::upper_bound(s.cluKeyOffsets.begin(), s.cluKeyOffsets.end(), static_cast<size_t>(targets[first])) - s.cluKeyOffsets.begin() - 1;
        openClusterIndex(s, cluFile);
        size_t last = std::min(targets.size(), first + chunkTargets);
        chunkFiles.push_back(cluFile);
        chunkOffsets.push_back(std::lower_bound(targets.begin() + first, targets.begin() + last, s.cluKeyOffsets[cluFile + 1]) - targets.begin());
    }

    std::vector<std::vector<DBKeyType> > chunkMembers(chunkFiles.size());
    memberOffsets.assign(targets.size() - begin + 1, 0);
    size_t nextChunk = 0;
    size_t size = 0;
    size_t tasks = std::min(maxTasks, chunkFiles.size());
    __sync_fetch_and_add(&s.waitingFetchTasks, tasks);
#pragma omp taskgroup
    for (size_t task = 0; task < tasks; task++) {
#pragma omp task shared(s, targets, memberOffsets, chunkFiles, chunkOffsets, chunkMembers, nextChunk, size)
        {
            __sync_fetch_and_sub(&s.waitingFetchTasks, 1);
            std::vector<std::pair<size_t, size_t> > pieces;
            std::vector<uint64_t> buffer;
            while (__atomic_load_n(&size, __ATOMIC_RELAXED) < s.fetchSize) {
                size_t chunk = __sync_fetch_and_add(&nextChunk, 1);
                if (chunk >= chunkFiles.size()) {
                    break;
                }
                const ClusterIndex &index = s.cluIndexes[chunkFiles[chunk]];
                const DBKeyType *keys = targets.data() + chunkOffsets[chunk];
                size_t keyCount = chunkOffsets[chunk + 1] - chunkOffsets[chunk];
                // include the pair after each sample
                pieces.clear();
                for (size_t i = 0; i < keyCount; i++) {
                    size_t sample = std::upper_bound(index.sampledKeys.begin() + 1, index.sampledKeys.end(), keys[i]) - index.sampledKeys.begin() - 1;
                    pieces.push_back(std::make_pair(sample * CLUSTER_SAMPLE_PAIRS * pairSize, std::min(index.reader->getSize(), (sample + 1) * CLUSTER_SAMPLE_PAIRS) * pairSize + pairSize));
                }
                char keyStr[32];
                size_t dataEnd = 0;
                for (size_t i = 0, next = 0; i < keyCount; i = next) {
                    next = findReadEnd(pieces, i);
                    size_t readSize = pieces[next - 1].second - pieces[i].first;
                    buffer.resize(std::max(buffer.size(), readSize / sizeof(uint64_t)));
                    index.reader->readIndexPairs(pieces[i].first / pairSize, pieces[next - 1].second / pairSize, buffer.data());
                    const uint64_t *pair = buffer.data();
                    for (size_t j = i; j < next; j++) {
                        // the last pair has a larger key
                        while (pair[0] < keys[j]) {
                            pair += 2;
                        }
                        // a singleton has an empty piece
                        size_t keySize = Itoa::u64toa_sse2(static_cast<uint64_t>(keys[j]), keyStr) - keyStr;
                        bool hasMembers = pair[0] == keys[j] && pair[3] - pair[1] > keySize + 1;
                        pieces[j] = std::make_pair(hasMembers ? pair[1] : dataEnd, hasMembers ? pair[3] : dataEnd);
                        dataEnd = pieces[j].second;
                    }
                }
                std::vector<DBKeyType> &decoded = chunkMembers[chunk];
                for (size_t i = 0, next = 0; i < keyCount; i = next) {
                    next = findReadEnd(pieces, i);
                    size_t readBegin = pieces[i].first / alignment * alignment;
                    size_t readSize = MathUtil::roundUp(pieces[next - 1].second, alignment) - readBegin;
                    buffer.resize(std::max(buffer.size(), (readSize + alignment) / sizeof(uint64_t) + 1));
                    char *data = reinterpret_cast<char *>(MathUtil::roundUp(reinterpret_cast<size_t>(buffer.data()), alignment));
                    FileUtil::preadAll(index.reader->getBufferedFds()[0], index.reader->getDataFileName(), data, readSize, readBegin);
                    for (size_t j = i; j < next; j++) {
                        const char *entryEnd = data + (pieces[j].second - readBegin);
                        for (char *entry = data + (pieces[j].first - readBegin); entry < entryEnd && *entry != '\0'; entry = Util::skipLine(entry)) {
                            DBKeyType key = Util::fast_atoi<DBKeyType>(entry);
                            if (key != keys[j]) {
                                decoded.push_back(key);
                            }
                        }
                        memberOffsets[chunkOffsets[chunk] - begin + j + 1] = decoded.size();
                    }
                }
                // joining the chunks holds the members twice
                __sync_fetch_and_add(&size, 2 * decoded.size() * sizeof(DBKeyType));
            }
        }
    }

    size_t end = chunkOffsets[std::min(nextChunk, chunkFiles.size())];
    members.clear();
    for (size_t chunk = 0; chunkOffsets[chunk] < end; chunk++) {
        for (size_t i = chunkOffsets[chunk]; i < chunkOffsets[chunk + 1]; i++) {
            memberOffsets[i - begin + 1] += members.size();
        }
        members.insert(members.end(), chunkMembers[chunk].begin(), chunkMembers[chunk].end());
        std::vector<DBKeyType>().swap(chunkMembers[chunk]);
    }
    return end;
}

// members of the target splits of this node
static void readMembers(NodeState &s, size_t targetRange) {
    releaseInTasks(s.loadedMembers, s.loadedMemberCount * sizeof(ClusterMember));
    releaseInTasks(s.loadedMemberData, s.loadedMemberDataSize);
    delete[] s.loadedMembers;
    delete[] s.loadedMemberData;
#pragma omp critical (reader)
    s.loadedRange = targetRange;
    const size_t splitBegin = std::lower_bound(s.splitKeyOffsets.begin(), s.splitKeyOffsets.end(), s.targetKeyOffsets[targetRange]) - s.splitKeyOffsets.begin();
    const size_t splitEnd = std::lower_bound(s.splitKeyOffsets.begin(), s.splitKeyOffsets.end(), s.targetKeyOffsets[targetRange + 1]) - s.splitKeyOffsets.begin();
    ExchangeTableFiles files(s.par.filterSeqDBFile, 0, MMseqsNode::nodeCount, splitBegin, splitEnd, s.par.threads);
    std::vector<BatchReader::ReadRequest> readRequests;
    std::vector<size_t> memberOffsets(1, 0);
    for (size_t node = 0; node < MMseqsNode::nodeCount; node++) {
        const std::vector<size_t> &offsets = files.offsets[node];
        const size_t flushCount = offsets.size() / (splitEnd - splitBegin + 1);
        for (size_t i = 0; i + flushCount < offsets.size(); i++) {
            const size_t size = offsets[i + flushCount] - offsets[i];
            if (size > 0 && s.splitNodes[splitBegin + i / flushCount] == MMseqsNode::rank) {
                readRequests.push_back({ files.fds[node], files.names[node].c_str(), NULL, offsets[i], size, size });
                memberOffsets.push_back(memberOffsets.back() + size / sizeof(ClusterMember));
            }
        }
    }
    s.loadedMemberCount = memberOffsets.back();
    ClusterMember *unsortedMembers = new(std::nothrow) ClusterMember[s.loadedMemberCount];
    Util::checkAllocation(unsortedMembers, "Can not allocate unsortedMembers memory in Align2Clust");
    for (size_t i = 0; i < readRequests.size(); i++) {
        readRequests[i].destination = reinterpret_cast<char *>(unsortedMembers + memberOffsets[i]);
    }
    files.reader->readSync(readRequests);

    // sequences of a read follow each other
    std::vector<size_t> dataOffsets(1, 0);
    for (size_t i = 0; i < readRequests.size(); i++) {
        const ClusterMember &last = unsortedMembers[memberOffsets[i + 1] - 1];
        readRequests[i].fileOffset = unsortedMembers[memberOffsets[i]].offset;
        readRequests[i].size = last.offset + s.seqDbr.getSeqLen(last.memberKey) - readRequests[i].fileOffset;
        readRequests[i].minSize = readRequests[i].size;
        dataOffsets.push_back(dataOffsets.back() + readRequests[i].size);
    }

    // sort parts of similar size
    size_t parts = std::min(8 * static_cast<size_t>(s.par.threads), s.loadedMemberCount / 4096 + 1);
    std::vector<ClusterMember> partFirsts(1);
    for (size_t part = 1; part < parts; part++) {
        partFirsts.push_back(unsortedMembers[s.loadedMemberCount * part / parts]);
    }
    SORT_SERIAL(partFirsts.begin(), partFirsts.end(), ClusterMember::compareByRep);
    s.loadedMembers = new(std::nothrow) ClusterMember[s.loadedMemberCount];
    Util::checkAllocation(s.loadedMembers, "Can not allocate members memory in Align2Clust");
#pragma omp taskloop grainsize(1) shared(s, readRequests, memberOffsets, dataOffsets, unsortedMembers, partFirsts)
    for (size_t part = 0; part < parts; part++) {
        std::vector<size_t> readBegins;
        size_t partBegin = 0;
        for (size_t i = 0; i < readRequests.size(); i++) {
            readBegins.push_back(std::lower_bound(unsortedMembers + memberOffsets[i], unsortedMembers + memberOffsets[i + 1], partFirsts[part], ClusterMember::compareByRep) - unsortedMembers);
            partBegin += readBegins[i] - memberOffsets[i];
        }
        size_t partEnd = partBegin;
        for (size_t i = 0; i < readRequests.size(); i++) {
            for (size_t m = readBegins[i]; m < memberOffsets[i + 1] && (part + 1 == parts || ClusterMember::compareByRep(unsortedMembers[m], partFirsts[part + 1])); m++) {
                s.loadedMembers[partEnd] = unsortedMembers[m];
                s.loadedMembers[partEnd++].offset += dataOffsets[i] - readRequests[i].fileOffset;
            }
        }
        SORT_SERIAL(s.loadedMembers + partBegin, s.loadedMembers + partEnd, ClusterMember::compareByRep);
    }
    releaseInTasks(unsortedMembers, s.loadedMemberCount * sizeof(ClusterMember));
    delete[] unsortedMembers;

    s.loadedMemberDataSize = dataOffsets.back();
    s.loadedMemberData = new(std::nothrow) char[s.loadedMemberDataSize];
    Util::checkAllocation(s.loadedMemberData, "Can not allocate member sequence memory in Align2Clust");
    for (size_t i = 0; i < readRequests.size(); i++) {
        readRequests[i].destination = s.loadedMemberData + dataOffsets[i];
    }
    files.reader->readSync(readRequests);
}

// members of at least one target, up to fetchSize
static size_t findMembers(const NodeState &s, const std::vector<DBKeyType> &targets, size_t begin, std::vector<size_t> &memberOffsets, std::vector<DBKeyType> &members,
                          std::vector<const char *> &memberData) {
    size_t targetCount = targets.size() - begin;
    std::vector<size_t> firstMembers(targetCount);
    memberOffsets.assign(targetCount + 1, 0);
#pragma omp taskloop grainsize(std::max(static_cast<size_t>(4096), targetCount / (8 * s.par.threads))) shared(s, targets, memberOffsets, firstMembers)
    for (size_t i = 0; i < targetCount; i++) {
        ClusterMember first = { targets[begin + i], 0, 0 };
        ClusterMember last = { targets[begin + i], DB_KEY_INVALID, 0 };
        firstMembers[i] = std::lower_bound(s.loadedMembers, s.loadedMembers + s.loadedMemberCount, first, ClusterMember::compareByRep) - s.loadedMembers;
        memberOffsets[i + 1] = std::upper_bound(s.loadedMembers + firstMembers[i], s.loadedMembers + s.loadedMemberCount, last, ClusterMember::compareByRep) - s.loadedMembers - firstMembers[i];
    }
    size_t foundCount = 0;
    while (foundCount < targetCount && memberOffsets[foundCount] * (sizeof(DBKeyType) + sizeof(char *)) < s.fetchSize) {
        memberOffsets[foundCount + 1] += memberOffsets[foundCount];
        foundCount++;
    }
    members.resize(memberOffsets[foundCount]);
    memberData.resize(memberOffsets[foundCount]);
#pragma omp taskloop grainsize(std::max(static_cast<size_t>(4096), targetCount / (8 * s.par.threads))) shared(s, memberOffsets, members, memberData, firstMembers)
    for (size_t i = 0; i < foundCount; i++) {
        for (size_t m = memberOffsets[i]; m < memberOffsets[i + 1]; m++) {
            const ClusterMember &member = s.loadedMembers[firstMembers[i] + m - memberOffsets[i]];
            members[m] = member.memberKey;
            memberData[m] = s.loadedMemberData + member.offset;
        }
    }
    return begin + foundCount;
}

// false without members behind this slice
static bool alignMembers(NodeState &s, const FetchMemberCheck &memberCheck, unsigned int slot, std::vector<Candidate> &candidates, const std::vector<size_t> &memberOffsets,
                         const std::vector<DBKeyType> &members, const std::vector<const char *> &memberData, size_t begin, size_t end, size_t slice, ThreadAligners &t) {
    const Fetch &memberFetch = memberCheck.memberFetches[slot];
    RepMapper mapRep = { memberCheck.fetch };
    t.mappedRep = DB_KEY_INVALID;
    MemberChecks &memberChecks = t.aligners.memberChecks;
    memberChecks.checkCount = 0;
    t.repMemberCheckOffsets.assign(1, 0);
    t.repKeys.clear();
    t.checkCandidates.clear();
    std::vector<int> lengths;
    std::vector<std::pair<int, size_t> > order;
    std::vector<unsigned char> isLaneMember;
    bool hasNextSlice = false;
    for (size_t c = begin; c < end; c++) {
        Candidate &candidate = candidates[c];
        // can be assigned since the members were requested
        candidate.isPassing = candidate.isPassing && s.covered(candidate.repKey) == false && s.assigned(candidate.targetKey) == false;
        const size_t memberBegin = candidate.fetchedBegin[slot] + slice;
        const size_t memberEnd = std::min(memberBegin + CHECK_SLICE_MEMBERS, candidate.fetchedEnd[slot]);
        if (candidate.isPassing && memberBegin < memberEnd) {
            hasNextSlice = hasNextSlice || memberEnd < candidate.fetchedEnd[slot];
            MemberCheck &check = memberChecks.addCheck(candidate.targetKey, 0);
            for (size_t m = memberBegin; m < memberEnd; m++) {
                size_t sliceMember = (m - memberOffsets[candidate.targetIdx]) % CHECK_SLICE_MEMBERS;
                if (m == memberBegin || sliceMember == 0) {
                    // lane members of a slice by length difference
                    lengths.clear();
                    for (size_t i = m - sliceMember; i < memberOffsets[candidate.targetIdx + 1] && lengths.size() < CHECK_SLICE_MEMBERS; i++) {
                        lengths.push_back(s.seqDbr.getSeqLen(members[i]));
                    }
                    rankLaneMembers(lengths, static_cast<int>(s.seqDbr.getSeqLen(candidate.repKey)), order, &isLaneMember);
                }
                check.memberKeys.push_back(members[m]);
                check.memberData.push_back(memberData.empty() ? memberFetch.data + memberFetch.offsets[memberFetch.find(members[m])] : memberData[m]);
                check.isLaneMember.push_back(isLaneMember[sliceMember]);
            }
            t.checkCandidates.push_back(c);
        }
        if (memberChecks.checkCount > t.repMemberCheckOffsets.back() && (c + 1 == end || candidates[c + 1].repKey != candidate.repKey)) {
            t.repMemberCheckOffsets.push_back(memberChecks.checkCount);
            t.repKeys.push_back(candidate.repKey);
        }
    }
    if (t.repKeys.empty()) {
        return hasNextSlice;
    }
    alignMemberChecksSwipe(s.par, t.aligners, &s.seqDbr, 0, t.repMemberCheckOffsets, t.repKeys, mapRep);
    for (size_t i = 0; i < t.checkCandidates.size(); i++) {
        candidates[t.checkCandidates[i]].isPassing = memberChecks.checks[i].isPassing;
    }
    return hasNextSlice;
}

// batches shrink at the end of a fetch
static uint128 getBatchEndCells(uint128 cells, uint128 fetchCells, uint128 batchCells, size_t threads) {
    return cells + std::max(batchCells / 8 + 1, std::min(batchCells, (fetchCells - cells) / (2 * threads)));
}

static void alignMemberBatches(NodeState &s, const FetchMemberCheck &memberCheck, unsigned int slot, std::vector<Candidate> &candidates, const std::vector<size_t> &memberOffsets,
                               const std::vector<DBKeyType> &members, const std::vector<const char *> &memberData, size_t first, size_t last) {
    // batches of similar cell counts, large reps are split
    size_t threads = static_cast<size_t>(s.par.threads);
    uint128 fetchCells = 0;
    for (size_t c = first; c < last; c++) {
        fetchCells += candidates[c].memberCells * (candidates[c].fetchedEnd[slot] - candidates[c].fetchedBegin[slot]);
    }
    uint128 batchCells = fetchCells / (8 * threads);
    uint128 batchEndCells = getBatchEndCells(0, fetchCells, batchCells, threads);
    uint128 cells = 0;
    size_t batchMembers = 0;
    std::vector<size_t> batchOffsets(1, first);
    for (size_t c = first; c < last; c++) {
        size_t memberCount = candidates[c].fetchedEnd[slot] - candidates[c].fetchedBegin[slot];
        cells += candidates[c].memberCells * memberCount;
        batchMembers += memberCount;
        if (c + 1 == last || cells >= batchEndCells || batchMembers >= CHECK_SLICE_MEMBERS) {
            batchOffsets.push_back(c + 1);
            batchMembers = 0;
            batchEndCells = getBatchEndCells(cells, fetchCells, batchCells, threads);
        }
    }
    size_t nextBatch = 0;
    size_t tasks = std::min(threads, batchOffsets.size() - 1);
    __sync_fetch_and_add(&s.waitingFetchTasks, tasks);
#pragma omp taskgroup
    for (size_t task = 0; task < tasks; task++) {
#pragma omp task shared(s, memberCheck, candidates, memberOffsets, members, memberData, batchOffsets, nextBatch)
        {
            __sync_fetch_and_sub(&s.waitingFetchTasks, 1);
            ThreadAligners &t = getThreadAligners(s);
            for (size_t batch = __sync_fetch_and_add(&nextBatch, 1); batch + 1 < batchOffsets.size(); batch = __sync_fetch_and_add(&nextBatch, 1)) {
                bool hasNextSlice = true;
                for (size_t slice = 0; hasNextSlice; slice += CHECK_SLICE_MEMBERS) {
                    runDueSteps(s, false);
                    hasNextSlice = alignMembers(s, memberCheck, slot, candidates, memberOffsets, members, memberData, batchOffsets[batch], batchOffsets[batch + 1], slice, t);
                }
            }
        }
    }
}

static size_t checkMembers(NodeState &s, FetchMemberCheck &check, const ClusterPair *pairs, size_t pairCount, ClusterPair *passingPairs) {
    std::vector<Candidate> candidates(pairCount);
    std::vector<DBKeyType> targets;
    std::vector<size_t> memberOffsets;
    std::vector<DBKeyType> members;
    std::vector<const char *> memberData;
    std::vector<size_t> targetFetches;
    for (size_t c = 0; c < pairCount; c++) {
        Candidate candidate = { pairs[c].repKey, pairs[c].memberKey, SIZE_MAX, { 0, 0 }, { 0, 0 }, 0, s.covered(pairs[c].repKey) == false && s.assigned(pairs[c].memberKey) == false };
        candidates[c] = candidate;
        if (candidate.isPassing) {
            targets.push_back(candidate.targetKey);
        }
    }
    SORT_SERIAL(targets.begin(), targets.end());
    targets.erase(std::unique(targets.begin(), targets.end()), targets.end());

    for (size_t targetBegin = 0, targetEnd = 0; targetBegin < targets.size(); targetBegin = targetEnd) {
        if (s.hasMemberFiles) {
            targetEnd = findMembers(s, targets, targetBegin, memberOffsets, members, memberData);
        } else {
            // the checks share the cluster index
#pragma omp critical (clusterIndex)
            targetEnd = readClusterMembers(s, targets, targetBegin, memberOffsets, members);
        }
#pragma omp taskloop grainsize(std::max(static_cast<size_t>(4096), candidates.size() / (8 * s.par.threads))) shared(s, candidates, targets, memberOffsets, members)
        for (size_t c = 0; c < candidates.size(); c++) {
            Candidate &candidate = candidates[c];
            size_t target = std::lower_bound(targets.begin() + targetBegin, targets.begin() + targetEnd, candidate.targetKey) - targets.begin();
            candidate.targetIdx = SIZE_MAX;
            candidate.fetchedBegin[0] = 0;
            candidate.fetchedEnd[0] = 0;
            if (candidate.isPassing && target < targetEnd && targets[target] == candidate.targetKey) {
                candidate.targetIdx = target - targetBegin;
                candidate.fetchedBegin[0] = memberOffsets[candidate.targetIdx];
                candidate.fetchedEnd[0] = memberOffsets[candidate.targetIdx + 1];
                int repLen = s.seqDbr.getSeqLen(candidate.repKey);
                size_t memberResidues = 0;
                for (size_t m = memberOffsets[candidate.targetIdx]; m < memberOffsets[candidate.targetIdx + 1] && candidate.isPassing; m++) {
                    int memberLen = s.seqDbr.getSeqLen(members[m]);
                    candidate.isPassing = canCoverMember(s.par, repLen, memberLen);
                    memberResidues += memberLen;
                }
                candidate.memberCells = repLen * memberResidues / std::max(static_cast<size_t>(1), memberOffsets[candidate.targetIdx + 1] - memberOffsets[candidate.targetIdx]);
            }
        }

        if (s.hasMemberFiles) {
            alignMemberBatches(s, check, 0, candidates, memberOffsets, members, memberData, 0, candidates.size());
            continue;
        }

        // request the next member fetch while aligning the current
        targetFetches.assign(targetEnd - targetBegin, SIZE_MAX);
        size_t candidateBegin[2] = { 0, 0 };
        size_t candidateEnd[2] = { 0, 0 };
        for (size_t first = 0, firstMember = 0, fetchCount = 0;; fetchCount++) {
            unsigned int slot = fetchCount % 2;
            Fetch &memberFetch = check.memberFetches[slot];
            memberFetch.keys.clear();
            size_t size = 0;
            size_t last = first;
            size_t nextMember = 0;
            for (; last < candidates.size() && nextMember == 0 && (size < s.fetchSize || memberFetch.keys.empty()); last++) {
                Candidate &candidate = candidates[last];
                candidate.fetchedBegin[slot] = 0;
                candidate.fetchedEnd[slot] = 0;
                if (candidate.isPassing == false || candidate.targetIdx == SIZE_MAX) {
                    continue;
                }
                size_t memberOffset = memberOffsets[candidate.targetIdx];
                candidate.fetchedBegin[slot] = memberOffset + ((last == first) ? firstMember : 0);
                candidate.fetchedEnd[slot] = memberOffsets[candidate.targetIdx + 1];
                if (targetFetches[candidate.targetIdx] == fetchCount) {
                    continue;
                }
                size_t m = candidate.fetchedBegin[slot];
                for (; m < candidate.fetchedEnd[slot] && (size < s.fetchSize || memberFetch.keys.empty()); m++) {
                    size += s.seqDbr.getSeqLen(members[m]) + 2;
                    memberFetch.keys.push_back(members[m]);
                }
                if (m < candidate.fetchedEnd[slot]) {
                    candidate.fetchedEnd[slot] = m;
                    nextMember = m - memberOffset;
                } else if (candidate.fetchedBegin[slot] == memberOffset) {
                    targetFetches[candidate.targetIdx] = fetchCount;
                }
            }
            bool isFetching = memberFetch.keys.empty() == false;
            if (isFetching) {
                candidateBegin[slot] = first;
                candidateEnd[slot] = last;
                first = (nextMember != 0) ? last - 1 : last;
                firstMember = nextMember;
            }
            unsigned int alignedSlot = 1 - slot;
            Fetch &alignedFetch = check.memberFetches[alignedSlot];
#pragma omp taskgroup
            {
                if (isFetching) {
                    __sync_fetch_and_add(&s.waitingFetchTasks, 1);
#pragma omp task if (s.par.threads > 1) shared(s, memberFetch)
                    {
                        __sync_fetch_and_sub(&s.waitingFetchTasks, 1);
                        requestFetch(s, memberFetch);
                    }
                }
                if (fetchCount > 0) {
                    waitForFetch(s, alignedFetch);
                    alignMemberBatches(s, check, alignedSlot, candidates, memberOffsets, members, memberData, candidateBegin[alignedSlot], candidateEnd[alignedSlot]);
                }
            }
            if (fetchCount > 0) {
#pragma omp critical (fetch)
                alignedFetch.state = Fetch::FREE;
            }
            if (isFetching == false) {
                break;
            }
        }
    }
    size_t kept = 0;
    for (size_t c = 0; c < candidates.size(); c++) {
        if (candidates[c].isPassing) {
            passingPairs[kept++] = pairs[c];
        }
    }
    return kept;
}

static void freeFetch(NodeState &s, Fetch &fetch) {
#pragma omp critical (fetch)
    fetch.state = Fetch::FREE;
    __sync_fetch_and_add(&s.notifyCount, 1);
}

// logs checked fetches in order, leaves at most maxMemberChecks
static void finishFetchMemberChecks(NodeState &s, size_t maxMemberChecks) {
    MMseqsNode::WaitWarning warning;
    while (s.loggedMemberChecks < s.startedMemberChecks) {
        FetchMemberCheck &check = s.fetchMemberChecks[s.loggedMemberChecks % s.fetchMemberChecks.size()];
        size_t notifyCount = __sync_fetch_and_add(&s.notifyCount, 0);
        if (__atomic_load_n(&check.isDone, __ATOMIC_ACQUIRE)) {
            logSortedPairs(s, *check.fetch, check.pairs, 0, check.fetch->records[check.fetch->recordOffsets.back()]);
            freeFetch(s, *check.fetch);
            s.loggedMemberChecks++;
            startAcceptedWrite(s, false);
            warning = MMseqsNode::WaitWarning();
            continue;
        }
        if (s.startedMemberChecks - s.loggedMemberChecks <= maxMemberChecks) {
            break;
        }
        startAcceptedWrite(s, true);
        if (runDueSteps(s, s.par.threads < THREADS_PER_FETCH) == false) {
            waitForNotify(s, notifyCount, 0);
        }
        warning.check("sequences from the other nodes");
    }
}

static void checkFetchMembers(NodeState &s, FetchMemberCheck &check) {
    // one fetch buffer of candidates, reps stay whole
    const size_t maxCheckedPairs = std::max(static_cast<size_t>(1), s.fetchSize / sizeof(Candidate));
    size_t kept = 0;
    SORT_SERIAL(check.pairs.begin(), check.pairs.end(), ClusterPair::compareByRep);
    for (size_t begin = 0; begin < check.pairs.size();) {
        size_t end = std::min(check.pairs.size(), begin + maxCheckedPairs);
        while (end < check.pairs.size() && check.pairs[end].repKey == check.pairs[end - 1].repKey) {
            end++;
        }
        kept += checkMembers(s, check, check.pairs.data() + begin, end - begin, check.pairs.data() + kept);
        begin = end;
    }
    check.pairs.resize(kept);
    __atomic_store_n(&check.isDone, true, __ATOMIC_RELEASE);
    __sync_fetch_and_add(&s.notifyCount, 1);
}

static void scheduleSteps(NodeState &s) {
    MMseqsNode::WaitWarning warning;
    size_t lastNotifyCount = SIZE_MAX;
    size_t scheduledMemberChecks = 0;
    while (areStepsDone(s) == false) {
        size_t notifyCount = __sync_fetch_and_add(&s.notifyCount, 0);
        wakeSteps(s, notifyCount != lastNotifyCount);
        size_t dueSteps = 0;
        for (int i = 0; i < STEP_COUNT; i++) {
            dueSteps += __atomic_load_n(&s.stepStates[i], __ATOMIC_RELAXED) == NodeState::STEP_DUE;
        }
        if (notifyCount != lastNotifyCount) {
            warning = MMseqsNode::WaitWarning();
        }
        lastNotifyCount = notifyCount;
        // the aligning thread would wait for these tasks
        size_t startedMemberChecks = hasMemberCheckTasks(s) ? __atomic_load_n(&s.startedMemberChecks, __ATOMIC_ACQUIRE) : 0;
        for (; scheduledMemberChecks < startedMemberChecks; scheduledMemberChecks++) {
            FetchMemberCheck &check = s.fetchMemberChecks[scheduledMemberChecks % s.fetchMemberChecks.size()];
            __sync_fetch_and_add(&s.waitingFetchTasks, 1);
#pragma omp task shared(s, check)
            {
                __sync_fetch_and_sub(&s.waitingFetchTasks, 1);
                checkFetchMembers(s, check);
            }
        }
        // the next group is listed and sent during the alignment
        if (__sync_bool_compare_and_swap(&s.nextGroupState, NodeState::WAITING, NodeState::QUEUED)) {
#pragma omp task shared(s)
            if (__sync_bool_compare_and_swap(&s.nextGroupState, NodeState::QUEUED, NodeState::SENDING)) {
                sendGroup(s, true);
            }
        }
        // only this thread starts these tasks
        for (size_t i = __sync_fetch_and_add(&s.waitingTasks, 0); i < dueSteps; i++) {
            __sync_fetch_and_add(&s.waitingTasks, 1);
#pragma omp task shared(s)
            {
                __sync_fetch_and_sub(&s.waitingTasks, 1);
                while (areStepsDone(s) == false && runDueSteps(s, true)) {
                }
            }
        }
        if (S3Client::isEnabled()) {
            std::vector<std::string> objectKeys;
#pragma omp critical (served)
            if (s.removingTasks < S3Client::getMaxCleanupHandles()) {
                // the end of a round waits for the started tasks
                const size_t begin = s.finishedObjectKeys.size() - std::min(s.finishedObjectKeys.size(), static_cast<size_t>(256));
                objectKeys.assign(s.finishedObjectKeys.begin() + begin, s.finishedObjectKeys.end());
                s.finishedObjectKeys.resize(begin);
                s.removingTasks += objectKeys.empty() == false;
            }
            if (objectKeys.empty() == false) {
                // no child tasks inside the reader lock
#pragma omp task firstprivate(objectKeys) shared(s)
                {
                    S3Client::removeObjects(objectKeys);
#pragma omp critical (served)
                    s.removingTasks--;
                }
            }
        }
        waitForNotify(s, notifyCount, 0);
        warning.check("the other nodes");
    }
    if (s.batchCount > 1) {
        // lin8clust removes the remaining S3 objects
        S3Client::stopRemoving();
    }
}

// aligns the next fetches during the member check
static void startFetchMemberCheck(NodeState &s, Fetch &fetch) {
    size_t targetRange = s.getTargetRange(fetch.orderBase / s.paddedSize);
    if (s.hasMemberFiles && (s.loadedMembers == NULL || targetRange != s.loadedRange)) {
        finishFetchMemberChecks(s, 0);
        readMembers(s, targetRange);
    }
    finishFetchMemberChecks(s, s.fetchMemberChecks.size() - 1);
    FetchMemberCheck &check = s.fetchMemberChecks[s.startedMemberChecks % s.fetchMemberChecks.size()];
    check.fetch = &fetch;
    check.pairs.swap(s.donePairs);
    check.isDone = false;
    __atomic_store_n(&s.startedMemberChecks, s.startedMemberChecks + 1, __ATOMIC_RELEASE);
    if (hasMemberCheckTasks(s)) {
        __sync_fetch_and_add(&s.notifyCount, 1);
    } else {
        checkFetchMembers(s, check);
    }
}

static void alignFetches(NodeState &s) {
    std::vector<BatchBegin> batches;
    std::vector<size_t> recordCells;
    size_t alignedFetches = 0;
    for (;;) {
        Fetch *fetch = NULL;
        bool isDone = false;
        MMseqsNode::WaitWarning warning;
        while (fetch == NULL) {
            size_t notifyCount = __sync_fetch_and_add(&s.notifyCount, 0);
            finishFetchMemberChecks(s, s.fetchMemberChecks.size());
#pragma omp critical (fetch)
            {
                isDone = s.isPrefRead && s.builtFetches == alignedFetches;
                for (size_t i = 0; i < s.fetches.size(); i++) {
                    if (s.fetches[i].state == Fetch::READY && s.fetches[i].number == alignedFetches) {
                        fetch = &s.fetches[i];
                    }
                }
            }
            if (fetch != NULL || isDone) {
                break;
            }
            startAcceptedWrite(s, true);
            // with many threads the idle ones build the fetches
            if (runDueSteps(s, s.par.threads < THREADS_PER_FETCH) == false) {
                waitForNotify(s, notifyCount, 0);
            }
            warning.check("sequences from the other nodes");
        }
        if (fetch == NULL) {
            break;
        }
        // batches of similar cell counts, large reps are split
        size_t recordCount = fetch->recordOffsets.size();
        recordCells.resize(recordCount);
#pragma omp taskloop grainsize(std::max(static_cast<size_t>(256), recordCount / (8 * s.par.threads))) shared(s, fetch, recordCells)
        for (size_t r = 0; r < recordCount; r++) {
            const uint64_t *record = fetch->records.data() + fetch->recordOffsets[r];
            size_t range = SIZE_MAX;
            size_t targetResidues = 0;
            for (size_t i = 0; i < record[1]; i++) {
                targetResidues += s.seqDbr.getSeqLenFromRange(range, record[2 + i] >> s.targetBits);
            }
            recordCells[r] = s.seqDbr.getSeqLenFromRange(range, record[0]) * targetResidues;
        }
        uint128 fetchCells = std::accumulate(recordCells.begin(), recordCells.end(), static_cast<uint128>(0));
        size_t threads = static_cast<size_t>(s.par.threads);
        uint128 batchCells = fetchCells / (64 * threads);
        uint128 batchEndCells = getBatchEndCells(0, fetchCells, batchCells, threads);
        uint128 cells = 0;
        size_t range = SIZE_MAX;
        batches.assign(1, BatchBegin());
        for (size_t r = 0; r < recordCount; r++) {
            const uint64_t *record = fetch->records.data() + fetch->recordOffsets[r];
            uint128 recordEndCells = cells + recordCells[r];
            size_t repLen = (recordEndCells > batchEndCells) ? s.seqDbr.getSeqLenFromRange(range, record[0]) : 0;
            for (size_t i = 0; recordEndCells > batchEndCells && i + 1 < record[1]; i++) {
                cells += repLen * s.seqDbr.getSeqLenFromRange(range, record[2 + i] >> s.targetBits);
                if (cells >= batchEndCells) {
                    batches.push_back({ r, i + 1 });
                    batchEndCells = getBatchEndCells(cells, fetchCells, batchCells, threads);
                }
            }
            cells = recordEndCells;
            if (r + 1 == recordCount || cells >= batchEndCells) {
                batches.push_back({ r + 1, 0 });
                batchEndCells = getBatchEndCells(cells, fetchCells, batchCells, threads);
            }
        }
        size_t nextBatch = 0;
        s.isBatchDone.assign(batches.size(), 0);
        s.loggedBatches = 0;
#pragma omp taskgroup
        for (int i = 0; i < s.par.threads; i++) {
#pragma omp task shared(s, fetch, batches, nextBatch)
            alignBatches(s, *fetch, batches, nextBatch);
        }
        alignedFetches++;
        if (s.fetchMemberChecks.empty() == false) {
            startFetchMemberCheck(s, *fetch);
            finishFetchMemberChecks(s, s.fetchMemberChecks.size());
        } else {
            logAccepted(s, *fetch, batches);
            freeFetch(s, *fetch);
        }
        startAcceptedWrite(s, false);
    }
    finishFetchMemberChecks(s, 0);
#pragma omp taskwait
    writeAccepted(s, s.acceptedWords, s.endOrder, true);
    if (MMseqsNode::nodeCount > 1) {
#pragma omp critical (request)
        publishRequestProgress(s, true);
    }
    __atomic_store_n(&s.isAligningDone, true, __ATOMIC_RELEASE);
    __sync_fetch_and_add(&s.notifyCount, 1);
}

static uint64_t *getSingletonBits(const AssignedKeys &assigned, size_t firstKey, size_t keyCount) {
    uint64_t *singletonBits = new(std::nothrow) uint64_t[keyCount / 64 + 1]();
    Util::checkAllocation(singletonBits, "Can not allocate singleton memory in Align2Clust");
#pragma omp parallel for schedule(static)
    for (size_t word = 0; word < keyCount / 64 + 1; word++) {
        for (size_t i = word * 64; i < std::min(keyCount, (word + 1) * 64); i++) {
            singletonBits[word] |= static_cast<uint64_t>(assigned(firstKey + i) == false) << (i % 64);
        }
    }
    return singletonBits;
}

int align2clustLinfinity(Parameters &par) {
    S3Client::init(par);
    DBReader<DBKeyType> seqDbr(par.db1.c_str(), par.db1Index.c_str(), par.threads, DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_LINFINITY);
    seqDbr.open(DBReader<DBKeyType>::NOSORT);
    size_t representatives = 0;
    size_t representativeResidues = 0;
    for (size_t range = 0; range < seqDbr.getIndexSize(); range++) {
        representatives += seqDbr.getRangeRepresentativeCount(range);
        representativeResidues += seqDbr.getRangeRepresentativeCount(range) * (seqDbr.getIndex()[range].length - 2);
    }
    AlignmentScoring scoring(par, representativeResidues, seqDbr.getDbtype());

    NodeState s(par, seqDbr, scoring);
    s.clu = par.db3;
    s.dbSize = seqDbr.getSize();
    s.paddedSize = (s.dbSize + 63) / 64 * 64;
    s.classCount = (par.clusteringMode == Parameters::SET_COVER) ? MathUtil::getBitWidth(s.dbSize | 1) : 1;
    s.setClasses.resize(s.classCount + 1);
    s.setClassIdx = s.classCount;
    s.setsName = s.clu + "_clustered_sets";
    if (MMseqsNode::isMaster() && MMseqsNode::nodeCount > 1 && s.classCount > 1 && par.localTmp.empty() == false) {
        std::string reason = LinfinityUtil::checkLocalTmp(par.localTmp, par.db1Index);
        if (reason.empty()) {
            s.setsName = par.localTmp + "/" + FileUtil::baseName(s.setsName);
        } else {
            LinfinityUtil::reportUnusableLocalTmp("Cannot keep the set cover sets in --local-tmp " + par.localTmp + ": " + reason);
        }
    }
    s.firstAlignNode = MMseqsNode::getFirstAlignNode();
    s.alignNodes = MMseqsNode::nodeCount - s.firstAlignNode;
    const bool isAligning = MMseqsNode::rank >= s.firstAlignNode;
    // one node sees whole sets, nucleotide SWIPE is slow
    if (MMseqsNode::nodeCount == 1 && s.classCount > 1 && scoring.isNucleotide && par.filterCluDBFile.empty()) {
        s.swipePassCount = 2;
    }
    s.endOrder = static_cast<uint64_t>(s.swipePassCount * s.classCount - 1) * s.paddedSize + s.dbSize;
    s.targetBits = scoring.isNucleotide ? STRAND_BITS + ((par.diagonalMode == Parameters::DIAGONAL_MODE_KMER) ? getDiagonalBits(seqDbr.getMaxSeqLen()) : 0) : 0;
    s.filterRecordCount = par.threads;
    std::fill_n(packCodes, sizeof(packCodes), RAW_ENTRY);
    for (size_t i = 0; i < sizeof(PACK_ALPHABET) - 1; i++) {
        packCodes[static_cast<unsigned char>(PACK_ALPHABET[i])] = i;
    }

    s.acceptedName = s.clu + "_accepted." + SSTR(MMseqsNode::rank);
    s.assignedName = s.clu + "_assigned_keys";
    std::string requestsName = s.clu + "_sequence_requests";
    std::string servedName = s.clu + "_served_sequences";
    if (isAligning) {
        FileUtil::publishFile(s.acceptedName, "");
        FileUtil::makeDir(requestsName.c_str());
        FileUtil::makeDir(servedName.c_str());
    }
    const std::string settingsFile = s.clu + ".settings";
    const bool hasEarlierRun = MMseqsNode::isMaster() && S3Client::isEnabled() && MMseqsNode::republishRunFile(settingsFile);
    if (MMseqsNode::isMaster() && MMseqsNode::nodeCount > 1 && hasEarlierRun == false) {
        FileUtil::publishFile(s.assignedName, "");
    }
    size_t memoryLimit = Util::computeMemory(par.splitMemoryLimit);
    bool hasLocalClasses = s.classCount > 1 && par.localTmp.empty() == false && LinfinityUtil::checkLocalTmp(par.localTmp, par.db1Index).empty();
    size_t smallestMemoryLimit = MMseqsNode::getSmallestMemoryLimit(s.clu + ".memory", memoryLimit, 0, (hasLocalClasses || S3Client::isEnabled()) ? par.localTmp : "", &s.localNodeCount);
    bool isSubset = FileUtil::statSharedFile(par.db1 + ".bits." + SSTR(MMseqsNode::rank));
    size_t assignedSize = (s.dbSize / 64 + 1) * sizeof(uint64_t);
    if (assignedSize >= memoryLimit) {
        Debug(Debug::ERROR) << "Not enough memory to align " << s.dbSize << " sequences. Raise --split-memory-limit\n";
        EXIT(EXIT_FAILURE);
    }
    s.assigned.bits = static_cast<uint64_t *>(calloc(s.dbSize / 64 + 1, sizeof(uint64_t)));
    Util::checkAllocation(s.assigned.bits, "Can not allocate assigned memory in Align2Clust");
    s.covered = s.assigned;
    size_t freeMemory = (memoryLimit - assignedSize) / ((MMseqsNode::nodeCount == 1) ? 2 : 1);
    s.maxFilePairs = std::max(static_cast<size_t>(1024), freeMemory / 16 / sizeof(ClusterPair));
    // a step needs up to nine times its sets
    s.setsMemoryLimit = freeMemory / 12;
    // fewer fetches on one node, but larger ones
    s.fetches.resize((MMseqsNode::nodeCount == 1) ? 3 : 3 + par.threads / THREADS_PER_FETCH);
    if (par.filterCluDBFile.empty() == false) {
        s.fetchMemberChecks.resize(hasMemberCheckTasks(s) ? 4 : 1);
        // fetches stay in use during the member check
        s.fetches.resize(s.fetches.size() + s.fetchMemberChecks.size() - 1);
    }
    // fetches, received parts, member fetches, index blocks and candidates
    size_t fetchBuffers = s.fetches.size() + (par.filterCluDBFile.empty() ? 3 : 2 + 3 * s.fetchMemberChecks.size());
    // a fetch holds work for all threads
    s.fetchSize = std::min(freeMemory / 4 / fetchBuffers, static_cast<size_t>(std::max(par.threads, THREADS_PER_FETCH)) * BatchReader::MAX_READ_REQUEST_SIZE);
    // grow fetches below 16 SWIPE buffers per thread
    s.minFetchTargets = 16 * static_cast<size_t>(par.threads) * SwipeExtender::LANES * SwipeExtender::LANES;
    s.maxFetchSize = s.fetchSize;
    if (MMseqsNode::nodeCount == 1) {
        s.maxFetchSize += (freeMemory / 4 - fetchBuffers * s.fetchSize) / s.fetches.size();
    }
    s.pref.bufferSize = freeMemory / 64;
    s.servedFileSize = std::min(std::max(BatchReader::MAX_READ_REQUEST_SIZE, smallestMemoryLimit / 512), std::min(freeMemory, smallestMemoryLimit) / 32);
    size_t reservedMemory = 2 * s.maxFilePairs * sizeof(ClusterPair) + fetchBuffers * s.fetchSize + s.fetches.size() * (s.maxFetchSize - s.fetchSize) + 3 * s.pref.bufferSize
                            + ((s.alignNodes > 1) ? 2 * s.servedBufferSize() : 0) + BatchReader::MAX_READ_REQUEST_SIZE;
    if (reservedMemory > freeMemory) {
        Debug(Debug::ERROR) << "Not enough memory to align. The buffers need " << ByteParser::formatBytes(assignedSize + reservedMemory) << ". Raise --split-memory-limit\n";
        EXIT(EXIT_FAILURE);
    }
    if (s.swipePassCount > 1) {
        size_t deferredSize = std::min(s.pref.bufferSize, freeMemory - reservedMemory);
        s.maxDeferredRecords = deferredSize / 2 / (sizeof(PrefRecord) + sizeof(std::pair<DBKeyType, DBKeyType>));
        s.maxDeferredTargets = deferredSize / 2 / sizeof(uint64_t);
        s.deferredRecords = new(std::nothrow) PrefRecord[s.maxDeferredRecords];
        Util::checkAllocation(s.deferredRecords, "Can not allocate deferred record memory in Align2Clust");
        s.repToRecord.reserve(s.maxDeferredRecords);
        s.deferredTargets = new(std::nothrow) uint64_t[s.maxDeferredTargets];
        Util::checkAllocation(s.deferredTargets, "Can not allocate deferred target memory in Align2Clust");
        reservedMemory += deferredSize;
    }
    s.blockCacheSize = isAligning ? freeMemory - reservedMemory : 0;
    seqDbr.setBlockCacheSize(s.blockCacheSize);

    std::vector<size_t> nodeKeyOffsets = seqDbr.getEvenNodeKeyOffsets(MMseqsNode::nodeCount);
    std::vector<size_t> balancedKeyOffsets;
    openPrefPartitions(s);
    s.targetKeyOffsets.assign(1, 0);
    // with several batches no node sends sequences to another one and the cluster pairs are flushed early
    const size_t smallestFree = std::min(freeMemory, smallestMemoryLimit - assignedSize);
    const size_t unusedSize = smallestFree / 16 - smallestFree / 256 + std::min(s.fetchSize, smallestFree / 4 / fetchBuffers);
    if (s.classCount == 1) {
        const std::vector<size_t> &blockIdOffsets = seqDbr.getBlockIdOffsets();
        const size_t blockCount = blockIdOffsets.size() - 1;
        const size_t splitCount = s.splitNodes.size();
        // the cache holds whole pages
        const size_t blockSize = seqDbr.getDataSize() / blockCount + 2 * Util::getPageSize();
        // target blocks one rep can reach
        std::vector<size_t> windowBlocks(MMseqsNode::nodeCount, 0);
        size_t largestWindow = 0;
        for (size_t rep = 0, begin = 0, end = 0; rep < blockCount; rep++) {
            float longest = seqDbr.getSeqLen(blockIdOffsets[rep]);
            float shortest = seqDbr.getSeqLen(blockIdOffsets[rep + 1] - 1);
            for (; begin < rep && Util::canBeCovered(par.covThr, par.covMode, longest, seqDbr.getSeqLen(blockIdOffsets[begin + 1] - 1)) == false; begin++) {
                windowBlocks[s.getSplitNode(blockIdOffsets[begin])]--;
            }
            for (; end < blockCount && (end <= rep || Util::canBeCovered(par.covThr, par.covMode, shortest, seqDbr.getSeqLen(blockIdOffsets[end]))); end++) {
                largestWindow = std::max(largestWindow, ++windowBlocks[s.getSplitNode(blockIdOffsets[end])]);
            }
        }
        size_t smallestCacheSize = MMseqsNode::getSmallestMemoryLimit(s.clu + ".block_cache", freeMemory - reservedMemory, 0);
        bool needsBatches = largestWindow * blockSize > smallestCacheSize;
        if (par.filterCluDBFile.empty() == false) {
            // the members of a cluster lie anywhere behind it
            needsBatches = seqDbr.getDataSize() / s.alignNodes > smallestCacheSize
                          && Parameters::isEqualDbtype(FileUtil::parseDbType(par.filterSeqDBFile.c_str()), Parameters::DBTYPE_GENERIC_DB) && FileUtil::statSharedFile(par.filterSeqDBFile + ".index");
        }
        if (needsBatches && smallestCacheSize > assignedSize) {
            std::vector<size_t> splitSizes(splitCount, 0);
            if (par.filterCluDBFile.empty() == false) {
                s.hasMemberFiles = true;
                std::string index = FileUtil::readFile(par.filterSeqDBFile + ".index");
                const char *line = index.c_str();
                std::vector<size_t> row;
                // one line per node and split
                for (size_t i = 0; i < MMseqsNode::nodeCount * splitCount; i++) {
                    size_t split = i % splitCount;
                    line = parseNumbers(line, row);
                    if (row.size() != 2 || row[0] != s.splitKeyOffsets[split]) {
                        Debug(Debug::ERROR) << par.filterSeqDBFile << " and " << par.db2 << " have different target splits. Remove " << par.filterSeqDBFile << ".dbtype and restart with the --split-memory-limit of kmermatcher\n";
                        EXIT(EXIT_FAILURE);
                    }
                    splitSizes[split] += row[1];
                }
            }
            const size_t cacheSize = smallestCacheSize - assignedSize + unusedSize;
            // packed reps, writes, reads and lists take a quarter each
            s.exchangeSize = std::min(cacheSize / 4, 2 * par.threads * S3Client::SEGMENT_SIZE);
            const size_t columnSize = s.exchangeSize / 4 / s.alignNodes;
            s.segmentSize = std::min(columnSize, std::max(BatchReader::MAX_READ_REQUEST_SIZE, s.exchangeSize / 2 / par.threads));
            s.segmentSize = MathUtil::roundUp(std::max(seqDbr.getMaxSeqLen() + 16, s.segmentSize), Util::getPageSize());
            s.groupBatches = std::max(static_cast<size_t>(1), columnSize / s.segmentSize);
            s.segmentsPerRead = std::max(static_cast<size_t>(1), std::min(par.threads * BatchReader::MAX_READ_REQUEST_SIZE, cacheSize / 16) * 2 / SEGMENT_READERS / s.segmentSize);
            // never one batch, its targets would not fit without these buffers
            const size_t rangeSize = std::min(smallestCacheSize - assignedSize, cacheSize - std::min(cacheSize, (s.alignNodes + SEGMENT_READERS * s.segmentsPerRead) * s.segmentSize + s.exchangeSize));
            size_t largestSplit = *std::max_element(splitSizes.begin(), splitSizes.end());
            if (largestSplit > rangeSize) {
                Debug(Debug::ERROR) << "Not enough memory to align. The cluster members of one target split need " << ByteParser::formatBytes(largestSplit) << " but only "
                                    << ByteParser::formatBytes(rangeSize) << " are free. Raise --split-memory-limit and use --force-reuse 1\n";
                EXIT(EXIT_FAILURE);
            }
            // a round has one split per node
            std::vector<size_t> splitBlockSizes;
            for (size_t split = 0; split < splitCount; split++) {
                splitBlockSizes.push_back((seqDbr.getIdBlock(s.splitKeyOffsets[split + 1] - 1) - seqDbr.getIdBlock(s.splitKeyOffsets[split]) + 1) * blockSize);
            }
            std::vector<size_t> nodeSizes(MMseqsNode::nodeCount, 0);
            s.memberSizes.assign(1, 0);
            for (size_t round = 0; round < splitCount; round += s.alignNodes) {
                size_t roundEnd = std::min(splitCount, round + s.alignNodes);
                bool isFull = false;
                for (size_t split = round; split < roundEnd; split++) {
                    isFull = isFull || nodeSizes[s.splitNodes[split]] + splitSizes[split] + splitBlockSizes[split] > rangeSize;
                }
                if (isFull && round > 0) {
                    s.targetKeyOffsets.push_back(s.splitKeyOffsets[round]);
                    nodeSizes.assign(nodeSizes.size(), 0);
                    s.memberSizes.push_back(0);
                }
                for (size_t split = round; split < roundEnd; split++) {
                    nodeSizes[s.splitNodes[split]] += splitSizes[split] + splitBlockSizes[split];
                    if (s.splitNodes[split] == MMseqsNode::rank) {
                        s.memberSizes.back() += splitSizes[split];
                    }
                }
            }
        }
    }
    s.targetKeyOffsets.push_back(s.dbSize);
    const size_t targetRangeCount = s.targetKeyOffsets.size() - 1;
    if (targetRangeCount > 1) {
        // more groups read the own reps more often, fewer ones send more reps without targets left
        s.groupBatches = std::min(s.groupBatches, (targetRangeCount + 7) / 8);
        // no small last group
        const size_t groupCount = (targetRangeCount + s.groupBatches - 1) / s.groupBatches;
        s.groupBatches = (targetRangeCount + groupCount - 1) / groupCount;
        // centers can still take members
        s.covered.bits = static_cast<uint64_t *>(calloc(s.dbSize / 64 + 1, sizeof(uint64_t)));
        Util::checkAllocation(s.covered.bits, "Can not allocate covered memory in Align2Clust");
        const size_t segmentMemory = (s.alignNodes + SEGMENT_READERS * s.segmentsPerRead) * s.segmentSize;
        if (isAligning) {
            s.blockCacheSize += unusedSize;
            s.blockCacheSize -= std::min(s.blockCacheSize, assignedSize + segmentMemory + s.exchangeSize);
            seqDbr.setBlockCacheSize(s.blockCacheSize);
            s.segmentData = static_cast<char *>(malloc(segmentMemory));
            Util::checkAllocation(s.segmentData, "Can not allocate segment memory in Align2Clust");
            // the targets of the batch stay in the cache of seqDbr
            s.sendDbr = new DBReader<DBKeyType>(par.db1.c_str(), par.db1Index.c_str(), par.threads, DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_LINFINITY);
            s.sendDbr->open(DBReader<DBKeyType>::NOSORT);
            s.sendDbr->setBlockCacheSize(0);
            s.sendDbr->setLocalBlockCacheSize(SIZE_MAX);
        }
        // the first batch starts with an exchange
        s.pref.batch = SIZE_MAX;
        s.batchCount = 2 * targetRangeCount;
        s.endOrder += (s.batchCount - 1) * s.paddedSize;
        Debug(Debug::INFO) << "The sequences of a node do not fit in memory. Aligning them in " << s.batchCount << " batches\n";
    }
    // a restart needs the same batches and pairs
    std::string settings = SSTR(MMseqsNode::nodeCount);
    for (size_t targetRange = 1; targetRange <= targetRangeCount; targetRange++) {
        settings += "\t" + SSTR(s.targetKeyOffsets[targetRange]);
    }
    settings += "\t" + par.db2 + "\t" + par.createParameterString(par.align2clust);
    if (hasEarlierRun && MMseqsNode::waitForRunFile(settingsFile) != settings) {
        Debug(Debug::ERROR) << "Cannot go on after " << s.assignedName << ": the earlier run had other settings, memory or number of nodes. Delete " << settingsFile << " and "
                            << s.assignedName << "* to start again\n";
        EXIT(EXIT_FAILURE);
    }
    s.isRestartable = S3Client::isEnabled() && MMseqsNode::nodeCount > 1 && s.batchCount > 1;
    if (s.isRestartable) {
        const uint64_t order = hasEarlierRun ? reuseAssigned(s) : 0;
        if (MMseqsNode::isMaster() && hasEarlierRun == false) {
            MMseqsNode::publishRunFile(settingsFile, settings);
        }
        // the line of the master comes first
        std::vector<size_t> row;
        parseNumbers(MMseqsNode::barrier(s.clu + ".first_batch", SSTR((order + s.paddedSize - s.dbSize) / s.paddedSize) + "\t" + SSTR(s.assignedFiles) + "\n").c_str(), row);
        s.pref.batch = row[0] - 1;
        s.assignedFiles = row[1];
    }
    std::string pairsName = s.clu + "_cluster_pairs";
    // assigned keys are not read during a flush
    s.pairWriter = new MMseqsNode::ClusterPairWriter(pairsName, (s.batchCount > 1) ? s.maxFilePairs / 16 : s.maxFilePairs, ClusterPair::compareByRep, nodeKeyOffsets, &balancedKeyOffsets);
    if (par.filterCluDBFile.empty() == false && s.hasMemberFiles == false) {
        s.cluKeyOffsets = LinfinityUtil::getClusterKeyOffsets(s.clu + ".cluster_key_offsets", par.filterCluDBFile, s.dbSize);
        s.cluKeyOffsets[0] = 0;
        s.cluIndexes.resize(s.cluKeyOffsets.size() - 1);

        // every node samples its own cluster index
        DBReader<DBKeyType> cluDbr((par.filterCluDBFile + "." + SSTR(MMseqsNode::rank)).c_str(), (par.filterCluDBFile + ".index." + SSTR(MMseqsNode::rank)).c_str(), 1,
                                   DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_LINFINITY);
        cluDbr.open(DBReader<DBKeyType>::NOSORT);
        const size_t pairsPerRead = 1024 * 1024 / (2 * sizeof(uint64_t));
        // the index has one more pair than the entries
        size_t pairCount = cluDbr.getSize() + 1;
        std::vector<uint64_t> sampledKeys((pairCount - 1) / CLUSTER_SAMPLE_PAIRS + 1);
#pragma omp parallel
        {
            std::vector<uint64_t> indexPairs(2 * pairsPerRead);
#pragma omp for schedule(dynamic, 1)
            for (size_t first = 0; first < pairCount; first += pairsPerRead) {
                size_t last = std::min(pairCount, first + pairsPerRead);
                cluDbr.readIndexPairs(first, last, indexPairs.data());
                for (size_t pair = first; pair < last; pair += CLUSTER_SAMPLE_PAIRS) {
                    sampledKeys[pair / CLUSTER_SAMPLE_PAIRS] = indexPairs[2 * (pair - first)];
                }
            }
        }
        cluDbr.close();
        MMseqsNode::publishRunFile(s.clu + ".cluster_samples." + SSTR(MMseqsNode::rank), std::string(reinterpret_cast<const char *>(sampledKeys.data()), sampledKeys.size() * sizeof(uint64_t)));
    }
    if (isAligning && s.batchCount == 1) {
        openPrefFiles(s, s.pref);
    }
    s.logs = new AcceptedLog[MMseqsNode::nodeCount];
    s.nodeRequests = new NodeRequests[MMseqsNode::nodeCount];
    s.progressSeconds = 2.0 * (s.alignNodes - 1) / 100;
    for (unsigned int node = 0; node < MMseqsNode::nodeCount; node++) {
        s.logs[node].reader.index.file = s.clu + "_accepted." + SSTR(node);
        s.nodeRequests[node].progress.file = requestsName + "." + SSTR(node) + ".progress";
        s.nodeRequests[node].servedProgress.file = servedName + "." + SSTR(node) + ".progress";
    }
    s.assignedReader.index.file = s.assignedName;
    for (size_t i = 0; i < 2 && isAligning && s.alignNodes > 1 && s.batchCount == 1; i++) {
        s.servedBuffers[i].data = static_cast<char *>(malloc(s.servedBufferSize()));
        Util::checkAllocation(s.servedBuffers[i].data, "Can not allocate served sequence memory in Align2Clust");
    }

    Timer timer;
    if (s.cluKeyOffsets.empty() == false && S3Client::isEnabled()) {
        Debug(Debug::INFO) << "The aligning nodes copy the clusters from S3 to --local-tmp first\n";
        if (isAligning) {
            copyClusterFiles(s);
        }
    }
    const char *sequenceType = isSubset ? " representatives" : " sequences";
    Debug(Debug::INFO) << "Aligning the candidate pairs of " << representatives << sequenceType << " on " << s.alignNodes << " of " << MMseqsNode::nodeCount << " nodes and clustering the accepted pairs on node 0\n";
    if (s.assignedFiles > 0) {
        Debug(Debug::INFO) << "Going on after " << s.pref.batch + 1 << " of " << s.batchCount << " batches of an earlier run\n";
#pragma omp parallel
#pragma omp single
        while (s.assignedReader.count < s.assignedFiles) {
            readAssigned(s);
        }
        s.clusteredMembers = Util::countSetBits(s.covered.bits, 0, s.dbSize);
    }
    if (isAligning && s.classCount > 1) {
        // the threads decode the pref partitions as tasks
#pragma omp parallel
#pragma omp single
        splitPrefBySizeClass(s);
    }
    // copy into the space the size classes leave
    if (isAligning && par.localTmp.empty() == false) {
        reserveLocalBlocks(s);
    }

    // blocks from S3 are copied when they are loaded
    s.steps = (isAligning ? STEP_FETCH | (S3Client::isEnabled() ? 0 : STEP_COPY) : 0) | (MMseqsNode::isMaster() ? STEP_CLUSTER : 0);
    if (isAligning && MMseqsNode::nodeCount > 1) {
        s.steps |= STEP_READ_ASSIGNED;
    }
    if (isAligning && (s.alignNodes > 1 || s.batchCount > 1)) {
        s.steps |= STEP_RECEIVE;
    }
    if (isAligning && s.alignNodes > 1 && s.batchCount == 1) {
        s.steps |= STEP_PACK | STEP_WRITE;
    }
    const int teamSize = par.threads + 1;
    s.threadAligners.assign(teamSize, NULL);
    if (isAligning == false) {
        clusterOnMaster(s);
    } else {
#pragma omp parallel num_threads(teamSize)
        {
            unsigned int thread_idx = 0;
#ifdef OPENMP
            thread_idx = static_cast<unsigned int>(omp_get_thread_num());
            if (omp_get_num_threads() < teamSize) {
                Debug(Debug::ERROR) << "Cannot start " << teamSize << " threads for align2clust\n";
                EXIT(EXIT_FAILURE);
            }
#else
            Debug(Debug::ERROR) << "Cannot align a linfinity database without OpenMP\n";
            EXIT(EXIT_FAILURE);
#endif
            if (thread_idx == 0) {
                scheduleSteps(s);
            } else if (thread_idx == 1) {
                alignFetches(s);
            }
        }
    }
    MMseqsNode::printPhaseTime("aligning and clustering", timer);

    char percent[32];
    snprintf(percent, sizeof(percent), "%.1f", 100.0 * s.clusteredMembers / std::max(representatives, static_cast<size_t>(1)));
    Debug(Debug::INFO) << "Number of clusters: " << representatives - s.clusteredMembers << " from " << representatives << sequenceType << " (" << percent << "% fewer)\n";
    Debug(Debug::INFO) << "Sending the cluster pairs to the nodes of their representatives\n";
    for (int i = 0; i < teamSize; i++) {
        delete s.threadAligners[i];
    }
    delete[] s.stepPairs;
    delete[] s.firstReps;
    delete[] s.deferredRecords;
    delete[] s.deferredTargets;
    for (size_t i = 0; i < s.fetches.size(); i++) {
        free(s.fetches[i].data);
    }
    for (size_t i = 0; i < 2 * s.fetchMemberChecks.size(); i++) {
        free(s.fetchMemberChecks[i / 2].memberFetches[i % 2].data);
    }
    std::vector<Fetch>().swap(s.fetches);
    std::vector<PrefRecord>().swap(s.prefRecords);
    std::vector<uint64_t>().swap(s.prefTargets);
    delete s.classReader;
    std::vector<uint64_t>().swap(s.classWords);
    std::vector<PrefRecord>().swap(s.filteredRecords);
    std::vector<uint64_t>().swap(s.filteredTargets);
    std::vector<unsigned int>().swap(s.filteredSizes);
    delete[] s.loadedMembers;
    delete[] s.loadedMemberData;
    closePrefFiles(s.pref);
    for (size_t i = 0; i < 2; i++) {
        free(s.servedBuffers[i].data);
    }
    seqDbr.close();

    // unassigned keys are singletons
    size_t firstKey = nodeKeyOffsets[MMseqsNode::rank];
    size_t keyCount = nodeKeyOffsets[MMseqsNode::rank + 1] - firstKey;
    uint64_t *singletonBits = isSubset ? NULL : getSingletonBits(s.assigned, firstKey, keyCount);
    std::string pairsIndex = s.pairWriter->close(singletonBits, firstKey, keyCount);
    delete s.pairWriter;
    delete[] singletonBits;
    closeRepSegments(s);
    removeRepSegments(s, s.lastGroup);
    removeRepSegments(s, s.group);
    free(s.segmentData);
    if (s.sendDbr != NULL) {
        s.sendDbr->close();
        delete s.sendDbr;
    }
    if (s.batchCount == 1) {
        S3Client::removeObjects(s.finishedObjectKeys);
    }
    firstKey = balancedKeyOffsets[MMseqsNode::rank];
    keyCount = balancedKeyOffsets[MMseqsNode::rank + 1] - firstKey;
    singletonBits = isSubset ? NULL : getSingletonBits(s.assigned, firstKey, keyCount);
    if (s.batchCount > 1) {
        free(s.covered.bits);
    }
    free(s.assigned.bits);
    MMseqsNode::printPhaseTime("sending cluster pairs", timer);
    Debug(Debug::INFO) << "Writing the clusters on all nodes\n";
    LinfinityUtil::writeClustering(pairsIndex, pairsName, s.clu, singletonBits, firstKey, keyCount);
    delete[] singletonBits;
    MMseqsNode::printPhaseTime("writing clusters", timer);

    if (isAligning) {
        FileUtil::remove(s.acceptedName.c_str());
        FileUtil::remove(s.nodeRequests[MMseqsNode::rank].progress.file.c_str());
        FileUtil::remove(s.nodeRequests[MMseqsNode::rank].servedProgress.file.c_str());
        for (size_t i = 0; i < s.classFds.size(); i++) {
            close(s.classFds[i]);
        }
        for (size_t cluFile = 0; cluFile < s.cluIndexes.size(); cluFile++) {
            if (s.cluIndexes[cluFile].reader != NULL) {
                s.cluIndexes[cluFile].reader->close();
                delete s.cluIndexes[cluFile].reader;
            }
        }
    }
    delete[] s.logs;
    delete[] s.nodeRequests;
    for (size_t i = 0; i < s.copyFds.size(); i++) {
        close(s.sourceFds[i]);
        close(s.copyFds[i]);
        if (s.directCopyFds[i] != s.copyFds[i]) {
            close(s.directCopyFds[i]);
        }
    }
    MMseqsNode::removeExchanges(s.clu, std::vector<std::string>(1, pairsName));
    FileUtil::remove((s.clu + ".cluster_samples." + SSTR(MMseqsNode::rank)).c_str());
    if (MMseqsNode::isMaster()) {
        DBWriter::writeDbtypeFile(s.clu.c_str(), DBReader<DBKeyType>::setExtendedDbtype(Parameters::DBTYPE_CLUSTER_RES, Parameters::DBTYPE_EXTENDED_LINFINITY), false);
        // no restart without the settings
        FileUtil::remove(settingsFile.c_str());
        for (; s.removedAssignedFiles < s.assignedFiles; s.removedAssignedFiles++) {
            FileUtil::remove((s.assignedName + "." + SSTR(s.removedAssignedFiles)).c_str());
        }
        FileUtil::remove(s.assignedName.c_str());
        FileUtil::remove((s.clu + ".memory").c_str());
        FileUtil::remove((s.clu + ".block_cache").c_str());
        FileUtil::remove((s.clu + ".first_batch").c_str());
        rmdir(requestsName.c_str());
        rmdir(servedName.c_str());
    }
    return EXIT_SUCCESS;
}
