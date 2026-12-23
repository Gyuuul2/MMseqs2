#include "Align2clust.h"
#include "DistanceCalculator.h"
#include "Util.h"
#include "Parameters.h"
#include "Matcher.h"
#include "Debug.h"
#include "DBReader.h"
#include "DBWriter.h"
#include "QueryMatcher.h"
#include "IndexReader.h"
#include "FastSort.h"
#include "BlockAligner.h"
#include "SwipeAligner.h"
#include "Alignment.h"
#include "AlignmentSymmetry.h"
#include "MMseqsNode.h"
#include "FileUtil.h"
#include "NucleotideMatrix.h"
#include "MemoryMapped.h"
#include <atomic>
#include <climits>
#include <cstdlib>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <algorithm>
#include <unordered_map>
#include <unistd.h>

#ifdef OPENMP
#include <omp.h>
#endif

#define MIN_SIZE 32

struct ClusterResult {
    size_t sequenceIdx;
    DBLocalId representativeId;
    size_t prefSize;
    std::vector<DBLocalId> memberIds;
    std::vector<SwipeSeed> swipeSeeds;

    static bool compareByIdxReverse(const ClusterResult &first, const ClusterResult &second) {
        return first.sequenceIdx > second.sequenceIdx;
    }
};

struct SplitSet {
    size_t missingParts;
    std::vector<DBLocalId> memberIds;
};

struct SetCoverBucket {
    std::vector<SetCoverCandidate> sets;
    std::vector<DBLocalId> memberIds;
};

// with NOSORT the id of a key is the number of keys before it
struct KeyBits {
    uint64_t keyMask;
    size_t keysBefore;
};

// accepted targets of a result whose members are not checked yet
struct WaitingResult {
    // a copy, the members replace the sequences of the window
    std::string repSeq;
    std::vector<DBLocalId> memberIds;
    std::vector<std::pair<size_t, unsigned short>> targets;
    std::string aln;
    std::vector<std::string> targetAln;
};

struct PrefInfo {
    DBLocalId id;
    DBLocalId len;
    size_t size;

    static bool compareBySizeLengthAndId(const PrefInfo &first, const PrefInfo &second){
        if(first.size > second.size)
            return true;
        if(second.size > first.size)
            return false;
        if(first.len > second.len)
            return true;
        if(second.len > first.len)
            return false;
        if(first.id < second.id)
            return true;
        if(second.id < first.id)
            return false;
        return false;
    }
};

static std::mutex clusterMutex;
// never freed, threads may still wait at exit
static std::condition_variable &clusterCondition = *new std::condition_variable();
static std::condition_variable &reorderSpaceCondition = *new std::condition_variable();
static std::condition_variable &finishCondition = *new std::condition_variable();
static std::vector<ClusterResult> reorderSlots;
static std::vector<std::atomic<unsigned char>> reorderFilled;
static size_t reorderCapacity = 0;
// sets not assigned yet, by member count
static std::vector<SetCoverBucket> setCoverBuckets;
static size_t setCoverBucketBytes = 0;
static std::atomic<size_t> setCoverBytes(0);

static std::atomic<size_t> currentProcessPosition(0);
static size_t currentPrefSize = 0;
static bool allCalculationsDone = false;
static size_t clusterResultCount = 0;
static std::vector<std::vector<ClusterResult>> deferredSets;
static std::vector<size_t> unfinishedSetCounts;
static size_t finishBound = 0;
static std::atomic<bool> hasSetsToFinish(false);
static std::vector<ClusterResult> finishedSets;
static std::unordered_map<DBLocalId, SplitSet> splitSets;
static bool areSetsFinished = false;
static std::atomic<size_t> deferredSetBytes(0);
static size_t deferredSetLimit = 0;

static size_t getDeferredSetBytes(const ClusterResult &result) {
    return sizeof(ClusterResult) + result.memberIds.capacity() * sizeof(DBLocalId) + result.swipeSeeds.capacity() * sizeof(SwipeSeed);
}

static DBLocalId loadAssignedCluster(const ClusterAssignment *assignedCluster, size_t sequenceId) {
    return assignedCluster[sequenceId].load(std::memory_order_relaxed);
}

static void storeAssignedCluster(ClusterAssignment *assignedCluster, size_t sequenceId, DBLocalId representativeId) {
    assignedCluster[sequenceId].store(representativeId, std::memory_order_relaxed);
}

void appendAlignmentResult(std::string &alnResultBuffer, const Matcher::result_t &result, bool addBacktrace) {
    size_t start = alnResultBuffer.size();
    // a CIGAR has at most two characters per backtrace column
    alnResultBuffer.resize(start + 1024 + 2 * result.backtrace.length());
    size_t len = Matcher::resultToBuffer(&alnResultBuffer[start], result, addBacktrace);
    alnResultBuffer.resize(start + len);
}

void NucleotideAligners::mapReverseQuery(Sequence &query) {
    if (isReverseQueryMapped) {
        return;
    }
    NucleotideMatrix *nucleotideMatrix = static_cast<NucleotideMatrix *>(query.subMat);
    const char *querySequence = query.getSeqData();
    reverseQuerySeqBuffer.resize(query.L);
    for (int pos = query.L - 1; pos > -1; pos--) {
        unsigned char res = query.subMat->aa2num[static_cast<unsigned char>(querySequence[pos])];
        reverseQuerySeqBuffer[(query.L - 1) - pos] = query.subMat->num2aa[nucleotideMatrix->reverseResidue(res)];
    }
    reverseQuery.mapSequence(query.getId(), query.getDbKey(), reverseQuerySeqBuffer.c_str(), query.L);
    reverseBlockAligner.setQuery(&reverseQuery);
    isReverseQueryMapped = true;
}

// negative seedQuery = reverse strand
static void addSeedTarget(SwipeTargets &swipeTargets, NucleotideAligners *nucleotideAligners, Sequence &query, BlockAligner &blockAligner,
                          Sequence &target, DBKeyType key, const SwipeSeed &seed) {
    if (seed.seedQuery > 0) {
        swipeTargets.addTarget(query, blockAligner.getQueryCompBias(), target, key, seed.seedQuery, seed.seedTarget);
        return;
    }
    nucleotideAligners->mapReverseQuery(query);
    swipeTargets.swapStrand();
    swipeTargets.addTarget(nucleotideAligners->reverseQuery, nucleotideAligners->reverseBlockAligner.getQueryCompBias(), target, key, -seed.seedQuery, seed.seedTarget);
    swipeTargets.swapStrand();
}

static size_t getSetCoverBucketBytes(const SetCoverBucket &bucket) {
    return bucket.sets.capacity() * sizeof(SetCoverCandidate) + bucket.memberIds.capacity() * sizeof(DBLocalId);
}

static void addSetCoverCandidate(DBLocalId representativeId, const DBLocalId *members, size_t memberCount) {
    if (memberCount <= 1) {
        return;
    }
    if (memberCount >= setCoverBuckets.size()) {
        setCoverBuckets.resize(memberCount + 1);
    }
    SetCoverBucket &bucket = setCoverBuckets[memberCount];
    setCoverBucketBytes -= getSetCoverBucketBytes(bucket);
    const SetCoverCandidate candidate = { representativeId, memberCount, bucket.memberIds.size() };
    bucket.sets.push_back(candidate);
    bucket.memberIds.insert(bucket.memberIds.end(), members, members + memberCount);
    setCoverBucketBytes += getSetCoverBucketBytes(bucket);
}

// greedy set cover of the sets larger than maxSetSize, the higher rep first at equal size
static void assignSetCoverCandidates(size_t maxSetSize, ClusterAssignment *assignedCluster) {
    while (setCoverBuckets.size() > maxSetSize + 1) {
        SetCoverBucket &bucket = setCoverBuckets.back();
        SORT_SERIAL(bucket.sets.begin(), bucket.sets.end(), SetCoverComparator());
        while (bucket.sets.empty() == false) {
            const SetCoverCandidate candidate = bucket.sets.back();
            bucket.sets.pop_back();
            if (loadAssignedCluster(assignedCluster, candidate.representativeId) != DB_LOCAL_ID_INVALID) {
                continue;
            }
            DBLocalId *members = bucket.memberIds.data() + candidate.memberOffset;
            size_t valid = 0;
            for (size_t i = 0; i < candidate.memberCount; i++) {
                if (loadAssignedCluster(assignedCluster, members[i]) == DB_LOCAL_ID_INVALID) {
                    members[valid++] = members[i];
                }
            }
            if (valid <= 1) {
                continue;
            }
            // requeue sets that lost members, always into a smaller bucket
            if (valid != candidate.memberCount) {
                addSetCoverCandidate(candidate.representativeId, members, valid);
                continue;
            }
            for (size_t i = 0; i < candidate.memberCount; i++) {
                storeAssignedCluster(assignedCluster, members[i], candidate.representativeId);
            }
        }
        setCoverBucketBytes -= getSetCoverBucketBytes(bucket);
        setCoverBuckets.pop_back();
    }
}

static size_t computeReorderCapacity(size_t memoryLimit, size_t fixedMemory, size_t resultSize, size_t resultCount, size_t minCapacity, bool isDeferring, size_t &deferredLimit) {
    size_t budget = 0;
    if (memoryLimit > fixedMemory) {
        budget = static_cast<size_t>(static_cast<double>(memoryLimit - fixedMemory) * 0.9);
    }

    // the reorder buffer takes at most half when deferring
    size_t capacity = std::min(resultCount, std::max(minCapacity, (isDeferring ? budget / 2 : budget) / resultSize));
    capacity = std::max((size_t) 1, capacity);
    deferredLimit = budget - std::min(budget, capacity * resultSize);

    return capacity;
}

// lock only beyond the buffer or for the next in order
static void pushClusterResult(ClusterResult &&clusterResult) {
    size_t idx = clusterResult.sequenceIdx;
    if (idx >= currentProcessPosition + reorderCapacity) {
        std::unique_lock<std::mutex> lock(clusterMutex);
        // the next result in order never waits
        while ((allCalculationsDone || idx < currentProcessPosition + reorderCapacity) == false) {
            reorderSpaceCondition.wait(lock);
        }
    }
    size_t slot = idx % reorderCapacity;
    reorderSlots[slot] = std::move(clusterResult);
    reorderFilled[slot] = 1;
    if (idx == currentProcessPosition) {
        // avoid a lost wakeup
        { std::lock_guard<std::mutex> lock(clusterMutex); }
        clusterCondition.notify_one();
    }
}

// call with clusterMutex
static void addFinishedSet(ClusterResult &result, int mode) {
    std::unordered_map<DBLocalId, SplitSet>::iterator splitSet = splitSets.find(result.representativeId);
    if (splitSet != splitSets.end()) {
        std::vector<DBLocalId> &memberIds = splitSet->second.memberIds;
        memberIds.insert(memberIds.end(), result.memberIds.begin(), result.memberIds.end());
        if (splitSet->second.missingParts > 0) {
            splitSet->second.missingParts--;
            return;
        }
        // the two strands of a target can be in different parts
        SORT_SERIAL(memberIds.begin(), memberIds.end());
        memberIds.erase(std::unique(memberIds.begin(), memberIds.end()), memberIds.end());
        result.memberIds.swap(memberIds);
        splitSets.erase(splitSet);
    }
    if (mode == Parameters::SET_COVER) {
        finishedSets.push_back(std::move(result));
    } else {
        size_t slot = result.sequenceIdx % reorderCapacity;
        reorderSlots[slot] = std::move(result);
        std::vector<SwipeSeed>().swap(reorderSlots[slot].swipeSeeds);
        reorderFilled[slot] = 1;
    }
}

static float parsePrecisionLib(const std::string &scoreFile, double targetSeqid, double targetCov, double targetPrecision) {
    std::stringstream in(scoreFile);
    std::string line;
    int intTargetSeqid = static_cast<int>((targetSeqid + 0.0001) * 100);
    int seqIdRest = (intTargetSeqid % 5);
    targetSeqid = static_cast<float>(intTargetSeqid - seqIdRest) / 100;
    targetCov = static_cast<float>(static_cast<int>((targetCov + 0.0001) * 10)) / 10;
    
    while (std::getline(in, line)) {
        std::vector<std::string> values = Util::split(line, " ");
        float cov = strtod(values[0].c_str(), NULL);
        float seqid = strtod(values[1].c_str(), NULL);
        float scorePerCol = strtod(values[2].c_str(), NULL);
        float precision = strtod(values[3].c_str(), NULL);
        if (MathUtil::AreSame(cov, targetCov) && MathUtil::AreSame(seqid, targetSeqid) && precision >= targetPrecision) {
            return scorePerCol;
        }
    }
    
    if (MMseqsNode::isMaster()) {
        Debug(Debug::WARNING) << "Can not find any score per column for coverage "
                              << targetCov << " and sequence identity " << targetSeqid
                              << ". No hit will be filtered.\n";
    }
    return 0;
}

static void writeClustering(DBWriter *dbWriter, const std::pair<DBKeyType, DBKeyType> * results, size_t dbSize) {
    std::string resultString;
    resultString.reserve(1024 * 1024 * 1024);
    char buffer[32];
    DBKeyType previousRepresentativeKey = DB_KEY_INVALID;
    
    Debug::Progress progress(dbSize);
    for (size_t i = 0; i < dbSize; i++) {
        progress.updateProgress(i);
        DBKeyType currentRepresentativeKey = results[i].first;
        
        if (previousRepresentativeKey != currentRepresentativeKey) {
            if (previousRepresentativeKey != DB_KEY_INVALID) {
                dbWriter->writeData(resultString.c_str(), resultString.length(), previousRepresentativeKey);
            }
            resultString.clear();
            char *outPos = Itoa::u64toa_sse2(static_cast<uint64_t>(currentRepresentativeKey), buffer);
            resultString.append(buffer, (outPos - buffer - 1));
            resultString.push_back('\n');
        }
        
        DBKeyType memberKey = results[i].second;
        if (memberKey != currentRepresentativeKey) {
            char *outPos = Itoa::u64toa_sse2(static_cast<uint64_t>(memberKey), buffer);
            resultString.append(buffer, (outPos - buffer - 1));
            resultString.push_back('\n');
        }
        
        previousRepresentativeKey = currentRepresentativeKey;
    }
    
    if (previousRepresentativeKey != DB_KEY_INVALID) {
        dbWriter->writeData(resultString.c_str(), resultString.length(), previousRepresentativeKey);
    }
}

// N scores 0, as in the ksw2 alignments of Matcher
static BaseMatrix *createNucleotideMatrix(const Parameters &par) {
    NucleotideMatrix *subMat = new NucleotideMatrix(par.scoringMatrixFile.values.nucleotide().c_str(), 1.0, 0.0);
    int wildcard = subMat->aa2num[static_cast<int>('X')];
    for (int a = 0; a < subMat->alphabetSize; a++) {
        subMat->subMatrix[a][wildcard] = 0;
        subMat->subMatrix[wildcard][a] = 0;
    }
    return subMat;
}

AlignmentScoring::AlignmentScoring(const Parameters &par, size_t dbResidues, int dbtype)
    : isNucleotide(Parameters::isEqualDbtype(dbtype, Parameters::DBTYPE_NUCLEOTIDES)),
      seqType(isNucleotide ? Parameters::DBTYPE_NUCLEOTIDES : Parameters::DBTYPE_AMINO_ACIDS),
      subMat(isNucleotide ? createNucleotideMatrix(par)
                          : new SubstitutionMatrix(par.scoringMatrixFile.values.aminoacid().c_str(), 2.0, 0.0)),
      fastMatrix(SubstitutionMatrix::createAsciiSubMat(*subMat)),
      biasTable(SwipeAligner::createBiasTable(subMat, par.compBiasCorrectionScale)),
      gapOpen(isNucleotide ? par.gapOpen.values.nucleotide() : par.gapOpen.values.aminoacid()),
      gapExtend(isNucleotide ? par.gapExtend.values.nucleotide() : par.gapExtend.values.aminoacid()),
      alignerGapOpen(isNucleotide ? gapOpen + gapExtend : gapOpen),
      scorePerColThreshold(parsePrecisionLib((par.covMode == Parameters::COV_MODE_BIDIRECTIONAL)
                                                 ? (isNucleotide ? getNuclCovSeqidQscPercMinDiag() : getCovSeqidQscPercMinDiag())
                                                 : (isNucleotide ? getNuclCovSeqidQscPercMinDiagTargetCov() : getCovSeqidQscPercMinDiagTargetCov()),
                                             par.seqIdThr, par.covThr, 0.98)),
      evaluer(dbResidues, subMat, gapOpen, gapExtend),
      xDrop(isNucleotide ? static_cast<int>(std::ceil(100 * std::log(2.0) / evaluer.getLambda())) : MIN_SIZE * gapExtend + gapOpen),
      floorDistance(isNucleotide ? xDrop + 1 : 222),
      bandSide(2 * (std::max(xDrop - alignerGapOpen, 0) / gapExtend + 1)),
      memoryLimit(Util::computeMemory(par.splitMemoryLimit)), threads(par.threads) {}

static bool canBeCoveredOnDiagonals(const Parameters &par, int queryLength, int targetLength, int &minDiag, int &maxDiag) {
    int diagBand = std::max(queryLength, targetLength) + targetLength;
    if (par.covMode == Parameters::COV_MODE_BIDIRECTIONAL) {
        diagBand = static_cast<int>((1.0f - par.covThr) * std::max(queryLength, targetLength) + (1.0f - par.seqIdThr) * (queryLength + targetLength)) + 1;
    }
    int minOverlap = static_cast<int>(std::ceil(Util::computeMinOverlap(Parameters::CLUST_LINEAR_DIAG_BAND_COV_SCALE * par.covThr, par.covMode,
                                                                            static_cast<float>(queryLength), static_cast<float>(targetLength))));
    minDiag = std::max(-diagBand, minOverlap - targetLength);
    maxDiag = std::min(diagBand, queryLength - minOverlap);
    return minDiag <= maxDiag;
}

// 0 if the keys are too sparse for KeyBits
static size_t getKeyBitsMemory(DBReader<DBKeyType> *reader) {
    size_t memory = (reader->getLastKey() / 64 + 1) * sizeof(KeyBits);
    return (memory <= reader->getSize() * sizeof(ClusterAssignment)) ? memory : 0;
}

// from the index text if the index is not loaded
static KeyBits *createKeyBits(DBReader<DBKeyType> *reader, char *indexText, size_t indexTextSize) {
    size_t keyWords = getKeyBitsMemory(reader) / sizeof(KeyBits);
    if (keyWords == 0) {
        return NULL;
    }
    KeyBits *keyBits = new(std::nothrow) KeyBits[keyWords];
    Util::checkAllocation(keyBits, "Can not allocate keyBits memory in Align2Clust");
    memset(keyBits, 0, sizeof(KeyBits) * keyWords);
    if (indexText != NULL) {
        size_t pageSize = Util::getPageSize();
#pragma omp parallel
        {
            std::vector<DBReader<DBKeyType>::Index> entries;
#pragma omp for schedule(dynamic, 16)
            for (size_t page = 0; page < indexTextSize; page += pageSize) {
                reader->readIndexLines(indexText, page, std::min(indexTextSize, page + pageSize), entries);
                for (size_t j = 0; j < entries.size(); j++) {
                    __sync_fetch_and_or(&keyBits[entries[j].id / 64].keyMask, 1ull << (entries[j].id % 64));
                }
            }
        }
    } else {
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < reader->getSize(); i++) {
            size_t key = reader->getDbKey(i);
            __sync_fetch_and_or(&keyBits[key / 64].keyMask, 1ull << (key % 64));
        }
    }
    for (size_t i = 0, keyCount = 0; i < keyWords; i++) {
        keyBits[i].keysBefore = keyCount;
        keyCount += __builtin_popcountll(keyBits[i].keyMask);
    }
    return keyBits;
}

static size_t getId(const KeyBits *keyBits, DBReader<DBKeyType> *reader, DBKeyType key) {
    if (keyBits == NULL) {
        return reader->getId(key);
    }
    if (key > reader->getLastKey() || ((keyBits[key / 64].keyMask >> (key % 64)) & 1) == 0) {
        return DB_ENTRY_NOT_FOUND;
    }
    return keyBits[key / 64].keysBefore + __builtin_popcountll(keyBits[key / 64].keyMask & ((1ull << (key % 64)) - 1));
}

static void getClusterMembers(DBReader<DBKeyType> *cluDbr, const KeyBits *cluKeyBits, DBKeyType targetKey, unsigned int threadIdx, std::vector<DBKeyType> &memberKeys) {
    memberKeys.clear();
    for (char *cluData = cluDbr->getData(getId(cluKeyBits, cluDbr, targetKey), threadIdx); *cluData != '\0'; cluData = Util::skipLine(cluData)) {
        DBKeyType key = Util::fast_atoi<DBKeyType>(cluData);
        if (key != targetKey) {
            memberKeys.push_back(key);
        }
    }
}

static Matcher::result_t createSwipeResult(const Parameters &par, EvalueComputation &evaluer, DBKeyType key, int rawScore, const s_align &alignment,
                                           int queryLength, int targetLength, const std::string &backtrace) {
    float seqId = Util::computeSeqId(par.seqIdMode, alignment.identicalAACnt, queryLength, targetLength, backtrace.size());
    return Matcher::result_t(key, static_cast<int>(evaluer.computeBitScore(rawScore) + 0.5),
                             SmithWaterman::computeCov(alignment.qStartPos1, alignment.qEndPos1, queryLength),
                             SmithWaterman::computeCov(alignment.dbStartPos1, alignment.dbEndPos1, targetLength), seqId,
                             evaluer.computeEvalue(rawScore, queryLength), backtrace.size(), alignment.qStartPos1, alignment.qEndPos1, queryLength,
                             alignment.dbStartPos1, alignment.dbEndPos1, targetLength, par.addBacktrace ? backtrace : std::string());
}

static bool canSwipeForwardPass(const Parameters &par, EvalueComputation &evaluer, const s_align &alignment, int queryLength, int targetLength) {
    if (alignment.dbEndPos1 < 0 || alignment.qEndPos1 < 0) {
        return false;
    }
    float qCov = SmithWaterman::computeCov(0, alignment.qEndPos1, queryLength);
    float tCov = SmithWaterman::computeCov(0, alignment.dbEndPos1, targetLength);
    return Util::hasCoverage(par.covThr, par.covMode, qCov, tCov) && evaluer.computeEvalue(alignment.score1, queryLength) <= par.evalThr;
}

// join the forward and backward extension at the seed cell
bool checkSwipeExtensions(const Parameters &par, SwipeTargets &swipeTargets, size_t i, Matcher::result_t &result) {
    const s_align &forward = swipeTargets.aligns[i];
    const s_align &backward = swipeTargets.backAligns[i];
    int rawScore = static_cast<int>(forward.score1) + static_cast<int>(backward.score1)
                         - swipeTargets.extender.getCellScore(swipeTargets.queryIds[i], swipeTargets.seedQueries[i], swipeTargets.targets[i][swipeTargets.seedTargets[i]]);
    std::string &gappedBacktrace = swipeTargets.gappedBacktrace;
    const SwipeExtender::Backtrace &backBacktrace = swipeTargets.backBacktraces[i];
    const SwipeExtender::Backtrace &forwardBacktrace = swipeTargets.backtraces[i];
    gappedBacktrace.assign(swipeTargets.backtraceData, backBacktrace.offset, backBacktrace.length - 1);
    gappedBacktrace.append(swipeTargets.backtraceData, forwardBacktrace.offset, forwardBacktrace.length);
    s_align joined = forward;
    joined.qStartPos1 = backward.qStartPos1;
    joined.dbStartPos1 = backward.dbStartPos1;
    const char *querySequence = swipeTargets.repSeqData.data() + swipeTargets.repOffsets[swipeTargets.queryIds[i]];
    const char *targetSequence = swipeTargets.targetSequences[i];
    joined.identicalAACnt = 0;
    for (size_t b = 0, q = joined.qStartPos1, t = joined.dbStartPos1; b < gappedBacktrace.size(); b++) {
        char op = gappedBacktrace[b];
        joined.identicalAACnt += (op == 'M' && (querySequence[q] & static_cast<unsigned char>(~0x20)) == (targetSequence[t] & static_cast<unsigned char>(~0x20)));
        q += (op != 'D');
        t += (op != 'I');
    }
    result = createSwipeResult(par, swipeTargets.evaluer, swipeTargets.targetKeys[i], rawScore, joined, swipeTargets.repLengths[swipeTargets.queryIds[i]], swipeTargets.lengths[i],
                               gappedBacktrace);
    return Alignment::checkCriteria(result, false, par.evalThr, par.seqIdThr, par.alnLenThr, par.covMode, par.covThr);
}

// as Alignment::checkCriteria, no identities when the ungapped score is 0 (positions -1)
static bool checkUngappedCriteria(const Parameters &par, const BlockAligner::UngappedAln_res &alignment, const char *querySequence, const char *targetSequence,
                                  int queryLength, int targetLength, float &seqId) {
    bool hasEvalue = (alignment.eval <= par.evalThr);
    int identicalCount = 0;
    if (hasEvalue && alignment.qStart >= 0 && alignment.tStart >= 0 && alignment.qEnd >= alignment.qStart) {
        for (int q = alignment.qStart; q <= alignment.qEnd; q++) {
            char queryLetter = querySequence[q] & static_cast<unsigned char>(~0x20);
            char targetLetter = targetSequence[alignment.tStart + (q - alignment.qStart)] & static_cast<unsigned char>(~0x20);
            identicalCount += (queryLetter == targetLetter) ? 1 : 0;
        }
    }
    seqId = Util::computeSeqId(par.seqIdMode, identicalCount, queryLength, targetLength, alignment.alnLen);
    return hasEvalue && alignment.alnLen >= par.alnLenThr && Util::hasCoverage(par.covThr, par.covMode, alignment.qcov, alignment.tcov)
           && seqId >= (par.seqIdThr - std::numeric_limits<float>::epsilon());
}

// seed after the first 3 matches in a row
static bool findMatchSeed(const char *querySequence, const char *targetSequence, const BlockAligner::UngappedAln_res &alignment, int &seedQuery, int &seedTarget) {
    if (alignment.qStart == -1 || alignment.tStart == -1) {
        return false;
    }
    for (int i = 0; i <= alignment.alnLen - 3; ++i) {
        int queryPos = alignment.qStart + i;
        int targetPos = alignment.tStart + i;
        if (querySequence[queryPos] == targetSequence[targetPos] &&
            querySequence[queryPos + 1] == targetSequence[targetPos + 1] &&
            querySequence[queryPos + 2] == targetSequence[targetPos + 2]) {
            seedQuery = queryPos + 1;
            seedTarget = targetPos + 1;
            return true;
        }
    }
    return false;
}

static bool extendSeed(const Parameters &par, BlockAligner &blockAligner, bool &blockAlignerInitialized, Sequence &query, Sequence &target,
                       const AlignmentScoring &scoring, int seedQuery, int seedTarget, Matcher::result_t &result) {
    if (blockAlignerInitialized == false) {
        blockAligner.initQuery(&query);
        blockAlignerInitialized = true;
    }
    std::string gappedBacktrace;
    s_align gappedAlignment = blockAligner.bandedalign(&target, seedQuery, seedTarget,
                                                       gappedBacktrace, scoring.xDrop, par.covThr, par.covMode);
    if (gappedAlignment.evalue < 0 || gappedBacktrace.empty()) {
        return false;
    }
    unsigned int gappedAlnLength = gappedBacktrace.size();
    double gappedSeqId = Util::computeSeqId(par.seqIdMode, gappedAlignment.identicalAACnt,
                                           query.L, target.L, gappedAlnLength);
    result = Matcher::result_t(
        target.getDbKey(), gappedAlignment.score1, gappedAlignment.qCov, gappedAlignment.tCov,
        gappedSeqId, gappedAlignment.evalue, gappedAlnLength,
        gappedAlignment.qStartPos1, gappedAlignment.qEndPos1, query.L,
        gappedAlignment.dbStartPos1, gappedAlignment.dbEndPos1, target.L, gappedBacktrace
    );
    return Alignment::checkCriteria(result, false, par.evalThr, par.seqIdThr,
                                    par.alnLenThr, par.covMode, par.covThr);
}

void alignMembersSwipe(const Parameters &par, Matcher &matcher, bool &matcherInitialized, MemberChecks &memberChecks, Sequence &query, Sequence &element,
                       DBReader<DBKeyType> *cluSeqDbr, unsigned int swMode, unsigned int threadIdx, bool withRecords) {
    SwipeBatch &swipeMembers = *memberChecks.swipeMembers;
    NucleotideAligners *nucleotideAligners = memberChecks.nucleotideAligners;
    std::vector<size_t> &gappedMemberBatchIndices = memberChecks.gappedMemberBatchIndices;
    std::vector<size_t> &openMembers = memberChecks.openMembers;
    openMembers.clear();
    for (size_t g = 0; g < swipeMembers.gapped.size(); g++) {
        openMembers.push_back(g);
    }
    // member strand is unknown
    int strandCount = (nucleotideAligners != NULL) ? nucleotideAligners->strandCount : 1;
    bool isNucleotideLane = nucleotideAligners != NULL && SwipeAligner::canTraceBack(query.L);
    for (int strand = 0; strand < strandCount && openMembers.empty() == false; strand++) {
        bool isReverse = (strand == 1);
        bool isLastStrand = (strand == strandCount - 1);
        if (isReverse) {
            nucleotideAligners->mapReverseQuery(query);
            swipeMembers.startRep();
        }
        Sequence &strandQuery = isReverse ? nucleotideAligners->reverseQuery : query;
        gappedMemberBatchIndices.assign(swipeMembers.gapped.size(), SIZE_MAX);
        swipeMembers.entries.clear();
        for (size_t o = 0; o < openMembers.size(); o++) {
            size_t g = openMembers[o];
            if (isNucleotideLane || (nucleotideAligners == NULL && memberChecks.checks[memberChecks.gappedMemberChecks[g]].isLaneMember[swipeMembers.gapped[g]])) {
                gappedMemberBatchIndices[g] = swipeMembers.entries.size();
                swipeMembers.entries.push_back(g);
            }
        }
        size_t laneCount = swipeMembers.entries.size();
        if (laneCount > 0) {
            swipeMembers.select(laneCount);
            swipeMembers.laneLengths.resize(laneCount);
            for (size_t l = 0; l < laneCount; l++) {
                swipeMembers.laneLengths[l] = swipeMembers.lengths[swipeMembers.entries[l]];
            }
            swipeMembers.setQuery(strandQuery);
            swipeMembers.aligner.alignForward(laneCount, swipeMembers.targets.data(), swipeMembers.laneLengths.data(), swipeMembers.aligns.data());
            for (size_t l = 0; l < laneCount; l++) {
                const s_align &alignment = swipeMembers.aligns[l];
                if (alignment.word < 2 && canSwipeForwardPass(par, swipeMembers.evaluer, alignment, query.L, swipeMembers.laneLengths[l]) == false) {
                    size_t g = swipeMembers.entries[l];
                    if (isLastStrand) {
                        memberChecks.checks[memberChecks.gappedMemberChecks[g]].isPassing = false;
                    } else {
                        // try the next strand
                        gappedMemberBatchIndices[g] = SIZE_MAX;
                    }
                }
                swipeMembers.diagonals[l] = alignment.dbEndPos1 - alignment.qEndPos1;
                swipeMembers.columnEnds[l] = alignment.dbEndPos1 + 1;
                swipeMembers.minScores[l] = alignment.score1;
            }
            swipeMembers.aligner.alignBanded(laneCount, swipeMembers.targets.data(), swipeMembers.laneLengths.data(), swipeMembers.diagonals.data(),
                                             swipeMembers.aligns.data(), swipeMembers.backtraces.data(), swipeMembers.columnEnds.data(), swipeMembers.minScores.data());
        }

        size_t openCount = 0;
        for (size_t o = 0; o < openMembers.size(); o++) {
            size_t g = openMembers[o];
            MemberCheck &check = memberChecks.checks[memberChecks.gappedMemberChecks[g]];
            if (check.isPassing == false) {
                continue;
            }
            size_t i = swipeMembers.gapped[g];
            DBKeyType elementKey = check.memberKeys[i];
            size_t elementId = check.memberIds[i];
            element.mapSequence(elementId, elementKey, check.memberData.empty() ? cluSeqDbr->getData(elementId, threadIdx) : check.memberData[i], check.lengths[i]);
            size_t l = gappedMemberBatchIndices[g];
            Matcher::result_t res_element;
            bool isAligned = true;
            if (l != SIZE_MAX && swipeMembers.aligns[l].word < 2) {
                res_element = createSwipeResult(par, swipeMembers.evaluer, elementKey, swipeMembers.minScores[l], swipeMembers.aligns[l], query.L, element.L, swipeMembers.backtraces[l]);
                if (isReverse) {
                    std::swap(res_element.dbStartPos, res_element.dbEndPos);
                }
            } else if (nucleotideAligners == NULL) {
                if (matcherInitialized == false) {
                    matcher.initQuery(&query);
                    matcherInitialized = true;
                }
                res_element = matcher.getSWResult(&element, 0, false, par.covMode, par.covThr, par.evalThr, swMode, par.seqIdMode, false);
            } else {
                // no exact nucleotide fallback
                isAligned = false;
            }
            if (isAligned == false || Alignment::checkCriteria(res_element, false, par.evalThr, par.seqIdThr, par.alnLenThr, par.covMode, par.covThr) == false) {
                if (isLastStrand) {
                    check.isPassing = false;
                } else {
                    openMembers[openCount++] = g;
                }
                continue;
            }
            if (withRecords) {
                appendAlignmentResult(check.records[i], res_element, par.addBacktrace);
            }
        }
        openMembers.resize(openCount);
    }
}

bool canCoverMember(const Parameters &par, int queryLength, int memberLength) {
    int minDiag, maxDiag;
    return Util::canBeCovered(par.covThr, par.covMode, queryLength, memberLength)
           && (par.diagonalMode != Parameters::DIAGONAL_MODE_UNGAPPED || canBeCoveredOnDiagonals(par, queryLength, memberLength, minDiag, maxDiag));
}

// rounds of at least 4 members share the SWIPE lanes
bool isSwipeLaneMember(size_t position, size_t memberCount) {
    size_t roundSize = 1;
    while (2 * roundSize - 1 <= position) {
        roundSize *= 2;
    }
    return std::min(roundSize, memberCount - (roundSize - 1)) >= 4;
}

void prepareMemberChecks(const Parameters &par, Sequence &query, DBReader<DBKeyType> *cluSeqDbr, bool withRecords, MemberChecks &memberChecks, size_t checkBegin, size_t checkEnd) {
    int queryLength = query.L;
    memberChecks.blockAlignerInitialized = false;
    for (size_t g = checkBegin; g < checkEnd; g++) {
        MemberCheck &check = memberChecks.checks[g];
        check.nextMember = 0;
        check.isPassing = true;
        check.order.resize(check.memberKeys.size());
        check.memberIds.resize(check.memberKeys.size());
        check.lengths.resize(check.memberKeys.size());
        for (size_t i = 0; i < check.memberKeys.size(); i++) {
            check.order[i] = i;
            check.memberIds[i] = getId(memberChecks.memberKeyBits, cluSeqDbr, check.memberKeys[i]);
            check.lengths[i] = static_cast<int>(cluSeqDbr->getSeqLen(check.memberIds[i]));
            if (canCoverMember(par, query.L, check.lengths[i]) == false) {
                check.isPassing = false;
                break;
            }
        }
        if (check.isPassing == false) {
            continue;
        }
        // most different lengths first
        const std::vector<int> &memberLengths = check.lengths;
        std::stable_sort(check.order.begin(), check.order.end(), [&memberLengths, queryLength](size_t first, size_t second) {
            return std::abs(memberLengths[first] - queryLength) > std::abs(memberLengths[second] - queryLength);
        });
        if (check.isLaneMember.empty()) {
            check.isLaneMember.resize(check.order.size());
            for (size_t o = 0; o < check.order.size(); o++) {
                check.isLaneMember[check.order[o]] = isSwipeLaneMember(o, check.order.size());
            }
        }
        if (withRecords) {
            check.records.assign(check.memberKeys.size(), std::string());
        }
    }
}

bool alignNextMembers(const Parameters &par, BlockAligner &blockAligner, Matcher &matcher, bool &matcherInitialized, Sequence &query, Sequence &element,
                      DBReader<DBKeyType> *cluSeqDbr, unsigned int swMode, unsigned int threadIdx, bool withRecords, MemberChecks &memberChecks,
                      size_t checkBegin, size_t checkEnd, size_t batchSize) {
    SwipeBatch *swipeMembers = memberChecks.swipeMembers;
    NucleotideAligners *nucleotideAligners = memberChecks.nucleotideAligners;
    // member strand is unknown
    int strandCount = (nucleotideAligners != NULL) ? nucleotideAligners->strandCount : 1;
    bool isOwnDiagonal = nucleotideAligners != NULL || par.diagonalMode == Parameters::DIAGONAL_MODE_UNGAPPED;
    bool isExactDiagonal = nucleotideAligners != NULL && par.diagonalMode == Parameters::DIAGONAL_MODE_KMER;
    Matcher::result_t elementResult;
    bool hasOpenCheck = false;
    for (size_t g = checkBegin; g < checkEnd; g++) {
        MemberCheck &check = memberChecks.checks[g];
        if (check.isPassing == false || check.nextMember == check.memberKeys.size()) {
            continue;
        }
        hasOpenCheck = true;
        size_t batchEnd = std::min(check.memberKeys.size(), check.nextMember + batchSize);
        for (size_t o = check.nextMember; o < batchEnd && check.isPassing; o++) {
            size_t i = check.order[o];
            DBKeyType elementKey = check.memberKeys[i];
            size_t elementId = check.memberIds[i];
            size_t elementLength = check.lengths[i];

            // 1. ungapped alignment
            element.mapSequence(elementId, elementKey, check.memberData.empty() ? cluSeqDbr->getData(elementId, threadIdx) : check.memberData[i], elementLength);
            if (Util::canBeCovered(par.covThr, par.covMode, query.L, element.L) == false) {
                check.isPassing = false;
                break;
            }
            int minDiag, maxDiag;
            if (isOwnDiagonal && canBeCoveredOnDiagonals(par, query.L, element.L, minDiag, maxDiag) == false) {
                check.isPassing = false;
                break;
            }
            const char *elementSequence = BlockAligner::getIdentityData(&element);
            int elementDiagonal = check.startDiagonal;
            BlockAligner::UngappedAln_res elementUngappedAlignment;
            SwipeSeed seeds[2];
            int seedCount = 0;
            bool isAccepted = false;
            bool isReverse = false;
            for (int strand = 0; strand < strandCount && isAccepted == false; strand++) {
                isReverse = (strand == 1);
                if (isReverse) {
                    nucleotideAligners->mapReverseQuery(query);
                }
                Sequence &strandQuery = isReverse ? nucleotideAligners->reverseQuery : query;
                BlockAligner &aligner = isReverse ? nucleotideAligners->reverseBlockAligner : blockAligner;
                const char *querySequence = BlockAligner::getIdentityData(&strandQuery);
                if (isOwnDiagonal) {
                    elementDiagonal = aligner.computeBestDiagonal(&element, minDiag, maxDiag);
                }
                elementUngappedAlignment = aligner.ungappedAlign(&element, elementDiagonal, isExactDiagonal);

                // 2. check the criteria
                float elementSeqId = 0;
                if (checkUngappedCriteria(par, elementUngappedAlignment, querySequence, elementSequence, query.L, elementLength, elementSeqId)) {
                    isAccepted = true;
                    if (withRecords) {
                        std::string elementBacktrace = par.addBacktrace ? std::string(elementUngappedAlignment.alnLen, 'M') : std::string();
                        elementResult = Matcher::result_t(elementKey, elementUngappedAlignment.bitScore, elementUngappedAlignment.qcov,
                            elementUngappedAlignment.tcov, elementSeqId, elementUngappedAlignment.eval, elementUngappedAlignment.alnLen,
                            elementUngappedAlignment.qStart, elementUngappedAlignment.qEnd, query.L,
                            elementUngappedAlignment.tStart, elementUngappedAlignment.tEnd, elementLength, elementBacktrace);
                    }
                } else if (memberChecks.swipeTargets != NULL) {
                    int seedQuery, seedTarget;
                    if (findMatchSeed(querySequence, elementSequence, elementUngappedAlignment, seedQuery, seedTarget)) {
                        SwipeSeed seed = { 0, isReverse ? -seedQuery : seedQuery, seedTarget };
                        seeds[seedCount++] = seed;
                    }
                } else {
                    int seedQuery, seedTarget;
                    bool &blockAlignerInitialized = isReverse ? nucleotideAligners->reverseBlockAlignerInitialized : memberChecks.blockAlignerInitialized;
                    isAccepted = findMatchSeed(querySequence, elementSequence, elementUngappedAlignment, seedQuery, seedTarget)
                                 && extendSeed(par, aligner, blockAlignerInitialized, strandQuery, element, memberChecks.scoring, seedQuery, seedTarget, elementResult);
                }
            }
            if (isAccepted) {
                if (withRecords) {
                    // as alignReverseTarget
                    if (isReverse) {
                        std::swap(elementResult.dbStartPos, elementResult.dbEndPos);
                    }
                    appendAlignmentResult(check.records[i], elementResult, par.addBacktrace);
                }
                continue;
            }

            // 3. gapped alignment
            if (memberChecks.swipeTargets != NULL) {
                // key = index in extendedMemberChecks
                for (int s = 0; s < seedCount; s++) {
                    addSeedTarget(*memberChecks.swipeTargets, nucleotideAligners, query, blockAligner, element, memberChecks.extendedMemberChecks.size(), seeds[s]);
                }
                memberChecks.extendedMemberChecks.push_back(g);
                memberChecks.gappedMembers.push_back(i);
                continue;
            }
            if (nucleotideAligners != NULL) {
                check.isPassing = false;
                break;
            }
            if (swipeMembers != NULL) {
                swipeMembers->add(element);
                swipeMembers->gapped.push_back(i);
                memberChecks.gappedMemberChecks.push_back(g);
                continue;
            }
            if (matcherInitialized == false) {
                matcher.initQuery(&query);
                matcherInitialized = true;
            }
            // skip the byte pass for high ungapped scores
            Matcher::result_t res_element = matcher.getSWResult(&element, elementDiagonal, false, par.covMode, par.covThr, par.evalThr,
                                                                swMode, par.seqIdMode, false, false, NULL, elementUngappedAlignment.score >= UCHAR_MAX);
            if (Alignment::checkCriteria(res_element, false, par.evalThr, par.seqIdThr, par.alnLenThr, par.covMode, par.covThr) == false) {
                check.isPassing = false;
                break;
            }
            if (withRecords) {
                appendAlignmentResult(check.records[i], res_element, par.addBacktrace);
            }
        }
        check.nextMember = batchEnd;
    }
    return hasOpenCheck;
}

void alignClusterMembers(const Parameters &par, BlockAligner &blockAligner, Matcher &matcher, bool &matcherInitialized, Sequence &query, Sequence &element,
                         DBReader<DBKeyType> *cluSeqDbr, unsigned int swMode, unsigned int threadIdx, bool withRecords,
                         MemberChecks &memberChecks) {
    SwipeBatch *swipeMembers = memberChecks.swipeMembers;
    prepareMemberChecks(par, query, cluSeqDbr, withRecords, memberChecks, 0, memberChecks.checkCount);
    for (size_t batchSize = 1; ; batchSize *= (swipeMembers != NULL) ? 2 : 1) {
        if (swipeMembers != NULL) {
            swipeMembers->clear();
            memberChecks.gappedMemberChecks.clear();
        }
        if (alignNextMembers(par, blockAligner, matcher, matcherInitialized, query, element, cluSeqDbr, swMode, threadIdx, withRecords, memberChecks,
                             0, memberChecks.checkCount, batchSize) == false) {
            break;
        }
        if (swipeMembers != NULL && swipeMembers->gapped.empty() == false) {
            alignMembersSwipe(par, matcher, matcherInitialized, memberChecks, query, element, cluSeqDbr, swMode, threadIdx, withRecords);
        }
    }
}

static bool alignTargetMembers(const Parameters &par, BlockAligner &blockAligner, Matcher &matcher, bool &matcherInitialized, Sequence &query, Sequence &element,
                               DBReader<DBKeyType> *cluDbr, const KeyBits *cluKeyBits, DBReader<DBKeyType> *cluSeqDbr, DBKeyType targetKey, size_t targetId, short startDiagonal,
                               unsigned int swMode, unsigned int threadIdx, std::string *pendingMemberAln, MemberChecks &memberChecks) {
    if (memberChecks.isMemberCheckDeferred == false) {
        memberChecks.checkCount = 0;
    }
    MemberCheck &check = memberChecks.addCheck(targetId, startDiagonal);
    getClusterMembers(cluDbr, cluKeyBits, targetKey, threadIdx, check.memberKeys);
    if (pendingMemberAln != NULL) {
        pendingMemberAln->clear();
    }
    if (memberChecks.isMemberCheckDeferred) {
        return true;
    }
    alignClusterMembers(par, blockAligner, matcher, matcherInitialized, query, element, cluSeqDbr, swMode, threadIdx, pendingMemberAln != NULL, memberChecks);
    if (check.isPassing && pendingMemberAln != NULL) {
        for (size_t r = 0; r < check.records.size(); r++) {
            *pendingMemberAln += check.records[r];
        }
    }
    return check.isPassing;
}

// false if no diagonal can cover the target
static bool findBestDiagonal(const Parameters &par, BlockAligner &blockAligner, const Sequence &query, Sequence &target, int &diagonal) {
    if (par.diagonalMode == Parameters::DIAGONAL_MODE_UNGAPPED) {
        int minDiag, maxDiag;
        if (canBeCoveredOnDiagonals(par, query.L, target.L, minDiag, maxDiag) == false) {
            return false;
        }
        diagonal = blockAligner.computeBestDiagonal(&target, minDiag, maxDiag);
    }
    return true;
}

ShortWordFilter::ShortWordFilter(const Parameters &par, bool isNucleotide)
    : queryWords((1 << (5 * WORD_LENGTH)) / 64), queryKey(DB_KEY_INVALID), minWordShare(0), minTargetCoverage(0), minQueryCoverage(0) {
    // seq id and coverage are compared as float
    const double seqId = static_cast<double>(par.seqIdThr) - 2 * std::numeric_limits<float>::epsilon();
    const double coverage = static_cast<double>(par.covThr) * (1 - 2 * std::numeric_limits<float>::epsilon());
    if (isNucleotide == false && par.seqIdMode == Parameters::SEQ_ID_ALN_LEN) {
        minWordShare = std::max(0, static_cast<int>(std::floor(SHARE_SCALE * (1 - WORD_LENGTH * (1 - seqId)))));
    }
    if (par.covMode == Parameters::COV_MODE_BIDIRECTIONAL || par.covMode == Parameters::COV_MODE_TARGET) {
        minTargetCoverage = coverage;
    }
    // the target range holds the identities, at least seq id times the covered query range
    if (par.covMode == Parameters::COV_MODE_BIDIRECTIONAL || par.covMode == Parameters::COV_MODE_QUERY) {
        minQueryCoverage = seqId * coverage;
    }
}

static unsigned int getShortWord(const char *seq) {
    return (seq[0] & 31) << 10 | (seq[1] & 31) << 5 | (seq[2] & 31);
}

// a target range of the covered length must keep enough query words
bool ShortWordFilter::canPass(Sequence &query, const char *data, size_t length) {
    if (minWordShare == 0) {
        return true;
    }
    int64_t rangeWords = static_cast<int64_t>(std::max(minTargetCoverage * length, minQueryCoverage * query.L)) - WORD_LENGTH + 1;
    if (rangeWords <= 0) {
        return true;
    }
    if (query.getDbKey() != queryKey) {
        queryKey = query.getDbKey();
        std::fill(queryWords.begin(), queryWords.end(), 0);
        const char *querySeq = query.getSeqData();
        for (int i = 0; i + WORD_LENGTH <= query.L; i++) {
            unsigned int word = getShortWord(querySeq + i);
            queryWords[word / 64] |= 1ULL << (word % 64);
        }
    }
    const int64_t minSum = -(WORD_LENGTH - 1) * static_cast<int64_t>(SHARE_SCALE - minWordShare);
    int64_t sum = 0;
    // best sum of the words just before the range
    int64_t before = 0;
    for (int64_t i = 0; i + WORD_LENGTH <= static_cast<int64_t>(length); i++) {
        unsigned int word = getShortWord(data + i);
        sum += static_cast<int64_t>((queryWords[word / 64] >> (word % 64)) & 1) * SHARE_SCALE - minWordShare;
        if (i >= rangeWords) {
            unsigned int firstWord = getShortWord(data + i - rangeWords);
            int64_t first = static_cast<int64_t>((queryWords[firstWord / 64] >> (firstWord % 64)) & 1) * SHARE_SCALE - minWordShare;
            sum -= first;
            before = std::max(static_cast<int64_t>(0), before + first);
        }
        if (i + 1 >= rangeWords && sum + before >= minSum) {
            return true;
        }
    }
    return false;
}

UngappedLanes::UngappedLanes(const Parameters &par, const AlignmentScoring &scoring, BlockAligner &blockAligner, Sequence &query, size_t maxSeqLen)
    : par(par), scoring(scoring), blockAligner(blockAligner), query(query), shortWordFilter(par, scoring.isNucleotide), count(0), end(0) {
    for (int i = 0; i < BlockAligner::UNGAPPED_LANES; i++) {
        targets[i] = new Sequence((maxSeqLen < MAX_PAIR_LENGTH) ? maxSeqLen : MAX_PAIR_LENGTH, scoring.seqType, scoring.subMat, 0, false, par.compBiasCorrection);
    }
}

UngappedLanes::~UngappedLanes() {
    for (int i = 0; i < BlockAligner::UNGAPPED_LANES; i++) {
        delete targets[i];
    }
}

void UngappedLanes::add(size_t index, size_t id, DBKeyType key, const char *data, size_t length, int diagonal) {
    if (Util::canBeCovered(par.covThr, par.covMode, query.L, length) == false || query.L + length > MAX_PAIR_LENGTH
        || shortWordFilter.canPass(query, data, length) == false) {
        return;
    }
    sequences[count].assign(data, length);
    targets[count]->mapSequence(id, key, sequences[count].c_str(), length);
    if (findBestDiagonal(par, blockAligner, query, *targets[count], diagonal) == false) {
        return;
    }
    targetIndices[count] = index;
    diagonals[count] = diagonal;
    count++;
}

void UngappedLanes::align() {
    blockAligner.ungappedAlignTargets(targets, diagonals, count, results, scoring.isNucleotide && par.diagonalMode == Parameters::DIAGONAL_MODE_KMER);
}

Sequence *UngappedLanes::find(size_t index, int &diagonal, const BlockAligner::UngappedAln_res *&result) {
    size_t lane = std::lower_bound(targetIndices, targetIndices + count, index) - targetIndices;
    if (lane == count || targetIndices[lane] != index) {
        return NULL;
    }
    diagonal = diagonals[lane];
    result = &results[lane];
    return targets[lane];
}

bool UngappedLanes::canPass(const char *data, size_t length) {
    if (scoring.isNucleotide) {
        return true;
    }
    return query.L + length > MAX_PAIR_LENGTH && shortWordFilter.canPass(query, data, length);
}

static bool isTargetAssigned(const ClusterAssignment *assignedCluster, size_t targetId) {
    return assignedCluster != NULL && loadAssignedCluster(assignedCluster, targetId) != DB_LOCAL_ID_INVALID;
}

bool alignTarget(const Parameters &par, BlockAligner &blockAligner, bool &blockAlignerInitialized, Sequence &query, Sequence &target,
                 const AlignmentScoring &scoring, int &diagonal, const ClusterAssignment *assignedCluster, size_t targetId, Matcher::result_t *result,
                 SwipeTargets *swipeTargets, std::vector<SwipeSeed> *swipeSeeds, bool isExactDiagonal, const BlockAligner::UngappedAln_res *ungappedResult) {
    const char *querySequence = BlockAligner::getIdentityData(&query);
    const char *targetSequence = BlockAligner::getIdentityData(&target);
    if (Util::canBeCovered(par.covThr, par.covMode, query.L, target.L) == false) {
        return false;
    }

    BlockAligner::UngappedAln_res ungappedAlignment;
    if (ungappedResult != NULL) {
        ungappedAlignment = *ungappedResult;
    } else {
        if (findBestDiagonal(par, blockAligner, query, target, diagonal) == false) {
            return false;
        }
        ungappedAlignment = blockAligner.ungappedAlign(&target, diagonal, isExactDiagonal);
    }

    float seqId = 0;
    bool isHit = checkUngappedCriteria(par, ungappedAlignment, querySequence, targetSequence, query.L, target.L, seqId);
    if (isTargetAssigned(assignedCluster, targetId)) {
        return false;
    }

    if (isHit) {
        if (result != NULL) {
            std::string backtrace = par.addBacktrace ? std::string(ungappedAlignment.alnLen, 'M') : std::string();
            *result = Matcher::result_t(target.getDbKey(), ungappedAlignment.bitScore, ungappedAlignment.qcov,
                ungappedAlignment.tcov, seqId, ungappedAlignment.eval, ungappedAlignment.alnLen,
                ungappedAlignment.qStart, ungappedAlignment.qEnd, query.L,
                ungappedAlignment.tStart, ungappedAlignment.tEnd, target.L, backtrace);
        }
        return true;
    }

    float currentScorePerCol = static_cast<float>(ungappedAlignment.score) / static_cast<float>(ungappedAlignment.diagonalLen);
    if (currentScorePerCol < scoring.scorePerColThreshold) {
        return false;
    }

    int seedQuery, seedTarget;
    if (isTargetAssigned(assignedCluster, targetId) || findMatchSeed(querySequence, targetSequence, ungappedAlignment, seedQuery, seedTarget) == false) {
        return false;
    }
    if (swipeSeeds != NULL) {
        SwipeSeed seed = { static_cast<DBLocalId>(targetId), seedQuery, seedTarget };
        swipeSeeds->push_back(seed);
        return false;
    }
    if (swipeTargets != NULL) {
        swipeTargets->addTarget(query, blockAligner.getQueryCompBias(), target, target.getDbKey(), seedQuery, seedTarget);
        return false;
    }

    Matcher::result_t gappedResult;
    if (extendSeed(par, blockAligner, blockAlignerInitialized, query, target, scoring, seedQuery, seedTarget, gappedResult) == false) {
        return false;
    }
    if (isTargetAssigned(assignedCluster, targetId)) {
        return false;
    }
    diagonal = 0;
    if (result != NULL) {
        *result = gappedResult;
    }
    return true;
}

// reverse strand seeds get a negative query position
bool alignReverseTarget(const Parameters &par, NucleotideAligners &nucleotideAligners, Sequence &query, Sequence &target, const AlignmentScoring &scoring, int &diagonal,
                        const ClusterAssignment *assignedCluster, size_t targetId, Matcher::result_t *result, SwipeTargets *swipeTargets, std::vector<SwipeSeed> *swipeSeeds,
                        bool isExactDiagonal) {
    nucleotideAligners.mapReverseQuery(query);
    if (swipeTargets != NULL) {
        swipeTargets->swapStrand();
    }
    size_t seedCount = (swipeSeeds != NULL) ? swipeSeeds->size() : 0;
    bool isAccepted = alignTarget(par, nucleotideAligners.reverseBlockAligner, nucleotideAligners.reverseBlockAlignerInitialized, nucleotideAligners.reverseQuery, target,
                                  scoring, diagonal, assignedCluster, targetId, result, swipeTargets, swipeSeeds, isExactDiagonal);
    if (swipeTargets != NULL) {
        swipeTargets->swapStrand();
    }
    if (swipeSeeds != NULL && swipeSeeds->size() > seedCount) {
        swipeSeeds->back().seedQuery = -swipeSeeds->back().seedQuery;
    }
    if (isAccepted && result != NULL) {
        std::swap(result->dbStartPos, result->dbEndPos);
    }
    return isAccepted;
}

// try the reverse strand if forward fails
bool alignTargetStrands(const Parameters &par, BlockAligner &blockAligner, bool &blockAlignerInitialized, NucleotideAligners *nucleotideAligners, Sequence &query, Sequence &target,
                        const AlignmentScoring &scoring, int &diagonal, bool alignForward, bool alignReverse, const ClusterAssignment *assignedCluster, size_t targetId,
                        Matcher::result_t *result, SwipeTargets *swipeTargets, std::vector<SwipeSeed> *swipeSeeds, bool isExactDiagonal,
                        const BlockAligner::UngappedAln_res *ungappedResult) {
    bool isAccepted = false;
    if (alignForward) {
        isAccepted = alignTarget(par, blockAligner, blockAlignerInitialized, query, target, scoring, diagonal, assignedCluster, targetId, result, swipeTargets, swipeSeeds, isExactDiagonal,
                                 ungappedResult);
    }
    if (isAccepted == false && alignReverse) {
        isAccepted = alignReverseTarget(par, *nucleotideAligners, query, target, scoring, diagonal, assignedCluster, targetId, result, swipeTargets, swipeSeeds, isExactDiagonal);
    }
    return isAccepted;
}

static void (*clusterThreadFunc)(ClusterAssignment*) = NULL;

void clusterThreadFuncSetcover(ClusterAssignment* assignedCluster) {
    std::vector<ClusterResult> completeSets;
    std::unique_lock<std::mutex> lock(clusterMutex);
    while (true) {
        // move the results in order, defer sets with pending extensions
        while (reorderFilled[currentProcessPosition % reorderCapacity] != 0) {
            size_t slot = currentProcessPosition % reorderCapacity;
            ClusterResult result = std::move(reorderSlots[slot]);
            reorderFilled[slot] = 0;
            currentProcessPosition++;
            reorderSpaceCondition.notify_all();
            currentPrefSize = result.prefSize;
            size_t bound = result.memberIds.size() + result.swipeSeeds.size();
            if (result.swipeSeeds.empty()) {
                completeSets.push_back(std::move(result));
            } else if (bound > 1 && loadAssignedCluster(assignedCluster, result.representativeId) == DB_LOCAL_ID_INVALID) {
                if (bound >= deferredSets.size()) {
                    deferredSets.resize(bound + 1);
                }
                if (bound >= unfinishedSetCounts.size()) {
                    unfinishedSetCounts.resize(bound + 1, 0);
                }
                deferredSetBytes += getDeferredSetBytes(result);
                deferredSets[bound].push_back(std::move(result));
                unfinishedSetCounts[bound]++;
            }
        }
        for (ClusterResult &result : finishedSets) {
            unfinishedSetCounts[result.prefSize]--;
            completeSets.push_back(std::move(result));
        }
        finishedSets.clear();

        // let workers finish sets that may be the largest
        finishBound = (currentProcessPosition == clusterResultCount) ? 0 : currentPrefSize;
        if (hasSetsToFinish == false && deferredSets.size() > finishBound + 1) {
            hasSetsToFinish = true;
            finishCondition.notify_all();
        }
        while (unfinishedSetCounts.empty() == false && unfinishedSetCounts.back() == 0) {
            unfinishedSetCounts.pop_back();
        }
        size_t maxSetSize = std::max(finishBound, unfinishedSetCounts.empty() ? 0 : unfinishedSetCounts.size() - 1);

        // assign the sets no unfinished set can exceed
        lock.unlock();
        for (const ClusterResult &result : completeSets) {
            addSetCoverCandidate(result.representativeId, result.memberIds.data(), result.memberIds.size());
        }
        completeSets.clear();
        assignSetCoverCandidates(maxSetSize, assignedCluster);
        setCoverBytes = setCoverBucketBytes + setCoverBuckets.capacity() * sizeof(SetCoverBucket);
        lock.lock();

        if (currentProcessPosition == clusterResultCount && unfinishedSetCounts.empty() && finishedSets.empty()) {
            areSetsFinished = true;
            finishCondition.notify_all();
            break;
        }
        while (reorderFilled[currentProcessPosition % reorderCapacity] == 0 && finishedSets.empty()) {
            clusterCondition.wait(lock);
        }
    }
}

void clusterThreadFuncGreedy(ClusterAssignment* assignedCluster) {
    while (true) {
        std::unique_lock<std::mutex> lock(clusterMutex);
        if (currentProcessPosition == clusterResultCount) {
            areSetsFinished = true;
            finishCondition.notify_all();
        }

        while (reorderFilled[currentProcessPosition % reorderCapacity] == 0 && allCalculationsDone == false) {
            clusterCondition.wait(lock);
        }

        if (allCalculationsDone && reorderFilled[currentProcessPosition % reorderCapacity] == 0) {
            break;
        }

        while (reorderFilled[currentProcessPosition % reorderCapacity] != 0) {
            size_t slot = currentProcessPosition % reorderCapacity;
            ClusterResult result = std::move(reorderSlots[slot]);
            reorderFilled[slot] = 0;
            currentProcessPosition++;
            reorderSpaceCondition.notify_all();

            if (loadAssignedCluster(assignedCluster, result.representativeId) != DB_LOCAL_ID_INVALID) {
                continue;
            }

            size_t valid = 0;
            for (DBLocalId memberId : result.memberIds) {
                if (loadAssignedCluster(assignedCluster, memberId) == DB_LOCAL_ID_INVALID) {
                    result.memberIds[valid++] = memberId;
                }
            }

            if (valid <= 1) {
                continue;
            }

            result.memberIds.resize(valid);
            for (DBLocalId memberId : result.memberIds) {
                storeAssignedCluster(assignedCluster, memberId, result.representativeId);
            }
        }
    }
}

static size_t getRepresentativeId(const PrefInfo *prefRepSizePair, const DBLocalId *lengthOrder, size_t i) {
    return (prefRepSizePair != NULL) ? prefRepSizePair[i].id : ((lengthOrder != NULL) ? lengthOrder[i] : i);
}

// reserve window bytes a step at a time
static bool reserveWindowBytes(size_t bytes, size_t step, size_t windowSize, size_t &threadBytes, size_t &windowBytes) {
    if (bytes > threadBytes) {
        size_t reservedBytes = std::max(bytes - threadBytes, step);
        if (__sync_add_and_fetch(&windowBytes, reservedBytes) > windowSize) {
            __sync_sub_and_fetch(&windowBytes, reservedBytes);
            return false;
        }
        threadBytes += reservedBytes;
    }
    threadBytes -= bytes;
    return true;
}

// count a target on both strands once
static size_t countPrefTargets(const char *data, size_t dataSize, bool reversePrefilterResult) {
    size_t size = (*data == '\0') ? 1 : Util::countLines(data, dataSize);
    DBKeyType prevKey = DB_KEY_INVALID;
    for (char *line = (char *) data; reversePrefilterResult && *line != '\0'; line = Util::skipLine(line)) {
        DBKeyType key = Util::fast_atoi<DBKeyType>(line);
        size -= (key == prevKey);
        prevKey = key;
    }
    return size;
}

// write the index entries in position order
static void writeIndexByPosition(DBReader<DBKeyType> &reader, char *indexText, size_t indexTextSize, size_t positionCount, const KeyBits *keyBits, DBReader<DBKeyType> *seqDbr,
                                 const DBLocalId *positions, unsigned int *seqLengths, size_t fileOrderWindow, size_t memory, unsigned int threads, int fd, const std::string &file) {
    size_t pageSize = Util::getPageSize();
    // sort each split in memory
    size_t splitSize = std::max(std::min(positionCount, memory / (2 * sizeof(DBReader<DBKeyType>::Index))), (size_t) 1);
    if (fileOrderWindow > 0 && splitSize < positionCount) {
        splitSize = std::max(splitSize / fileOrderWindow, (size_t) 1) * fileOrderWindow;
    }
    size_t splits = std::max((positionCount + splitSize - 1) / splitSize, (size_t) 1);
    size_t bufferSize = std::max(std::min(splitSize, memory / (static_cast<size_t>(threads) * splits * sizeof(DBReader<DBKeyType>::Index))), (size_t) 1);
    size_t *splitCounts = new(std::nothrow) size_t[splits];
    Util::checkAllocation(splitCounts, "Can not allocate splitCounts memory in Align2Clust");
    memset(splitCounts, 0, splits * sizeof(size_t));
    size_t entryCount = 0;
#pragma omp parallel reduction(+: entryCount)
    {
        DBReader<DBKeyType>::Index *splitBuffers = new(std::nothrow) DBReader<DBKeyType>::Index[splits * bufferSize];
        Util::checkAllocation(splitBuffers, "Can not allocate splitBuffers memory in Align2Clust");
        std::vector<size_t> bufferCounts(splits, 0);
        std::vector<DBReader<DBKeyType>::Index> entries;
#pragma omp for schedule(dynamic, 16)
        for (size_t page = 0; page < indexTextSize; page += pageSize) {
            reader.readIndexLines(indexText, page, std::min(indexTextSize, page + pageSize), entries);
            for (size_t j = 0; j < entries.size(); j++) {
                size_t id = getId(keyBits, seqDbr, entries[j].id);
                if (id == DB_ENTRY_NOT_FOUND) {
                    continue;
                }
                size_t position = (positions != NULL) ? positions[id] : id;
                if (seqLengths != NULL) {
                    seqLengths[position] = static_cast<unsigned int>(std::max(entries[j].length, (size_t) 2) - 2);
                }
                size_t split = position / splitSize;
                splitBuffers[split * bufferSize + bufferCounts[split]++] = entries[j];
                entryCount++;
                if (bufferCounts[split] == bufferSize) {
                    size_t first = split * splitSize + __sync_fetch_and_add(&splitCounts[split], bufferSize);
                    FileUtil::pwriteAll(fd, file.c_str(), (const char *) (splitBuffers + split * bufferSize),
                                        bufferSize * sizeof(DBReader<DBKeyType>::Index), first * sizeof(DBReader<DBKeyType>::Index));
                    bufferCounts[split] = 0;
                }
            }
        }
        for (size_t split = 0; split < splits; split++) {
            size_t first = split * splitSize + __sync_fetch_and_add(&splitCounts[split], bufferCounts[split]);
            FileUtil::pwriteAll(fd, file.c_str(), (const char *) (splitBuffers + split * bufferSize),
                                bufferCounts[split] * sizeof(DBReader<DBKeyType>::Index), first * sizeof(DBReader<DBKeyType>::Index));
        }
        delete[] splitBuffers;
    }
    if (entryCount != positionCount) {
        Debug(Debug::ERROR) << "Cannot find the index entries of " << (positionCount - entryCount) << " sequences in " << reader.getIndexFileName() << ". Please check your database.\n";
        EXIT(EXIT_FAILURE);
    }
    DBReader<DBKeyType>::Index *splitEntries = new(std::nothrow) DBReader<DBKeyType>::Index[2 * splitSize];
    Util::checkAllocation(splitEntries, "Can not allocate splitEntries memory in Align2Clust");
    for (size_t split = 0; split < splits; split++) {
        size_t first = split * splitSize;
        FileUtil::preadAll(fd, file.c_str(), (char *) splitEntries, splitCounts[split] * sizeof(DBReader<DBKeyType>::Index), first * sizeof(DBReader<DBKeyType>::Index));
#pragma omp parallel for schedule(static)
        for (size_t j = 0; j < splitCounts[split]; j++) {
            size_t id = getId(keyBits, seqDbr, splitEntries[j].id);
            size_t position = (positions != NULL) ? positions[id] : id;
            splitEntries[splitSize + position - first] = splitEntries[j];
            if (fileOrderWindow > 0) {
                splitEntries[splitSize + position - first].id = position;
            }
        }
        if (fileOrderWindow > 0) {
            for (size_t window = 0; window < splitCounts[split]; window += fileOrderWindow) {
                SORT_PARALLEL(splitEntries + splitSize + window, splitEntries + splitSize + std::min(window + fileOrderWindow, splitCounts[split]), DBReader<DBKeyType>::Index::compareByOffset);
            }
        }
        FileUtil::pwriteAll(fd, file.c_str(), (const char *) (splitEntries + splitSize),
                            splitCounts[split] * sizeof(DBReader<DBKeyType>::Index), first * sizeof(DBReader<DBKeyType>::Index));
    }
    delete[] splitEntries;
    delete[] splitCounts;
}

static const size_t PREF_INDEX_WINDOWS = 4;
static const size_t PREF_INDEX_WINDOWS_LEFT = 2;
// minimum window share of the waiting results
static const double MIN_WAITING_SHARE = 0.125;

// shortest and longest member length, USHRT_MAX if unknown
struct MemberLengths {
    unsigned short shortest;
    unsigned short longest;
};

struct WindowPlan {
    // not available to the reorder buffer
    size_t reservedMemory;
    // to sort the windowed indexes
    size_t splitMemory;
    size_t sequenceBytes;
    size_t prefBufferSize;
    size_t prefIndexReps;
    // for the sequences, in windows also for the prefilter
    size_t freeMemory;
    bool isPrefBatched;
    bool canReadSequencesInWindows;
    bool isPrefIndexWindowed;
    bool isSequenceWindowed;
    bool areMembersWindowed;
    bool isSeqIndexWindowed;
    // false if the cluster entries are mapped
    bool isClusterLoaded;
};

// the prefilter index window gets its share of the memory
static size_t getPrefIndexReps(size_t freeMemory, size_t sequenceBytes, size_t dbSize, size_t swipeQueueReps) {
    size_t prefIndexBytes = dbSize * sizeof(DBReader<DBKeyType>::Index);
    return std::min(dbSize, std::max(PREF_INDEX_WINDOWS * swipeQueueReps, static_cast<size_t>(static_cast<double>(freeMemory) / std::max(prefIndexBytes + sequenceBytes, (size_t) 1) * dbSize)));
}

// one window of the prefilter index, the rest for the prefilter and the sequences
static WindowPlan planSequenceWindows(WindowPlan plan, size_t memoryLimit, size_t usedMemory, size_t dbSize, size_t swipeQueueReps, bool areMembersWindowed) {
    plan.isSequenceWindowed = true;
    plan.areMembersWindowed = areMembersWindowed;
    plan.reservedMemory = memoryLimit;
    plan.splitMemory = memoryLimit - std::min(memoryLimit, usedMemory);
    plan.prefIndexReps = getPrefIndexReps(plan.splitMemory, plan.sequenceBytes, dbSize, swipeQueueReps);
    // prefIds and waitingIds
    size_t prefIndexMemory = plan.prefIndexReps * (sizeof(DBReader<DBKeyType>::Index) + (areMembersWindowed ? 2 : 1) * sizeof(DBLocalId));
    plan.freeMemory = plan.splitMemory - std::min(plan.splitMemory, prefIndexMemory);
    return plan;
}

static WindowPlan planWindows(DBReader<DBKeyType> &alnDbr, DBReader<DBKeyType> *seqDbr, DBReader<DBKeyType> *cluDbr, DBReader<DBKeyType> *cluSeqDbr, int mode,
                              size_t resultSize, size_t swipeQueueReps, size_t maxSeqLen, int preloadMode, int threads, size_t splitMemoryLimit) {
    WindowPlan plan;
    size_t dbSize = seqDbr->getSize();
    size_t keyBitsMemory = getKeyBitsMemory(seqDbr) + ((cluDbr != NULL) ? getKeyBitsMemory(cluDbr) + getKeyBitsMemory(cluSeqDbr) : 0);
    size_t fixedMemory = dbSize * sizeof(ClusterAssignment) + keyBitsMemory + swipeQueueReps * resultSize;
    if (mode == Parameters::SET_COVER) {
        fixedMemory += dbSize * sizeof(PrefInfo);
    }
    // largest arrays around the main loop
    size_t orderMemory = dbSize * ((mode == Parameters::SET_COVER) ? sizeof(PrefInfo) : sizeof(DBLocalId));
    size_t loopMemory = keyBitsMemory + orderMemory + swipeQueueReps * (resultSize + 5 * maxSeqLen);
    size_t prepareMemory = keyBitsMemory + orderMemory;
    size_t loopAndEndMemory = std::max(loopMemory, dbSize * sizeof(std::pair<DBKeyType, DBKeyType>) + keyBitsMemory);
    // positions of a windowed prefilter index, lengths of a windowed sequence index
    size_t alignMemoryWholeIndexes = dbSize * sizeof(ClusterAssignment) + std::max(prepareMemory, loopAndEndMemory);
    size_t alignMemoryPrefIndexWindowed = dbSize * sizeof(ClusterAssignment) + std::max(prepareMemory + dbSize * sizeof(DBLocalId), loopAndEndMemory);
    size_t alignMemorySeqIndexWindowed = alignMemoryPrefIndexWindowed + dbSize * sizeof(unsigned int);
    plan.sequenceBytes = seqDbr->getTotalDataSize();
    if (cluDbr != NULL) {
        // round 2 also reads the members, maybe from the same file
        struct stat seqStat, cluSeqStat;
        bool isSameFile = FileUtil::statSharedFile(seqDbr->getDataFileNames()[0], &seqStat) && FileUtil::statSharedFile(cluSeqDbr->getDataFileNames()[0], &cluSeqStat)
                          && seqStat.st_dev == cluSeqStat.st_dev && seqStat.st_ino == cluSeqStat.st_ino;
        plan.sequenceBytes += cluDbr->getTotalDataSize() + (isSameFile ? 0 : cluSeqDbr->getTotalDataSize());
    }
    plan.isPrefBatched = alnDbr.isCompressed() == DBReader<DBKeyType>::UNCOMPRESSED && preloadMode != Parameters::PRELOAD_MODE_MMAP
                         && preloadMode != Parameters::PRELOAD_MODE_MMAP_TOUCH;
    plan.canReadSequencesInWindows = plan.isPrefBatched && seqDbr->hasPlainEntries() && (cluSeqDbr == NULL || cluSeqDbr->hasPlainEntries());
    // first try two prefilter buffers and all sequences in memory
    plan.prefBufferSize = plan.isPrefBatched ? 1024 * 1024 * 1024 : 0;
    size_t prefBytes = alnDbr.getTotalDataSize();
    size_t prefBufferMemory = 2 * std::min(plan.prefBufferSize, prefBytes);
    // window the prefilter index if the indexes do not fit
    size_t seqIndexBytes = dbSize * sizeof(DBReader<DBKeyType>::Index);
    size_t indexBytes = (dbSize + alnDbr.getSize() + ((cluDbr != NULL) ? cluDbr->getSize() + cluSeqDbr->getSize() : 0)) * sizeof(DBReader<DBKeyType>::Index);
    size_t indexMemory = indexBytes + alignMemoryWholeIndexes + prefBufferMemory + (plan.canReadSequencesInWindows ? plan.sequenceBytes : maxSeqLen + 2);
    size_t memoryLimit = Util::computeMemory(splitMemoryLimit);
    plan.isPrefIndexWindowed = plan.isPrefBatched && indexMemory > memoryLimit;
    plan.isSequenceWindowed = false;
    plan.areMembersWindowed = false;
    plan.isSeqIndexWindowed = false;
    plan.isClusterLoaded = false;
    indexBytes -= plan.isPrefIndexWindowed ? alnDbr.getSize() * sizeof(DBReader<DBKeyType>::Index) : 0;
    size_t alignMemory = plan.isPrefIndexWindowed ? alignMemoryPrefIndexWindowed : alignMemoryWholeIndexes;
    plan.freeMemory = memoryLimit - std::min(memoryLimit, indexBytes + alignMemory + prefBufferMemory);
    // indexes are sorted before the windows are allocated
    plan.splitMemory = plan.freeMemory + prefBufferMemory;
    plan.prefIndexReps = plan.isPrefIndexWindowed ? getPrefIndexReps(plan.freeMemory, plan.sequenceBytes, dbSize, swipeQueueReps) : 0;
    size_t prefIndexMemory = plan.prefIndexReps * sizeof(DBReader<DBKeyType>::Index);
    plan.freeMemory -= std::min(plan.freeMemory, prefIndexMemory);
    plan.reservedMemory = plan.isPrefBatched ? alignMemory + plan.sequenceBytes + 2 * plan.prefBufferSize + prefIndexMemory : fixedMemory;
    if (plan.isPrefIndexWindowed == false || plan.canReadSequencesInWindows == false || plan.sequenceBytes <= plan.freeMemory) {
        return plan;
    }
    // each window scans the marks, do not scan more than a window holds
    size_t markMemory = seqDbr->getMarkedEntriesMemory() + ((cluSeqDbr != NULL) ? cluSeqDbr->getMarkedEntriesMemory() : 0);
    size_t minSequenceWindow = std::max(maxSeqLen + 2, markMemory);
    size_t usedMemory = indexBytes + alignMemory + markMemory + alnDbr.getMarkedEntriesMemory() + static_cast<size_t>(threads) * DBReader<DBKeyType>::MARKED_READ_SIZE;
    // only set cover reads the members after the targets
    bool areMembersWindowed = cluDbr != NULL && mode == Parameters::SET_COVER;
    // compressed cluster entries are mapped
    bool canLoadCluster = cluDbr != NULL && cluDbr->isCompressed() == DBReader<DBKeyType>::UNCOMPRESSED;
    usedMemory += areMembersWindowed ? dbSize * sizeof(MemberLengths) + (canLoadCluster ? cluDbr->getMarkedEntriesMemory() : 0) : 0;
    // greedy keeps the cluster entries in memory if the windows stay large enough
    size_t clusterMemory = (canLoadCluster && areMembersWindowed == false) ? cluDbr->getDataSize() + cluDbr->getMarkedEntriesMemory() : 0;
    WindowPlan sequenceWindows = planSequenceWindows(plan, memoryLimit, usedMemory + clusterMemory, dbSize, swipeQueueReps, areMembersWindowed);
    sequenceWindows.isClusterLoaded = canLoadCluster;
    if (sequenceWindows.freeMemory < minSequenceWindow && clusterMemory > 0) {
        sequenceWindows = planSequenceWindows(plan, memoryLimit, usedMemory, dbSize, swipeQueueReps, areMembersWindowed);
    }
    // window the sequence index too if needed
    if (sequenceWindows.freeMemory < minSequenceWindow && getKeyBitsMemory(seqDbr) > 0 && cluDbr == NULL) {
        usedMemory = usedMemory - seqIndexBytes - alignMemory + alignMemorySeqIndexWindowed;
        sequenceWindows = planSequenceWindows(plan, memoryLimit, usedMemory, dbSize, swipeQueueReps, areMembersWindowed);
        sequenceWindows.isSeqIndexWindowed = true;
        minSequenceWindow = maxSeqLen + 2;
    }
    return (sequenceWindows.freeMemory >= minSequenceWindow) ? sequenceWindows : plan;
}

int doAlign2clust(Parameters &par, DBWriter &resultWriter, DBReader<DBKeyType> &alnDbr, DBWriter *alnWriter) {
    Timer timer;
    // load the indexes after planning the memory
    DBReader<DBKeyType> *seqDbr = new DBReader<DBKeyType>(
        par.db1.c_str(), par.db1Index.c_str(), par.threads,
        DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_LAZY_INDEX
    );
    seqDbr->open(DBReader<DBKeyType>::NOSORT);

    DBReader<DBKeyType> *cluDbr = NULL;
    DBReader<DBKeyType> *cluSeqDbr = NULL;
    if (par.filterCluDBFile.empty() == false) {
        std::string cluIndex = par.filterCluDBFile + ".index";
        cluDbr = new DBReader<DBKeyType>(
            par.filterCluDBFile.c_str(), cluIndex.c_str(), par.threads,
            DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_LAZY_INDEX
        );
        cluDbr->open(DBReader<DBKeyType>::NOSORT);

        std::string cluSeqIndex = par.filterSeqDBFile + ".index";
        cluSeqDbr = new DBReader<DBKeyType>(
            par.filterSeqDBFile.c_str(), cluSeqIndex.c_str(), par.threads,
            DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_LAZY_INDEX
        );
            
        cluSeqDbr->open(DBReader<DBKeyType>::NOSORT);
    }

    size_t dbSize = seqDbr->getSize();

    AlignmentScoring scoring(par, seqDbr->getAminoAcidDBSize(), seqDbr->getDbtype());
    Debug(Debug::INFO) << "Score per column threshold for filtering: " << scoring.scorePerColThreshold << "\n";
    const int seqType = scoring.seqType;
    const bool reversePrefilterResult = Parameters::isEqualDbtype(alnDbr.getDbtype(), Parameters::DBTYPE_PREFILTER_REV_RES);

    ClusterAssignment *assignedCluster = new(std::nothrow) ClusterAssignment[dbSize];
    Util::checkAllocation(assignedCluster, "Can not allocate assignedCluster memory in Align2Clust");
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < dbSize; ++i) {
        storeAssignedCluster(assignedCluster, i, DB_LOCAL_ID_INVALID);
    }

    int mode = par.clusteringMode;
    
    if (mode == Parameters::SET_COVER) {
        clusterThreadFunc = clusterThreadFuncSetcover;
        Debug(Debug::INFO) << "Using SET_COVER clustering mode\n";
    } else {
        clusterThreadFunc = clusterThreadFuncGreedy;
        Debug(Debug::INFO) << "Using GREEDY clustering mode\n";
    }

    const bool isSwipeEnabled = par.align2clustAlignerMode != Parameters::ALIGNER_MODE_FARRAR;
    // alignment output is written with the result, no deferring
    bool isDeferring = isSwipeEnabled && cluDbr == NULL && alnWriter == NULL;
    size_t align2clustResultCount = (mode == Parameters::SET_COVER) ? dbSize : alnDbr.getSize();
    size_t deferredLimit = 0;
    size_t db_maxseqlen = seqDbr->getMaxSeqLen();
    if (cluSeqDbr != NULL) {
        db_maxseqlen = std::max(db_maxseqlen, cluSeqDbr->getMaxSeqLen());
    }
    size_t resultSize = sizeof(ClusterResult) + (par.maxResListLen + 1) * (sizeof(DBLocalId) + ((isDeferring && mode == Parameters::SET_COVER) ? sizeof(SwipeSeed) : 0));
    // the SWIPE queues of all threads
    size_t swipeQueueReps = static_cast<size_t>(par.threads) * SwipeExtender::LANES * SwipeExtender::LANES;
    const size_t pageSize = Util::getPageSize();
    const WindowPlan plan = planWindows(alnDbr, seqDbr, cluDbr, cluSeqDbr, mode, resultSize, swipeQueueReps, db_maxseqlen,
                                        par.preloadMode, par.threads, par.splitMemoryLimit);
    if (plan.isSeqIndexWindowed == false) {
        seqDbr->loadIndex();
    }
    if (cluDbr != NULL) {
        cluDbr->loadIndex();
        cluSeqDbr->loadIndex();
    }
    if (plan.isPrefIndexWindowed == false) {
        alnDbr.loadIndex();
    }

    MemoryMapped seqIndexData;
    char *seqIndexText = plan.isSeqIndexWindowed ? seqDbr->mapIndexData(seqIndexData) : NULL;
    size_t seqIndexTextSize = seqIndexData.size();
    KeyBits *keyBits = createKeyBits(seqDbr, seqIndexText, seqIndexTextSize);
    KeyBits *cluKeyBits = (cluDbr != NULL) ? createKeyBits(cluDbr, NULL, 0) : NULL;
    KeyBits *cluSeqKeyBits = (cluSeqDbr != NULL) ? createKeyBits(cluSeqDbr, NULL, 0) : NULL;

    // computeMemory counts the loaded indexes
    size_t memoryLimit = Util::computeMemory(par.splitMemoryLimit);
    scoring.memoryLimit = memoryLimit;
    if (plan.canReadSequencesInWindows && plan.sequenceBytes > plan.freeMemory && plan.isSequenceWindowed == false) {
        Debug(Debug::WARNING) << "Free memory of " << MMseqsNode::formatBytes(plan.freeMemory) << " is too small to read the sequences in windows, the sequences are mapped. "
                              << "This is slow if they do not fit into the page cache. Raise --split-memory-limit or use fewer --threads\n";
    }
    if (plan.isSequenceWindowed && cluDbr != NULL && plan.isClusterLoaded == false && cluDbr->isCompressed() == DBReader<DBKeyType>::UNCOMPRESSED) {
        Debug(Debug::WARNING) << "The clustering of " << MMseqsNode::formatBytes(cluDbr->getTotalDataSize()) << " does not fit next to the sequence windows, it is mapped. "
                              << "This is slow if it does not fit into the page cache. Raise --split-memory-limit or use fewer --threads\n";
    }
    // deferred sets would read outside their window
    isDeferring = isDeferring && plan.isSequenceWindowed == false;
    Debug(Debug::INFO) << "Prefilter " << MMseqsNode::formatBytes(alnDbr.getTotalDataSize()) << (plan.isSequenceWindowed ? " and sequences" : "")
                       << (plan.isPrefBatched ? " read in windows of " + MMseqsNode::formatBytes(plan.isSequenceWindowed ? plan.freeMemory : plan.prefBufferSize) : " mapped")
                       << (plan.isPrefIndexWindowed ? ", the prefilter index in windows of " + SSTR(plan.prefIndexReps) + " entries" : "")
                       << (plan.isSeqIndexWindowed ? ", the sequence index with the sequences" : "")
                       << " (sequences " << MMseqsNode::formatBytes(plan.sequenceBytes) << ", free memory " << MMseqsNode::formatBytes(plan.freeMemory) << ")\n";
    if (par.preloadMode == Parameters::PRELOAD_MODE_MMAP_TOUCH) {
        seqDbr->readMmapedDataInMemory();
    }
    // the reorder buffer must hold the SWIPE queues of all threads
    size_t reorderCapacityChosen = computeReorderCapacity(memoryLimit, plan.reservedMemory, resultSize, align2clustResultCount,
                                                          plan.isPrefBatched ? swipeQueueReps : 1, isDeferring && mode == Parameters::SET_COVER, deferredLimit);
    // waitingBytes counts the members of waiting results
    if (plan.areMembersWindowed) {
        reorderCapacityChosen = std::min(align2clustResultCount, reorderCapacityChosen * (resultSize / sizeof(ClusterResult)));
    }
    {
        std::lock_guard<std::mutex> lock(clusterMutex);
        reorderCapacity = reorderCapacityChosen;
        reorderSlots.clear();
        reorderSlots.resize(reorderCapacity);
        reorderFilled = std::vector<std::atomic<unsigned char>>(reorderCapacity);
        setCoverBuckets.clear();
        setCoverBuckets.shrink_to_fit();
        setCoverBucketBytes = 0;
        setCoverBytes = 0;
        clusterResultCount = align2clustResultCount;
        deferredSets.clear();
        unfinishedSetCounts.clear();
        hasSetsToFinish = false;
        finishedSets.clear();
        splitSets.clear();
        areSetsFinished = false;
        deferredSetBytes = 0;
        deferredSetLimit = deferredLimit;
        currentProcessPosition = 0;
        currentPrefSize = 0;
        allCalculationsDone = false;
    }

    std::thread clusterThread(clusterThreadFunc, assignedCluster);
    
    // sort a windowed sequence index by id
    int seqIndexFd = -1;
    const std::string seqIndexFile = par.db3 + "_seq_index";
    unsigned int *seqLengths = NULL;
    if (plan.isSeqIndexWindowed) {
        seqLengths = new(std::nothrow) unsigned int[dbSize];
        Util::checkAllocation(seqLengths, "Can not allocate seqLengths memory in Align2Clust");
        seqIndexFd = FileUtil::openSharedFd(seqIndexFile, O_RDWR | O_CREAT | O_TRUNC);
        FileUtil::remove(seqIndexFile.c_str());
        writeIndexByPosition(*seqDbr, seqIndexText, seqIndexTextSize, dbSize, keyBits, seqDbr, NULL, seqLengths, 0, plan.splitMemory, par.threads, seqIndexFd, seqIndexFile);
        seqIndexData.close();
    }
    const auto getSeqLen = [&](size_t id) -> size_t {
        return (seqLengths != NULL) ? seqLengths[id] : seqDbr->getSeqLen(id);
    };
    PrefInfo *prefRepSizePair = NULL;
    DBLocalId *lengthOrder = NULL;
    if (mode != Parameters::SET_COVER) {
        bool alreadyDescending = true;
        for (size_t i = 1; i < dbSize; i++) {
            if (getSeqLen(i) > getSeqLen(i - 1)) {
                alreadyDescending = false;
                break;
            }
        }
        if (alreadyDescending == false) {
            lengthOrder = new(std::nothrow) DBLocalId[dbSize];
            Util::checkAllocation(lengthOrder, "Can not allocate lengthOrder memory in Align2Clust");
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < dbSize; i++) {
                lengthOrder[i] = static_cast<DBLocalId>(i);
            }
            SORT_PARALLEL(lengthOrder, lengthOrder + dbSize,
                          [&getSeqLen](DBLocalId first, DBLocalId second) {
                              size_t firstLen = getSeqLen(first);
                              size_t secondLen = getSeqLen(second);
                              if (firstLen != secondLen) {
                                  return firstLen > secondLen;
                              }
                              return first < second;
                          });
        }
    }
    
    MemoryMapped prefIndexData;
    char *prefIndexText = plan.isPrefIndexWindowed ? alnDbr.mapIndexData(prefIndexData) : NULL;
    size_t prefIndexTextSize = prefIndexData.size();
    if (mode == Parameters::SET_COVER) {
        prefRepSizePair = new(std::nothrow) PrefInfo[dbSize];
        Util::checkAllocation(prefRepSizePair, "Can not allocate prefRepSizePair memory in ClusteringAlgorithms::execute");
        
        Debug::Progress prefProgress((prefIndexTextSize + pageSize - 1) / pageSize);
#pragma omp parallel
        {
            int thread_idx = 0;
#ifdef OPENMP
            thread_idx = omp_get_thread_num();
#endif
#pragma omp for schedule(dynamic, 1000)
            for (size_t i = 0; i < seqDbr->getSize(); i++) {
                prefRepSizePair[i].id = i;
                prefRepSizePair[i].len = static_cast<DBLocalId>(getSeqLen(i));
                prefRepSizePair[i].size = 0;
                if (plan.isPrefIndexWindowed == false) {
                    size_t alnId = alnDbr.getId(seqDbr->getDbKey(i));
                    prefRepSizePair[i].size = countPrefTargets(alnDbr.getData(alnId, thread_idx), alnDbr.getEntryLen(alnId), reversePrefilterResult);
                }
            }
            if (plan.isPrefIndexWindowed) {
                std::vector<DBReader<DBKeyType>::Index> entries;
#pragma omp for schedule(dynamic, 16)
                for (size_t page = 0; page < prefIndexTextSize; page += pageSize) {
                    prefProgress.updateProgress();
                    alnDbr.readIndexLines(prefIndexText, page, std::min(prefIndexTextSize, page + pageSize), entries);
                    for (size_t j = 0; j < entries.size(); j++) {
                        size_t id = getId(keyBits, seqDbr, entries[j].id);
                        if (id != DB_ENTRY_NOT_FOUND) {
                            prefRepSizePair[id].size = countPrefTargets(alnDbr.getDataByOffset(entries[j].offset), entries[j].length, reversePrefilterResult);
                        }
                    }
                }
            }
        }
        SORT_PARALLEL(prefRepSizePair, prefRepSizePair + dbSize, PrefInfo::compareBySizeLengthAndId);
    }

    // sort a windowed prefilter index by position
    int prefIndexFd = -1;
    const std::string prefIndexFile = par.db3 + "_pref_index";
    if (plan.isPrefIndexWindowed) {
        DBLocalId *positions = new(std::nothrow) DBLocalId[dbSize];
        Util::checkAllocation(positions, "Can not allocate positions memory in Align2Clust");
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < dbSize; i++) {
            positions[getRepresentativeId(prefRepSizePair, lengthOrder, i)] = i;
        }
        prefIndexFd = FileUtil::openSharedFd(prefIndexFile, O_RDWR | O_CREAT | O_TRUNC);
        FileUtil::remove(prefIndexFile.c_str());
        writeIndexByPosition(alnDbr, prefIndexText, prefIndexTextSize, dbSize, keyBits, seqDbr, positions, NULL, plan.isSequenceWindowed ? plan.prefIndexReps : 0, plan.splitMemory, par.threads, prefIndexFd, prefIndexFile);
        delete[] positions;
        prefIndexData.close();
    }

    timer.reset();

    size_t endRange = (mode == Parameters::SET_COVER) ? dbSize : alnDbr.getSize();
    unsigned int swMode = Alignment::initSWMode(par.alignmentMode, par.covThr, par.seqIdThr);
    MMseqsNode::Progress progress;
    size_t startedReps = 0;
    // read the next prefilter window ahead
    size_t windowEnd = plan.isPrefBatched ? 0 : endRange;
    size_t nextWindowEnd = 0;
    std::vector<DBKeyType> nextWindowIds;
    if (plan.isPrefBatched) {
        size_t openFiles = alnDbr.getDataFileCnt();
        if (plan.isSequenceWindowed) {
            openFiles += seqDbr->getDataFileCnt() + ((cluSeqDbr != NULL) ? cluSeqDbr->getDataFileCnt() : 0) + (plan.isClusterLoaded ? cluDbr->getDataFileCnt() : 0);
            // large files are also opened with O_DIRECT
            openFiles *= 2;
        }
        FileUtil::checkRlimitNoFile(FileUtil::UNCOUNTED_OPEN_FILES + openFiles + ((alnWriter != NULL) ? 2 * par.threads : 0));
        if (plan.isSequenceWindowed) {
            alnDbr.openMarkedEntries();
        } else {
            alnDbr.openBatchReader();
        }
    }
    const size_t prefWindowReps = plan.isPrefIndexWindowed ? std::max(plan.prefIndexReps / PREF_INDEX_WINDOWS, (size_t) 1) : SIZE_MAX;
    size_t markedBytes = 0;
    size_t markedMemberBytes = 0;
    size_t nextRep = 0;
    // load the members after the alignments of a window
    std::vector<WaitingResult> waitingResults;
    size_t waitingBytes = 0;
    size_t maxWaitingBytes = 0;
    size_t waitingEnd = 0;
    // sequences, their index and prefilter entries, then members and cluster entries
    char *windowBuffer = NULL;
    size_t windowBufferSize = plan.freeMemory;
    size_t sequenceWindow = 0;
    size_t prefWindow = 0;
    // equal parts first, then the shares the last window used
    size_t usedPrefBytes = 0;
    double prefShare = 0.5;
    double waitingShare = MIN_WAITING_SHARE;
    bool isOverrunReported = false;
    // the entries of a single rep can be larger than their window
    const auto warnIfOverrun = [&](size_t windowSize) {
        if (markedBytes > windowSize && isOverrunReported == false) {
            Debug(Debug::WARNING) << "The entries of one representative need " << MMseqsNode::formatBytes(markedBytes)
                                  << ", more than their window of " << MMseqsNode::formatBytes(windowSize) << ". Raise --split-memory-limit\n";
            isOverrunReported = true;
        }
    };
    // prefilter entry of each position of the index window
    DBLocalId *prefIds = NULL;
    // waiting result of each position of the index window
    DBLocalId *waitingIds = NULL;
    MemberLengths *memberLengths = NULL;
    if (plan.isSequenceWindowed) {
        seqDbr->openMarkedEntries(seqIndexFd, seqIndexFile);
        if (cluSeqDbr != NULL) {
            cluSeqDbr->openMarkedEntries();
        }
        if (plan.isClusterLoaded) {
            cluDbr->openMarkedEntries();
        }
        windowBuffer = new(std::nothrow) char[plan.freeMemory];
        Util::checkAllocation(windowBuffer, "Can not allocate windowBuffer memory in Align2Clust");
        prefIds = new(std::nothrow) DBLocalId[plan.prefIndexReps];
        Util::checkAllocation(prefIds, "Can not allocate prefIds memory in Align2Clust");
        if (plan.areMembersWindowed) {
            waitingIds = new(std::nothrow) DBLocalId[plan.prefIndexReps];
            Util::checkAllocation(waitingIds, "Can not allocate waitingIds memory in Align2Clust");
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < plan.prefIndexReps; i++) {
                waitingIds[i] = DB_LOCAL_ID_INVALID;
            }
            memberLengths = new(std::nothrow) MemberLengths[dbSize];
            Util::checkAllocation(memberLengths, "Can not allocate memberLengths memory in Align2Clust");
        }
    }
#pragma omp parallel
    {
        unsigned int threadIdx = 0;
#ifdef OPENMP
        threadIdx = (unsigned int) omp_get_thread_num();
#endif
        Matcher matcher(seqType, db_maxseqlen, scoring.subMat, &scoring.evaluer,
                       par.compBiasCorrection, par.compBiasCorrectionScale,
                       scoring.gapOpen, scoring.gapExtend,
                       0.0, par.zdrop);
        Sequence query(db_maxseqlen, seqType, scoring.subMat, 0, false, par.compBiasCorrection);
        Sequence target(db_maxseqlen, seqType, scoring.subMat, 0, false, par.compBiasCorrection);
        Sequence element(db_maxseqlen, seqType, scoring.subMat, 0, false, par.compBiasCorrection);
        BlockAligner blockAligner(seqType, scoring.subMat, &scoring.fastMatrix, &scoring.biasTable,
                                 &scoring.evaluer, par.compBiasCorrection,
                                 -scoring.alignerGapOpen, -scoring.gapExtend, scoring.memoryLimit, scoring.threads);
        // reverse hits use the reverse complemented rep
        NucleotideAligners *nucleotideAligners = scoring.isNucleotide ? new NucleotideAligners(par, scoring, db_maxseqlen, 2) : NULL;
        std::vector<std::pair<size_t, hit_t>> targetsWithDiagonal;
        targetsWithDiagonal.reserve(1000);
        UngappedLanes ungappedLanes(par, scoring, blockAligner, query, db_maxseqlen);
        SwipeBatch swipeMembers(par, scoring, db_maxseqlen);
        SwipeTargets swipeTargets(scoring);
        SwipeTargets memberTargets(scoring);
        MemberChecks memberChecks(scoring, isSwipeEnabled ? &swipeMembers : NULL, isSwipeEnabled && cluDbr != NULL, isSwipeEnabled ? &memberTargets : NULL, nucleotideAligners, cluSeqKeyBits);
        std::vector<ClusterPair> swipePairs;
        std::vector<Matcher::result_t> swipeResults;
        std::vector<size_t> repMemberCheckOffsets;
        std::vector<DBKeyType> repKeys;
        std::vector<size_t> repResults;
        std::string querySeqBuffer;
        querySeqBuffer.reserve(db_maxseqlen + 1);

        // reps sharing the lanes, in loop order
        std::vector<ClusterResult> pendingResults;
        std::vector<std::pair<size_t, unsigned short>> acceptedTargets;
        std::vector<size_t> acceptedTargetOffsets(1, 0);
        bool matcherInitialized = false;
        std::unordered_map<DBLocalId, std::string> waitingRepSeqs;
        const auto mapRep = [&](Sequence &rep, BlockAligner &aligner, DBKeyType repKey) {
            size_t repId = getId(keyBits, seqDbr, repKey);
            if (plan.areMembersWindowed) {
                querySeqBuffer = waitingRepSeqs[repId];
            } else {
                querySeqBuffer.assign(seqDbr->getData(repId, threadIdx), seqDbr->getSeqLenFromLoadedIndex(repId));
            }
            rep.mapSequence(repId, repKey, querySeqBuffer.c_str(), querySeqBuffer.size());
            aligner.setQuery(&rep);
        };

        const bool includeAlignFiles = (alnWriter != NULL);
        std::string alnResultBuffer;
        Matcher::result_t targetResult;
        std::string pendingMemberAln;
        std::vector<std::string> pendingAln;
        // SWIPE lines last for a stable order
        std::string swipeAln;
        std::vector<std::string> acceptedTargetAln;
        const auto clearPendingResults = [&]() {
            pendingResults.clear();
            pendingAln.clear();
            acceptedTargets.clear();
            acceptedTargetAln.clear();
            acceptedTargetOffsets.assign(1, 0);
            waitingRepSeqs.clear();
        };

        // true while the targets of a window are aligned
        bool isWaitingForMembers = plan.areMembersWindowed;
        const auto alignPendingResults = [&](bool isFinishing) {
            swipePairs.clear();
            swipeResults.clear();
            alignTargetsSwipe(par, swipeTargets, [&](DBKeyType key) { return loadAssignedCluster(assignedCluster, getId(keyBits, seqDbr, key)) != DB_LOCAL_ID_INVALID; }, swipePairs,
                              includeAlignFiles ? &swipeResults : NULL);
            swipeTargets.clearTargets();
            if (isWaitingForMembers) {
                for (size_t r = 0, p = 0; r < pendingResults.size(); r++) {
                    WaitingResult waiting;
                    waiting.targets.assign(acceptedTargets.begin() + acceptedTargetOffsets[r], acceptedTargets.begin() + acceptedTargetOffsets[r + 1]);
                    if (includeAlignFiles) {
                        waiting.aln.swap(pendingAln[r]);
                        waiting.targetAln.assign(std::make_move_iterator(acceptedTargetAln.begin() + acceptedTargetOffsets[r]),
                                                 std::make_move_iterator(acceptedTargetAln.begin() + acceptedTargetOffsets[r + 1]));
                    }
                    // assigned reps may be outside the window
                    for (; p < swipePairs.size() && getId(keyBits, seqDbr, swipePairs[p].repKey) == pendingResults[r].representativeId; p++) {
                        waiting.targets.push_back(std::make_pair(getId(keyBits, seqDbr, swipePairs[p].memberKey), 0));
                        if (includeAlignFiles) {
                            waiting.targetAln.emplace_back();
                            appendAlignmentResult(waiting.targetAln.back(), swipeResults[p], par.addBacktrace);
                        }
                    }
                    if (waiting.targets.empty() && waiting.aln.empty()) {
                        continue;
                    }
                    size_t repId = pendingResults[r].representativeId;
                    waiting.repSeq.assign(seqDbr->getData(repId, threadIdx), seqDbr->getSeqLenFromLoadedIndex(repId));
                    waiting.memberIds.swap(pendingResults[r].memberIds);
                    // the array of results grows by doubling
                    size_t bytes = 2 * sizeof(WaitingResult) + waiting.repSeq.capacity() + waiting.memberIds.capacity() * sizeof(DBLocalId) + waiting.targets.capacity() * (sizeof(waiting.targets[0]) + 2 * sizeof(DBLocalId))
                                   + waiting.aln.capacity() + waiting.targetAln.capacity() * sizeof(std::string);
                    for (size_t t = 0; t < waiting.targetAln.size(); t++) {
                        bytes += waiting.targetAln[t].capacity();
                    }
                    __sync_fetch_and_add(&waitingBytes, bytes);
#pragma omp critical
                    {
                        waitingIds[pendingResults[r].sequenceIdx % plan.prefIndexReps] = waitingResults.size();
                        waitingResults.push_back(std::move(waiting));
                    }
                }
                clearPendingResults();
                return;
            }
            repMemberCheckOffsets.assign(1, 0);
            repKeys.clear();
            repResults.clear();
            for (size_t r = 0, p = 0; r < pendingResults.size(); r++) {
                ClusterResult &result = pendingResults[r];
                // without SWIPE the members are aligned here
                if (memberChecks.isMemberCheckDeferred == false && acceptedTargetOffsets[r] < acceptedTargetOffsets[r + 1]) {
                    mapRep(query, blockAligner, seqDbr->getDbKey(result.representativeId));
                    matcherInitialized = false;
                    if (nucleotideAligners != NULL) {
                        nucleotideAligners->startRep();
                    }
                }
                for (size_t a = acceptedTargetOffsets[r]; a < acceptedTargetOffsets[r + 1]; a++) {
                    size_t targetId = acceptedTargets[a].first;
                    bool isPassing = alignTargetMembers(par, blockAligner, matcher, matcherInitialized, query, element, cluDbr, cluKeyBits, cluSeqDbr, seqDbr->getDbKey(targetId), targetId,
                                                        acceptedTargets[a].second, swMode, threadIdx, includeAlignFiles ? &pendingMemberAln : NULL, memberChecks);
                    if (memberChecks.isMemberCheckDeferred) {
                        if (includeAlignFiles) {
                            memberChecks.checks[memberChecks.checkCount - 1].targetRecord.swap(acceptedTargetAln[a]);
                        }
                    } else if (isPassing) {
                        result.memberIds.push_back(targetId);
                        if (includeAlignFiles) {
                            pendingAln[r] += acceptedTargetAln[a] + pendingMemberAln;
                        }
                    }
                }
                // assigned reps may be outside the window
                for (; p < swipePairs.size() && getId(keyBits, seqDbr, swipePairs[p].repKey) == result.representativeId; p++) {
                    size_t targetId = getId(keyBits, seqDbr, swipePairs[p].memberKey);
                    if (cluDbr == NULL) {
                        result.memberIds.push_back(targetId);
                    } else {
                        alignTargetMembers(par, blockAligner, matcher, matcherInitialized, query, element, cluDbr, cluKeyBits, cluSeqDbr, swipePairs[p].memberKey, targetId,
                                           0, swMode, threadIdx, NULL, memberChecks);
                    }
                    if (includeAlignFiles) {
                        appendAlignmentResult((cluDbr == NULL) ? pendingAln[r] : memberChecks.checks[memberChecks.checkCount - 1].targetRecord,
                                              swipeResults[p], par.addBacktrace);
                    }
                }
                if (memberChecks.isMemberCheckDeferred && memberChecks.checkCount > repMemberCheckOffsets.back()) {
                    repMemberCheckOffsets.push_back(memberChecks.checkCount);
                    repKeys.push_back(seqDbr->getDbKey(result.representativeId));
                    repResults.push_back(r);
                }
            }
            if (repKeys.empty() == false) {
                alignMemberChecksSwipe(par, blockAligner, matcher, query, element, cluSeqDbr, swMode, threadIdx, memberChecks, repMemberCheckOffsets, repKeys, mapRep,
                                       includeAlignFiles);
                for (size_t rep = 0; rep < repKeys.size(); rep++) {
                    for (size_t g = repMemberCheckOffsets[rep]; g < repMemberCheckOffsets[rep + 1]; g++) {
                        const MemberCheck &check = memberChecks.checks[g];
                        if (check.isPassing == false) {
                            continue;
                        }
                        pendingResults[repResults[rep]].memberIds.push_back(check.targetId);
                        if (includeAlignFiles) {
                            pendingAln[repResults[rep]] += check.targetRecord;
                            for (const std::string &record : check.records) {
                                pendingAln[repResults[rep]] += record;
                            }
                        }
                    }
                }
                memberChecks.checkCount = 0;
            }
            // keep a target that passed on both strands once
            for (size_t r = 0; nucleotideAligners != NULL && r < pendingResults.size(); r++) {
                std::vector<DBLocalId> &memberIds = pendingResults[r].memberIds;
                SORT_SERIAL(memberIds.begin(), memberIds.end());
                memberIds.erase(std::unique(memberIds.begin(), memberIds.end()), memberIds.end());
            }
            for (size_t r = 0; includeAlignFiles && r < pendingResults.size(); r++) {
                if (pendingAln[r].empty() == false) {
                    alnWriter->writeData(pendingAln[r].c_str(), pendingAln[r].length(), seqDbr->getDbKey(pendingResults[r].representativeId), threadIdx);
                }
            }
            if (isFinishing) {
                {
                    std::lock_guard<std::mutex> lock(clusterMutex);
                    for (size_t r = 0; r < pendingResults.size(); r++) {
                        addFinishedSet(pendingResults[r], mode);
                    }
                }
                clusterCondition.notify_one();
            } else {
                for (size_t r = 0; r < pendingResults.size(); r++) {
                    pushClusterResult(std::move(pendingResults[r]));
                }
            }
            clearPendingResults();
        };

        const size_t maxTargets = SwipeExtender::LANES * SwipeExtender::LANES;
        // align the largest sets above finishBound, for greedy clustering the first sets
        const auto finishSets = [&]() {
            {
                std::lock_guard<std::mutex> lock(clusterMutex);
                for (size_t targets = 0; deferredSets.size() > finishBound + 1 && targets < maxTargets;) {
                    size_t bound = deferredSets.size() - 1;
                    std::vector<ClusterResult> &sets = deferredSets[bound];
                    if (sets.empty()) {
                        deferredSets.pop_back();
                        continue;
                    }
                    ClusterResult &result = sets.back();
                    result.prefSize = bound;
                    bool isAssigned = loadAssignedCluster(assignedCluster, result.representativeId) != DB_LOCAL_ID_INVALID;
                    // threads share the extensions of a large set
                    if (isAssigned == false && result.swipeSeeds.size() > maxTargets) {
                        ClusterResult part = { result.sequenceIdx, result.representativeId, bound, std::vector<DBLocalId>(),
                                               std::vector<SwipeSeed>(result.swipeSeeds.end() - maxTargets, result.swipeSeeds.end()) };
                        result.swipeSeeds.resize(result.swipeSeeds.size() - maxTargets);
                        splitSets[result.representativeId].missingParts++;
                        pendingResults.push_back(std::move(part));
                        break;
                    }
                    deferredSetBytes -= getDeferredSetBytes(result);
                    // return assigned reps empty, they are still counted
                    if (isAssigned) {
                        result.memberIds.clear();
                        addFinishedSet(result, mode);
                    } else {
                        targets += result.swipeSeeds.size() + 1;
                        pendingResults.push_back(std::move(result));
                    }
                    sets.pop_back();
                }
                hasSetsToFinish = deferredSets.size() > finishBound + 1;
            }
            for (ClusterResult &result : pendingResults) {
                DBKeyType repKey = seqDbr->getDbKey(result.representativeId);
                mapRep(query, blockAligner, repKey);
                if (nucleotideAligners != NULL) {
                    nucleotideAligners->startRep();
                }
                swipeTargets.startRep(repKey);
                for (const SwipeSeed &seed : result.swipeSeeds) {
                    if (loadAssignedCluster(assignedCluster, seed.targetId) == DB_LOCAL_ID_INVALID) {
                        target.mapSequence(seed.targetId, seqDbr->getDbKey(seed.targetId), seqDbr->getData(seed.targetId, threadIdx), seqDbr->getSeqLenFromLoadedIndex(seed.targetId));
                        addSeedTarget(swipeTargets, nucleotideAligners, query, blockAligner, target, target.getDbKey(), seed);
                    }
                }
                acceptedTargetOffsets.push_back(acceptedTargets.size());
            }
            alignPendingResults(true);
        };

        size_t windowBegin = 0;
        size_t prefIndexEnd = 0;
        // bytes this thread reserved and has not used
        size_t threadBytes = 0;
        // prefilter entries of the reps whose sequences this thread marked
        size_t threadPrefBytes = 0;
        std::vector<size_t> repSeqIds;
        std::vector<size_t> repMemberIds;
        std::vector<DBKeyType> memberKeys;
        const auto getSeqBytes = [&](size_t id) -> size_t {
            return (seqLengths != NULL) ? seqLengths[id] + 2 + sizeof(DBReader<DBKeyType>::Index) : seqDbr->getEntryLen(id);
        };
        // skip a target with a member that the lengths exclude
        const auto canCoverMembers = [&](size_t repLength, size_t targetId) -> bool {
            const MemberLengths &lengths = memberLengths[targetId];
            return lengths.longest == USHRT_MAX || (canCoverMember(par, repLength, lengths.shortest) && canCoverMember(par, repLength, lengths.longest));
        };
        // mark what a rep needs, false if it does not fit into the window
        const auto markPrefEntry = [&](size_t i, size_t windowSize) -> bool {
            if (loadAssignedCluster(assignedCluster, getRepresentativeId(prefRepSizePair, lengthOrder, i)) != DB_LOCAL_ID_INVALID) {
                return true;
            }
            size_t prefId = prefIds[i % plan.prefIndexReps];
            if (reserveWindowBytes(alnDbr.getEntryLenFromLoadedIndex(prefId), prefWindow / par.threads / 64, windowSize, threadBytes, markedBytes) == false) {
                return false;
            }
            alnDbr.markEntry(prefId);
            return true;
        };
        const auto markCluster = [&](size_t targetId, size_t windowSize) -> bool {
            if (plan.isClusterLoaded == false) {
                return true;
            }
            size_t cluId = getId(cluKeyBits, cluDbr, seqDbr->getDbKey(targetId));
            size_t entryBytes = cluDbr->getEntryLen(cluId);
            if (reserveWindowBytes(entryBytes, plan.freeMemory / par.threads / 64, windowSize, threadBytes, markedBytes) == false) {
                return false;
            }
            threadBytes += cluDbr->markEntry(cluId) ? 0 : entryBytes;
            return true;
        };
        // the sequences in repSeqIds and the members in repMemberIds
        const auto markSeqIds = [&](size_t windowSize) -> bool {
            size_t bytes = 0;
            for (size_t j = 0; j < repSeqIds.size(); j++) {
                bytes += getSeqBytes(repSeqIds[j]);
            }
            for (size_t j = 0; j < repMemberIds.size(); j++) {
                bytes += cluSeqDbr->getEntryLen(repMemberIds[j]);
            }
            if (reserveWindowBytes(bytes, plan.freeMemory / par.threads / 64, windowSize, threadBytes, markedBytes) == false) {
                return false;
            }
            // return the bytes of entries that are already marked
            for (size_t j = 0; j < repSeqIds.size(); j++) {
                threadBytes += seqDbr->markEntry(repSeqIds[j]) ? 0 : getSeqBytes(repSeqIds[j]);
            }
            size_t memberBytes = 0;
            for (size_t j = 0; j < repMemberIds.size(); j++) {
                size_t entryBytes = cluSeqDbr->getEntryLen(repMemberIds[j]);
                if (cluSeqDbr->markEntry(repMemberIds[j])) {
                    memberBytes += entryBytes;
                } else {
                    threadBytes += entryBytes;
                }
            }
            if (memberBytes > 0) {
                __sync_fetch_and_add(&markedMemberBytes, memberBytes);
            }
            return true;
        };
        const auto markSequences = [&](size_t i, size_t windowSize) -> bool {
            size_t rep = getRepresentativeId(prefRepSizePair, lengthOrder, i);
            if (loadAssignedCluster(assignedCluster, rep) != DB_LOCAL_ID_INVALID) {
                return true;
            }
            repSeqIds.assign(1, rep);
            for (char *data = alnDbr.getData(prefIds[i % plan.prefIndexReps], threadIdx); *data != '\0'; data = Util::skipLine(data)) {
                DBKeyType targetKey = Util::fast_atoi<DBKeyType>(data);
                size_t targetId = getId(keyBits, seqDbr, targetKey);
                // assigned targets are not aligned
                if (loadAssignedCluster(assignedCluster, targetId) == DB_LOCAL_ID_INVALID && seqDbr->isEntryMarked(targetId) == false
                    && (plan.areMembersWindowed == false || canCoverMembers(getSeqLen(rep), targetId))) {
                    repSeqIds.push_back(targetId);
                }
            }
            repMemberIds.clear();
            for (size_t j = 0; cluDbr != NULL && plan.areMembersWindowed == false && j < repSeqIds.size(); j++) {
                getClusterMembers(cluDbr, cluKeyBits, seqDbr->getDbKey(repSeqIds[j]), threadIdx, memberKeys);
                for (size_t k = 0; k < memberKeys.size(); k++) {
                    size_t memberId = getId(cluSeqKeyBits, cluSeqDbr, memberKeys[k]);
                    if (cluSeqDbr->isEntryMarked(memberId) == false) {
                        repMemberIds.push_back(memberId);
                    }
                }
            }
            if (markSeqIds(windowSize) == false) {
                return false;
            }
            threadPrefBytes += alnDbr.getEntryLenFromLoadedIndex(prefIds[i % plan.prefIndexReps]);
            return true;
        };
        const auto markWaitingClusters = [&](size_t i, size_t windowSize) -> bool {
            size_t waitingId = waitingIds[i % plan.prefIndexReps];
            if (waitingId == DB_LOCAL_ID_INVALID || loadAssignedCluster(assignedCluster, getRepresentativeId(prefRepSizePair, lengthOrder, i)) != DB_LOCAL_ID_INVALID) {
                return true;
            }
            for (const std::pair<size_t, unsigned short> &waitingTarget : waitingResults[waitingId].targets) {
                if (loadAssignedCluster(assignedCluster, waitingTarget.first) == DB_LOCAL_ID_INVALID && markCluster(waitingTarget.first, windowSize) == false) {
                    return false;
                }
            }
            return true;
        };
        const auto markMembers = [&](size_t i, size_t windowSize) -> bool {
            size_t waitingId = waitingIds[i % plan.prefIndexReps];
            if (waitingId == DB_LOCAL_ID_INVALID || loadAssignedCluster(assignedCluster, getRepresentativeId(prefRepSizePair, lengthOrder, i)) != DB_LOCAL_ID_INVALID) {
                return true;
            }
            repSeqIds.clear();
            repMemberIds.clear();
            for (const std::pair<size_t, unsigned short> &waitingTarget : waitingResults[waitingId].targets) {
                if (loadAssignedCluster(assignedCluster, waitingTarget.first) != DB_LOCAL_ID_INVALID) {
                    continue;
                }
                getClusterMembers(cluDbr, cluKeyBits, seqDbr->getDbKey(waitingTarget.first), threadIdx, memberKeys);
                for (size_t k = 0; k < memberKeys.size(); k++) {
                    size_t memberId = getId(cluSeqKeyBits, cluSeqDbr, memberKeys[k]);
                    if (cluSeqDbr->isEntryMarked(memberId) == false) {
                        repMemberIds.push_back(memberId);
                    }
                }
            }
            return markSeqIds(windowSize);
        };
        // windowEnd is the first rep that does not fit
        const auto fillWindow = [&](size_t end, size_t windowSize, const auto &markRep, int chunkSize = 16) {
#pragma omp single
            {
                windowEnd = end;
                markedBytes = 0;
                markedMemberBytes = 0;
                markRep(windowBegin, SIZE_MAX);
            }
#pragma omp for schedule(dynamic, chunkSize) nowait
            for (size_t i = windowBegin + 1; i < end; i++) {
                if (i < __atomic_load_n(&windowEnd, __ATOMIC_RELAXED) && markRep(i, windowSize) == false) {
#pragma omp critical
                    __atomic_store_n(&windowEnd, std::min(windowEnd, i), __ATOMIC_RELAXED);
                }
            }
            __sync_fetch_and_sub(&markedBytes, threadBytes);
            __sync_fetch_and_add(&usedPrefBytes, threadPrefBytes);
            threadBytes = 0;
            threadPrefBytes = 0;
#pragma omp barrier
        };
        // the marked entries go behind the sequences, which get the rest of the window
        const auto loadBehindSequences = [&](DBReader<DBKeyType> *reader) {
#pragma omp single
            {
                warnIfOverrun(windowBufferSize);
                sequenceWindow = windowBufferSize - ((markedBytes <= windowBufferSize) ? markedBytes : 0);
            }
            // NULL for mapped cluster entries
            if (reader != NULL) {
                reader->loadMarkedEntries(markedBytes, windowBuffer + sequenceWindow, windowBufferSize - sequenceWindow);
            }
        };
        if (plan.isClusterLoaded && plan.areMembersWindowed == false) {
#pragma omp for schedule(static)
            for (size_t id = 0; id < cluDbr->getSize(); id++) {
                cluDbr->markEntry(id);
            }
            cluDbr->loadMarkedEntries(cluDbr->getDataSize());
        }
        // the lengths need every cluster once
        while (plan.areMembersWindowed && windowBegin < dbSize) {
            fillWindow(dbSize, windowBufferSize, markCluster, 1000);
            loadBehindSequences(plan.isClusterLoaded ? cluDbr : NULL);
#pragma omp for schedule(dynamic, 1000) nowait
            for (size_t id = windowBegin; id < windowEnd; id++) {
                getClusterMembers(cluDbr, cluKeyBits, seqDbr->getDbKey(id), threadIdx, memberKeys);
                MemberLengths &lengths = memberLengths[id];
                lengths.shortest = USHRT_MAX;
                lengths.longest = memberKeys.empty() ? USHRT_MAX : 0;
                for (size_t k = 0; k < memberKeys.size(); k++) {
                    size_t memberLength = cluSeqDbr->getSeqLen(getId(cluSeqKeyBits, cluSeqDbr, memberKeys[k]));
                    unsigned short length = static_cast<unsigned short>(std::min(memberLength, (size_t) USHRT_MAX));
                    lengths.shortest = std::min(lengths.shortest, length);
                    lengths.longest = std::max(lengths.longest, length);
                }
            }
            windowBegin = windowEnd;
#pragma omp barrier
        }
        windowBegin = 0;
        // none if the waiting results need their members first
        const auto takeNextRep = [&]() -> size_t {
            return (__atomic_load_n(&waitingBytes, __ATOMIC_RELAXED) <= maxWaitingBytes) ? __sync_fetch_and_add(&nextRep, 1) : SIZE_MAX;
        };
        while (windowBegin < endRange) {
            if (plan.isSequenceWindowed) {
                if (windowBegin == prefIndexEnd) {
                    prefIndexEnd = std::min(dbSize, windowBegin + plan.prefIndexReps);
#pragma omp single
                    alnDbr.loadIndex(prefIndexFd, prefIndexFile, windowBegin, prefIndexEnd);
                    // the index window is in file order, its keys are positions
#pragma omp for schedule(static)
                    for (size_t id = windowBegin; id < prefIndexEnd; id++) {
                        prefIds[alnDbr.getDbKey(id) % plan.prefIndexReps] = id;
                    }
                }
#pragma omp single
                {
                    // the waiting sets of set cover grow with the database
                    size_t windowMemory = plan.freeMemory - std::min(plan.freeMemory / 2, setCoverBytes.load());
                    maxWaitingBytes = plan.areMembersWindowed ? static_cast<size_t>(waitingShare * windowMemory) : 0;
                    windowBufferSize = windowMemory - maxWaitingBytes;
                    Util::releasePages(windowBuffer + windowBufferSize, plan.freeMemory - windowBufferSize);
                    prefWindow = static_cast<size_t>(prefShare * windowBufferSize);
                    usedPrefBytes = 0;
                }
                fillWindow(prefIndexEnd, prefWindow, markPrefEntry);
                size_t prefEnd = windowEnd;
                loadBehindSequences(&alnDbr);
                fillWindow(prefEnd, sequenceWindow, markSequences);
                size_t seqBytes = markedBytes - markedMemberBytes;
#pragma omp single
                {
                    if (usedPrefBytes > 0) {
                        prefShare = static_cast<double>(usedPrefBytes) / (usedPrefBytes + markedBytes);
                    }
                    warnIfOverrun(sequenceWindow);
                    nextRep = windowBegin;
                }
                seqDbr->loadMarkedEntries(seqBytes, windowBuffer, sequenceWindow);
                // greedy reads the members with the targets
                if (cluSeqDbr != NULL && plan.areMembersWindowed == false) {
                    size_t memberOffset = std::min(sequenceWindow, seqBytes);
                    cluSeqDbr->loadMarkedEntries(markedMemberBytes, windowBuffer + memberOffset, sequenceWindow - memberOffset);
                }
            } else if (plan.isPrefBatched) {
                // the first pass only starts reading the first window
                if (threadIdx == 0) {
                    windowEnd = nextWindowEnd;
                    nextRep = windowBegin;
                    // reload the index window
                    if (plan.isPrefIndexWindowed && prefIndexEnd < std::min(dbSize, windowBegin + PREF_INDEX_WINDOWS_LEFT * prefWindowReps)) {
                        size_t indexBegin = std::min(windowBegin, dbSize - plan.prefIndexReps);
                        alnDbr.loadIndex(prefIndexFd, prefIndexFile, indexBegin, indexBegin + plan.prefIndexReps);
                        prefIndexEnd = indexBegin + plan.prefIndexReps;
                    }
                    alnDbr.loadData(nextWindowIds);
                }
#pragma omp barrier
                // skip reps that are already assigned
                if (threadIdx == 0 && windowEnd < endRange) {
                    nextWindowIds.clear();
                    size_t windowBytes = 0;
                    for (nextWindowEnd = windowEnd; nextWindowEnd < endRange && nextWindowEnd - windowEnd < prefWindowReps; nextWindowEnd++) {
                        size_t rep = getRepresentativeId(prefRepSizePair, lengthOrder, nextWindowEnd);
                        if (loadAssignedCluster(assignedCluster, rep) != DB_LOCAL_ID_INVALID) {
                            continue;
                        }
                        size_t alnId = plan.isPrefIndexWindowed ? nextWindowEnd : alnDbr.getId(seqDbr->getDbKey(rep));
                        // reads are rounded to pages
                        size_t entryBytes = alnDbr.getEntryLenFromLoadedIndex(alnId) + 2 * pageSize;
                        if (nextWindowIds.size() >= swipeQueueReps && windowBytes + entryBytes > plan.prefBufferSize) {
                            break;
                        }
                        windowBytes += entryBytes;
                        nextWindowIds.push_back(alnId);
                    }
                    SORT_SERIAL(nextWindowIds.begin(), nextWindowIds.end());
                    alnDbr.prefetchData(nextWindowIds);
                }
            }
            for (size_t i = takeNextRep(); i < windowEnd; i = takeNextRep()) {
                size_t started = __sync_add_and_fetch(&startedReps, 1);
                MMseqsNode::printProgress(progress, started - 1, started, endRange);
                if ((swipeTargets.targetKeys.empty() && isWaitingForMembers == false)
                    || swipeTargets.targetKeys.size() + acceptedTargets.size() + pendingResults.size() >= maxTargets) {
                    alignPendingResults(false);
                }
                ClusterResult clusterResult;
                clusterResult.sequenceIdx = i;
                targetsWithDiagonal.clear();
                if (includeAlignFiles) {
                    alnResultBuffer.clear();
                }

                size_t representativeId;

                if (mode == Parameters::SET_COVER) {
                    representativeId = prefRepSizePair[i].id;
                    clusterResult.prefSize = prefRepSizePair[i].size;
                } else {
                    representativeId = (lengthOrder != NULL) ? lengthOrder[i] : static_cast<DBLocalId>(i);
                    clusterResult.prefSize = 0;
                }
                clusterResult.representativeId = representativeId;

                if (loadAssignedCluster(assignedCluster, representativeId) != DB_LOCAL_ID_INVALID) {
                    pendingResults.push_back(std::move(clusterResult));
                    acceptedTargetOffsets.push_back(acceptedTargets.size());
                    if (includeAlignFiles) {
                        pendingAln.emplace_back();
                    }
                    continue;
                }

                // assigned reps were not marked
                DBKeyType queryKey = seqDbr->getDbKey(representativeId);
                size_t queryId = representativeId;
                size_t queryLength = seqDbr->getSeqLenFromLoadedIndex(queryId);
                size_t alignmentId = plan.isSequenceWindowed ? prefIds[i % plan.prefIndexReps] : (plan.isPrefIndexWindowed ? i : alnDbr.getId(queryKey));
                char *alignmentData = alnDbr.getData(alignmentId, threadIdx);
                while (*alignmentData != '\0') {
                    hit_t hit = QueryMatcher::parsePrefilterHit(alignmentData);
                    size_t targetId = getId(keyBits, seqDbr, hit.seqId);
                    // markSequences did not load the other targets
                    if (plan.areMembersWindowed ? (targetId == queryId || (loadAssignedCluster(assignedCluster, targetId) == DB_LOCAL_ID_INVALID && canCoverMembers(queryLength, targetId)))
                                                : (mode == Parameters::SET_COVER || loadAssignedCluster(assignedCluster, targetId) == DB_LOCAL_ID_INVALID)) {
                        targetsWithDiagonal.push_back(std::make_pair(targetId, hit));
                    }
                    alignmentData = Util::skipLine(alignmentData);
                }

                // no copy when the only target is the rep itself
                if (targetsWithDiagonal.size() > 1 || (targetsWithDiagonal.empty() == false && targetsWithDiagonal[0].first != queryId)) {
                    querySeqBuffer.assign(seqDbr->getData(queryId, threadIdx), queryLength);
                    query.mapSequence(queryId, queryKey, querySeqBuffer.c_str(), queryLength);
                    blockAligner.setQuery(&query);
                }
                bool blockAlignerInitialized = false;
                if (nucleotideAligners != NULL) {
                    nucleotideAligners->startRep();
                }
                matcherInitialized = false;
                swipeMembers.startRep();
                swipeTargets.startRep(queryKey);
                ungappedLanes.clear(0);
                // defer extensions while they fit in memory
                bool isDeferred = isDeferring && ((mode == Parameters::SET_COVER) ? deferredSetBytes <= deferredSetLimit :
                                                  targetsWithDiagonal.size() > maxTargets && i < currentProcessPosition + reorderCapacity);
                std::vector<SwipeSeed> *swipeSeeds = isDeferred ? &clusterResult.swipeSeeds : NULL;
                size_t forwardAcceptedTarget = SIZE_MAX;

                for (size_t targetIdx = 0; targetIdx < targetsWithDiagonal.size(); targetIdx++) {
                    if (loadAssignedCluster(assignedCluster, representativeId) != DB_LOCAL_ID_INVALID) {
                        break;
                    }

                    size_t targetId = targetsWithDiagonal[targetIdx].first;
                    DBKeyType targetKey = targetsWithDiagonal[targetIdx].second.seqId;

                    bool isIdentity = (queryKey == targetKey);
                    if (isIdentity) {
                        clusterResult.memberIds.push_back(queryId);
                        if (includeAlignFiles) {
                            std::string backtrace = par.addBacktrace ? std::string(queryLength, 'M') : std::string();
                            const char *selfSeq = seqDbr->getData(queryId, threadIdx);
                            unsigned int selfScore = DistanceCalculator::computeSubstitutionDistance(selfSeq, selfSeq, queryLength, scoring.fastMatrix.matrix, true);
                            Matcher::result_t selfResult(queryKey, static_cast<int>(scoring.evaluer.computeBitScore(selfScore) + 0.5), 1.0f, 1.0f, 1.0f, 0.0,
                                queryLength, 0, queryLength - 1, queryLength, 0, queryLength - 1, queryLength, backtrace);
                            appendAlignmentResult(alnResultBuffer, selfResult, par.addBacktrace);
                        }
                        continue;
                    }

                    if (loadAssignedCluster(assignedCluster, targetId) != DB_LOCAL_ID_INVALID) {
                        continue;
                    }
                    const bool isReverse = reversePrefilterResult && targetsWithDiagonal[targetIdx].second.prefScore < 0;
                    // skip the reverse line if the forward line passed
                    if (isReverse && targetId == forwardAcceptedTarget) {
                        continue;
                    }

                    int diagonal = targetsWithDiagonal[targetIdx].second.diagonal;
                    // align the queue once the lanes are full
                    if (memberChecks.isMemberCheckDeferred == false && swipeTargets.targetKeys.size() >= SwipeExtender::LANES * SwipeExtender::LANES) {
                        alignPendingResults(false);
                        for (size_t p = 0; p < swipePairs.size(); p++) {
                            if (swipePairs[p].repKey == queryKey) {
                                clusterResult.memberIds.push_back(getId(keyBits, seqDbr, swipePairs[p].memberKey));
                                if (includeAlignFiles) {
                                    appendAlignmentResult(swipeAln, swipeResults[p], par.addBacktrace);
                                }
                            }
                        }
                    }
                    // ungapped align the next forward targets in lanes
                    if (targetIdx >= ungappedLanes.end) {
                        for (ungappedLanes.clear(targetIdx); ungappedLanes.end < targetsWithDiagonal.size() && ungappedLanes.isFull() == false; ungappedLanes.end++) {
                            size_t laneTargetId = targetsWithDiagonal[ungappedLanes.end].first;
                            if (laneTargetId == queryId || loadAssignedCluster(assignedCluster, laneTargetId) != DB_LOCAL_ID_INVALID
                                || (reversePrefilterResult && targetsWithDiagonal[ungappedLanes.end].second.prefScore < 0)) {
                                continue;
                            }
                            ungappedLanes.add(ungappedLanes.end, laneTargetId, seqDbr->getDbKey(laneTargetId), seqDbr->getData(laneTargetId, threadIdx),
                                              seqDbr->getSeqLenFromLoadedIndex(laneTargetId), targetsWithDiagonal[ungappedLanes.end].second.diagonal);
                        }
                        ungappedLanes.align();
                    }
                    const BlockAligner::UngappedAln_res *ungappedResult = NULL;
                    Sequence *laneTarget = ungappedLanes.find(targetIdx, diagonal, ungappedResult);
                    if (laneTarget == NULL) {
                        const char *targetData = seqDbr->getData(targetId, threadIdx);
                        size_t targetLength = seqDbr->getSeqLenFromLoadedIndex(targetId);
                        if (ungappedLanes.canPass(targetData, targetLength) == false) {
                            continue;
                        }
                        target.mapSequence(targetId, targetKey, targetData, targetLength);
                    }
                    // without a prefilter strand, also try the reverse strand
                    bool isAccepted = alignTargetStrands(par, blockAligner, blockAlignerInitialized, nucleotideAligners, query, (laneTarget != NULL) ? *laneTarget : target, scoring,
                                                         diagonal, isReverse == false, isReverse || (nucleotideAligners != NULL && reversePrefilterResult == false),
                                                         assignedCluster, targetId, includeAlignFiles ? &targetResult : NULL, isSwipeEnabled ? &swipeTargets : NULL, swipeSeeds,
                                                         nucleotideAligners != NULL && par.diagonalMode == Parameters::DIAGONAL_MODE_KMER, ungappedResult);
                    if (isReverse == false) {
                        forwardAcceptedTarget = isAccepted ? targetId : SIZE_MAX;
                    }
                    if (isAccepted && (memberChecks.isMemberCheckDeferred || isWaitingForMembers)) {
                        acceptedTargets.push_back(std::make_pair(targetId, diagonal));
                        if (includeAlignFiles) {
                            acceptedTargetAln.emplace_back();
                            appendAlignmentResult(acceptedTargetAln.back(), targetResult, par.addBacktrace);
                        }
                    } else if (isAccepted && (cluDbr == NULL || alignTargetMembers(par, blockAligner, matcher, matcherInitialized, query, element, cluDbr, cluKeyBits, cluSeqDbr, targetKey, targetId,
                                                                                   diagonal, swMode, threadIdx, includeAlignFiles ? &pendingMemberAln : NULL, memberChecks))) {
                        if (includeAlignFiles) {
                            appendAlignmentResult(alnResultBuffer, targetResult, par.addBacktrace);
                            alnResultBuffer += pendingMemberAln;
                        }
                        clusterResult.memberIds.push_back(targetId);
                    }
                }

                if (includeAlignFiles) {
                    alnResultBuffer += swipeAln;
                    swipeAln.clear();
                    pendingAln.push_back(alnResultBuffer);
                }
                if (isDeferred && mode != Parameters::SET_COVER) {
                    std::lock_guard<std::mutex> lock(clusterMutex);
                    deferredSetBytes += getDeferredSetBytes(clusterResult);
                    deferredSets.resize(2);
                    std::vector<ClusterResult> &sets = deferredSets.back();
                    sets.insert(std::upper_bound(sets.begin(), sets.end(), clusterResult, ClusterResult::compareByIdxReverse), std::move(clusterResult));
                    hasSetsToFinish = true;
                    finishCondition.notify_all();
                } else {
                    pendingResults.push_back(std::move(clusterResult));
                    acceptedTargetOffsets.push_back(acceptedTargets.size());
                }
                // after the rep, so its result does not wait
                if (isDeferring && hasSetsToFinish) {
                    alignPendingResults(false);
                    // the results after a greedy set wait for it
                    do {
                        finishSets();
                    } while (mode != Parameters::SET_COVER && hasSetsToFinish);
                }
            }
            if (isWaitingForMembers) {
                alignPendingResults(false);
                isWaitingForMembers = false;
#pragma omp barrier
#pragma omp single
                {
                    waitingEnd = std::min(nextRep, windowEnd);
                    if (usedPrefBytes > 0) {
                        // scaled to all reps of the window, a full part ends the alignments early
                        double neededBytes = static_cast<double>(waitingBytes) / (waitingEnd - windowBegin) * (windowEnd - windowBegin);
                        waitingShare = std::max(MIN_WAITING_SHARE, neededBytes / (neededBytes + usedPrefBytes + markedBytes));
                    }
                }
                while (windowBegin < waitingEnd) {
                    // the cluster entries are much smaller than the members
                    fillWindow(waitingEnd, windowBufferSize / 2, markWaitingClusters);
                    size_t clusterEnd = windowEnd;
                    loadBehindSequences(plan.isClusterLoaded ? cluDbr : NULL);
                    fillWindow(clusterEnd, sequenceWindow, markMembers);
#pragma omp single
                    {
                        warnIfOverrun(sequenceWindow);
                        nextRep = windowBegin;
                    }
                    cluSeqDbr->loadMarkedEntries(markedBytes, windowBuffer, sequenceWindow);
                    // take and push the reps in order
                    for (size_t i = __sync_fetch_and_add(&nextRep, 1); i < windowEnd; i = __sync_fetch_and_add(&nextRep, 1)) {
                        if (acceptedTargets.size() + pendingResults.size() >= maxTargets) {
                            alignPendingResults(false);
                        }
                        pendingResults.emplace_back();
                        ClusterResult &result = pendingResults.back();
                        result.sequenceIdx = i;
                        result.representativeId = getRepresentativeId(prefRepSizePair, lengthOrder, i);
                        result.prefSize = (prefRepSizePair != NULL) ? prefRepSizePair[i].size : 0;
                        if (includeAlignFiles) {
                            pendingAln.emplace_back();
                        }
                        size_t waitingId = waitingIds[i % plan.prefIndexReps];
                        waitingIds[i % plan.prefIndexReps] = DB_LOCAL_ID_INVALID;
                        // each thread frees the results it takes
                        WaitingResult waiting;
                        if (waitingId != DB_LOCAL_ID_INVALID) {
                            waiting = std::move(waitingResults[waitingId]);
                        }
                        // the members of assigned reps and targets were not marked
                        if (loadAssignedCluster(assignedCluster, result.representativeId) == DB_LOCAL_ID_INVALID) {
                            result.memberIds.swap(waiting.memberIds);
                            waitingRepSeqs[result.representativeId].swap(waiting.repSeq);
                            if (includeAlignFiles) {
                                pendingAln.back().swap(waiting.aln);
                            }
                            for (size_t t = 0; t < waiting.targets.size(); t++) {
                                if (loadAssignedCluster(assignedCluster, waiting.targets[t].first) != DB_LOCAL_ID_INVALID) {
                                    continue;
                                }
                                acceptedTargets.push_back(waiting.targets[t]);
                                if (includeAlignFiles) {
                                    acceptedTargetAln.emplace_back();
                                    acceptedTargetAln.back().swap(waiting.targetAln[t]);
                                }
                            }
                        }
                        acceptedTargetOffsets.push_back(acceptedTargets.size());
                    }
                    windowBegin = windowEnd;
                    alignPendingResults(false);
#pragma omp barrier
                }
                isWaitingForMembers = true;
#pragma omp single
                {
                    std::vector<WaitingResult>().swap(waitingResults);
                    waitingBytes = 0;
                }
            }
            windowBegin = windowEnd;
            if (plan.isPrefBatched) {
                // threads waiting for reorder space may need these
                alignPendingResults(false);
#pragma omp barrier
            }
        }
        alignPendingResults(false);
        while (isDeferring) {
            {
                std::unique_lock<std::mutex> lock(clusterMutex);
                while (hasSetsToFinish == false && areSetsFinished == false) {
                    finishCondition.wait(lock);
                }
                if (hasSetsToFinish == false) {
                    break;
                }
            }
            finishSets();
        }
        delete nucleotideAligners;
    }
    {
        std::lock_guard<std::mutex> lock(clusterMutex);
        allCalculationsDone = true;
    }
    clusterCondition.notify_one();
    reorderSpaceCondition.notify_all();
    
    if (clusterThread.joinable()) {
        clusterThread.join(); 
    }
    Debug(Debug::INFO) << "Time for aligning and clustering: " << timer.lap() << "\n";
    timer.reset();

#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < dbSize; ++i) {
        if (loadAssignedCluster(assignedCluster, i) == DB_LOCAL_ID_INVALID) {
            storeAssignedCluster(assignedCluster, i, i);
        }
    }

    if (plan.isPrefBatched) {
        alnDbr.releaseDataPages();
    }
    if (prefIndexFd >= 0) {
        close(prefIndexFd);
    }
    if (seqIndexFd >= 0) {
        close(seqIndexFd);
    }
    if (plan.isSequenceWindowed) {
        seqDbr->releaseDataPages();
        if (cluDbr != NULL) {
            cluDbr->releaseDataPages();
            cluSeqDbr->releaseDataPages();
        }
        delete[] windowBuffer;
        delete[] prefIds;
        delete[] waitingIds;
        delete[] memberLengths;
        delete[] seqLengths;
    }
    if (prefRepSizePair != NULL) {
        delete[] prefRepSizePair;
    }
    delete[] lengthOrder;
    setCoverBuckets.clear();
    setCoverBuckets.shrink_to_fit();
    std::pair<DBKeyType, DBKeyType> *assignment = new std::pair<DBKeyType, DBKeyType>[dbSize];
    if (plan.isSeqIndexWindowed) {
#pragma omp parallel for schedule(static)
        for (size_t word = 0; word < getKeyBitsMemory(seqDbr) / sizeof(KeyBits); word++) {
            size_t id = keyBits[word].keysBefore;
            for (uint64_t keyMask = keyBits[word].keyMask; keyMask != 0; keyMask &= keyMask - 1) {
                assignment[id++].second = static_cast<DBKeyType>(word) * 64 + __builtin_ctzll(keyMask);
            }
        }
    } else {
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < dbSize; i++) {
            assignment[i].second = seqDbr->getDbKey(i);
        }
    }
    delete[] keyBits;
    delete[] cluKeyBits;
    delete[] cluSeqKeyBits;
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < dbSize; i++) {
        assignment[i].first = assignment[loadAssignedCluster(assignedCluster, i)].second;
    }
    
    SORT_PARALLEL(assignment, assignment + dbSize);

    size_t clusterCount = (dbSize > 0) ? 1 : 0;
    for (size_t i = 1; i < dbSize; i++) {
        clusterCount += (assignment[i].first != assignment[i - 1].first);
    }

    Debug(Debug::INFO) << "Size of the alignment database: " << dbSize << "\n";
    Debug(Debug::INFO) << "Number of clusters: " << clusterCount << "\n";
    
    writeClustering(&resultWriter, assignment, dbSize);
    Debug(Debug::INFO) << "Time for writing the clusters: " << timer.lap() << "\n";
    
    delete[] assignedCluster;
    delete[] assignment;
    seqDbr->close();
    delete seqDbr;

    if (cluDbr != NULL) {
        cluDbr->close();
        delete cluDbr;
    }
    if (cluSeqDbr != NULL) {
        cluSeqDbr->close();
        delete cluSeqDbr;
    }
    return 0;
}

int align2clust(int argc, const char **argv, const Command &command) {
    MMseqsNode::init();
    Parameters &par = Parameters::getInstance();
    par.parseParameters(argc, argv, command, true, 0, 0);
    if (par.filterCluDBFile.empty() != par.filterSeqDBFile.empty()) {
        Debug(Debug::ERROR)<< "Error: Both filterCluDBFile and filterSeqDBFile should be provided together.\n";
        EXIT(EXIT_FAILURE);
    }
    if (par.gapExtend.values.aminoacid() < 1 || par.gapExtend.values.nucleotide() < 1
        || par.gapOpen.values.aminoacid() + par.gapExtend.values.aminoacid() > INT8_MAX
        || par.gapOpen.values.nucleotide() + par.gapExtend.values.nucleotide() > INT8_MAX) {
        Debug(Debug::ERROR) << "Align2clust needs --gap-extend of at least 1 and --gap-open plus --gap-extend of at most " << INT8_MAX << "\n";
        EXIT(EXIT_FAILURE);
    }
    if (par.clusteringMode != Parameters::SET_COVER && par.clusteringMode != Parameters::GREEDY && par.clusteringMode != Parameters::GREEDY_MEM) {
        Debug(Debug::ERROR) << "Align2clust supports only --cluster-mode " << Parameters::SET_COVER << ", " << Parameters::GREEDY << " and " << Parameters::GREEDY_MEM << "\n";
        EXIT(EXIT_FAILURE);
    }
    const int seqDbtype = FileUtil::parseDbType(par.db1.c_str());
    if (Parameters::isEqualDbtype(seqDbtype, Parameters::DBTYPE_NUCLEOTIDES) == false && par.gapOpen.values.aminoacid() <= par.gapExtend.values.aminoacid()) {
        Debug(Debug::ERROR) << "Align2clust needs a --gap-open larger than --gap-extend for proteins\n";
        EXIT(EXIT_FAILURE);
    }
    if (Parameters::isEqualDbtype(seqDbtype, Parameters::DBTYPE_NUCLEOTIDES) && par.align2clustAlignerMode == Parameters::ALIGNER_MODE_FARRAR && par.gapOpen.values.nucleotide() < 1) {
        Debug(Debug::ERROR) << "Align2clust needs a --gap-open of at least 1 for nucleotides with --align2clust-aligner-mode " << Parameters::ALIGNER_MODE_FARRAR << "\n";
        EXIT(EXIT_FAILURE);
    }
    const bool isLinfinity = DBReader<DBKeyType>::getExtendedDbtype(seqDbtype) & Parameters::DBTYPE_EXTENDED_LINFINITY;
    if (isLinfinity) {
        int prefDbtype = FileUtil::parseDbType(par.db2.c_str());
        if (Parameters::isEqualDbtype(prefDbtype, Parameters::DBTYPE_PREFILTER_RES) == false
            || (DBReader<DBKeyType>::getExtendedDbtype(prefDbtype) & Parameters::DBTYPE_EXTENDED_LINFINITY) == 0) {
            Debug(Debug::ERROR) << par.db2 << " is not a linfinity prefilter result (--createdb-mode " << Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH << "). Please run kmermatcher on the linfinity database first\n";
            EXIT(EXIT_FAILURE);
        }
        if (par.compressed) {
            if (MMseqsNode::isMaster()) {
                Debug(Debug::WARNING) << "--compressed cannot be combined with linfinity databases (--createdb-mode " << Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH << ")\n";
                Debug(Debug::WARNING) << "We recompute with --compressed 0\n";
            }
            par.compressed = 0;
        }
        if (par.includeAlignFiles) {
            if (MMseqsNode::isMaster()) {
                Debug(Debug::WARNING) << "--include-align-files cannot be combined with linfinity databases (--createdb-mode " << Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH << ")\n";
                Debug(Debug::WARNING) << "We recompute with --include-align-files 0\n";
            }
            par.includeAlignFiles = false;
        }
        // amino acid linfinity k-mer matches have no diagonal
        if (Parameters::isEqualDbtype(seqDbtype, Parameters::DBTYPE_NUCLEOTIDES) == false) {
            par.diagonalMode = Parameters::DIAGONAL_MODE_UNGAPPED;
        }
        return align2clustLinfinity(par);
    }
    if (par.s3Tmp.empty() == false) {
        Debug(Debug::WARNING) << "--s3-tmp is only used with linfinity databases (--createdb-mode " << Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH << ") and is ignored\n";
    }

    Timer timer;
    timer.reset();
    
    DBReader<DBKeyType> alnDbr(par.db2.c_str(), par.db2Index.c_str(), par.threads,
                                  DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_LAZY_INDEX);
    alnDbr.open(DBReader<DBKeyType>::NOSORT);

    DBWriter resultWriter(par.db3.c_str(), par.db3Index.c_str(), 1, par.compressed, Parameters::DBTYPE_CLUSTER_RES);
    resultWriter.open();

    DBWriter *alnWriter = NULL;
    if (par.includeAlignFiles) {
        unsigned int effectiveSwMode = Alignment::initSWMode(par.alignmentMode, par.covThr, par.seqIdThr);
        if (par.addBacktrace == false || effectiveSwMode != Matcher::SCORE_COV_SEQID) {
            Debug(Debug::ERROR) << "Writing alignment files requires backtrace and score+cov+seqid alignment.\n"
                                << "Please re-run with '-a 1' and '--alignment-mode "
                                << Parameters::ALIGNMENT_MODE_SCORE_COV_SEQID << "'.\n";
            EXIT(EXIT_FAILURE);
        }
        std::string alnDb = par.db3 + "_aln";
        std::string alnDbIndex = alnDb + ".index";
        alnWriter = new DBWriter(alnDb.c_str(), alnDbIndex.c_str(), par.threads, par.compressed, Parameters::DBTYPE_ALIGNMENT_RES);
        alnWriter->open();
    }

    int status = doAlign2clust(par, resultWriter, alnDbr, alnWriter);

    Debug(Debug::INFO) << "Time for run Align2Clust: " << timer.lap() << " sec\n";

    resultWriter.close();
    if (alnWriter != NULL) {
        alnWriter->close();
        delete alnWriter;
    }
    alnDbr.close();

    return status;
}
