#include "align2clust.h"
#include "ByteParser.h"
#include "DistanceCalculator.h"
#include "Util.h"
#include "Parameters.h"
#include "Matcher.h"
#include "Debug.h"
#include "DBReader.h"
#include "DBWriter.h"
#include "QueryMatcher.h"
#include "FastSort.h"
#include "BlockAligner.h"
#include "Alignment.h"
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
    DBLocalId representativeId;
    size_t missingParts;
    std::vector<DBLocalId> memberIds;
};

struct SetCoverBucket {
    // representative and offset in memberIds
    std::vector<std::pair<DBLocalId, size_t>> sets;
    std::vector<DBLocalId> memberIds;
};

struct KeyBits {
    uint64_t keyMask;
    size_t keysBefore;
};

struct WaitingResult {
    std::string repSeq;
    std::vector<DBLocalId> memberIds;
    std::vector<std::pair<size_t, unsigned short>> targets;
    std::string aln;
    std::vector<std::string> targetAln;
};

struct WindowEntry {
    size_t position;
    size_t alnId;
    size_t bytes;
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
        return first.id < second.id;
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
// few at a time
static std::vector<SplitSet> splitSets;
static bool allSetsFinished = false;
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

void appendAlignmentResult(std::string &alnResultBuffer, const Matcher::result_t &result) {
    size_t start = alnResultBuffer.size();
    alnResultBuffer.resize(start + 1024 + 2 * result.backtrace.length());
    size_t len = Matcher::resultToBuffer(&alnResultBuffer[start], result, true);
    alnResultBuffer.resize(start + len);
}

void NucleotideAligners::mapReverseQuery(Sequence &query) {
    if (queryKey == query.getDbKey()) {
        return;
    }
    queryKey = query.getDbKey();
    NucleotideMatrix *nucleotideMatrix = static_cast<NucleotideMatrix *>(query.subMat);
    const char *querySequence = query.getSeqData();
    reverseQuerySeqBuffer.resize(query.L);
    for (int pos = query.L - 1; pos > -1; pos--) {
        unsigned char res = query.subMat->aa2num[static_cast<unsigned char>(querySequence[pos])];
        reverseQuerySeqBuffer[(query.L - 1) - pos] = query.subMat->num2aa[nucleotideMatrix->reverseResidue(res)];
    }
    reverseQuery.mapSequence(query.getId(), query.getDbKey(), reverseQuerySeqBuffer.c_str(), query.L);
    reverseBlockAligner.initQuery(&reverseQuery);
}

// negative seedQueryPos = reverse strand
static void addSeedTarget(Aligners &aligners, SwipeTargets &swipeTargets, Sequence &target, DBKeyType key, const SwipeSeed &seed) {
    if (seed.seedQueryPos > 0) {
        swipeTargets.addTarget(aligners.query, aligners.blockAligner.getQueryCompBias(), false, target, key, seed.seedQueryPos, seed.seedTargetPos);
        return;
    }
    NucleotideAligners *nucleotideAligners = aligners.nucleotideAligners;
    nucleotideAligners->mapReverseQuery(aligners.query);
    swipeTargets.addTarget(nucleotideAligners->reverseQuery, nucleotideAligners->reverseBlockAligner.getQueryCompBias(), true, target, key, -seed.seedQueryPos, seed.seedTargetPos);
}

static size_t getSetCoverBucketBytes(const SetCoverBucket &bucket) {
    return bucket.sets.capacity() * sizeof(bucket.sets[0]) + bucket.memberIds.capacity() * sizeof(DBLocalId);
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
    bucket.sets.push_back(std::make_pair(representativeId, bucket.memberIds.size()));
    bucket.memberIds.insert(bucket.memberIds.end(), members, members + memberCount);
    setCoverBucketBytes += getSetCoverBucketBytes(bucket);
}

static void assignSetCoverCandidates(size_t maxSetSize, ClusterAssignment *assignedCluster) {
    while (setCoverBuckets.size() > maxSetSize + 1) {
        SetCoverBucket &bucket = setCoverBuckets.back();
        const size_t memberCount = setCoverBuckets.size() - 1;
        SORT_SERIAL(bucket.sets.begin(), bucket.sets.end());
        while (bucket.sets.empty() == false) {
            const DBLocalId representativeId = bucket.sets.back().first;
            DBLocalId *members = bucket.memberIds.data() + bucket.sets.back().second;
            bucket.sets.pop_back();
            if (loadAssignedCluster(assignedCluster, representativeId) != DB_LOCAL_ID_INVALID) {
                continue;
            }
            size_t validCount = 0;
            for (size_t i = 0; i < memberCount; i++) {
                if (loadAssignedCluster(assignedCluster, members[i]) == DB_LOCAL_ID_INVALID) {
                    members[validCount++] = members[i];
                }
            }
            if (validCount <= 1) {
                continue;
            }
            // requeue in a smaller bucket
            if (validCount != memberCount) {
                addSetCoverCandidate(representativeId, members, validCount);
                continue;
            }
            for (size_t i = 0; i < memberCount; i++) {
                storeAssignedCluster(assignedCluster, members[i], representativeId);
            }
        }
        setCoverBucketBytes -= getSetCoverBucketBytes(bucket);
        setCoverBuckets.pop_back();
    }
}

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

static size_t findSplitSet(DBLocalId representativeId) {
    size_t split = 0;
    while (split < splitSets.size() && splitSets[split].representativeId != representativeId) {
        split++;
    }
    return split;
}

// call with clusterMutex
static void addFinishedSet(ClusterResult &result, int mode) {
    size_t split = findSplitSet(result.representativeId);
    if (split < splitSets.size()) {
        std::vector<DBLocalId> &memberIds = splitSets[split].memberIds;
        memberIds.insert(memberIds.end(), result.memberIds.begin(), result.memberIds.end());
        if (splitSets[split].missingParts > 0) {
            splitSets[split].missingParts--;
            return;
        }
        SORT_SERIAL(memberIds.begin(), memberIds.end());
        memberIds.erase(std::unique(memberIds.begin(), memberIds.end()), memberIds.end());
        result.memberIds.swap(memberIds);
        splitSets.erase(splitSets.begin() + split);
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

static bool compareByRepresentative(const std::pair<DBKeyType, DBKeyType> &a, const std::pair<DBKeyType, DBKeyType> &b) {
    return a.first < b.first;
}

static void writeClustering(DBWriter *dbWriter, const std::pair<DBKeyType, DBKeyType> * results, size_t dbSize) {
    Debug::Progress progress(dbSize);
#pragma omp parallel
    {
        unsigned int thread_idx = 0;
        unsigned int threads = 1;
#ifdef OPENMP
        thread_idx = static_cast<unsigned int>(omp_get_thread_num());
        threads = static_cast<unsigned int>(omp_get_num_threads());
#endif
        // each thread writes whole clusters
        size_t begin = dbSize * thread_idx / threads;
        size_t end = dbSize * (thread_idx + 1) / threads;
        if (begin > 0 && begin < dbSize) {
            begin = std::upper_bound(results + begin, results + dbSize, results[begin - 1], compareByRepresentative) - results;
        }
        if (end > 0 && end < dbSize) {
            end = std::upper_bound(results + end, results + dbSize, results[end - 1], compareByRepresentative) - results;
        }
        std::string resultString;
        char buffer[32];
        DBKeyType previousRepresentativeKey = DB_KEY_INVALID;
        for (size_t i = begin; i < end; i++) {
            progress.updateProgress();
            DBKeyType currentRepresentativeKey = results[i].first;

            if (previousRepresentativeKey != currentRepresentativeKey) {
                if (previousRepresentativeKey != DB_KEY_INVALID) {
                    dbWriter->writeData(resultString.c_str(), resultString.length(), previousRepresentativeKey, thread_idx);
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
            dbWriter->writeData(resultString.c_str(), resultString.length(), previousRepresentativeKey, thread_idx);
        }
    }
}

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
      biasTable(BlockAligner::createBiasTable(subMat, par.compBiasCorrectionScale)),
      gapOpen(isNucleotide ? par.gapOpen.values.nucleotide() : par.gapOpen.values.aminoacid()),
      gapExtend(isNucleotide ? par.gapExtend.values.nucleotide() : par.gapExtend.values.aminoacid()),
      alignerGapOpen(isNucleotide ? gapOpen + gapExtend : gapOpen),
      scorePerColThreshold(parsePrecisionLib((par.covMode == Parameters::COV_MODE_BIDIRECTIONAL)
                                                 ? (isNucleotide ? getNuclCovSeqidQscPercMinDiag() : getCovSeqidQscPercMinDiag())
                                                 : (isNucleotide ? getNuclCovSeqidQscPercMinDiagTargetCov() : getCovSeqidQscPercMinDiagTargetCov()),
                                             par.seqIdThr, par.covThr, 0.98)),
      evaluer(dbResidues, subMat, gapOpen, gapExtend),
      xDrop(isNucleotide ? static_cast<int>(std::ceil(100 * std::log(2.0) / evaluer.getLambda())) : MIN_SIZE * gapExtend + gapOpen),
      maxRelativeBest(isNucleotide ? xDrop + 1 : 222),
      bandHalfWidth(2 * (std::max(xDrop - alignerGapOpen, 0) / gapExtend + 1)),
      memoryLimit(Util::computeMemory(par.splitMemoryLimit)), threads(par.threads) {}

static bool findDiagonalRange(const Parameters &par, int queryLength, int targetLength, int &minDiag, int &maxDiag) {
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

static size_t getKeyBitsMemory(DBReader<DBKeyType> *reader) {
    size_t memory = (reader->getLastKey() / 64 + 1) * sizeof(KeyBits);
    return (memory <= reader->getSize() * sizeof(ClusterAssignment)) ? memory : 0;
}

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

static void getClusterMembers(DBReader<DBKeyType> *cluDbr, const KeyBits *cluKeyBits, DBKeyType targetKey, unsigned int thread_idx, std::vector<DBKeyType> &memberKeys) {
    memberKeys.clear();
    for (char *cluData = cluDbr->getData(getId(cluKeyBits, cluDbr, targetKey), thread_idx); *cluData != '\0'; cluData = Util::skipLine(cluData)) {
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

static Matcher::result_t createUngappedResult(const Parameters &par, DBKeyType key, const BlockAligner::UngappedAln_res &alignment, float seqId, int queryLength, int targetLength) {
    return Matcher::result_t(key, alignment.bitScore, alignment.qcov, alignment.tcov, seqId, alignment.eval, alignment.alnLen, alignment.qStart, alignment.qEnd, queryLength,
                             alignment.tStart, alignment.tEnd, targetLength, par.addBacktrace ? std::string(alignment.alnLen, 'M') : std::string());
}

bool checkSwipeExtensions(const Parameters &par, SwipeTargets &swipeTargets, size_t i, Matcher::result_t &result) {
    const SwipeExtender::Target &target = swipeTargets.targets[i];
    const s_align &forward = swipeTargets.alignments[i];
    const s_align &backward = swipeTargets.backwardAlignments[i];
    int rawScore = static_cast<int>(forward.score1) + static_cast<int>(backward.score1)
                         - swipeTargets.extender.getCellScore(target.queryId, target.seedQueryPos, target.numSequence[target.seedTargetPos]);
    std::string &gappedBacktrace = swipeTargets.gappedBacktrace;
    const SwipeExtender::Backtrace &backwardBacktrace = swipeTargets.backwardBacktraces[i];
    const SwipeExtender::Backtrace &forwardBacktrace = swipeTargets.backtraces[i];
    gappedBacktrace.assign(swipeTargets.backtraceData, backwardBacktrace.offset, backwardBacktrace.length - 1);
    gappedBacktrace.append(swipeTargets.backtraceData, forwardBacktrace.offset, forwardBacktrace.length);
    s_align joined = forward;
    joined.qStartPos1 = backward.qStartPos1;
    joined.dbStartPos1 = backward.dbStartPos1;
    const char *querySequence = swipeTargets.querySeqData.data() + swipeTargets.queryOffsets[target.queryId];
    const char *targetSequence = swipeTargets.targetSeqData.data() + target.offset;
    joined.identicalAACnt = 0;
    for (size_t b = 0, q = joined.qStartPos1, t = joined.dbStartPos1; b < gappedBacktrace.size(); b++) {
        char op = gappedBacktrace[b];
        joined.identicalAACnt += (op == 'M' && (querySequence[q] & static_cast<unsigned char>(~0x20)) == (targetSequence[t] & static_cast<unsigned char>(~0x20)));
        q += (op != 'D');
        t += (op != 'I');
    }
    result = createSwipeResult(par, swipeTargets.scoring.evaluer, target.key, rawScore, joined, swipeTargets.queryLengths[target.queryId], target.length, gappedBacktrace);
    return Alignment::checkCriteria(result, false, par.evalThr, par.seqIdThr, par.alnLenThr, par.covMode, par.covThr);
}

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

// middle of the first 3 consecutive matches
static bool findMatchSeed(const char *querySequence, const char *targetSequence, const BlockAligner::UngappedAln_res &alignment, int &seedQueryPos, int &seedTargetPos) {
    if (alignment.qStart == -1 || alignment.tStart == -1) {
        return false;
    }
    for (int i = 0; i <= alignment.alnLen - 3; ++i) {
        int queryPos = alignment.qStart + i;
        int targetPos = alignment.tStart + i;
        if (querySequence[queryPos] == targetSequence[targetPos] &&
            querySequence[queryPos + 1] == targetSequence[targetPos + 1] &&
            querySequence[queryPos + 2] == targetSequence[targetPos + 2]) {
            seedQueryPos = queryPos + 1;
            seedTargetPos = targetPos + 1;
            return true;
        }
    }
    return false;
}

static Matcher::result_t alignMemberMatcher(const Parameters &par, Aligners &aligners) {
    if (aligners.matcherQueryKey != aligners.query.getDbKey()) {
        aligners.matcher.initQuery(&aligners.query);
        aligners.matcherQueryKey = aligners.query.getDbKey();
    }
    return aligners.matcher.getSWResult(&aligners.element, 0, false, par.covMode, par.covThr, par.evalThr,
                                        Alignment::initSWMode(par.alignmentMode, par.covThr, par.seqIdThr), par.seqIdMode, false);
}

void alignMembersSwipe(const Parameters &par, Aligners &aligners, DBReader<DBKeyType> *cluSeqDbr, unsigned int thread_idx) {
    Sequence &query = aligners.query;
    Sequence &element = aligners.element;
    MemberChecks &memberChecks = aligners.memberChecks;
    SwipeBatch &swipeMembers = aligners.swipeMembers;
    NucleotideAligners *nucleotideAligners = aligners.nucleotideAligners;
    std::vector<size_t> &memberLanes = memberChecks.memberLanes;
    std::vector<size_t> &remainingMembers = memberChecks.remainingMembers;
    remainingMembers.clear();
    for (size_t g = 0; g < swipeMembers.memberIndices.size(); g++) {
        remainingMembers.push_back(g);
    }
    // member strand is unknown
    int strandCount = (nucleotideAligners != NULL) ? 2 : 1;
    bool isNucleotideLane = nucleotideAligners != NULL && SwipeAligner::canTraceBack(query.L);
    for (int strand = 0; strand < strandCount && remainingMembers.empty() == false; strand++) {
        bool isReverse = (strand == 1);
        bool isLastStrand = (strand == strandCount - 1);
        if (isReverse) {
            nucleotideAligners->mapReverseQuery(query);
        }
        Sequence &strandQuery = isReverse ? nucleotideAligners->reverseQuery : query;
        memberLanes.assign(swipeMembers.memberIndices.size(), SIZE_MAX);
        swipeMembers.laneMembers.clear();
        for (size_t o = 0; o < remainingMembers.size(); o++) {
            size_t gappedIdx = remainingMembers[o];
            if (isNucleotideLane || (nucleotideAligners == NULL && memberChecks.checks[memberChecks.gappedMemberChecks[gappedIdx]].isLaneMember[swipeMembers.memberIndices[gappedIdx]])) {
                memberLanes[gappedIdx] = swipeMembers.laneMembers.size();
                swipeMembers.laneMembers.push_back(gappedIdx);
            }
        }
        size_t laneCount = swipeMembers.laneMembers.size();
        if (laneCount > 0) {
            swipeMembers.targets.resize(laneCount);
            swipeMembers.laneLengths.resize(laneCount);
            swipeMembers.alignments.resize(laneCount);
            for (size_t l = 0; l < laneCount; l++) {
                swipeMembers.targets[l] = swipeMembers.sequences.data() + swipeMembers.offsets[swipeMembers.laneMembers[l]];
                swipeMembers.laneLengths[l] = swipeMembers.lengths[swipeMembers.laneMembers[l]];
            }
            swipeMembers.aligner.initQuery(&strandQuery);
            swipeMembers.aligner.alignForward(laneCount, swipeMembers.targets.data(), swipeMembers.laneLengths.data(), swipeMembers.alignments.data());
            swipeMembers.backtraces.resize(laneCount);
            for (size_t l = 0; l < laneCount; l++) {
                const s_align &alignment = swipeMembers.alignments[l];
                if (alignment.word < 2 && (alignment.dbEndPos1 < 0 || alignment.qEndPos1 < 0
                                           || Util::hasCoverage(par.covThr, par.covMode, SmithWaterman::computeCov(0, alignment.qEndPos1, query.L),
                                                                SmithWaterman::computeCov(0, alignment.dbEndPos1, swipeMembers.laneLengths[l])) == false
                                           || (aligners.scoring.evaluer.computeEvalue(alignment.score1, query.L) <= par.evalThr) == false)) {
                    swipeMembers.alignments[l].word = 2;
                    if (isLastStrand) {
                        size_t gappedIdx = swipeMembers.laneMembers[l];
                        memberChecks.checks[memberChecks.gappedMemberChecks[gappedIdx]].isPassing = false;
                    }
                }
            }
            swipeMembers.aligner.alignBanded(laneCount, swipeMembers.targets.data(), swipeMembers.alignments.data(), swipeMembers.backtraces.data());
        }

        size_t remainingCount = 0;
        for (size_t o = 0; o < remainingMembers.size(); o++) {
            size_t gappedIdx = remainingMembers[o];
            MemberCheck &check = memberChecks.checks[memberChecks.gappedMemberChecks[gappedIdx]];
            if (check.isPassing == false) {
                continue;
            }
            size_t memberIdx = swipeMembers.memberIndices[gappedIdx];
            aligners.mapMember(check, memberIdx, cluSeqDbr, thread_idx);
            size_t lane = memberLanes[gappedIdx];
            Matcher::result_t res_element;
            bool isAligned = true;
            if (lane != SIZE_MAX && swipeMembers.alignments[lane].word < 2) {
                res_element = createSwipeResult(par, aligners.scoring.evaluer, element.getDbKey(), swipeMembers.alignments[lane].score1, swipeMembers.alignments[lane], query.L, element.L, swipeMembers.backtraces[lane]);
                if (isReverse) {
                    std::swap(res_element.dbStartPos, res_element.dbEndPos);
                }
            } else if (nucleotideAligners == NULL) {
                res_element = alignMemberMatcher(par, aligners);
            } else {
                // no exact nucleotide fallback
                isAligned = false;
            }
            if (isAligned == false || Alignment::checkCriteria(res_element, false, par.evalThr, par.seqIdThr, par.alnLenThr, par.covMode, par.covThr) == false) {
                if (isLastStrand) {
                    check.isPassing = false;
                } else {
                    remainingMembers[remainingCount++] = gappedIdx;
                }
                continue;
            }
            if (par.includeAlignFiles) {
                appendAlignmentResult(check.memberAln[memberIdx], res_element);
            }
        }
        remainingMembers.resize(remainingCount);
    }
}

bool canCoverMember(const Parameters &par, int queryLength, int memberLength) {
    int minDiag, maxDiag;
    return Util::canBeCovered(par.covThr, par.covMode, queryLength, memberLength)
           && (par.diagonalMode != Parameters::DIAGONAL_MODE_UNGAPPED || findDiagonalRange(par, queryLength, memberLength, minDiag, maxDiag));
}

void rankLaneMembers(const std::vector<int> &lengths, int repLength, std::vector<std::pair<int, size_t>> &order, std::vector<unsigned char> *isLaneMember) {
    // most different lengths first
    order.clear();
    for (size_t i = 0; i < lengths.size(); i++) {
        order.push_back(std::make_pair(-std::abs(lengths[i] - repLength), i));
    }
    SORT_SERIAL(order.begin(), order.end());
    if (isLaneMember != NULL) {
        isLaneMember->resize(order.size());
        size_t roundSize = 1;
        for (size_t o = 0; o < order.size(); o++) {
            while (2 * roundSize - 1 <= o) {
                roundSize *= 2;
            }
            (*isLaneMember)[order[o].second] = std::min(roundSize, order.size() - (roundSize - 1)) >= 4;
        }
    }
}

void prepareMemberChecks(const Parameters &par, Sequence &query, DBReader<DBKeyType> *cluSeqDbr, MemberChecks &memberChecks, size_t checkBegin, size_t checkEnd) {
    for (size_t g = checkBegin; g < checkEnd; g++) {
        MemberCheck &check = memberChecks.checks[g];
        check.nextMember = 0;
        check.isPassing = true;
        check.memberIds.resize(check.memberKeys.size());
        check.memberLengths.resize(check.memberKeys.size());
        for (size_t i = 0; i < check.memberKeys.size(); i++) {
            check.memberIds[i] = getId(memberChecks.memberKeyBits, cluSeqDbr, check.memberKeys[i]);
            check.memberLengths[i] = static_cast<int>(cluSeqDbr->getSeqLen(check.memberIds[i]));
            if (canCoverMember(par, query.L, check.memberLengths[i]) == false) {
                check.isPassing = false;
                break;
            }
        }
        if (check.isPassing == false) {
            continue;
        }
        // keep the lane members of the caller
        rankLaneMembers(check.memberLengths, query.L, check.order, check.isLaneMember.empty() ? &check.isLaneMember : NULL);
        if (par.includeAlignFiles) {
            check.memberAln.assign(check.memberKeys.size(), std::string());
        }
    }
}

bool alignNextMembers(const Parameters &par, Aligners &aligners, DBReader<DBKeyType> *cluSeqDbr, unsigned int thread_idx,
                      size_t checkBegin, size_t checkEnd, size_t batchSize) {
    Sequence &query = aligners.query;
    Sequence &element = aligners.element;
    MemberChecks &memberChecks = aligners.memberChecks;
    NucleotideAligners *nucleotideAligners = aligners.nucleotideAligners;
    // member strand is unknown
    int strandCount = (nucleotideAligners != NULL) ? 2 : 1;
    bool needsBestDiagonal = nucleotideAligners != NULL || par.diagonalMode == Parameters::DIAGONAL_MODE_UNGAPPED;
    bool isExactDiagonal = nucleotideAligners != NULL && par.diagonalMode == Parameters::DIAGONAL_MODE_KMER;
    Matcher::result_t elementResult;
    bool hasRemainingMembers = false;
    for (size_t g = checkBegin; g < checkEnd; g++) {
        MemberCheck &check = memberChecks.checks[g];
        if (check.isPassing == false || check.nextMember == check.memberKeys.size()) {
            continue;
        }
        hasRemainingMembers = true;
        size_t batchEnd = std::min(check.memberKeys.size(), check.nextMember + batchSize);
        for (size_t o = check.nextMember; o < batchEnd; o++) {
            size_t i = check.order[o].second;

            // 1. ungapped alignment
            aligners.mapMember(check, i, cluSeqDbr, thread_idx);
            int minDiag, maxDiag;
            if (needsBestDiagonal && findDiagonalRange(par, query.L, element.L, minDiag, maxDiag) == false) {
                check.isPassing = false;
                break;
            }
            const char *elementSequence = BlockAligner::getIdentitySeq(&element);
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
                BlockAligner &aligner = isReverse ? nucleotideAligners->reverseBlockAligner : aligners.blockAligner;
                const char *querySequence = BlockAligner::getIdentitySeq(&strandQuery);
                if (needsBestDiagonal) {
                    elementDiagonal = aligner.computeBestDiagonal(&element, minDiag, maxDiag);
                }
                elementUngappedAlignment = aligner.ungappedAlign(&element, elementDiagonal, isExactDiagonal);

                // 2. check the criteria
                float elementSeqId = 0;
                int seedQueryPos, seedTargetPos;
                if (checkUngappedCriteria(par, elementUngappedAlignment, querySequence, elementSequence, query.L, element.L, elementSeqId)) {
                    isAccepted = true;
                    if (par.includeAlignFiles) {
                        elementResult = createUngappedResult(par, element.getDbKey(), elementUngappedAlignment, elementSeqId, query.L, element.L);
                    }
                } else if (findMatchSeed(querySequence, elementSequence, elementUngappedAlignment, seedQueryPos, seedTargetPos)) {
                    seeds[seedCount++] = { 0, isReverse ? -seedQueryPos : seedQueryPos, seedTargetPos };
                }
            }
            if (isAccepted) {
                if (par.includeAlignFiles) {
                    // as alignTargetStrands
                    if (isReverse) {
                        std::swap(elementResult.dbStartPos, elementResult.dbEndPos);
                    }
                    appendAlignmentResult(check.memberAln[i], elementResult);
                }
                continue;
            }

            // 3. gapped alignment
            // key = index in extendedMemberChecks
            for (int s = 0; s < seedCount; s++) {
                addSeedTarget(aligners, aligners.memberTargets, element, memberChecks.extendedMemberChecks.size(), seeds[s]);
            }
            memberChecks.extendedMemberChecks.push_back(g);
            memberChecks.extendedMembers.push_back(i);
        }
        check.nextMember = batchEnd;
    }
    return hasRemainingMembers;
}

// false if no diagonal can cover the target
static bool findBestDiagonal(const Parameters &par, BlockAligner &blockAligner, const Sequence &query, Sequence &target, int &diagonal) {
    if (par.diagonalMode == Parameters::DIAGONAL_MODE_UNGAPPED) {
        int minDiag, maxDiag;
        if (findDiagonalRange(par, query.L, target.L, minDiag, maxDiag) == false) {
            return false;
        }
        diagonal = blockAligner.computeBestDiagonal(&target, minDiag, maxDiag);
    }
    return true;
}

KmerFilter::KmerFilter(const Parameters &par, bool isNucleotide)
    : queryKmers((1 << (5 * KMER_SIZE)) / 64), queryKey(DB_KEY_INVALID), minKmerShare(0), minTargetCoverage(0), minQueryCoverage(0) {
    // seq id and coverage are compared as float
    const double seqId = static_cast<double>(par.seqIdThr) - 2 * std::numeric_limits<float>::epsilon();
    const double coverage = static_cast<double>(par.covThr) * (1 - 2 * std::numeric_limits<float>::epsilon());
    if (isNucleotide == false && par.seqIdMode == Parameters::SEQ_ID_ALN_LEN) {
        minKmerShare = std::max(0, static_cast<int>(std::floor(SHARE_SCALE * (1 - KMER_SIZE * (1 - seqId)))));
    }
    if (par.covMode == Parameters::COV_MODE_BIDIRECTIONAL || par.covMode == Parameters::COV_MODE_TARGET) {
        minTargetCoverage = coverage;
    }
    if (par.covMode == Parameters::COV_MODE_BIDIRECTIONAL || par.covMode == Parameters::COV_MODE_QUERY) {
        minQueryCoverage = seqId * coverage;
    }
}

static unsigned int getKmer(const char *seq) {
    return (seq[0] & 31) << 10 | (seq[1] & 31) << 5 | (seq[2] & 31);
}

bool KmerFilter::canPass(Sequence &query, const char *data, size_t length) {
    if (minKmerShare == 0) {
        return true;
    }
    int64_t rangeKmers = static_cast<int64_t>(std::max(minTargetCoverage * length, minQueryCoverage * query.L)) - KMER_SIZE + 1;
    if (rangeKmers <= 0) {
        return true;
    }
    if (query.getDbKey() != queryKey) {
        queryKey = query.getDbKey();
        std::fill(queryKmers.begin(), queryKmers.end(), 0);
        const char *querySeq = query.getSeqData();
        for (int i = 0; i + KMER_SIZE <= query.L; i++) {
            unsigned int kmer = getKmer(querySeq + i);
            queryKmers[kmer / 64] |= 1ULL << (kmer % 64);
        }
    }
    const int64_t minSum = -(KMER_SIZE - 1) * static_cast<int64_t>(SHARE_SCALE - minKmerShare);
    int64_t sum = 0;
    // best sum before the range
    int64_t before = 0;
    for (int64_t i = 0; i + KMER_SIZE <= static_cast<int64_t>(length); i++) {
        unsigned int kmer = getKmer(data + i);
        sum += static_cast<int64_t>((queryKmers[kmer / 64] >> (kmer % 64)) & 1) * SHARE_SCALE - minKmerShare;
        if (i >= rangeKmers) {
            unsigned int firstKmer = getKmer(data + i - rangeKmers);
            int64_t first = static_cast<int64_t>((queryKmers[firstKmer / 64] >> (firstKmer % 64)) & 1) * SHARE_SCALE - minKmerShare;
            sum -= first;
            before = std::max(static_cast<int64_t>(0), before + first);
        }
        if (i + 1 >= rangeKmers && sum + before >= minSum) {
            return true;
        }
    }
    return false;
}

UngappedBatch::UngappedBatch(const Parameters &par, const AlignmentScoring &scoring, BlockAligner &blockAligner, Sequence &query, size_t maxSeqLen)
    : par(par), scoring(scoring), blockAligner(blockAligner), query(query), kmerFilter(par, scoring.isNucleotide), count(0), end(0) {
    for (int i = 0; i < BlockAligner::UNGAPPED_LANES; i++) {
        targets[i] = new Sequence((maxSeqLen < MAX_PAIR_LENGTH) ? maxSeqLen : MAX_PAIR_LENGTH, scoring.seqType, scoring.subMat, 0, false, par.compBiasCorrection);
    }
}

UngappedBatch::~UngappedBatch() {
    for (int i = 0; i < BlockAligner::UNGAPPED_LANES; i++) {
        delete targets[i];
    }
}

void UngappedBatch::add(size_t index, size_t id, DBKeyType key, const char *data, size_t length, int diagonal) {
    if (Util::canBeCovered(par.covThr, par.covMode, query.L, length) == false || query.L + length > MAX_PAIR_LENGTH
        || kmerFilter.canPass(query, data, length) == false) {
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

void UngappedBatch::align() {
    blockAligner.ungappedAlignTargets(targets, diagonals, count, results, scoring.isNucleotide && par.diagonalMode == Parameters::DIAGONAL_MODE_KMER);
}

Sequence *UngappedBatch::find(size_t index, int &diagonal, const BlockAligner::UngappedAln_res *&result) {
    size_t lane = std::lower_bound(targetIndices, targetIndices + count, index) - targetIndices;
    if (lane == count || targetIndices[lane] != index) {
        return NULL;
    }
    diagonal = diagonals[lane];
    result = &results[lane];
    return targets[lane];
}

Sequence *UngappedBatch::mapSkipped(Sequence &target, size_t id, DBKeyType key, const char *data, size_t length) {
    if (scoring.isNucleotide == false && (query.L + length <= MAX_PAIR_LENGTH || kmerFilter.canPass(query, data, length) == false)) {
        return NULL;
    }
    target.mapSequence(id, key, data, length);
    return &target;
}

static bool isTargetAssigned(const ClusterAssignment *assignedCluster, size_t targetId) {
    return assignedCluster != NULL && loadAssignedCluster(assignedCluster, targetId) != DB_LOCAL_ID_INVALID;
}

static bool alignTarget(const Parameters &par, BlockAligner &blockAligner, Sequence &query, Sequence &target, bool isReverse,
                        const AlignmentScoring &scoring, int &diagonal, const ClusterAssignment *assignedCluster, size_t targetId, Matcher::result_t *result,
                        SwipeTargets &swipeTargets, std::vector<SwipeSeed> *swipeSeeds, const BlockAligner::UngappedAln_res *ungappedResult) {
    const char *querySequence = BlockAligner::getIdentitySeq(&query);
    const char *targetSequence = BlockAligner::getIdentitySeq(&target);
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
        ungappedAlignment = blockAligner.ungappedAlign(&target, diagonal, scoring.isNucleotide && par.diagonalMode == Parameters::DIAGONAL_MODE_KMER);
    }

    float seqId = 0;
    bool isHit = checkUngappedCriteria(par, ungappedAlignment, querySequence, targetSequence, query.L, target.L, seqId);
    if (isTargetAssigned(assignedCluster, targetId)) {
        return false;
    }

    if (isHit) {
        if (result != NULL) {
            *result = createUngappedResult(par, target.getDbKey(), ungappedAlignment, seqId, query.L, target.L);
        }
        return true;
    }

    float currentScorePerCol = static_cast<float>(ungappedAlignment.score) / static_cast<float>(ungappedAlignment.diagonalLen);
    if (currentScorePerCol < scoring.scorePerColThreshold) {
        return false;
    }

    int seedQueryPos, seedTargetPos;
    if (isTargetAssigned(assignedCluster, targetId) || findMatchSeed(querySequence, targetSequence, ungappedAlignment, seedQueryPos, seedTargetPos) == false) {
        return false;
    }
    if (swipeSeeds != NULL) {
        swipeSeeds->push_back({ static_cast<DBLocalId>(targetId), isReverse ? -seedQueryPos : seedQueryPos, seedTargetPos });
    } else {
        swipeTargets.addTarget(query, blockAligner.getQueryCompBias(), isReverse, target, target.getDbKey(), seedQueryPos, seedTargetPos);
    }
    return false;
}

bool alignTargetStrands(const Parameters &par, Aligners &aligners, Sequence &target, int &diagonal, bool alignForward, bool alignReverse,
                        const ClusterAssignment *assignedCluster, size_t targetId, Matcher::result_t *result, std::vector<SwipeSeed> *swipeSeeds,
                        const BlockAligner::UngappedAln_res *ungappedResult) {
    if (alignForward && alignTarget(par, aligners.blockAligner, aligners.query, target, false, aligners.scoring, diagonal, assignedCluster, targetId, result, aligners.swipeTargets, swipeSeeds, ungappedResult)) {
        return true;
    }
    if (alignReverse == false) {
        return false;
    }
    aligners.nucleotideAligners->mapReverseQuery(aligners.query);
    bool isAccepted = alignTarget(par, aligners.nucleotideAligners->reverseBlockAligner, aligners.nucleotideAligners->reverseQuery, target, true,
                                  aligners.scoring, diagonal, assignedCluster, targetId, result, aligners.swipeTargets, swipeSeeds, NULL);
    if (isAccepted && result != NULL) {
        std::swap(result->dbStartPos, result->dbEndPos);
    }
    return isAccepted;
}

void clusterThreadFuncSetcover(ClusterAssignment* assignedCluster) {
    std::vector<ClusterResult> completeSets;
    std::unique_lock<std::mutex> lock(clusterMutex);
    while (true) {
        // collect results in order
        while (reorderFilled[currentProcessPosition % reorderCapacity] != 0) {
            size_t slot = currentProcessPosition % reorderCapacity;
            ClusterResult result = std::move(reorderSlots[slot]);
            reorderFilled[slot] = 0;
            currentProcessPosition++;
            reorderSpaceCondition.notify_all();
            currentPrefSize = result.prefSize;
            size_t maxMemberCount = result.memberIds.size() + result.swipeSeeds.size();
            if (result.swipeSeeds.empty()) {
                completeSets.push_back(std::move(result));
            } else if (maxMemberCount > 1 && loadAssignedCluster(assignedCluster, result.representativeId) == DB_LOCAL_ID_INVALID) {
                if (maxMemberCount >= deferredSets.size()) {
                    deferredSets.resize(maxMemberCount + 1);
                }
                if (maxMemberCount >= unfinishedSetCounts.size()) {
                    unfinishedSetCounts.resize(maxMemberCount + 1, 0);
                }
                deferredSetBytes += getDeferredSetBytes(result);
                deferredSets[maxMemberCount].push_back(std::move(result));
                unfinishedSetCounts[maxMemberCount]++;
            }
        }
        for (ClusterResult &result : finishedSets) {
            unfinishedSetCounts[result.prefSize]--;
            completeSets.push_back(std::move(result));
        }
        finishedSets.clear();

        // notify the threads to finish larger sets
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
            allSetsFinished = true;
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
        {
            std::unique_lock<std::mutex> lock(clusterMutex);
            reorderSpaceCondition.notify_all();
            if (currentProcessPosition == clusterResultCount) {
                allSetsFinished = true;
                finishCondition.notify_all();
            }

            while (reorderFilled[currentProcessPosition % reorderCapacity] == 0 && allCalculationsDone == false) {
                clusterCondition.wait(lock);
            }

            if (allCalculationsDone && reorderFilled[currentProcessPosition % reorderCapacity] == 0) {
                break;
            }
        }

        // assign in order without the lock
        for (size_t slot = currentProcessPosition % reorderCapacity; reorderFilled[slot] != 0; slot = currentProcessPosition % reorderCapacity) {
            ClusterResult result = std::move(reorderSlots[slot]);
            reorderFilled[slot] = 0;
            currentProcessPosition++;
            // a missed notify is repeated under the lock
            reorderSpaceCondition.notify_all();
            size_t validCount = 0;
            if (result.memberIds.size() > 1 && loadAssignedCluster(assignedCluster, result.representativeId) == DB_LOCAL_ID_INVALID) {
                for (DBLocalId memberId : result.memberIds) {
                    if (loadAssignedCluster(assignedCluster, memberId) == DB_LOCAL_ID_INVALID) {
                        result.memberIds[validCount++] = memberId;
                    }
                }
            }
            for (size_t m = 0; validCount > 1 && m < validCount; m++) {
                storeAssignedCluster(assignedCluster, result.memberIds[m], result.representativeId);
            }
        }
    }
}

static size_t getRepresentativeId(const PrefInfo *prefRepSizePair, const DBLocalId *lengthOrder, size_t i) {
    return (prefRepSizePair != NULL) ? prefRepSizePair[i].id : ((lengthOrder != NULL) ? lengthOrder[i] : i);
}

static bool reserveWindowBytes(size_t bytes, size_t minReservedBytes, size_t windowSize, size_t &threadBytes, size_t &windowBytes) {
    if (bytes > threadBytes) {
        size_t reservedBytes = std::max(bytes - threadBytes, minReservedBytes);
        if (__sync_add_and_fetch(&windowBytes, reservedBytes) > windowSize) {
            __sync_sub_and_fetch(&windowBytes, reservedBytes);
            return false;
        }
        threadBytes += reservedBytes;
    }
    threadBytes -= bytes;
    return true;
}

static void warnIfOverrun(size_t markedBytes, size_t windowSize, bool &isOverrunReported) {
    if (markedBytes > windowSize && isOverrunReported == false) {
        Debug(Debug::WARNING) << "The data of one representative needs " << ByteParser::formatBytes(markedBytes)
                              << ", more than the " << ByteParser::formatBytes(windowSize) << " reserved for it. Raise --split-memory-limit\n";
        isOverrunReported = true;
    }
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

static void writeIndexByPosition(DBReader<DBKeyType> &reader, char *indexText, size_t indexTextSize, size_t positionCount, const KeyBits *keyBits, DBReader<DBKeyType> *seqDbr,
                                 const DBLocalId *positions, unsigned int *seqLengths, size_t fileOrderWindowSize, size_t memory, unsigned int threads, int fd, const std::string &file) {
    size_t pageSize = Util::getPageSize();
    // sort each split in memory
    size_t splitSize = std::max(std::min(positionCount, memory / (2 * sizeof(DBReader<DBKeyType>::Index))), (size_t) 1);
    if (fileOrderWindowSize > 0 && splitSize < positionCount) {
        splitSize = std::max(splitSize / fileOrderWindowSize, (size_t) 1) * fileOrderWindowSize;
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
            if (fileOrderWindowSize > 0) {
                splitEntries[splitSize + position - first].id = position;
            }
        }
        if (fileOrderWindowSize > 0) {
            for (size_t window = 0; window < splitCounts[split]; window += fileOrderWindowSize) {
                SORT_PARALLEL(splitEntries + splitSize + window, splitEntries + splitSize + std::min(window + fileOrderWindowSize, splitCounts[split]), DBReader<DBKeyType>::Index::compareByOffset);
            }
        }
        FileUtil::pwriteAll(fd, file.c_str(), (const char *) (splitEntries + splitSize),
                            splitCounts[split] * sizeof(DBReader<DBKeyType>::Index), first * sizeof(DBReader<DBKeyType>::Index));
    }
    delete[] splitEntries;
    delete[] splitCounts;
}

static const size_t PREF_INDEX_WINDOWS = 4;
static const double MIN_WAITING_SHARE = 0.125;

struct MemberLengthRange {
    unsigned short minLength;
    unsigned short maxLength;
};

struct WindowPlan {
    // not available to the reorder buffer
    size_t reservedMemory;
    // to sort the windowed indexes
    size_t splitMemory;
    size_t seqBytes;
    size_t prefBufferSize;
    size_t prefIndexReps;
    size_t freeMemory;
    bool isPrefBatched;
    bool canReadSeqsInWindows;
    bool isPrefIndexWindowed;
    bool isSeqWindowed;
    bool isMemberWindowed;
    bool isSeqIndexWindowed;
    bool isClusterLoaded;
};

static size_t getPrefIndexReps(size_t freeMemory, size_t seqBytes, size_t dbSize, size_t swipeQueueReps) {
    size_t prefIndexBytes = dbSize * sizeof(DBReader<DBKeyType>::Index);
    return std::min(dbSize, std::max(PREF_INDEX_WINDOWS * swipeQueueReps, static_cast<size_t>(static_cast<double>(freeMemory) / std::max(prefIndexBytes + seqBytes, (size_t) 1) * dbSize)));
}

static WindowPlan planSequenceWindows(WindowPlan plan, size_t memoryLimit, size_t usedMemory, size_t dbSize, size_t swipeQueueReps, bool isMemberWindowed) {
    plan.isSeqWindowed = true;
    plan.isMemberWindowed = isMemberWindowed;
    plan.reservedMemory = memoryLimit;
    plan.splitMemory = memoryLimit - std::min(memoryLimit, usedMemory);
    plan.prefIndexReps = getPrefIndexReps(plan.splitMemory, plan.seqBytes, dbSize, swipeQueueReps);
    // prefIds and waitingIds
    size_t prefIndexMemory = plan.prefIndexReps * (sizeof(DBReader<DBKeyType>::Index) + (isMemberWindowed ? 2 : 1) * sizeof(DBLocalId));
    plan.freeMemory = plan.splitMemory - std::min(plan.splitMemory, prefIndexMemory);
    return plan;
}

static WindowPlan planWindows(DBReader<DBKeyType> &alnDbr, DBReader<DBKeyType> *seqDbr, DBReader<DBKeyType> *cluDbr, DBReader<DBKeyType> *cluSeqDbr, int mode,
                              size_t resultSize, size_t swipeQueueReps, size_t maxSeqLen, int preloadMode, int threads, size_t splitMemoryLimit) {
    WindowPlan plan = {};
    size_t dbSize = seqDbr->getSize();
    size_t keyBitsMemory = getKeyBitsMemory(seqDbr) + ((cluDbr != NULL) ? getKeyBitsMemory(cluDbr) + getKeyBitsMemory(cluSeqDbr) : 0);
    size_t fixedMemory = dbSize * (sizeof(ClusterAssignment) + sizeof(DBLocalId)) + keyBitsMemory + swipeQueueReps * resultSize;
    if (mode == Parameters::SET_COVER) {
        fixedMemory += dbSize * sizeof(PrefInfo);
    }
    // largest arrays around the main loop
    size_t orderMemory = dbSize * ((mode == Parameters::SET_COVER) ? sizeof(PrefInfo) : sizeof(DBLocalId));
    size_t loopMemory = keyBitsMemory + orderMemory + swipeQueueReps * (resultSize + 5 * maxSeqLen);
    size_t prepareMemory = keyBitsMemory + orderMemory;
    size_t loopAndEndMemory = std::max(loopMemory, dbSize * sizeof(std::pair<DBKeyType, DBKeyType>) + keyBitsMemory);
    // alnIds until the end of the loop
    size_t alignMemoryWholeIndices = dbSize * sizeof(ClusterAssignment) + std::max(loopMemory + dbSize * sizeof(DBLocalId), loopAndEndMemory);
    size_t alignMemoryPrefIndexWindowed = dbSize * sizeof(ClusterAssignment) + std::max(prepareMemory + dbSize * sizeof(DBLocalId), loopAndEndMemory);
    size_t alignMemorySeqIndexWindowed = alignMemoryPrefIndexWindowed + dbSize * sizeof(unsigned int);
    plan.seqBytes = seqDbr->getTotalDataSize();
    if (cluDbr != NULL) {
        // round 2 also reads the members
        struct stat seqStat, cluSeqStat;
        bool isSameFile = FileUtil::statSharedFile(seqDbr->getDataFileNames()[0], &seqStat) && FileUtil::statSharedFile(cluSeqDbr->getDataFileNames()[0], &cluSeqStat)
                          && seqStat.st_dev == cluSeqStat.st_dev && seqStat.st_ino == cluSeqStat.st_ino;
        plan.seqBytes += cluDbr->getTotalDataSize() + (isSameFile ? 0 : cluSeqDbr->getTotalDataSize());
    }
    plan.isPrefBatched = alnDbr.isCompressed() == DBReader<DBKeyType>::UNCOMPRESSED && preloadMode != Parameters::PRELOAD_MODE_MMAP
                         && preloadMode != Parameters::PRELOAD_MODE_MMAP_TOUCH;
    plan.canReadSeqsInWindows = plan.isPrefBatched && seqDbr->hasPlainEntries() && (cluSeqDbr == NULL || cluSeqDbr->hasPlainEntries());
    // first try two prefilter buffers
    plan.prefBufferSize = plan.isPrefBatched ? 1024 * 1024 * 1024 : 0;
    size_t prefBytes = alnDbr.getTotalDataSize();
    size_t prefBufferMemory = 2 * std::min(plan.prefBufferSize, prefBytes);
    size_t seqIndexBytes = dbSize * sizeof(DBReader<DBKeyType>::Index);
    size_t indexBytes = (dbSize + alnDbr.getSize() + ((cluDbr != NULL) ? cluDbr->getSize() + cluSeqDbr->getSize() : 0)) * sizeof(DBReader<DBKeyType>::Index);
    size_t indexMemory = indexBytes + alignMemoryWholeIndices + prefBufferMemory + (plan.canReadSeqsInWindows ? plan.seqBytes : maxSeqLen + 2);
    size_t memoryLimit = Util::computeMemory(splitMemoryLimit);
    plan.isPrefIndexWindowed = plan.isPrefBatched && indexMemory > memoryLimit;
    indexBytes -= plan.isPrefIndexWindowed ? alnDbr.getSize() * sizeof(DBReader<DBKeyType>::Index) : 0;
    size_t alignMemory = plan.isPrefIndexWindowed ? alignMemoryPrefIndexWindowed : alignMemoryWholeIndices;
    plan.freeMemory = memoryLimit - std::min(memoryLimit, indexBytes + alignMemory + prefBufferMemory);
    // indexes are sorted before the windows are allocated
    plan.splitMemory = plan.freeMemory + prefBufferMemory;
    plan.prefIndexReps = plan.isPrefIndexWindowed ? getPrefIndexReps(plan.freeMemory, plan.seqBytes, dbSize, swipeQueueReps) : 0;
    size_t prefIndexMemory = plan.prefIndexReps * sizeof(DBReader<DBKeyType>::Index);
    plan.freeMemory -= std::min(plan.freeMemory, prefIndexMemory);
    plan.reservedMemory = plan.isPrefBatched ? alignMemory + plan.seqBytes + 2 * plan.prefBufferSize + prefIndexMemory : fixedMemory;
    if (plan.isPrefIndexWindowed == false || plan.canReadSeqsInWindows == false || plan.seqBytes <= plan.freeMemory) {
        return plan;
    }
    size_t markMemory = seqDbr->getMarkedEntriesMemory() + ((cluSeqDbr != NULL) ? cluSeqDbr->getMarkedEntriesMemory() : 0);
    size_t minSequenceWindowSize = std::max(maxSeqLen + 2, markMemory);
    size_t usedMemory = indexBytes + alignMemory + markMemory + alnDbr.getMarkedEntriesMemory() + static_cast<size_t>(threads) * DBReader<DBKeyType>::MARKED_READ_SIZE;
    bool isMemberWindowed = cluDbr != NULL && mode == Parameters::SET_COVER;
    // compressed cluster entries are mapped
    bool canLoadCluster = cluDbr != NULL && cluDbr->isCompressed() == DBReader<DBKeyType>::UNCOMPRESSED;
    usedMemory += isMemberWindowed ? dbSize * sizeof(MemberLengthRange) + (canLoadCluster ? cluDbr->getMarkedEntriesMemory() : 0) : 0;
    size_t clusterMemory = (canLoadCluster && isMemberWindowed == false) ? cluDbr->getDataSize() + cluDbr->getMarkedEntriesMemory() : 0;
    WindowPlan sequenceWindows = planSequenceWindows(plan, memoryLimit, usedMemory + clusterMemory, dbSize, swipeQueueReps, isMemberWindowed);
    sequenceWindows.isClusterLoaded = canLoadCluster;
    if (sequenceWindows.freeMemory < minSequenceWindowSize && clusterMemory > 0) {
        sequenceWindows = planSequenceWindows(plan, memoryLimit, usedMemory, dbSize, swipeQueueReps, isMemberWindowed);
    }
    // window the sequence index too if needed
    if (sequenceWindows.freeMemory < minSequenceWindowSize && getKeyBitsMemory(seqDbr) > 0 && cluDbr == NULL) {
        usedMemory = usedMemory - seqIndexBytes - alignMemory + alignMemorySeqIndexWindowed;
        sequenceWindows = planSequenceWindows(plan, memoryLimit, usedMemory, dbSize, swipeQueueReps, isMemberWindowed);
        sequenceWindows.isSeqIndexWindowed = true;
        minSequenceWindowSize = maxSeqLen + 2;
    }
    return (sequenceWindows.freeMemory >= minSequenceWindowSize) ? sequenceWindows : plan;
}

// doAlign2clust values shared by its threads
struct Align2clustState {
    const Parameters &par;
    const WindowPlan &plan;
    DBReader<DBKeyType> &alnDbr;
    DBReader<DBKeyType> *seqDbr;
    DBReader<DBKeyType> *cluDbr;
    DBReader<DBKeyType> *cluSeqDbr;
    const KeyBits *keyBits;
    const KeyBits *cluKeyBits;
    const KeyBits *cluSeqKeyBits;
    const ClusterAssignment *assignedCluster;
    const unsigned int *seqLengths;
    const PrefInfo *prefRepSizePair;
    const DBLocalId *lengthOrder;
    const DBLocalId *prefIds;
    DBLocalId *waitingIds;
    const MemberLengthRange *memberLengthRanges;
    std::vector<WaitingResult> waitingResults;
    size_t waitingBytes;
    DBWriter *alnWriter;
    size_t windowEnd;
    size_t nextMarkedRep;
    size_t markedBytes;
    size_t markedMemberBytes;
    size_t usedPrefBytes;
    size_t prefWindowSize;
    char *windowBuffer;
    size_t windowBufferSize;
    size_t sequenceWindowSize;
    bool isOverrunReported;
};

struct Align2clustThread {
    unsigned int threadIdx;
    Aligners aligners;
    std::vector<ClusterPair> swipePairs;
    std::vector<Matcher::result_t> swipeResults;
    std::vector<size_t> repMemberCheckOffsets;
    std::vector<DBKeyType> repKeys;
    std::vector<size_t> repPendingIndices;
    std::string querySeqBuffer;
    // reps sharing the lanes, in loop order
    std::vector<ClusterResult> pendingResults;
    std::vector<std::pair<size_t, unsigned short>> acceptedTargets;
    std::vector<size_t> acceptedTargetOffsets;
    // one per pending result
    std::vector<std::string> waitingRepSeqs;
    std::vector<std::string> pendingAln;
    std::vector<std::string> acceptedTargetAln;
    bool isWaitingForMembers;
    // bytes this thread reserved and has not used
    size_t threadBytes;
    size_t threadPrefBytes;
    std::vector<size_t> repSeqIds;
    std::vector<size_t> repMemberIds;
    std::vector<DBKeyType> memberKeys;

    Align2clustThread(const Parameters &par, AlignmentScoring &scoring, size_t maxSeqLen, const KeyBits *memberKeyBits, bool isWaitingForMembers, unsigned int threadIdx)
        : threadIdx(threadIdx), aligners(par, scoring, maxSeqLen, memberKeyBits),
          acceptedTargetOffsets(1, 0), isWaitingForMembers(isWaitingForMembers), threadBytes(0), threadPrefBytes(0) {
        querySeqBuffer.reserve(maxSeqLen + 1);
    }
};

struct RepSeqMapper {
    const Align2clustState &s;
    Align2clustThread &t;

    void operator()(Sequence &rep, BlockAligner &aligner, DBKeyType repKey) const {
        size_t repId = getId(s.keyBits, s.seqDbr, repKey);
        if (s.plan.isMemberWindowed) {
            size_t i = 0;
            while (t.pendingResults[i].representativeId != repId) {
                i++;
            }
            t.querySeqBuffer = t.waitingRepSeqs[i];
        } else {
            t.querySeqBuffer.assign(s.seqDbr->getData(repId, t.threadIdx), s.seqDbr->getSeqLen(repId));
        }
        rep.mapSequence(repId, repKey, t.querySeqBuffer.c_str(), t.querySeqBuffer.size());
        aligner.initQuery(&rep);
    }
};

static size_t getSeqLen(const unsigned int *seqLengths, DBReader<DBKeyType> *seqDbr, size_t id) {
    return (seqLengths != NULL) ? seqLengths[id] : seqDbr->getSeqLen(id);
}

static size_t getSeqBytes(const unsigned int *seqLengths, DBReader<DBKeyType> *seqDbr, size_t id) {
    return (seqLengths != NULL) ? seqLengths[id] + 2 + sizeof(DBReader<DBKeyType>::Index) : seqDbr->getEntryLen(id);
}

static bool canCoverMembers(const Parameters &par, const MemberLengthRange *memberLengthRanges, size_t repLength, size_t targetId) {
    const MemberLengthRange &lengths = memberLengthRanges[targetId];
    return lengths.maxLength == USHRT_MAX || (canCoverMember(par, repLength, lengths.minLength) && canCoverMember(par, repLength, lengths.maxLength));
}

static size_t takeNextRep(size_t &waitingBytes, size_t maxWaitingBytes, size_t &nextRep) {
    return (__atomic_load_n(&waitingBytes, __ATOMIC_RELAXED) <= maxWaitingBytes) ? __sync_fetch_and_add(&nextRep, 1) : SIZE_MAX;
}

struct AssignedClusterKeys {
    const Align2clustState &s;

    bool operator()(DBKeyType key) const {
        return loadAssignedCluster(s.assignedCluster, getId(s.keyBits, s.seqDbr, key)) != DB_LOCAL_ID_INVALID;
    }
};

static void alignPendingResults(Align2clustState &s, Align2clustThread &t, bool isFinishing) {
    RepSeqMapper mapRep = { s, t };
    AssignedClusterKeys isAssigned = { s };
    MemberChecks &memberChecks = t.aligners.memberChecks;
    t.swipePairs.clear();
    t.swipeResults.clear();
    alignTargetsSwipe(s.par, t.aligners.swipeTargets, isAssigned, t.swipePairs, s.par.includeAlignFiles ? &t.swipeResults : NULL);
    if (t.isWaitingForMembers) {
        for (size_t r = 0, p = 0; r < t.pendingResults.size(); r++) {
            WaitingResult waiting;
            waiting.targets.assign(t.acceptedTargets.begin() + t.acceptedTargetOffsets[r], t.acceptedTargets.begin() + t.acceptedTargetOffsets[r + 1]);
            if (s.par.includeAlignFiles) {
                waiting.aln.swap(t.pendingAln[r]);
                waiting.targetAln.assign(std::make_move_iterator(t.acceptedTargetAln.begin() + t.acceptedTargetOffsets[r]),
                                         std::make_move_iterator(t.acceptedTargetAln.begin() + t.acceptedTargetOffsets[r + 1]));
            }
            // assigned reps may be outside the window
            for (; p < t.swipePairs.size() && getId(s.keyBits, s.seqDbr, t.swipePairs[p].repKey) == t.pendingResults[r].representativeId; p++) {
                waiting.targets.push_back(std::make_pair(getId(s.keyBits, s.seqDbr, t.swipePairs[p].memberKey), 0));
                if (s.par.includeAlignFiles) {
                    waiting.targetAln.emplace_back();
                    appendAlignmentResult(waiting.targetAln.back(), t.swipeResults[p]);
                }
            }
            if (waiting.targets.empty() && waiting.aln.empty()) {
                continue;
            }
            size_t repId = t.pendingResults[r].representativeId;
            waiting.repSeq.assign(s.seqDbr->getData(repId, t.threadIdx), s.seqDbr->getSeqLen(repId));
            waiting.memberIds.swap(t.pendingResults[r].memberIds);
            // the array of results grows by doubling
            size_t bytes = 2 * sizeof(WaitingResult) + waiting.repSeq.capacity() + waiting.memberIds.capacity() * sizeof(DBLocalId) + waiting.targets.capacity() * (sizeof(waiting.targets[0]) + 2 * sizeof(DBLocalId))
                           + waiting.aln.capacity() + waiting.targetAln.capacity() * sizeof(std::string);
            for (size_t j = 0; j < waiting.targetAln.size(); j++) {
                bytes += waiting.targetAln[j].capacity();
            }
            __sync_fetch_and_add(&s.waitingBytes, bytes);
#pragma omp critical
            {
                s.waitingIds[t.pendingResults[r].sequenceIdx % s.plan.prefIndexReps] = s.waitingResults.size();
                s.waitingResults.push_back(std::move(waiting));
            }
        }
    } else {
        t.repMemberCheckOffsets.assign(1, 0);
        t.repKeys.clear();
        t.repPendingIndices.clear();
        for (size_t r = 0, p = 0; r < t.pendingResults.size(); r++) {
            ClusterResult &result = t.pendingResults[r];
            for (size_t a = t.acceptedTargetOffsets[r]; a < t.acceptedTargetOffsets[r + 1]; a++) {
                size_t targetId = t.acceptedTargets[a].first;
                MemberCheck &check = memberChecks.addCheck(targetId, t.acceptedTargets[a].second);
                getClusterMembers(s.cluDbr, s.cluKeyBits, s.seqDbr->getDbKey(targetId), t.threadIdx, check.memberKeys);
                if (s.par.includeAlignFiles) {
                    check.targetAln.swap(t.acceptedTargetAln[a]);
                }
            }
            // assigned reps may be outside the window
            for (; p < t.swipePairs.size() && getId(s.keyBits, s.seqDbr, t.swipePairs[p].repKey) == result.representativeId; p++) {
                size_t targetId = getId(s.keyBits, s.seqDbr, t.swipePairs[p].memberKey);
                if (s.cluDbr == NULL) {
                    result.memberIds.push_back(targetId);
                } else {
                    getClusterMembers(s.cluDbr, s.cluKeyBits, t.swipePairs[p].memberKey, t.threadIdx, memberChecks.addCheck(targetId, 0).memberKeys);
                }
                if (s.par.includeAlignFiles) {
                    appendAlignmentResult((s.cluDbr == NULL) ? t.pendingAln[r] : memberChecks.checks[memberChecks.checkCount - 1].targetAln, t.swipeResults[p]);
                }
            }
            if (memberChecks.checkCount > t.repMemberCheckOffsets.back()) {
                t.repMemberCheckOffsets.push_back(memberChecks.checkCount);
                t.repKeys.push_back(s.seqDbr->getDbKey(result.representativeId));
                t.repPendingIndices.push_back(r);
            }
        }
        if (t.repKeys.empty() == false) {
            alignMemberChecksSwipe(s.par, t.aligners, s.cluSeqDbr, t.threadIdx, t.repMemberCheckOffsets, t.repKeys, mapRep);
            for (size_t rep = 0; rep < t.repKeys.size(); rep++) {
                for (size_t g = t.repMemberCheckOffsets[rep]; g < t.repMemberCheckOffsets[rep + 1]; g++) {
                    const MemberCheck &check = memberChecks.checks[g];
                    if (check.isPassing == false) {
                        continue;
                    }
                    t.pendingResults[t.repPendingIndices[rep]].memberIds.push_back(check.targetId);
                    if (s.par.includeAlignFiles) {
                        t.pendingAln[t.repPendingIndices[rep]] += check.targetAln;
                        for (const std::string &record : check.memberAln) {
                            t.pendingAln[t.repPendingIndices[rep]] += record;
                        }
                    }
                }
            }
            memberChecks.checkCount = 0;
        }
        // keep each target once
        for (size_t r = 0; t.aligners.nucleotideAligners != NULL && r < t.pendingResults.size(); r++) {
            std::vector<DBLocalId> &memberIds = t.pendingResults[r].memberIds;
            SORT_SERIAL(memberIds.begin(), memberIds.end());
            memberIds.erase(std::unique(memberIds.begin(), memberIds.end()), memberIds.end());
        }
        for (size_t r = 0; s.par.includeAlignFiles && r < t.pendingResults.size(); r++) {
            if (t.pendingAln[r].empty() == false) {
                s.alnWriter->writeData(t.pendingAln[r].c_str(), t.pendingAln[r].length(), s.seqDbr->getDbKey(t.pendingResults[r].representativeId), t.threadIdx);
            }
        }
        if (isFinishing) {
            {
                std::lock_guard<std::mutex> lock(clusterMutex);
                for (size_t r = 0; r < t.pendingResults.size(); r++) {
                    addFinishedSet(t.pendingResults[r], s.par.clusteringMode);
                }
            }
            clusterCondition.notify_one();
        } else {
            for (size_t r = 0; r < t.pendingResults.size(); r++) {
                pushClusterResult(std::move(t.pendingResults[r]));
            }
        }
    }
    t.pendingResults.clear();
    t.pendingAln.clear();
    t.acceptedTargets.clear();
    t.acceptedTargetAln.clear();
    t.acceptedTargetOffsets.assign(1, 0);
    t.waitingRepSeqs.clear();
}

static void finishSets(Align2clustState &s, Align2clustThread &t) {
    const size_t maxTargets = SwipeExtender::LANES * SwipeExtender::LANES;
    RepSeqMapper mapRep = { s, t };
    {
        std::lock_guard<std::mutex> lock(clusterMutex);
        for (size_t targetCount = 0; deferredSets.size() > finishBound + 1 && targetCount < maxTargets;) {
            size_t maxMemberCount = deferredSets.size() - 1;
            std::vector<ClusterResult> &sets = deferredSets[maxMemberCount];
            if (sets.empty()) {
                deferredSets.pop_back();
                continue;
            }
            ClusterResult &result = sets.back();
            result.prefSize = maxMemberCount;
            bool isAssigned = loadAssignedCluster(s.assignedCluster, result.representativeId) != DB_LOCAL_ID_INVALID;
            // threads share the extensions of a large set
            if (isAssigned == false && result.swipeSeeds.size() > maxTargets) {
                ClusterResult part = { result.sequenceIdx, result.representativeId, maxMemberCount, std::vector<DBLocalId>(),
                                       std::vector<SwipeSeed>(result.swipeSeeds.end() - maxTargets, result.swipeSeeds.end()) };
                result.swipeSeeds.resize(result.swipeSeeds.size() - maxTargets);
                size_t split = findSplitSet(result.representativeId);
                if (split == splitSets.size()) {
                    splitSets.push_back({ result.representativeId, 0, std::vector<DBLocalId>() });
                }
                splitSets[split].missingParts++;
                t.pendingResults.push_back(std::move(part));
                break;
            }
            deferredSetBytes -= getDeferredSetBytes(result);
            // return assigned reps empty, they are still counted
            if (isAssigned) {
                result.memberIds.clear();
                addFinishedSet(result, s.par.clusteringMode);
            } else {
                targetCount += result.swipeSeeds.size() + 1;
                t.pendingResults.push_back(std::move(result));
            }
            sets.pop_back();
        }
        hasSetsToFinish = deferredSets.size() > finishBound + 1;
    }
    for (ClusterResult &result : t.pendingResults) {
        DBKeyType repKey = s.seqDbr->getDbKey(result.representativeId);
        mapRep(t.aligners.query, t.aligners.blockAligner, repKey);
        t.aligners.swipeTargets.startRep(repKey);
        for (const SwipeSeed &seed : result.swipeSeeds) {
            if (loadAssignedCluster(s.assignedCluster, seed.targetId) == DB_LOCAL_ID_INVALID) {
                t.aligners.target.mapSequence(seed.targetId, s.seqDbr->getDbKey(seed.targetId), s.seqDbr->getData(seed.targetId, t.threadIdx), s.seqDbr->getSeqLen(seed.targetId));
                addSeedTarget(t.aligners, t.aligners.swipeTargets, t.aligners.target, t.aligners.target.getDbKey(), seed);
            }
        }
        t.acceptedTargetOffsets.push_back(t.acceptedTargets.size());
    }
    alignPendingResults(s, t, true);
}

static bool markPrefEntry(Align2clustState &s, Align2clustThread &t, size_t i, size_t windowSize) {
    if (loadAssignedCluster(s.assignedCluster, getRepresentativeId(s.prefRepSizePair, s.lengthOrder, i)) != DB_LOCAL_ID_INVALID) {
        return true;
    }
    size_t prefId = s.prefIds[i % s.plan.prefIndexReps];
    if (reserveWindowBytes(s.alnDbr.getEntryLen(prefId), s.prefWindowSize / s.par.threads / 64, windowSize, t.threadBytes, s.markedBytes) == false) {
        return false;
    }
    s.alnDbr.markEntry(prefId);
    return true;
}

static bool markCluster(Align2clustState &s, Align2clustThread &t, size_t targetId, size_t windowSize) {
    if (s.plan.isClusterLoaded == false) {
        return true;
    }
    size_t cluId = getId(s.cluKeyBits, s.cluDbr, s.seqDbr->getDbKey(targetId));
    size_t entryBytes = s.cluDbr->getEntryLen(cluId);
    if (reserveWindowBytes(entryBytes, s.plan.freeMemory / s.par.threads / 64, windowSize, t.threadBytes, s.markedBytes) == false) {
        return false;
    }
    t.threadBytes += s.cluDbr->markEntry(cluId) ? 0 : entryBytes;
    return true;
}

static bool markSeqIds(Align2clustState &s, Align2clustThread &t, size_t windowSize) {
    size_t bytes = 0;
    for (size_t j = 0; j < t.repSeqIds.size(); j++) {
        bytes += getSeqBytes(s.seqLengths, s.seqDbr, t.repSeqIds[j]);
    }
    for (size_t j = 0; j < t.repMemberIds.size(); j++) {
        bytes += s.cluSeqDbr->getEntryLen(t.repMemberIds[j]);
    }
    if (reserveWindowBytes(bytes, s.plan.freeMemory / s.par.threads / 64, windowSize, t.threadBytes, s.markedBytes) == false) {
        return false;
    }
    // return bytes of already marked entries
    for (size_t j = 0; j < t.repSeqIds.size(); j++) {
        t.threadBytes += s.seqDbr->markEntry(t.repSeqIds[j]) ? 0 : getSeqBytes(s.seqLengths, s.seqDbr, t.repSeqIds[j]);
    }
    size_t memberBytes = 0;
    for (size_t j = 0; j < t.repMemberIds.size(); j++) {
        size_t entryBytes = s.cluSeqDbr->getEntryLen(t.repMemberIds[j]);
        if (s.cluSeqDbr->markEntry(t.repMemberIds[j])) {
            memberBytes += entryBytes;
        } else {
            t.threadBytes += entryBytes;
        }
    }
    if (memberBytes > 0) {
        __sync_fetch_and_add(&s.markedMemberBytes, memberBytes);
    }
    return true;
}

static void addUnmarkedMembers(Align2clustState &s, Align2clustThread &t, size_t targetId) {
    getClusterMembers(s.cluDbr, s.cluKeyBits, s.seqDbr->getDbKey(targetId), t.threadIdx, t.memberKeys);
    for (size_t k = 0; k < t.memberKeys.size(); k++) {
        size_t memberId = getId(s.cluSeqKeyBits, s.cluSeqDbr, t.memberKeys[k]);
        if (s.cluSeqDbr->isEntryMarked(memberId) == false) {
            t.repMemberIds.push_back(memberId);
        }
    }
}

static bool markSequences(Align2clustState &s, Align2clustThread &t, size_t i, size_t windowSize) {
    size_t rep = getRepresentativeId(s.prefRepSizePair, s.lengthOrder, i);
    if (loadAssignedCluster(s.assignedCluster, rep) != DB_LOCAL_ID_INVALID) {
        return true;
    }
    t.repSeqIds.assign(1, rep);
    for (char *data = s.alnDbr.getData(s.prefIds[i % s.plan.prefIndexReps], t.threadIdx); *data != '\0'; data = Util::skipLine(data)) {
        DBKeyType targetKey = Util::fast_atoi<DBKeyType>(data);
        size_t targetId = getId(s.keyBits, s.seqDbr, targetKey);
        // assigned targets are not aligned
        if (loadAssignedCluster(s.assignedCluster, targetId) == DB_LOCAL_ID_INVALID && s.seqDbr->isEntryMarked(targetId) == false
            && (s.plan.isMemberWindowed == false || canCoverMembers(s.par, s.memberLengthRanges, getSeqLen(s.seqLengths, s.seqDbr, rep), targetId))) {
            t.repSeqIds.push_back(targetId);
        }
    }
    t.repMemberIds.clear();
    for (size_t j = 0; s.cluDbr != NULL && s.plan.isMemberWindowed == false && j < t.repSeqIds.size(); j++) {
        addUnmarkedMembers(s, t, t.repSeqIds[j]);
    }
    if (markSeqIds(s, t, windowSize) == false) {
        return false;
    }
    t.threadPrefBytes += s.alnDbr.getEntryLen(s.prefIds[i % s.plan.prefIndexReps]);
    return true;
}

static bool markWaitingClusters(Align2clustState &s, Align2clustThread &t, size_t i, size_t windowSize) {
    size_t waitingId = s.waitingIds[i % s.plan.prefIndexReps];
    if (waitingId == DB_LOCAL_ID_INVALID || loadAssignedCluster(s.assignedCluster, getRepresentativeId(s.prefRepSizePair, s.lengthOrder, i)) != DB_LOCAL_ID_INVALID) {
        return true;
    }
    for (const std::pair<size_t, unsigned short> &waitingTarget : s.waitingResults[waitingId].targets) {
        if (loadAssignedCluster(s.assignedCluster, waitingTarget.first) == DB_LOCAL_ID_INVALID && markCluster(s, t, waitingTarget.first, windowSize) == false) {
            return false;
        }
    }
    return true;
}

static bool markMembers(Align2clustState &s, Align2clustThread &t, size_t i, size_t windowSize) {
    size_t waitingId = s.waitingIds[i % s.plan.prefIndexReps];
    if (waitingId == DB_LOCAL_ID_INVALID || loadAssignedCluster(s.assignedCluster, getRepresentativeId(s.prefRepSizePair, s.lengthOrder, i)) != DB_LOCAL_ID_INVALID) {
        return true;
    }
    t.repSeqIds.clear();
    t.repMemberIds.clear();
    for (const std::pair<size_t, unsigned short> &waitingTarget : s.waitingResults[waitingId].targets) {
        if (loadAssignedCluster(s.assignedCluster, waitingTarget.first) != DB_LOCAL_ID_INVALID) {
            continue;
        }
        addUnmarkedMembers(s, t, waitingTarget.first);
    }
    return markSeqIds(s, t, windowSize);
}

typedef bool (*MarkRep)(Align2clustState &s, Align2clustThread &t, size_t i, size_t windowSize);

static void fillWindow(Align2clustState &s, Align2clustThread &t, size_t windowBegin, size_t end, size_t windowSize, MarkRep markRep, int chunkSize = 16) {
#pragma omp single
    {
        s.windowEnd = end;
        s.nextMarkedRep = windowBegin + 1;
        s.markedBytes = 0;
        s.markedMemberBytes = 0;
        markRep(s, t, windowBegin, SIZE_MAX);
    }
    // no chunks behind a full window
    size_t chunk;
    while ((chunk = __sync_fetch_and_add(&s.nextMarkedRep, chunkSize)) < __atomic_load_n(&s.windowEnd, __ATOMIC_RELAXED)) {
        for (size_t i = chunk; i < std::min(chunk + chunkSize, __atomic_load_n(&s.windowEnd, __ATOMIC_RELAXED)); i++) {
            if (markRep(s, t, i, windowSize) == false) {
#pragma omp critical
                __atomic_store_n(&s.windowEnd, std::min(s.windowEnd, i), __ATOMIC_RELAXED);
            }
        }
    }
    __sync_fetch_and_sub(&s.markedBytes, t.threadBytes);
    __sync_fetch_and_add(&s.usedPrefBytes, t.threadPrefBytes);
    t.threadBytes = 0;
    t.threadPrefBytes = 0;
#pragma omp barrier
}

static void loadBehindSequences(Align2clustState &s, DBReader<DBKeyType> *reader) {
#pragma omp single
    {
        warnIfOverrun(s.markedBytes, s.windowBufferSize, s.isOverrunReported);
        s.sequenceWindowSize = s.windowBufferSize - ((s.markedBytes <= s.windowBufferSize) ? s.markedBytes : 0);
    }
    // NULL for mapped cluster entries
    if (reader != NULL) {
        reader->loadMarkedEntries(s.markedBytes, s.windowBuffer + s.sequenceWindowSize, s.windowBufferSize - s.sequenceWindowSize);
    }
}

struct LengthOrderComparator {
    const unsigned int *seqLengths;
    DBReader<DBKeyType> *seqDbr;

    bool operator()(DBLocalId first, DBLocalId second) const {
        size_t firstLen = getSeqLen(seqLengths, seqDbr, first);
        size_t secondLen = getSeqLen(seqLengths, seqDbr, second);
        return firstLen > secondLen || (firstLen == secondLen && first < second);
    }
};

void doAlign2clust(Parameters &par, DBWriter &resultWriter, DBReader<DBKeyType> &alnDbr, DBWriter *alnWriter) {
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
    const bool reversePrefilterResult = Parameters::isEqualDbtype(alnDbr.getDbtype(), Parameters::DBTYPE_PREFILTER_REV_RES);
    const bool isKeyOnly = Parameters::isEqualDbtype(alnDbr.getDbtype(), Parameters::DBTYPE_CLUSTER_RES);
    if (isKeyOnly) {
        par.diagonalMode = Parameters::DIAGONAL_MODE_UNGAPPED;
    }

    ClusterAssignment *assignedCluster = new(std::nothrow) ClusterAssignment[dbSize];
    Util::checkAllocation(assignedCluster, "Can not allocate assignedCluster memory in Align2Clust");
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < dbSize; ++i) {
        storeAssignedCluster(assignedCluster, i, DB_LOCAL_ID_INVALID);
    }

    int mode = par.clusteringMode;
    Debug(Debug::INFO) << "Using " << ((mode == Parameters::SET_COVER) ? "SET_COVER" : "GREEDY") << " clustering mode\n";

    bool isDeferring = cluDbr == NULL && alnWriter == NULL;
    size_t endRange = (mode == Parameters::SET_COVER) ? dbSize : alnDbr.getSize();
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
    // pref id of each sequence
    DBLocalId *alnIds = NULL;
    if (plan.isPrefIndexWindowed == false) {
        alnDbr.loadIndex();
        alnIds = new(std::nothrow) DBLocalId[dbSize];
        Util::checkAllocation(alnIds, "Can not allocate alnIds memory in Align2Clust");
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < dbSize; i++) {
            alnIds[i] = alnDbr.getId(seqDbr->getDbKey(i));
        }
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
    if (alnWriter != NULL) {
        alnWriter->open();
    }
    if (plan.canReadSeqsInWindows && plan.seqBytes > plan.freeMemory && plan.isSeqWindowed == false) {
        Debug(Debug::WARNING) << "Free memory of " << ByteParser::formatBytes(plan.freeMemory) << " is too small to read the sequences in batches, they are read through the page cache. "
                              << "This is slow if they do not fit into the page cache. Raise --split-memory-limit or use fewer --threads\n";
    }
    if (plan.isSeqWindowed && cluDbr != NULL && plan.isClusterLoaded == false && cluDbr->isCompressed() == DBReader<DBKeyType>::UNCOMPRESSED) {
        Debug(Debug::WARNING) << "The clustering of " << ByteParser::formatBytes(cluDbr->getTotalDataSize()) << " does not fit into memory, it is read through the page cache. "
                              << "This is slow if it does not fit into the page cache. Raise --split-memory-limit or use fewer --threads\n";
    }
    // deferred sets would read outside their window
    isDeferring = isDeferring && plan.isSeqWindowed == false;
    if (par.preloadMode == Parameters::PRELOAD_MODE_MMAP_TOUCH) {
        seqDbr->readMmapedDataInMemory();
    }
    size_t reorderBudget = static_cast<size_t>(static_cast<double>(memoryLimit - std::min(memoryLimit, plan.reservedMemory)) * 0.9);
    size_t resultBudget = (isDeferring && mode == Parameters::SET_COVER) ? reorderBudget / 2 : reorderBudget;
    reorderCapacity = std::max((size_t) 1, std::min(endRange, std::max(plan.isPrefBatched ? swipeQueueReps : 1, resultBudget / resultSize)));
    deferredSetLimit = reorderBudget - std::min(reorderBudget, reorderCapacity * resultSize);
    // waitingBytes counts the members of waiting results
    if (plan.isMemberWindowed) {
        reorderCapacity = std::min(endRange, reorderCapacity * (resultSize / sizeof(ClusterResult)));
    }
    reorderSlots.resize(reorderCapacity);
    reorderFilled = std::vector<std::atomic<unsigned char>>(reorderCapacity);
    clusterResultCount = endRange;

    std::thread clusterThread((mode == Parameters::SET_COVER) ? clusterThreadFuncSetcover : clusterThreadFuncGreedy, assignedCluster);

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
    PrefInfo *prefRepSizePair = NULL;
    DBLocalId *lengthOrder = NULL;
    if (mode != Parameters::SET_COVER) {
        bool isSortedByLength = true;
        for (size_t i = 1; i < dbSize; i++) {
            if (getSeqLen(seqLengths, seqDbr, i) > getSeqLen(seqLengths, seqDbr, i - 1)) {
                isSortedByLength = false;
                break;
            }
        }
        if (isSortedByLength == false) {
            lengthOrder = new(std::nothrow) DBLocalId[dbSize];
            Util::checkAllocation(lengthOrder, "Can not allocate lengthOrder memory in Align2Clust");
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < dbSize; i++) {
                lengthOrder[i] = static_cast<DBLocalId>(i);
            }
            LengthOrderComparator compare = { seqLengths, seqDbr };
            SORT_PARALLEL(lengthOrder, lengthOrder + dbSize, compare);
        }
    }

    MemoryMapped prefIndexData;
    char *prefIndexText = plan.isPrefIndexWindowed ? alnDbr.mapIndexData(prefIndexData) : NULL;
    size_t prefIndexTextSize = prefIndexData.size();
    if (mode == Parameters::SET_COVER) {
        prefRepSizePair = new(std::nothrow) PrefInfo[dbSize];
        Util::checkAllocation(prefRepSizePair, "Can not allocate prefRepSizePair memory in Align2Clust");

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
                prefRepSizePair[i].len = static_cast<DBLocalId>(getSeqLen(seqLengths, seqDbr, i));
                prefRepSizePair[i].size = 0;
                if (plan.isPrefIndexWindowed == false) {
                    size_t alnId = alnIds[i];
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
        writeIndexByPosition(alnDbr, prefIndexText, prefIndexTextSize, dbSize, keyBits, seqDbr, positions, NULL, plan.isSeqWindowed ? plan.prefIndexReps : 0, plan.splitMemory, par.threads, prefIndexFd, prefIndexFile);
        delete[] positions;
        prefIndexData.close();
    }

    Debug::Progress progress(endRange);
    // read the next prefilter window ahead
    size_t nextWindowEnd = 0;
    std::vector<DBKeyType> nextWindowIds;
    if (plan.isPrefBatched) {
        if (plan.isSeqWindowed) {
            alnDbr.openMarkedEntries();
        } else {
            alnDbr.openBatchReader();
        }
    }
    const size_t prefWindowReps = plan.isPrefIndexWindowed ? std::max(plan.prefIndexReps / PREF_INDEX_WINDOWS, (size_t) 1) : SIZE_MAX;
    size_t nextWindowBytes = 0;
    bool isNextWindowFull = false;
    // doubled while most reps are assigned
    size_t windowScanSize = std::max(swipeQueueReps, plan.prefBufferSize / (2 * pageSize));
    std::vector<std::vector<WindowEntry>> windowEntries(par.threads);
    size_t nextRep = 0;
    size_t maxWaitingBytes = 0;
    size_t waitingEnd = 0;
    char *windowBuffer = NULL;
    double prefShare = 0.5;
    double waitingShare = MIN_WAITING_SHARE;
    DBLocalId *prefIds = NULL;
    DBLocalId *waitingIds = NULL;
    MemberLengthRange *memberLengthRanges = NULL;
    if (plan.isSeqWindowed) {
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
        if (plan.isMemberWindowed) {
            waitingIds = new(std::nothrow) DBLocalId[plan.prefIndexReps];
            Util::checkAllocation(waitingIds, "Can not allocate waitingIds memory in Align2Clust");
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < plan.prefIndexReps; i++) {
                waitingIds[i] = DB_LOCAL_ID_INVALID;
            }
            memberLengthRanges = new(std::nothrow) MemberLengthRange[dbSize];
            Util::checkAllocation(memberLengthRanges, "Can not allocate memberLengthRanges memory in Align2Clust");
        }
    }
    Align2clustState s = { par, plan, alnDbr, seqDbr, cluDbr, cluSeqDbr, keyBits, cluKeyBits, cluSeqKeyBits, assignedCluster, seqLengths, prefRepSizePair, lengthOrder, prefIds,
                           waitingIds, memberLengthRanges, std::vector<WaitingResult>(), 0, alnWriter, plan.isPrefBatched ? 0 : endRange, 0, 0, 0, 0, 0,
                           windowBuffer, plan.freeMemory, 0, false };
#pragma omp parallel
    {
        unsigned int threadIdx = 0;
#ifdef OPENMP
        threadIdx = (unsigned int) omp_get_thread_num();
#endif
        Align2clustThread t(par, scoring, db_maxseqlen, cluSeqKeyBits, plan.isMemberWindowed, threadIdx);
        std::vector<std::pair<size_t, hit_t>> targetsWithDiagonal;
        targetsWithDiagonal.reserve(1000);
        UngappedBatch ungappedLanes(par, scoring, t.aligners.blockAligner, t.aligners.query, db_maxseqlen);

        std::string alnResultBuffer;
        Matcher::result_t targetResult;
        // SWIPE lines last for a stable order
        std::string swipeAln;
        const size_t maxTargets = SwipeExtender::LANES * SwipeExtender::LANES;

        size_t windowBegin = 0;
        size_t prefIndexEnd = 0;
        if (plan.isClusterLoaded && plan.isMemberWindowed == false) {
#pragma omp for schedule(static)
            for (size_t id = 0; id < cluDbr->getSize(); id++) {
                cluDbr->markEntry(id);
            }
            cluDbr->loadMarkedEntries(cluDbr->getDataSize());
        }
        // the lengths need every cluster once
        while (plan.isMemberWindowed && windowBegin < dbSize) {
            fillWindow(s, t, windowBegin, dbSize, s.windowBufferSize, markCluster, 1000);
            loadBehindSequences(s, plan.isClusterLoaded ? cluDbr : NULL);
#pragma omp for schedule(dynamic, 1000) nowait
            for (size_t id = windowBegin; id < s.windowEnd; id++) {
                getClusterMembers(cluDbr, cluKeyBits, seqDbr->getDbKey(id), threadIdx, t.memberKeys);
                MemberLengthRange &lengths = memberLengthRanges[id];
                lengths.minLength = USHRT_MAX;
                lengths.maxLength = t.memberKeys.empty() ? USHRT_MAX : 0;
                for (size_t k = 0; k < t.memberKeys.size(); k++) {
                    size_t memberLength = cluSeqDbr->getSeqLen(getId(cluSeqKeyBits, cluSeqDbr, t.memberKeys[k]));
                    unsigned short length = static_cast<unsigned short>(std::min(memberLength, (size_t) USHRT_MAX));
                    lengths.minLength = std::min(lengths.minLength, length);
                    lengths.maxLength = std::max(lengths.maxLength, length);
                }
            }
            windowBegin = s.windowEnd;
#pragma omp barrier
        }
        windowBegin = 0;
        while (windowBegin < endRange) {
            if (plan.isSeqWindowed) {
                if (windowBegin == prefIndexEnd) {
                    prefIndexEnd = std::min(dbSize, windowBegin + plan.prefIndexReps);
#pragma omp single
                    alnDbr.loadIndex(prefIndexFd, prefIndexFile, windowBegin, prefIndexEnd);
                    // window keys are positions
#pragma omp for schedule(static)
                    for (size_t id = windowBegin; id < prefIndexEnd; id++) {
                        prefIds[alnDbr.getDbKey(id) % plan.prefIndexReps] = id;
                    }
                }
#pragma omp single
                {
                    size_t windowMemory = plan.freeMemory - std::min(plan.freeMemory / 2, setCoverBytes.load());
                    maxWaitingBytes = plan.isMemberWindowed ? static_cast<size_t>(waitingShare * windowMemory) : 0;
                    s.windowBufferSize = windowMemory - maxWaitingBytes;
                    Util::releasePages(windowBuffer + s.windowBufferSize, plan.freeMemory - s.windowBufferSize);
                    s.prefWindowSize = static_cast<size_t>(prefShare * s.windowBufferSize);
                    s.usedPrefBytes = 0;
                }
                fillWindow(s, t, windowBegin, prefIndexEnd, s.prefWindowSize, markPrefEntry);
                size_t prefEnd = s.windowEnd;
                loadBehindSequences(s, &alnDbr);
                fillWindow(s, t, windowBegin, prefEnd, s.sequenceWindowSize, markSequences);
                size_t seqBytes = s.markedBytes - s.markedMemberBytes;
#pragma omp single
                {
                    if (s.usedPrefBytes > 0) {
                        prefShare = static_cast<double>(s.usedPrefBytes) / (s.usedPrefBytes + s.markedBytes);
                    }
                    warnIfOverrun(s.markedBytes, s.sequenceWindowSize, s.isOverrunReported);
                    nextRep = windowBegin;
                }
                seqDbr->loadMarkedEntries(seqBytes, windowBuffer, s.sequenceWindowSize);
                // greedy reads the members with the targets
                if (cluSeqDbr != NULL && plan.isMemberWindowed == false) {
                    size_t memberOffset = std::min(s.sequenceWindowSize, seqBytes);
                    cluSeqDbr->loadMarkedEntries(s.markedMemberBytes, windowBuffer + memberOffset, s.sequenceWindowSize - memberOffset);
                }
            } else if (plan.isPrefBatched) {
                if (threadIdx == 0) {
                    s.windowEnd = nextWindowEnd;
                    nextRep = windowBegin;
                    // keep two index windows ahead
                    if (plan.isPrefIndexWindowed && prefIndexEnd < std::min(dbSize, windowBegin + 2 * prefWindowReps)) {
                        size_t indexBegin = std::min(windowBegin, dbSize - plan.prefIndexReps);
                        alnDbr.loadIndex(prefIndexFd, prefIndexFile, indexBegin, indexBegin + plan.prefIndexReps);
                        prefIndexEnd = indexBegin + plan.prefIndexReps;
                    }
                    alnDbr.loadData(nextWindowIds);
                    nextWindowIds.clear();
                    nextWindowBytes = 0;
                    isNextWindowFull = s.windowEnd == endRange;
                }
#pragma omp barrier
                // skip the assigned reps
                size_t windowLimit = s.windowEnd + std::min(prefWindowReps, endRange - s.windowEnd);
                while (isNextWindowFull == false) {
                    size_t scanBegin = nextWindowEnd;
                    size_t scanEnd = std::min(windowLimit, scanBegin + windowScanSize);
                    // static chunks keep the positions in order
#pragma omp for schedule(static)
                    for (size_t pos = scanBegin; pos < scanEnd; pos++) {
                        size_t rep = getRepresentativeId(prefRepSizePair, lengthOrder, pos);
                        if (loadAssignedCluster(assignedCluster, rep) == DB_LOCAL_ID_INVALID) {
                            size_t alnId = plan.isPrefIndexWindowed ? pos : alnIds[rep];
                            // reads are rounded to pages
                            windowEntries[threadIdx].push_back({ pos, alnId, alnDbr.getEntryLen(alnId) + 2 * pageSize });
                        }
                    }
#pragma omp single
                    {
                        nextWindowEnd = scanEnd;
                        for (size_t thread = 0; thread < windowEntries.size(); thread++) {
                            for (size_t e = 0; e < windowEntries[thread].size() && nextWindowEnd == scanEnd; e++) {
                                const WindowEntry &entry = windowEntries[thread][e];
                                if (nextWindowIds.size() >= swipeQueueReps && nextWindowBytes + entry.bytes > plan.prefBufferSize) {
                                    nextWindowEnd = entry.position;
                                    break;
                                }
                                nextWindowBytes += entry.bytes;
                                nextWindowIds.push_back(entry.alnId);
                            }
                            windowEntries[thread].clear();
                        }
                        isNextWindowFull = nextWindowEnd < scanEnd || nextWindowEnd == windowLimit;
                        if (isNextWindowFull == false) {
                            windowScanSize *= 2;
                        }
                    }
                }
                if (s.windowEnd < endRange) {
#pragma omp single
                    {
                        SORT_SERIAL(nextWindowIds.begin(), nextWindowIds.end());
                    }
                    alnDbr.prefetchData(nextWindowIds);
                }
            }
            for (size_t i = takeNextRep(s.waitingBytes, maxWaitingBytes, nextRep); i < s.windowEnd; i = takeNextRep(s.waitingBytes, maxWaitingBytes, nextRep)) {
                progress.updateProgress();
                if ((t.aligners.swipeTargets.targets.empty() && t.isWaitingForMembers == false)
                    || t.aligners.swipeTargets.targets.size() + t.acceptedTargets.size() + t.pendingResults.size() >= maxTargets) {
                    alignPendingResults(s, t, false);
                }
                ClusterResult clusterResult;
                clusterResult.sequenceIdx = i;
                targetsWithDiagonal.clear();
                if (par.includeAlignFiles) {
                    alnResultBuffer.clear();
                }

                size_t representativeId = getRepresentativeId(prefRepSizePair, lengthOrder, i);
                clusterResult.representativeId = representativeId;
                clusterResult.prefSize = (mode == Parameters::SET_COVER) ? prefRepSizePair[i].size : 0;

                if (loadAssignedCluster(assignedCluster, representativeId) != DB_LOCAL_ID_INVALID) {
                    t.pendingResults.push_back(std::move(clusterResult));
                    t.acceptedTargetOffsets.push_back(t.acceptedTargets.size());
                    if (par.includeAlignFiles) {
                        t.pendingAln.emplace_back();
                    }
                    continue;
                }

                // assigned reps were not marked
                DBKeyType queryKey = seqDbr->getDbKey(representativeId);
                size_t queryId = representativeId;
                size_t queryLength = seqDbr->getSeqLen(queryId);
                size_t alignmentId = plan.isSeqWindowed ? prefIds[i % plan.prefIndexReps] : (plan.isPrefIndexWindowed ? i : alnIds[queryId]);
                char *alignmentData = alnDbr.getData(alignmentId, threadIdx);
                while (*alignmentData != '\0') {
                    hit_t hit = isKeyOnly ? hit_t{ Util::fast_atoi<DBKeyType>(alignmentData), 0, 0 } : QueryMatcher::parsePrefilterHit(alignmentData);
                    size_t targetId = getId(keyBits, seqDbr, hit.seqId);
                    // markSequences did not load the other targets
                    if (plan.isMemberWindowed ? (targetId == queryId || (loadAssignedCluster(assignedCluster, targetId) == DB_LOCAL_ID_INVALID && canCoverMembers(par, memberLengthRanges, queryLength, targetId)))
                                                : loadAssignedCluster(assignedCluster, targetId) == DB_LOCAL_ID_INVALID) {
                        targetsWithDiagonal.push_back(std::make_pair(targetId, hit));
                    }
                    alignmentData = Util::skipLine(alignmentData);
                }

                // only reps with other targets need a copy
                if (targetsWithDiagonal.size() > 1 || (targetsWithDiagonal.empty() == false && targetsWithDiagonal[0].first != queryId)) {
                    t.querySeqBuffer.assign(seqDbr->getData(queryId, threadIdx), queryLength);
                    t.aligners.query.mapSequence(queryId, queryKey, t.querySeqBuffer.c_str(), queryLength);
                    t.aligners.blockAligner.initQuery(&t.aligners.query);
                }
                t.aligners.swipeTargets.startRep(queryKey);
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
                        if (par.includeAlignFiles) {
                            const char *selfSeq = seqDbr->getData(queryId, threadIdx);
                            unsigned int selfScore = DistanceCalculator::computeSubstitutionDistance(selfSeq, selfSeq, queryLength, scoring.fastMatrix.matrix, true);
                            Matcher::result_t selfResult(queryKey, static_cast<int>(scoring.evaluer.computeBitScore(selfScore) + 0.5), 1.0f, 1.0f, 1.0f, 0.0,
                                queryLength, 0, queryLength - 1, queryLength, 0, queryLength - 1, queryLength, std::string(queryLength, 'M'));
                            appendAlignmentResult(alnResultBuffer, selfResult);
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
                    if (cluDbr == NULL && t.aligners.swipeTargets.targets.size() >= maxTargets) {
                        alignPendingResults(s, t, false);
                        for (size_t p = 0; p < t.swipePairs.size(); p++) {
                            if (t.swipePairs[p].repKey == queryKey) {
                                clusterResult.memberIds.push_back(getId(keyBits, seqDbr, t.swipePairs[p].memberKey));
                                if (par.includeAlignFiles) {
                                    appendAlignmentResult(swipeAln, t.swipeResults[p]);
                                }
                            }
                        }
                    }
                    // ungapped align the next forward targets in lanes
                    if (targetIdx >= ungappedLanes.end) {
                        for (ungappedLanes.clear(targetIdx); ungappedLanes.end < targetsWithDiagonal.size() && ungappedLanes.count < BlockAligner::UNGAPPED_LANES; ungappedLanes.end++) {
                            size_t laneTargetId = targetsWithDiagonal[ungappedLanes.end].first;
                            if (laneTargetId == queryId || loadAssignedCluster(assignedCluster, laneTargetId) != DB_LOCAL_ID_INVALID
                                || (reversePrefilterResult && targetsWithDiagonal[ungappedLanes.end].second.prefScore < 0)) {
                                continue;
                            }
                            ungappedLanes.add(ungappedLanes.end, laneTargetId, seqDbr->getDbKey(laneTargetId), seqDbr->getData(laneTargetId, threadIdx),
                                              seqDbr->getSeqLen(laneTargetId), targetsWithDiagonal[ungappedLanes.end].second.diagonal);
                        }
                        ungappedLanes.align();
                    }
                    const BlockAligner::UngappedAln_res *ungappedResult = NULL;
                    Sequence *laneTarget = ungappedLanes.find(targetIdx, diagonal, ungappedResult);
                    if (laneTarget == NULL) {
                        laneTarget = ungappedLanes.mapSkipped(t.aligners.target, targetId, targetKey, seqDbr->getData(targetId, threadIdx), seqDbr->getSeqLen(targetId));
                        if (laneTarget == NULL) {
                            continue;
                        }
                    }
                    // without a prefilter strand, also try the reverse strand
                    bool isAccepted = alignTargetStrands(par, t.aligners, *laneTarget, diagonal, isReverse == false,
                                                         isReverse || (t.aligners.nucleotideAligners != NULL && reversePrefilterResult == false),
                                                         assignedCluster, targetId, par.includeAlignFiles ? &targetResult : NULL, swipeSeeds, ungappedResult);
                    if (isReverse == false) {
                        forwardAcceptedTarget = isAccepted ? targetId : SIZE_MAX;
                    }
                    if (isAccepted && cluDbr != NULL) {
                        t.acceptedTargets.push_back(std::make_pair(targetId, diagonal));
                        if (par.includeAlignFiles) {
                            t.acceptedTargetAln.emplace_back();
                            appendAlignmentResult(t.acceptedTargetAln.back(), targetResult);
                        }
                    } else if (isAccepted) {
                        if (par.includeAlignFiles) {
                            appendAlignmentResult(alnResultBuffer, targetResult);
                        }
                        clusterResult.memberIds.push_back(targetId);
                    }
                }

                if (par.includeAlignFiles) {
                    alnResultBuffer += swipeAln;
                    swipeAln.clear();
                    t.pendingAln.push_back(alnResultBuffer);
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
                    t.pendingResults.push_back(std::move(clusterResult));
                    t.acceptedTargetOffsets.push_back(t.acceptedTargets.size());
                }
                if (isDeferring && hasSetsToFinish) {
                    alignPendingResults(s, t, false);
                    do {
                        finishSets(s, t);
                    } while (mode != Parameters::SET_COVER && hasSetsToFinish);
                }
            }
            if (t.isWaitingForMembers) {
                alignPendingResults(s, t, false);
                t.isWaitingForMembers = false;
#pragma omp barrier
#pragma omp single
                {
                    waitingEnd = std::min(nextRep, s.windowEnd);
                    if (s.usedPrefBytes > 0) {
                        double neededBytes = static_cast<double>(s.waitingBytes) / (waitingEnd - windowBegin) * (s.windowEnd - windowBegin);
                        waitingShare = std::max(MIN_WAITING_SHARE, neededBytes / (neededBytes + s.usedPrefBytes + s.markedBytes));
                    }
                }
                while (windowBegin < waitingEnd) {
                    fillWindow(s, t, windowBegin, waitingEnd, s.windowBufferSize / 2, markWaitingClusters);
                    size_t clusterEnd = s.windowEnd;
                    loadBehindSequences(s, plan.isClusterLoaded ? cluDbr : NULL);
                    fillWindow(s, t, windowBegin, clusterEnd, s.sequenceWindowSize, markMembers);
#pragma omp single
                    {
                        warnIfOverrun(s.markedBytes, s.sequenceWindowSize, s.isOverrunReported);
                        nextRep = windowBegin;
                    }
                    cluSeqDbr->loadMarkedEntries(s.markedBytes, windowBuffer, s.sequenceWindowSize);
                    // the reps are taken in order
                    for (size_t i = __sync_fetch_and_add(&nextRep, 1); i < s.windowEnd; i = __sync_fetch_and_add(&nextRep, 1)) {
                        if (t.acceptedTargets.size() + t.pendingResults.size() >= maxTargets) {
                            alignPendingResults(s, t, false);
                        }
                        t.pendingResults.emplace_back();
                        ClusterResult &result = t.pendingResults.back();
                        result.sequenceIdx = i;
                        result.representativeId = getRepresentativeId(prefRepSizePair, lengthOrder, i);
                        result.prefSize = prefRepSizePair[i].size;
                        if (par.includeAlignFiles) {
                            t.pendingAln.emplace_back();
                        }
                        size_t waitingId = waitingIds[i % plan.prefIndexReps];
                        waitingIds[i % plan.prefIndexReps] = DB_LOCAL_ID_INVALID;
                        // each thread frees the results it takes
                        WaitingResult waiting;
                        if (waitingId != DB_LOCAL_ID_INVALID) {
                            waiting = std::move(s.waitingResults[waitingId]);
                        }
                        t.waitingRepSeqs.push_back(std::move(waiting.repSeq));
                        if (loadAssignedCluster(assignedCluster, result.representativeId) == DB_LOCAL_ID_INVALID) {
                            result.memberIds.swap(waiting.memberIds);
                            if (par.includeAlignFiles) {
                                t.pendingAln.back().swap(waiting.aln);
                            }
                            for (size_t j = 0; j < waiting.targets.size(); j++) {
                                if (loadAssignedCluster(assignedCluster, waiting.targets[j].first) != DB_LOCAL_ID_INVALID) {
                                    continue;
                                }
                                t.acceptedTargets.push_back(waiting.targets[j]);
                                if (par.includeAlignFiles) {
                                    t.acceptedTargetAln.emplace_back();
                                    t.acceptedTargetAln.back().swap(waiting.targetAln[j]);
                                }
                            }
                        }
                        t.acceptedTargetOffsets.push_back(t.acceptedTargets.size());
                    }
                    windowBegin = s.windowEnd;
                    alignPendingResults(s, t, false);
#pragma omp barrier
                }
                t.isWaitingForMembers = true;
#pragma omp single
                {
                    std::vector<WaitingResult>().swap(s.waitingResults);
                    s.waitingBytes = 0;
                }
            }
            windowBegin = s.windowEnd;
            if (plan.isPrefBatched) {
                // threads waiting for reorder space may need these
                alignPendingResults(s, t, false);
#pragma omp barrier
            }
        }
        alignPendingResults(s, t, false);
        while (isDeferring) {
            {
                std::unique_lock<std::mutex> lock(clusterMutex);
                while (hasSetsToFinish == false && allSetsFinished == false) {
                    finishCondition.wait(lock);
                }
                if (hasSetsToFinish == false) {
                    break;
                }
            }
            finishSets(s, t);
        }
    }
    {
        std::lock_guard<std::mutex> lock(clusterMutex);
        allCalculationsDone = true;
    }
    clusterCondition.notify_one();
    reorderSpaceCondition.notify_all();

    clusterThread.join();

    if (plan.isPrefBatched) {
        alnDbr.releaseDataPages();
    }
    if (prefIndexFd >= 0) {
        close(prefIndexFd);
    }
    if (seqIndexFd >= 0) {
        close(seqIndexFd);
    }
    if (plan.isSeqWindowed) {
        seqDbr->releaseDataPages();
        if (cluDbr != NULL) {
            cluDbr->releaseDataPages();
            cluSeqDbr->releaseDataPages();
        }
        delete[] windowBuffer;
        delete[] prefIds;
        delete[] waitingIds;
        delete[] memberLengthRanges;
        delete[] seqLengths;
    }
    delete[] prefRepSizePair;
    delete[] lengthOrder;
    delete[] alnIds;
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
        DBLocalId rep = loadAssignedCluster(assignedCluster, i);
        assignment[i].first = assignment[rep == DB_LOCAL_ID_INVALID ? i : rep].second;
    }
    delete[] assignedCluster;

    SORT_PARALLEL(assignment, assignment + dbSize);

    size_t clusterCount = (dbSize > 0) ? 1 : 0;
#pragma omp parallel for schedule(static) reduction(+: clusterCount)
    for (size_t i = 1; i < dbSize; i++) {
        clusterCount += (assignment[i].first != assignment[i - 1].first);
    }

    Debug(Debug::INFO) << "Size of the alignment database: " << dbSize << "\n";
    Debug(Debug::INFO) << "Number of clusters: " << clusterCount << "\n";

    resultWriter.open();
    writeClustering(&resultWriter, assignment, dbSize);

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
}

int align2clust(int argc, const char **argv, const Command &command) {
    MMseqsNode::init();
    Parameters &par = Parameters::getInstance();
    par.parseParameters(argc, argv, command, true, 0, 0);
    if (par.filterCluDBFile.empty() != par.filterSeqDBFile.empty()) {
        Debug(Debug::ERROR) << "Please provide --filter-cludb-file and --filter-seqdb-file together\n";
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
    const bool isNucleotide = Parameters::isEqualDbtype(seqDbtype, Parameters::DBTYPE_NUCLEOTIDES);
    if (isNucleotide == false && par.gapOpen.values.aminoacid() <= par.gapExtend.values.aminoacid()) {
        Debug(Debug::ERROR) << "Align2clust needs a --gap-open larger than --gap-extend for proteins\n";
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
        if (isNucleotide == false) {
            par.diagonalMode = Parameters::DIAGONAL_MODE_UNGAPPED;
        }
        return align2clustLinfinity(par);
    }

    DBReader<DBKeyType> alnDbr(par.db2.c_str(), par.db2Index.c_str(), par.threads,
                                  DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_LAZY_INDEX);
    alnDbr.open(DBReader<DBKeyType>::NOSORT);

    DBWriter resultWriter(par.db3.c_str(), par.db3Index.c_str(), par.threads, par.compressed, Parameters::DBTYPE_CLUSTER_RES);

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
    }

    doAlign2clust(par, resultWriter, alnDbr, alnWriter);

    // the thread files hold consecutive key ranges
    resultWriter.close(false, false);
    if (alnWriter != NULL) {
        alnWriter->close();
        delete alnWriter;
    }
    alnDbr.close();

    return EXIT_SUCCESS;
}
