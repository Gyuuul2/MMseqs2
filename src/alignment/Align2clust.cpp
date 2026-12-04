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
#include <atomic>
#include <cstdlib>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <algorithm>
#include <signal.h>
#include <unistd.h>

#ifdef OPENMP
#include <omp.h>
#endif

struct ClusterResult {
    size_t sequenceIdx;
    DBLocalId representativeId;
    size_t prefSize;
    std::vector<DBLocalId> memberIds;
    std::vector<SwipeSeed> swipeSeeds;
};

struct KeyBits {
    uint64_t keyMask;
    size_t keysBefore;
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
static std::condition_variable clusterCondition;
static std::condition_variable reorderSpaceCondition;
static std::vector<ClusterResult> reorderSlots;
static std::vector<std::atomic<unsigned char>> reorderFilled;
static size_t reorderCapacity = 0;
// max-heap by member count
static std::vector<SetCoverCandidate> setCoverCandidates;
static SetCoverComparator setCoverComparator;
static std::vector<DBLocalId> setCoverMemberPool;
static size_t setCoverLiveMemberCount = 0;

static std::atomic<size_t> currentProcessPosition(0);
static size_t currentPrefSize = 0;
static bool allCalculationsDone = false;
static size_t clusterResultCount = 0;
// set cover sets with extensions left, by size bound
static std::vector<std::vector<ClusterResult>> deferredSets;
static std::vector<size_t> unfinishedSetCounts;
static size_t finishBound = 0;
static std::atomic<bool> hasSetsToFinish(false);
static std::vector<ClusterResult> finishedSets;
static bool areSetsFinished = false;
static std::condition_variable finishCondition;
static std::atomic<size_t> deferredSetBytes(0);
static size_t deferredSetLimit = 0;

static size_t getDeferredSetBytes(const ClusterResult &result) {
    return sizeof(ClusterResult) + result.memberIds.capacity() * sizeof(DBLocalId) + result.swipeSeeds.capacity() * sizeof(SwipeSeed);
}

thread_local AlignmentTrace alignmentTrace;
thread_local int alignmentThread;

static char *appendText(char *p, const char *text) {
    while (*text != '\0') {
        *p++ = *text++;
    }
    return p;
}

// async-signal-safe: no allocation, no stdio
static void printCrash(int sig) {
    static const char *stageNames[] = { "", "ungapped", "gapped", "SWIPE", "member check" };
    const AlignmentTrace &trace = alignmentTrace;
    char line[512];
    char *p = Itoa::i32toa_sse2(sig, appendText(line, "align2clust: signal ")) - 1;
    p = Itoa::u32toa_sse2(MMseqsNode::rank, appendText(p, " (node ")) - 1;
    if (trace.stage == AlignmentTrace::NOT_ALIGNING) {
        p = appendText(p, "), no alignment on this thread yet");
    } else {
        p = Itoa::i32toa_sse2(alignmentThread, appendText(p, ", thread ")) - 1;
        p = Itoa::u64toa_sse2(trace.repKey, appendText(p, "), last alignment of this thread: rep key ")) - 1;
        p = Itoa::i32toa_sse2(trace.repLength, appendText(p, " (length ")) - 1;
        p = Itoa::u64toa_sse2(trace.targetKey, appendText(p, ") with target key ")) - 1;
        p = Itoa::i32toa_sse2(trace.targetLength, appendText(p, " (length ")) - 1;
        p = appendText(appendText(p, "), stage "), stageNames[trace.stage]);
    }
    *p++ = '\n';
    if (write(STDERR_FILENO, line, p - line) < 0) {}
    signal(sig, SIG_DFL);
    raise(sig);
}

static void installCrashReport() {
    struct sigaction act;
    memset(&act, 0, sizeof(act));
    act.sa_handler = printCrash;
    act.sa_flags = SA_RESETHAND;
    const int signals[] = { SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT };
    for (int sig : signals) {
        sigaction(sig, &act, NULL);
    }
}

static DBLocalId loadAssignedCluster(const ClusterAssignment *assignedCluster, size_t sequenceId) {
    return assignedCluster[sequenceId].load(std::memory_order_relaxed);
}

static void storeAssignedCluster(ClusterAssignment *assignedCluster, size_t sequenceId, DBLocalId representativeId) {
    assignedCluster[sequenceId].store(representativeId, std::memory_order_relaxed);
}

static void appendAlignmentResult(std::string &alnResultBuffer, char *lineBuffer, const Matcher::result_t &result, bool addBacktrace) {
    size_t len = Matcher::resultToBuffer(lineBuffer, result, addBacktrace);
    alnResultBuffer.append(lineBuffer, len);
}

// the letters of the nucleotide codes, so that both strands compare alike
void copyNucleotides(BaseMatrix *subMat, const char *sequence, size_t length, bool isReverse, std::string &buffer) {
    NucleotideMatrix *nucleotideMatrix = static_cast<NucleotideMatrix *>(subMat);
    buffer.resize(length);
    for (size_t pos = 0; pos < length; pos++) {
        int residue = subMat->aa2num[static_cast<unsigned char>(sequence[isReverse ? length - 1 - pos : pos])];
        buffer[pos] = subMat->num2aa[isReverse ? nucleotideMatrix->reverseResidue(residue) : residue];
    }
}

void NucleotideAligners::mapReverseQuery(Sequence &query) {
    if (isReverseQueryMapped) {
        return;
    }
    copyNucleotides(query.subMat, query.getSeqData(), query.L, true, reverseQuerySeqBuffer);
    reverseQuery.mapSequence(query.getId(), query.getDbKey(), reverseQuerySeqBuffer.c_str(), query.L);
    reverseBlockAligner.setQuery(&reverseQuery);
    isReverseQueryMapped = true;
}

// a rep of the member checks in nucleotide letters, as in the target loop
void NucleotideAligners::mapQuery(Sequence &query, BlockAligner &blockAligner) {
    copyNucleotides(query.subMat, query.getSeqData(), query.L, false, querySeqBuffer);
    query.mapSequence(query.getId(), query.getDbKey(), querySeqBuffer.c_str(), query.L);
    blockAligner.setQuery(&query);
    startRep();
}

// a reverse seed has a negative query position and extends from the reverse complemented rep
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

// compact when over a quarter of the pool is dead
static void compactSetCoverMemberPool(std::vector<SetCoverCandidate> &candidates, std::vector<DBLocalId> &memberPool, size_t liveMemberCount) {
    size_t deadMembers = memberPool.size() - liveMemberCount;
    if (memberPool.empty() || deadMembers < 16 * 1024 * 1024 / sizeof(DBLocalId) || deadMembers * 4 <= memberPool.size()) {
        return;
    }
    SORT_SERIAL(candidates.begin(), candidates.end(), SetCoverCandidate::compareByMemberOffset);
    size_t newOffset = 0;
    for (SetCoverCandidate &candidate : candidates) {
        if (candidate.memberOffset != newOffset) {
            std::copy(memberPool.begin() + candidate.memberOffset, memberPool.begin() + candidate.memberOffset + candidate.memberCount, memberPool.begin() + newOffset);
            candidate.memberOffset = newOffset;
        }
        newOffset += candidate.memberCount;
    }
    memberPool.resize(newOffset);
    std::make_heap(candidates.begin(), candidates.end(), SetCoverComparator());
}

static void assignSetCoverCandidates(std::vector<SetCoverCandidate> &candidates, std::vector<DBLocalId> &memberPool, size_t &liveMemberCount, size_t maxSetSize,
                                     ClusterAssignment *assignedCluster) {
    while (candidates.empty() == false && candidates.front().memberCount > maxSetSize) {
        std::pop_heap(candidates.begin(), candidates.end(), SetCoverComparator());
        SetCoverCandidate candidate = candidates.back();
        candidates.pop_back();
        liveMemberCount -= candidate.memberCount;
        if (loadAssignedCluster(assignedCluster, candidate.representativeId) != DB_LOCAL_ID_INVALID) {
            continue;
        }
        DBLocalId *members = memberPool.data() + candidate.memberOffset;
        size_t valid = 0;
        for (size_t i = 0; i < candidate.memberCount; i++) {
            if (loadAssignedCluster(assignedCluster, members[i]) == DB_LOCAL_ID_INVALID) {
                members[valid++] = members[i];
            }
        }
        if (valid <= 1) {
            continue;
        }
        // a set that lost members goes back
        if (valid != candidate.memberCount) {
            candidate.memberCount = valid;
            liveMemberCount += valid;
            candidates.push_back(candidate);
            std::push_heap(candidates.begin(), candidates.end(), SetCoverComparator());
            continue;
        }
        for (size_t i = 0; i < candidate.memberCount; i++) {
            storeAssignedCluster(assignedCluster, members[i], candidate.representativeId);
        }
    }
}

static size_t computeReorderCapacity(size_t memoryLimit, size_t fixedMemory, size_t resultSize, size_t resultCount, size_t minCapacity, bool isDeferring, size_t &deferredLimit) {
    size_t budget = 0;
    if (memoryLimit > fixedMemory) {
        budget = static_cast<size_t>(static_cast<double>(memoryLimit - fixedMemory) * 0.9);
    }

    // deferred sets share the budget with the reorder slots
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
        // the next slot in order is always free
        while ((allCalculationsDone || idx < currentProcessPosition + reorderCapacity) == false) {
            reorderSpaceCondition.wait(lock);
        }
    }
    size_t slot = idx % reorderCapacity;
    reorderSlots[slot] = std::move(clusterResult);
    reorderFilled[slot] = 1;
    if (idx == currentProcessPosition) {
        // so the notify cannot fall between check and wait
        { std::lock_guard<std::mutex> lock(clusterMutex); }
        clusterCondition.notify_one();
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
    
    for (size_t i = 0; i < dbSize; i++) {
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

AlignmentScoring::AlignmentScoring(const Parameters &par, size_t dbResidues, int dbtype)
    : isNucleotide(Parameters::isEqualDbtype(dbtype, Parameters::DBTYPE_NUCLEOTIDES)),
      seqType(isNucleotide ? Parameters::DBTYPE_NUCLEOTIDES : Parameters::DBTYPE_AMINO_ACIDS),
      subMat(isNucleotide ? new NucleotideMatrix(par.scoringMatrixFile.values.nucleotide().c_str(), 1.0, 0.0)
                          : new SubstitutionMatrix(par.scoringMatrixFile.values.aminoacid().c_str(), 2.0, 0.0)),
      fastMatrix(SubstitutionMatrix::createAsciiSubMat(*subMat)),
      biasTable(SwipeAligner::createBiasTable(subMat, par.compBiasCorrectionScale)),
      gapOpen(isNucleotide ? par.gapOpen.values.nucleotide() : par.gapOpen.values.aminoacid()),
      gapExtend(isNucleotide ? par.gapExtend.values.nucleotide() : par.gapExtend.values.aminoacid()),
      alignerGapOpen(isNucleotide ? gapOpen + gapExtend : gapOpen),
      // nucleotide tables from searches of a 10 % NT sample
      scorePerColThreshold(parsePrecisionLib((par.covMode == Parameters::COV_MODE_BIDIRECTIONAL)
                                                 ? (isNucleotide ? getNuclCovSeqidQscPercMinDiag() : getCovSeqidQscPercMinDiag())
                                                 : (isNucleotide ? getNuclCovSeqidQscPercMinDiagTargetCov() : getCovSeqidQscPercMinDiagTargetCov()),
                                             par.seqIdThr, par.covThr, 0.98)),
      evaluer(dbResidues, subMat, gapOpen, gapExtend),
      xDrop(isNucleotide ? static_cast<int>(std::ceil(100 * std::log(2.0) / evaluer.getLambda())) : MIN_SIZE * gapExtend + gapOpen),
      bandSide(isNucleotide ? 2 * ((xDrop - gapOpen) / gapExtend + 1) : 2 * (MIN_SIZE + 2)),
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

static void getClusterMembers(DBReader<DBKeyType> *cluDbr, DBKeyType targetKey, unsigned int threadIdx, std::vector<DBKeyType> &memberKeys) {
    memberKeys.clear();
    char buffer[1024];
    for (char *cluData = cluDbr->getData(cluDbr->getId(targetKey), threadIdx); *cluData != '\0'; cluData = Util::skipLine(cluData)) {
        Util::parseKey(cluData, buffer);
        DBKeyType key = Util::fast_atoi<DBKeyType>(buffer);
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
                             alignment.dbStartPos1, alignment.dbEndPos1, targetLength, backtrace);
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
bool doSwipeExtensionsPass(const Parameters &par, SwipeTargets &swipeTargets, size_t i, Matcher::result_t &result) {
    const s_align &forward = swipeTargets.aligns[i];
    const s_align &backward = swipeTargets.backAligns[i];
    int rawScore = static_cast<int>(forward.score1) + static_cast<int>(backward.score1)
                         - swipeTargets.extender.getCellScore(swipeTargets.queryIds[i], swipeTargets.seedQueries[i], swipeTargets.targets[i][swipeTargets.seedTargets[i]]);
    std::string &gappedBacktrace = swipeTargets.backBacktraces[i];
    gappedBacktrace.pop_back();
    gappedBacktrace += swipeTargets.backtraces[i];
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

void alignMembersSwipe(const Parameters &par, Matcher &matcher, bool &matcherInitialized, MemberChecks &memberChecks, Sequence &query, Sequence &element,
                       DBReader<DBKeyType> *cluSeqDbr, unsigned int swMode, unsigned int threadIdx, bool withRecords, char *alnLineBuffer) {
    SwipeBatch &swipeMembers = *memberChecks.swipeMembers;
    if (matcherInitialized == false) {
        matcher.initQuery(&query);
        matcherInitialized = true;
    }
    std::vector<size_t> &gappedMemberBatchIndices = memberChecks.gappedMemberBatchIndices;
    gappedMemberBatchIndices.assign(swipeMembers.gapped.size(), SIZE_MAX);
    swipeMembers.entries.clear();
    for (size_t g = 0; g < swipeMembers.gapped.size(); g++) {
        if (memberChecks.checks[memberChecks.gappedMemberChecks[g]].isLaneMember[swipeMembers.gapped[g]]) {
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
        swipeMembers.setQuery(query);
        size_t firstLane = swipeMembers.entries[0];
        alignmentTrace = { AlignmentTrace::MEMBER_CHECK, query.getDbKey(), query.L, memberChecks.checks[memberChecks.gappedMemberChecks[firstLane]].memberKeys[swipeMembers.gapped[firstLane]],
                           swipeMembers.laneLengths[0] };
        swipeMembers.aligner.alignForward(laneCount, swipeMembers.targets.data(), swipeMembers.laneLengths.data(), swipeMembers.aligns.data());
        for (size_t l = 0; l < laneCount; l++) {
            const s_align &alignment = swipeMembers.aligns[l];
            if (alignment.word < 2 && canSwipeForwardPass(par, swipeMembers.evaluer, alignment, query.L, swipeMembers.laneLengths[l]) == false) {
                memberChecks.checks[memberChecks.gappedMemberChecks[swipeMembers.entries[l]]].isPassing = false;
            }
        }
        swipeMembers.backtraces.resize(laneCount);
        swipeMembers.columnEnds.resize(laneCount);
        swipeMembers.minScores.resize(laneCount);
        for (size_t l = 0; l < laneCount; l++) {
            swipeMembers.diagonals[l] = swipeMembers.aligns[l].dbEndPos1 - swipeMembers.aligns[l].qEndPos1;
            swipeMembers.columnEnds[l] = swipeMembers.aligns[l].dbEndPos1 + 1;
            swipeMembers.minScores[l] = swipeMembers.aligns[l].score1;
        }
        swipeMembers.aligner.alignBanded(laneCount, swipeMembers.targets.data(), swipeMembers.laneLengths.data(), swipeMembers.diagonals.data(),
                                         swipeMembers.aligns.data(), swipeMembers.backtraces.data(), swipeMembers.columnEnds.data(), swipeMembers.minScores.data());
    }
    for (size_t g = 0; g < swipeMembers.gapped.size(); g++) {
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
        if (l == SIZE_MAX || swipeMembers.aligns[l].word >= 2) {
            alignmentTrace = { AlignmentTrace::MEMBER_CHECK, query.getDbKey(), query.L, elementKey, element.L };
            res_element = matcher.getSWResult(&element, 0, false, par.covMode, par.covThr, par.evalThr, swMode, par.seqIdMode, false);
        } else {
            res_element = createSwipeResult(par, swipeMembers.evaluer, elementKey, swipeMembers.minScores[l], swipeMembers.aligns[l], query.L, element.L, swipeMembers.backtraces[l]);
        }
        if (Alignment::checkCriteria(res_element, false, par.evalThr, par.seqIdThr, par.alnLenThr, par.covMode, par.covThr) == false) {
            check.isPassing = false;
            continue;
        }
        if (withRecords) {
            size_t len = Matcher::resultToBuffer(alnLineBuffer, res_element, par.addBacktrace);
            check.records[i].assign(alnLineBuffer, len);
        }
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
    for (size_t g = checkBegin; g < checkEnd; g++) {
        MemberCheck &check = memberChecks.checks[g];
        check.nextMember = 0;
        check.isPassing = true;
        check.order.resize(check.memberKeys.size());
        check.memberIds.resize(check.memberKeys.size());
        check.lengths.resize(check.memberKeys.size());
        for (size_t i = 0; i < check.memberKeys.size(); i++) {
            check.order[i] = i;
            check.memberIds[i] = cluSeqDbr->getId(check.memberKeys[i]);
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

// a nucleotide member passes on either strand of the rep; failing that, memberSeeds gets the seeds of the strands
bool alignNucleotideMember(const Parameters &par, BlockAligner &blockAligner, NucleotideAligners &nucleotideAligners, Sequence &query, Sequence &element,
                           const MemberCheck &check, size_t i, DBReader<DBKeyType> *cluSeqDbr, unsigned int threadIdx, Matcher::result_t *result,
                           std::vector<SwipeSeed> *memberSeeds) {
    size_t elementId = check.memberIds[i];
    copyNucleotides(element.subMat, check.memberData.empty() ? cluSeqDbr->getData(elementId, threadIdx) : check.memberData[i], check.lengths[i], false,
                    nucleotideAligners.elementSeqBuffer);
    element.mapSequence(elementId, check.memberKeys[i], nucleotideAligners.elementSeqBuffer.c_str(), check.lengths[i]);
    alignmentTrace = { AlignmentTrace::MEMBER_CHECK, query.getDbKey(), query.L, check.memberKeys[i], element.L };
    if (memberSeeds != NULL) {
        memberSeeds->clear();
    }
    // the strand of a member is not stored
    int minDiag, maxDiag;
    if (par.diagonalMode != Parameters::DIAGONAL_MODE_UNGAPPED && canBeCoveredOnDiagonals(par, query.L, element.L, minDiag, maxDiag) == false) {
        return false;
    }
    for (int strand = 0; strand < nucleotideAligners.strandCount; strand++) {
        const bool isReverse = (strand == 1);
        if (isReverse) {
            nucleotideAligners.mapReverseQuery(query);
        }
        BlockAligner &aligner = isReverse ? nucleotideAligners.reverseBlockAligner : blockAligner;
        // members have no prefilter diagonal
        int diagonal = 0;
        if (par.diagonalMode != Parameters::DIAGONAL_MODE_UNGAPPED) {
            diagonal = aligner.computeBestDiagonal(&element, minDiag, maxDiag);
        }
        const bool isExactDiagonal = par.diagonalMode != Parameters::DIAGONAL_MODE_UNGAPPED;
        bool isAccepted = isReverse ? alignReverseTarget(par, nucleotideAligners, query, element, nucleotideAligners.scoring, diagonal, NULL, 0, result, NULL, memberSeeds, isExactDiagonal)
                                    : alignTarget(par, blockAligner, nucleotideAligners.memberBlockAlignerInitialized, query, element, nucleotideAligners.scoring, diagonal,
                                                  NULL, 0, result, NULL, memberSeeds, isExactDiagonal);
        if (isAccepted) {
            return true;
        }
    }
    return false;
}

bool alignNextMembers(const Parameters &par, BlockAligner &blockAligner, Matcher &matcher, bool &matcherInitialized, Sequence &query, Sequence &element,
                      DBReader<DBKeyType> *cluSeqDbr, unsigned int swMode, unsigned int threadIdx, bool withRecords, char *alnLineBuffer, MemberChecks &memberChecks,
                      size_t checkBegin, size_t checkEnd, size_t batchSize) {
    const char *querySequence = query.getSeqData();
    SwipeBatch *swipeMembers = memberChecks.swipeMembers;
    NucleotideAligners *nucleotideAligners = memberChecks.nucleotideAligners;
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
            if (nucleotideAligners != NULL) {
                // with the lanes, the seeds of both strands extend after this round
                std::vector<SwipeSeed> *memberSeeds = (memberChecks.swipeTargets != NULL) ? &nucleotideAligners->memberSeeds : NULL;
                Matcher::result_t elementResult;
                if (alignNucleotideMember(par, blockAligner, *nucleotideAligners, query, element, check, i, cluSeqDbr, threadIdx, withRecords ? &elementResult : NULL, memberSeeds)) {
                    if (withRecords) {
                        appendAlignmentResult(check.records[i], alnLineBuffer, elementResult, par.addBacktrace);
                    }
                    continue;
                }
                if (memberSeeds == NULL || memberSeeds->empty()) {
                    check.isPassing = false;
                    break;
                }
                // key = position in extendedMemberChecks, shared by the strands
                for (const SwipeSeed &seed : *memberSeeds) {
                    addSeedTarget(*memberChecks.swipeTargets, nucleotideAligners, query, blockAligner, element, memberChecks.extendedMemberChecks.size(), seed);
                }
                memberChecks.extendedMemberChecks.push_back(g);
                memberChecks.gappedMembers.push_back(i);
                continue;
            }
            DBKeyType elementKey = check.memberKeys[i];
            size_t elementId = check.memberIds[i];
            const char *elementSequence = check.memberData.empty() ? cluSeqDbr->getData(elementId, threadIdx) : check.memberData[i];
            size_t elementLength = check.lengths[i];
            short elementDiagonal = check.startDiagonal;

            // 1. ungapped alignment
            element.mapSequence(elementId, elementKey, elementSequence, elementLength);
            alignmentTrace = { AlignmentTrace::MEMBER_CHECK, query.getDbKey(), query.L, elementKey, element.L };
            if (Util::canBeCovered(par.covThr, par.covMode, query.L, element.L) == false) {
                check.isPassing = false;
                break;
            }
            if (par.diagonalMode == Parameters::DIAGONAL_MODE_UNGAPPED) {
                int minDiag, maxDiag;
                if (canBeCoveredOnDiagonals(par, query.L, element.L, minDiag, maxDiag) == false) {
                    check.isPassing = false;
                    break;
                }
                elementDiagonal = blockAligner.computeBestDiagonal(&element, minDiag, maxDiag);
            }
            BlockAligner::UngappedAln_res elementUngappedAlignment = blockAligner.ungappedAlign(&element, elementDiagonal);

            // 2. check the criteria
            bool elementHasEvalue = (elementUngappedAlignment.eval <= par.evalThr);
            bool elementHasAlnLen = (elementUngappedAlignment.alnLen >= par.alnLenThr);
            bool elementHasCoverage = Util::hasCoverage(par.covThr, par.covMode, elementUngappedAlignment.qcov, elementUngappedAlignment.tcov);
            int elementIdenticalCount = 0;
            if (elementHasEvalue && elementUngappedAlignment.qStart >= 0 && elementUngappedAlignment.tStart >= 0
                && elementUngappedAlignment.qEnd >= elementUngappedAlignment.qStart) {
                for (int q = elementUngappedAlignment.qStart; q <= elementUngappedAlignment.qEnd; q++) {
                    char queryLetter = querySequence[q] & static_cast<unsigned char>(~0x20);
                    char elementLetter = elementSequence[elementUngappedAlignment.tStart + (q - elementUngappedAlignment.qStart)] & static_cast<unsigned char>(~0x20);
                    elementIdenticalCount += (queryLetter == elementLetter) ? 1 : 0;
                }
            }
            float elementSeqId = Util::computeSeqId(par.seqIdMode, elementIdenticalCount, query.L, elementLength, elementUngappedAlignment.alnLen);
            bool elementHasSeqId = elementSeqId >= (par.seqIdThr - std::numeric_limits<float>::epsilon());

            if (!(elementHasAlnLen && elementHasCoverage && elementHasSeqId && elementHasEvalue)) {
                // 3. gapped alignment
                if (memberChecks.swipeTargets != NULL) {
                    int seedQuery, seedTarget;
                    if (findMatchSeed(querySequence, elementSequence, elementUngappedAlignment, seedQuery, seedTarget)) {
                        // key = position in extendedMemberChecks
                        memberChecks.swipeTargets->addTarget(query, blockAligner.getQueryCompBias(), element, memberChecks.extendedMemberChecks.size(), seedQuery, seedTarget);
                    }
                    memberChecks.extendedMemberChecks.push_back(g);
                    memberChecks.gappedMembers.push_back(i);
                    continue;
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
                Matcher::result_t res_element = matcher.getSWResult(&element, static_cast<int>(elementDiagonal), false, par.covMode, par.covThr, par.evalThr,
                                                                    swMode, par.seqIdMode, false, false, NULL, elementUngappedAlignment.score >= UCHAR_MAX);
                if (Alignment::checkCriteria(res_element, false, par.evalThr, par.seqIdThr, par.alnLenThr, par.covMode, par.covThr) == false) {
                    check.isPassing = false;
                    break;
                }
                if (withRecords) {
                    appendAlignmentResult(check.records[i], alnLineBuffer, res_element, par.addBacktrace);
                }
            } else if (withRecords) {
                std::string elementBacktrace = par.addBacktrace ? std::string(elementUngappedAlignment.alnLen, 'M') : std::string();
                Matcher::result_t elementResult(elementKey, elementUngappedAlignment.bitScore, elementUngappedAlignment.qcov,
                    elementUngappedAlignment.tcov, elementSeqId, elementUngappedAlignment.eval, elementUngappedAlignment.alnLen,
                    elementUngappedAlignment.qStart, elementUngappedAlignment.qEnd, query.L,
                    elementUngappedAlignment.tStart, elementUngappedAlignment.tEnd, elementLength, elementBacktrace);
                appendAlignmentResult(check.records[i], alnLineBuffer, elementResult, par.addBacktrace);
            }
        }
        check.nextMember = batchEnd;
    }
    return hasOpenCheck;
}

void alignClusterMembers(const Parameters &par, BlockAligner &blockAligner, Matcher &matcher, bool &matcherInitialized, Sequence &query, Sequence &element,
                         DBReader<DBKeyType> *cluSeqDbr, unsigned int swMode, unsigned int threadIdx, bool withRecords, char *alnLineBuffer,
                         MemberChecks &memberChecks) {
    SwipeBatch *swipeMembers = memberChecks.swipeMembers;
    prepareMemberChecks(par, query, cluSeqDbr, withRecords, memberChecks, 0, memberChecks.checkCount);
    for (size_t batchSize = 1; ; batchSize *= (swipeMembers != NULL) ? 2 : 1) {
        if (swipeMembers != NULL) {
            swipeMembers->clear();
            memberChecks.gappedMemberChecks.clear();
        }
        if (alignNextMembers(par, blockAligner, matcher, matcherInitialized, query, element, cluSeqDbr, swMode, threadIdx, withRecords, alnLineBuffer, memberChecks,
                             0, memberChecks.checkCount, batchSize) == false) {
            break;
        }
        if (swipeMembers != NULL && swipeMembers->gapped.empty() == false) {
            alignMembersSwipe(par, matcher, matcherInitialized, memberChecks, query, element, cluSeqDbr, swMode, threadIdx, withRecords, alnLineBuffer);
        }
    }
}

static bool alignTargetMembers(const Parameters &par, BlockAligner &blockAligner, Matcher &matcher, bool &matcherInitialized, Sequence &query, Sequence &element,
                               DBReader<DBKeyType> *cluDbr, DBReader<DBKeyType> *cluSeqDbr, DBKeyType targetKey, size_t targetId, short startDiagonal,
                               unsigned int swMode, unsigned int threadIdx, std::string *pendingMemberAln, char *alnLineBuffer, MemberChecks &memberChecks) {
    if (memberChecks.isMemberCheckDeferred == false) {
        memberChecks.checkCount = 0;
    }
    MemberCheck &check = memberChecks.addCheck(targetId, startDiagonal);
    getClusterMembers(cluDbr, targetKey, threadIdx, check.memberKeys);
    if (pendingMemberAln != NULL) {
        pendingMemberAln->clear();
    }
    if (memberChecks.isMemberCheckDeferred) {
        return true;
    }
    alignClusterMembers(par, blockAligner, matcher, matcherInitialized, query, element, cluSeqDbr, swMode, threadIdx, pendingMemberAln != NULL, alnLineBuffer, memberChecks);
    if (check.isPassing && pendingMemberAln != NULL) {
        for (size_t r = 0; r < check.records.size(); r++) {
            *pendingMemberAln += check.records[r];
        }
    }
    return check.isPassing;
}

// the best diagonal of a mapped target in DIAGONAL_MODE_UNGAPPED, false if no diagonal can cover it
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

UngappedLanes::UngappedLanes(const Parameters &par, const AlignmentScoring &scoring, BlockAligner &blockAligner, Sequence &query, size_t maxSeqLen)
    : par(par), blockAligner(blockAligner), query(query), targets(), count(0), end(0) {
    if (scoring.isNucleotide == false) {
        for (int i = 0; i < BlockAligner::UNGAPPED_LANES; i++) {
            targets[i] = new Sequence(maxSeqLen, scoring.seqType, scoring.subMat, 0, false, par.compBiasCorrection);
        }
    }
}

UngappedLanes::~UngappedLanes() {
    for (int i = 0; i < BlockAligner::UNGAPPED_LANES; i++) {
        delete targets[i];
    }
}

void UngappedLanes::add(size_t index, size_t id, DBKeyType key, const char *data, size_t length, int diagonal) {
    alignmentTrace = { AlignmentTrace::UNGAPPED, query.getDbKey(), query.L, key, static_cast<int>(length) };
    if (Util::canBeCovered(par.covThr, par.covMode, query.L, length) == false) {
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
    blockAligner.ungappedAlignTargets(targets, diagonals, count, results);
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

static bool isTargetAssigned(const ClusterAssignment *assignedCluster, size_t targetId) {
    return assignedCluster != NULL && loadAssignedCluster(assignedCluster, targetId) != DB_LOCAL_ID_INVALID;
}

bool alignTarget(const Parameters &par, BlockAligner &blockAligner, bool &blockAlignerInitialized, Sequence &query, Sequence &target,
                 const AlignmentScoring &scoring, int &diagonal, const ClusterAssignment *assignedCluster, size_t targetId, Matcher::result_t *result,
                 SwipeTargets *swipeTargets, std::vector<SwipeSeed> *swipeSeeds, bool isExactDiagonal, const BlockAligner::UngappedAln_res *ungappedResult) {
    const char *querySequence = query.getSeqData();
    const char *targetSequence = target.getSeqData();
    alignmentTrace = { AlignmentTrace::UNGAPPED, query.getDbKey(), query.L, target.getDbKey(), target.L };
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

    bool hasEvalue = (ungappedAlignment.eval <= par.evalThr);
    bool hasAlnLen = (ungappedAlignment.alnLen >= par.alnLenThr);
    bool hasCoverage = Util::hasCoverage(par.covThr, par.covMode, ungappedAlignment.qcov, ungappedAlignment.tcov);
    float seqId = 0;

    if (hasEvalue) {
        int identicalCount = 0;
        for (int q = ungappedAlignment.qStart; q <= ungappedAlignment.qEnd; q++) {
            char queryLetter = querySequence[q] & static_cast<unsigned char>(~0x20);
            char targetLetter = targetSequence[ungappedAlignment.tStart + (q - ungappedAlignment.qStart)] & static_cast<unsigned char>(~0x20);
            identicalCount += (queryLetter == targetLetter) ? 1 : 0;
        }
        seqId = Util::computeSeqId(par.seqIdMode, identicalCount, query.L, target.L, ungappedAlignment.alnLen);
    }

    bool hasSeqId = seqId >= (par.seqIdThr - std::numeric_limits<float>::epsilon());
    if (isTargetAssigned(assignedCluster, targetId)) {
        return false;
    }

    if (hasAlnLen && hasCoverage && hasSeqId && hasEvalue) {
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

    std::string gappedBacktrace;
    if (blockAlignerInitialized == false) {
        blockAligner.initQuery(&query);
        blockAlignerInitialized = true;
    }
    alignmentTrace.stage = AlignmentTrace::GAPPED;
    s_align gappedAlignment = blockAligner.bandedalign(&target, seedQuery, seedTarget,
                                                       gappedBacktrace, scoring.xDrop, par.covThr, par.covMode);
    // bandedalign failed
    if (gappedAlignment.evalue < 0 || gappedBacktrace.empty()) {
        return false;
    }
    unsigned int gappedAlnLength = gappedBacktrace.size();
    double gappedSeqId = Util::computeSeqId(par.seqIdMode, gappedAlignment.identicalAACnt,
                                           query.L, target.L, gappedAlnLength);
    Matcher::result_t gappedResult = Matcher::result_t(
        target.getDbKey(), gappedAlignment.score1, gappedAlignment.qCov, gappedAlignment.tCov,
        gappedSeqId, gappedAlignment.evalue, gappedAlnLength,
        gappedAlignment.qStartPos1, gappedAlignment.qEndPos1, query.L,
        gappedAlignment.dbStartPos1, gappedAlignment.dbEndPos1, target.L, gappedBacktrace
    );
    if (Alignment::checkCriteria(gappedResult, false, par.evalThr, par.seqIdThr,
                                 par.alnLenThr, par.covMode, par.covThr) == false) {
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

// a nucleotide target on the reverse complemented rep, its seeds have a negative query position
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

// forward first, a target not accepted forward goes to the reverse complemented rep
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

static void addSetCoverCandidate(const ClusterResult &result) {
    if (result.memberIds.size() > 1) {
        SetCoverCandidate candidate;
        candidate.representativeId = result.representativeId;
        candidate.memberCount = result.memberIds.size();
        candidate.memberOffset = setCoverMemberPool.size();
        setCoverMemberPool.insert(setCoverMemberPool.end(), result.memberIds.begin(), result.memberIds.end());
        setCoverLiveMemberCount += candidate.memberCount;
        setCoverCandidates.push_back(candidate);
        std::push_heap(setCoverCandidates.begin(), setCoverCandidates.end(), setCoverComparator);
    }
}

void clusterThreadFuncSetcover(ClusterAssignment* assignedCluster) {
    std::vector<ClusterResult> completeSets;
    std::unique_lock<std::mutex> lock(clusterMutex);
    while (true) {
        // move the results in order, defer sets with extensions left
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

        // workers finish sets that may beat every set to come
        finishBound = (currentProcessPosition == clusterResultCount) ? 0 : currentPrefSize;
        if (hasSetsToFinish == false && deferredSets.size() > finishBound + 1) {
            hasSetsToFinish = true;
            finishCondition.notify_all();
        }
        while (unfinishedSetCounts.empty() == false && unfinishedSetCounts.back() == 0) {
            unfinishedSetCounts.pop_back();
        }
        size_t maxSetSize = std::max(finishBound, unfinishedSetCounts.empty() ? 0 : unfinishedSetCounts.size() - 1);

        // assign the sets that are surely the largest
        lock.unlock();
        for (const ClusterResult &result : completeSets) {
            addSetCoverCandidate(result);
        }
        completeSets.clear();
        assignSetCoverCandidates(setCoverCandidates, setCoverMemberPool, setCoverLiveMemberCount, maxSetSize, assignedCluster);
        compactSetCoverMemberPool(setCoverCandidates, setCoverMemberPool, setCoverLiveMemberCount);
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

int doAlign2clust(Parameters &par, DBWriter &resultWriter, DBReader<DBKeyType> &alnDbr, DBWriter *alnWriter) {
    DBReader<DBKeyType> *seqDbr = new DBReader<DBKeyType>(
        par.db1.c_str(), par.db1Index.c_str(), par.threads, 
        DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_INDEX
    );
    seqDbr->open(DBReader<DBKeyType>::NOSORT);
 
    DBReader<DBKeyType> *cluDbr = NULL;
    DBReader<DBKeyType> *cluSeqDbr = NULL;
    if (par.filterCluDBFile.empty() == false) {
        std::string cluIndex = par.filterCluDBFile + ".index";
        cluDbr = new DBReader<DBKeyType>(
            par.filterCluDBFile.c_str(), cluIndex.c_str(), par.threads, 
            DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_INDEX
        );
        cluDbr->open(DBReader<DBKeyType>::NOSORT);

        std::string cluSeqIndex = par.filterSeqDBFile + ".index";
        cluSeqDbr = new DBReader<DBKeyType>(
            par.filterSeqDBFile.c_str(), cluSeqIndex.c_str(), par.threads, 
            DBReader<DBKeyType>::USE_DATA | DBReader<DBKeyType>::USE_INDEX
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
    } else if (mode == Parameters::GREEDY || mode == Parameters::GREEDY_MEM) {
        clusterThreadFunc = clusterThreadFuncGreedy;
        Debug(Debug::INFO) << "Using GREEDY clustering mode\n";
    } else {
        Debug(Debug::ERROR) << "MMseqs2 align2clust doesn't support clustering mode: " << mode << "\n";
        delete[] assignedCluster;
        seqDbr->close();
        delete seqDbr;
        return EXIT_FAILURE;
    }

    // NOSORT: id of a key = number of keys before it
    size_t keyWords = ((dbSize > 0) ? seqDbr->getDbKey(dbSize - 1) : 0) / 64 + 1;
    KeyBits *keyBits = NULL;
    if (keyWords * sizeof(KeyBits) <= dbSize * sizeof(ClusterAssignment)) {
        keyBits = new(std::nothrow) KeyBits[keyWords];
        Util::checkAllocation(keyBits, "Can not allocate keyBits memory in Align2Clust");
        memset(keyBits, 0, sizeof(KeyBits) * keyWords);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < dbSize; i++) {
            size_t key = seqDbr->getDbKey(i);
            __sync_fetch_and_or(&keyBits[key / 64].keyMask, 1ull << (key % 64));
        }
        for (size_t i = 0, keyCount = 0; i < keyWords; i++) {
            keyBits[i].keysBefore = keyCount;
            keyCount += __builtin_popcountll(keyBits[i].keyMask);
        }
    }
    const auto getSeqId = [&](DBKeyType key) {
        if (keyBits == NULL) {
            return seqDbr->getId(key);
        }
        return keyBits[key / 64].keysBefore + __builtin_popcountll(keyBits[key / 64].keyMask & ((1ull << (key % 64)) - 1));
    };

    const bool isSwipeEnabled = par.align2clustAlignerMode != Parameters::ALIGNER_MODE_FARRAR && scoring.alignerGapOpen >= scoring.gapExtend;
    // the alignment lines of a rep are written once with its result, so its extensions are not deferred
    const bool isDeferring = mode == Parameters::SET_COVER && isSwipeEnabled && cluDbr == NULL && alnWriter == NULL;
    size_t align2clustResultCount = (mode == Parameters::SET_COVER) ? dbSize : alnDbr.getSize();
    size_t deferredLimit = 0;
    size_t db_maxseqlen = seqDbr->getMaxSeqLen();
    if (cluSeqDbr != NULL) {
        db_maxseqlen = std::max(db_maxseqlen, cluSeqDbr->getMaxSeqLen());
    }
    size_t memoryLimit = Util::computeMemory(par.splitMemoryLimit);
    size_t resultSize = sizeof(ClusterResult) + (par.maxResListLen + 1) * (sizeof(DBLocalId) + (isDeferring ? sizeof(SwipeSeed) : 0));
    // the SWIPE queues of all threads
    size_t swipeQueueReps = static_cast<size_t>(par.threads) * SwipeExtender::LANES * SwipeExtender::LANES;
    size_t fixedMemory = dbSize * sizeof(ClusterAssignment) + ((keyBits != NULL) ? keyWords * sizeof(KeyBits) : 0) + swipeQueueReps * resultSize;
    if (mode == Parameters::SET_COVER) {
        fixedMemory += dbSize * sizeof(PrefInfo);
    }
    // lengthOrder, assignment and the sequence copies of the SWIPE queues
    size_t alignMemory = fixedMemory + dbSize * (sizeof(DBLocalId) + sizeof(std::pair<DBKeyType, DBKeyType>)) + swipeQueueReps * 5 * db_maxseqlen;
    size_t freeMemory = memoryLimit - std::min(memoryLimit, alignMemory);
    size_t sequenceBytes = seqDbr->getTotalDataSize();
    if (cluDbr != NULL) {
        // round 2 also maps the member sequences, input_rep links the source data file
        struct stat seqStat, cluSeqStat;
        bool isSameFile = FileUtil::statSharedFile(seqDbr->getDataFileNames()[0], &seqStat) && FileUtil::statSharedFile(cluSeqDbr->getDataFileNames()[0], &cluSeqStat)
                          && seqStat.st_dev == cluSeqStat.st_dev && seqStat.st_ino == cluSeqStat.st_ino;
        sequenceBytes += cluDbr->getTotalDataSize() + (isSameFile ? 0 : cluSeqDbr->getTotalDataSize());
    }
    const bool isPrefBatched = alnDbr.isCompressed() == DBReader<DBKeyType>::UNCOMPRESSED && par.preloadMode != Parameters::PRELOAD_MODE_MMAP
                               && par.preloadMode != Parameters::PRELOAD_MODE_MMAP_TOUCH;
    const size_t prefBufferSize = isPrefBatched ? 1024 * 1024 * 1024 : 0;
    Debug(Debug::INFO) << "Prefilter " << MMseqsNode::formatBytes(alnDbr.getTotalDataSize()) << (isPrefBatched ? " read in windows of " + MMseqsNode::formatBytes(prefBufferSize) : " mapped")
                       << " (sequences " << MMseqsNode::formatBytes(sequenceBytes) << ", free memory " << MMseqsNode::formatBytes(freeMemory) << ")\n";
    if (par.preloadMode == Parameters::PRELOAD_MODE_MMAP_TOUCH) {
        seqDbr->readMmapedDataInMemory();
    }
    // a window fills the SWIPE queue of every thread, and the ring holds all queued reps
    size_t reorderCapacityChosen = computeReorderCapacity(memoryLimit, isPrefBatched ? alignMemory + sequenceBytes + 2 * prefBufferSize : fixedMemory, resultSize, align2clustResultCount,
                                                          isPrefBatched ? swipeQueueReps : 1, isDeferring, deferredLimit);
    {
        std::lock_guard<std::mutex> lock(clusterMutex);
        reorderCapacity = reorderCapacityChosen;
        reorderSlots.clear();
        reorderSlots.resize(reorderCapacity);
        reorderFilled = std::vector<std::atomic<unsigned char>>(reorderCapacity);
        setCoverCandidates.clear();
        setCoverCandidates.shrink_to_fit();
        setCoverMemberPool.clear();
        setCoverMemberPool.shrink_to_fit();
        setCoverLiveMemberCount = 0;
        clusterResultCount = align2clustResultCount;
        deferredSets.clear();
        unfinishedSetCounts.clear();
        hasSetsToFinish = false;
        finishedSets.clear();
        areSetsFinished = false;
        deferredSetBytes = 0;
        deferredSetLimit = deferredLimit;
        currentProcessPosition = 0;
        currentPrefSize = 0;
        allCalculationsDone = false;
    }

    std::thread clusterThread(clusterThreadFunc, assignedCluster);
    
    Timer timer;
    timer.reset();
    PrefInfo *prefRepSizePair = NULL;
    DBLocalId *lengthOrder = NULL;
    if (mode != Parameters::SET_COVER) {
        bool alreadyDescending = true;
        for (size_t i = 1; i < dbSize; i++) {
            if (seqDbr->getSeqLen(i) > seqDbr->getSeqLen(i - 1)) {
                alreadyDescending = false;
                break;
            }
        }
        if (alreadyDescending == false) {
            lengthOrder = new(std::nothrow) DBLocalId[dbSize];
            Util::checkAllocation(lengthOrder, "Can not allocate lengthOrder memory in align2clust");
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < dbSize; i++) {
                lengthOrder[i] = static_cast<DBLocalId>(i);
            }
            SORT_PARALLEL(lengthOrder, lengthOrder + dbSize,
                          [seqDbr](DBLocalId first, DBLocalId second) {
                              size_t firstLen = seqDbr->getSeqLen(first);
                              size_t secondLen = seqDbr->getSeqLen(second);
                              if (firstLen != secondLen) {
                                  return firstLen > secondLen;
                              }
                              return first < second;
                          });
        }
        Debug(Debug::INFO) << "Length order: " << (lengthOrder == NULL ? "db is already descending" : "built")
                           << " (" << timer.lap() << ")\n";
    }
    
    if (mode == Parameters::SET_COVER) {
        prefRepSizePair = new(std::nothrow) PrefInfo[dbSize];
        Util::checkAllocation(prefRepSizePair, "Can not allocate prefRepSizePair memory in ClusteringAlgorithms::execute");
        
#pragma omp parallel
        {
            int thread_idx = 0;
#ifdef OPENMP
            thread_idx = omp_get_thread_num();
#endif
#pragma omp for schedule(dynamic, 1000)
            for (size_t i = 0; i < seqDbr->getSize(); i++) {
                DBKeyType clusterId = seqDbr->getDbKey(i);
                size_t alnId = alnDbr.getId(clusterId);
                const char *data = alnDbr.getData(alnId, thread_idx);
                size_t dataSize = alnDbr.getEntryLen(alnId);
                prefRepSizePair[i].id = seqDbr->getId(clusterId);
                prefRepSizePair[i].len = static_cast<DBLocalId>(seqDbr->getSeqLen(prefRepSizePair[i].id));
                prefRepSizePair[i].size = (*data == '\0') ? 1 : Util::countLines(data, dataSize);
                // a target on both strands has a reverse line after its forward line
                DBKeyType prevKey = DB_KEY_INVALID;
                for (char *line = (char *) data; reversePrefilterResult && *line != '\0'; line = Util::skipLine(line)) {
                    DBKeyType key = Util::fast_atoi<DBKeyType>(line);
                    prefRepSizePair[i].size -= (key == prevKey);
                    prevKey = key;
                }
            }
        }
        SORT_PARALLEL(prefRepSizePair, prefRepSizePair + dbSize, PrefInfo::compareBySizeLengthAndId);
    }

    timer.reset();

    size_t endRange = (mode == Parameters::SET_COVER) ? dbSize : alnDbr.getSize();
    unsigned int swMode = Alignment::initSWMode(par.alignmentMode, par.covThr, par.seqIdThr);
    Debug::Progress progress(endRange);
    // a window of positions whose prefilter entries were read, the next one is read meanwhile
    size_t windowEnd = isPrefBatched ? 0 : endRange;
    size_t nextWindowEnd = 0;
    std::vector<DBKeyType> nextWindowIds;
    const size_t pageSize = Util::getPageSize();
    if (isPrefBatched) {
        alnDbr.openBatchReader();
    }
#pragma omp parallel
    {
        unsigned int threadIdx = 0;
#ifdef OPENMP
        threadIdx = (unsigned int) omp_get_thread_num();
#endif
        alignmentThread = threadIdx;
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
        // reverse hits align the reverse complement of the rep, as in upstream align
        NucleotideAligners *nucleotideAligners = scoring.isNucleotide ? new NucleotideAligners(par, scoring, db_maxseqlen, 2) : NULL;
        std::vector<std::pair<size_t, hit_t>> targetsWithDiagonal;
        targetsWithDiagonal.reserve(1000);
        UngappedLanes ungappedLanes(par, scoring, blockAligner, query, db_maxseqlen);
        SwipeBatch swipeMembers(par, scoring, db_maxseqlen);
        SwipeTargets swipeTargets(scoring);
        SwipeTargets memberTargets(scoring);
        MemberChecks memberChecks(isSwipeEnabled ? &swipeMembers : NULL, isSwipeEnabled && cluDbr != NULL, isSwipeEnabled ? &memberTargets : NULL, nucleotideAligners);
        std::vector<ClusterPair> swipePairs;
        std::vector<Matcher::result_t> swipeResults;
        std::vector<size_t> repMemberCheckOffsets;
        std::vector<DBKeyType> repKeys;
        std::vector<size_t> repResults;
        std::string querySeqBuffer;
        querySeqBuffer.reserve(db_maxseqlen + 1);
        std::string targetSeqBuffer;

        // reps sharing the lanes, in loop order
        std::vector<ClusterResult> pendingResults;
        std::vector<std::pair<size_t, unsigned short>> acceptedTargets;
        std::vector<size_t> acceptedTargetOffsets(1, 0);
        bool matcherInitialized = false;
        const auto mapRep = [&](Sequence &rep, BlockAligner &aligner, DBKeyType repKey) {
            size_t repId = getSeqId(repKey);
            querySeqBuffer.assign(seqDbr->getData(repId, threadIdx), seqDbr->getSeqLen(repId));
            rep.mapSequence(repId, repKey, querySeqBuffer.c_str(), querySeqBuffer.size());
            aligner.setQuery(&rep);
        };

        const bool includeAlignFiles = (alnWriter != NULL);
        std::string alnResultBuffer;
        Matcher::result_t targetResult;
        std::string pendingMemberAln;
        std::vector<std::string> pendingAln;
        // SWIPE lines of the rep follow its other lines, so that their order does not depend on the queue
        std::string swipeAln;
        std::vector<std::string> acceptedTargetAln;
        std::vector<char> alnLineBuffer;
        if (includeAlignFiles) {
            alnLineBuffer.resize(1024 + 32768 * 4);
        }

        const auto alignPendingResults = [&](bool isFinishing) {
            swipePairs.clear();
            swipeResults.clear();
            alignTargetsSwipe(par, swipeTargets, [&](DBKeyType key) { return loadAssignedCluster(assignedCluster, getSeqId(key)) != DB_LOCAL_ID_INVALID; }, swipePairs,
                              includeAlignFiles ? &swipeResults : NULL);
            swipeTargets.clearTargets();
            repMemberCheckOffsets.assign(1, 0);
            repKeys.clear();
            repResults.clear();
            for (size_t r = 0, p = 0; r < pendingResults.size(); r++) {
                ClusterResult &result = pendingResults[r];
                DBKeyType repKey = seqDbr->getDbKey(result.representativeId);
                for (size_t a = acceptedTargetOffsets[r]; a < acceptedTargetOffsets[r + 1]; a++) {
                    size_t targetId = acceptedTargets[a].first;
                    alignTargetMembers(par, blockAligner, matcher, matcherInitialized, query, element, cluDbr, cluSeqDbr, seqDbr->getDbKey(targetId), targetId,
                                       acceptedTargets[a].second, swMode, threadIdx, NULL, NULL, memberChecks);
                    if (includeAlignFiles) {
                        memberChecks.checks[memberChecks.checkCount - 1].targetRecord.swap(acceptedTargetAln[a]);
                    }
                }
                for (; p < swipePairs.size() && swipePairs[p].repKey == repKey; p++) {
                    size_t targetId = getSeqId(swipePairs[p].memberKey);
                    if (cluDbr == NULL || alignTargetMembers(par, blockAligner, matcher, matcherInitialized, query, element, cluDbr, cluSeqDbr, swipePairs[p].memberKey, targetId,
                                                             0, swMode, threadIdx, NULL, NULL, memberChecks)) {
                        result.memberIds.push_back(targetId);
                    }
                    if (includeAlignFiles) {
                        appendAlignmentResult((cluDbr == NULL) ? pendingAln[r] : memberChecks.checks[memberChecks.checkCount - 1].targetRecord, alnLineBuffer.data(),
                                              swipeResults[p], par.addBacktrace);
                    }
                }
                if (memberChecks.isMemberCheckDeferred && memberChecks.checkCount > repMemberCheckOffsets.back()) {
                    repMemberCheckOffsets.push_back(memberChecks.checkCount);
                    repKeys.push_back(repKey);
                    repResults.push_back(r);
                }
            }
            if (repKeys.empty() == false) {
                alignMemberChecksSwipe(par, blockAligner, matcher, query, element, cluSeqDbr, swMode, threadIdx, memberChecks, repMemberCheckOffsets, repKeys, mapRep,
                                       includeAlignFiles, alnLineBuffer.data());
                for (size_t rep = 0; rep < repKeys.size(); rep++) {
                    std::vector<DBLocalId> &memberIds = pendingResults[repResults[rep]].memberIds;
                    // checks follow the target order in memberIds
                    size_t g = repMemberCheckOffsets[rep];
                    size_t valid = 0;
                    for (DBLocalId memberId : memberIds) {
                        if (g < repMemberCheckOffsets[rep + 1] && memberChecks.checks[g].targetId == memberId && memberChecks.checks[g++].isPassing == false) {
                            continue;
                        }
                        memberIds[valid++] = memberId;
                    }
                    memberIds.resize(valid);
                    for (g = repMemberCheckOffsets[rep]; includeAlignFiles && g < repMemberCheckOffsets[rep + 1]; g++) {
                        const MemberCheck &check = memberChecks.checks[g];
                        if (check.isPassing) {
                            pendingAln[repResults[rep]] += check.targetRecord;
                            for (const std::string &record : check.records) {
                                pendingAln[repResults[rep]] += record;
                            }
                        }
                    }
                }
                memberChecks.checkCount = 0;
            }
            // a nucleotide target can pass on both strands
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
                        finishedSets.push_back(std::move(pendingResults[r]));
                    }
                }
                clusterCondition.notify_one();
            } else {
                for (size_t r = 0; r < pendingResults.size(); r++) {
                    pushClusterResult(std::move(pendingResults[r]));
                }
            }
            pendingResults.clear();
            pendingAln.clear();
            acceptedTargets.clear();
            acceptedTargetAln.clear();
            acceptedTargetOffsets.assign(1, 0);
        };

        // align the largest sets above finishBound
        const auto finishSets = [&]() {
            {
                std::lock_guard<std::mutex> lock(clusterMutex);
                for (size_t targets = 0; deferredSets.size() > finishBound + 1 && targets < SwipeExtender::LANES * SwipeExtender::LANES;) {
                    size_t bound = deferredSets.size() - 1;
                    std::vector<ClusterResult> &sets = deferredSets[bound];
                    if (sets.empty()) {
                        deferredSets.pop_back();
                        continue;
                    }
                    ClusterResult &result = sets.back();
                    result.prefSize = bound;
                    deferredSetBytes -= getDeferredSetBytes(result);
                    // return sets of assigned reps empty, the cluster thread counts them
                    if (loadAssignedCluster(assignedCluster, result.representativeId) != DB_LOCAL_ID_INVALID) {
                        result.memberIds.clear();
                        finishedSets.push_back(std::move(result));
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
                    nucleotideAligners->mapQuery(query, blockAligner);
                }
                swipeTargets.startRep(repKey);
                for (const SwipeSeed &seed : result.swipeSeeds) {
                    if (loadAssignedCluster(assignedCluster, seed.targetId) == DB_LOCAL_ID_INVALID) {
                        const char *targetSequence = seqDbr->getData(seed.targetId, threadIdx);
                        size_t targetLength = seqDbr->getSeqLen(seed.targetId);
                        if (nucleotideAligners != NULL) {
                            copyNucleotides(scoring.subMat, targetSequence, targetLength, false, targetSeqBuffer);
                            targetSequence = targetSeqBuffer.c_str();
                        }
                        target.mapSequence(seed.targetId, seqDbr->getDbKey(seed.targetId), targetSequence, targetLength);
                        addSeedTarget(swipeTargets, nucleotideAligners, query, blockAligner, target, target.getDbKey(), seed);
                    }
                }
                acceptedTargetOffsets.push_back(acceptedTargets.size());
            }
            alignPendingResults(true);
        };

        size_t windowBegin = 0;
        while (windowBegin < endRange) {
            // the first pass only starts reading the first window
            if (isPrefBatched) {
                if (threadIdx == 0) {
                    windowEnd = nextWindowEnd;
                    alnDbr.loadData(nextWindowIds);
                }
#pragma omp barrier
                // a rep assigned now stays assigned and is skipped before its entry is read
                if (threadIdx == 0 && windowEnd < endRange) {
                    nextWindowIds.clear();
                    size_t windowBytes = 0;
                    for (nextWindowEnd = windowEnd; nextWindowEnd < endRange; nextWindowEnd++) {
                        size_t rep = (mode == Parameters::SET_COVER) ? prefRepSizePair[nextWindowEnd].id : ((lengthOrder != NULL) ? lengthOrder[nextWindowEnd] : nextWindowEnd);
                        if (loadAssignedCluster(assignedCluster, rep) != DB_LOCAL_ID_INVALID) {
                            continue;
                        }
                        size_t alnId = alnDbr.getId(seqDbr->getDbKey(rep));
                        // a read rounds an entry out to pages
                        size_t entryBytes = alnDbr.getEntryLen(alnId) + 2 * pageSize;
                        if (nextWindowIds.size() >= swipeQueueReps && windowBytes + entryBytes > prefBufferSize) {
                            break;
                        }
                        windowBytes += entryBytes;
                        nextWindowIds.push_back(alnId);
                    }
                    SORT_SERIAL(nextWindowIds.begin(), nextWindowIds.end());
                    alnDbr.prefetchData(nextWindowIds);
                }
            }
#pragma omp for schedule(dynamic, 1) nowait
            for (size_t i = windowBegin; i < windowEnd; i++) {
                progress.updateProgress();
                if (swipeTargets.targetKeys.empty() || swipeTargets.targetKeys.size() + acceptedTargets.size() + pendingResults.size() >= SwipeExtender::LANES * SwipeExtender::LANES) {
                    alignPendingResults(false);
                }
                ClusterResult clusterResult;
                clusterResult.sequenceIdx = i;
                targetsWithDiagonal.clear();
                if (includeAlignFiles) {
                    alnResultBuffer.clear();
                }

                size_t representativeId;
                DBKeyType queryKey;

                if (mode == Parameters::SET_COVER) {
                    representativeId = prefRepSizePair[i].id;
                    queryKey = seqDbr->getDbKey(representativeId);
                    clusterResult.prefSize = prefRepSizePair[i].size;
                } else {
                    representativeId = (lengthOrder != NULL) ? lengthOrder[i] : static_cast<DBLocalId>(i);
                    queryKey = seqDbr->getDbKey(representativeId);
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

                size_t alignmentId = alnDbr.getId(queryKey);
                char *alignmentData = alnDbr.getData(alignmentId, threadIdx);
                size_t prefSize = 0;
                DBKeyType prevKey = DB_KEY_INVALID;
                while (*alignmentData != '\0') {
                    hit_t hit = QueryMatcher::parsePrefilterHit(alignmentData);
                    size_t targetId = getSeqId(hit.seqId);
                    if (mode == Parameters::SET_COVER || loadAssignedCluster(assignedCluster, targetId) == DB_LOCAL_ID_INVALID) {
                        targetsWithDiagonal.push_back(std::make_pair(targetId, hit));
                    }
                    alignmentData = Util::skipLine(alignmentData);
                    prefSize += (hit.seqId != prevKey);
                    prevKey = hit.seqId;
                }
                clusterResult.prefSize = prefSize;

                size_t queryId = representativeId;
                size_t queryLength = seqDbr->getSeqLen(queryId);
                // no copy when the only target is the rep itself
                if (targetsWithDiagonal.size() > 1 || (targetsWithDiagonal.empty() == false && targetsWithDiagonal[0].first != queryId)) {
                    if (nucleotideAligners != NULL) {
                        copyNucleotides(scoring.subMat, seqDbr->getData(queryId, threadIdx), queryLength, false, querySeqBuffer);
                    } else {
                        querySeqBuffer.assign(seqDbr->getData(queryId, threadIdx), queryLength);
                    }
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
                // defer extensions while the deferred sets fit their memory
                std::vector<SwipeSeed> *swipeSeeds = (isDeferring && deferredSetBytes <= deferredSetLimit) ? &clusterResult.swipeSeeds : NULL;
                size_t forwardAcceptedTarget = SIZE_MAX;

                for (size_t targetIdx = 0; targetIdx < targetsWithDiagonal.size(); targetIdx++) {
                    if (loadAssignedCluster(assignedCluster, representativeId) != DB_LOCAL_ID_INVALID) {
                        break;
                    }

                    size_t targetId = targetsWithDiagonal[targetIdx].first;
                    DBKeyType targetKey = seqDbr->getDbKey(targetId);

                    bool isIdentity = (queryKey == targetKey);
                    if (isIdentity) {
                        clusterResult.memberIds.push_back(queryId);
                        if (includeAlignFiles) {
                            std::string backtrace = par.addBacktrace ? std::string(queryLength, 'M') : std::string();
                            const char *selfSeq = seqDbr->getData(queryId, threadIdx);
                            unsigned int selfScore = DistanceCalculator::computeSubstitutionDistance(selfSeq, selfSeq, queryLength, scoring.fastMatrix.matrix, true);
                            Matcher::result_t selfResult(queryKey, static_cast<int>(scoring.evaluer.computeBitScore(selfScore) + 0.5), 1.0f, 1.0f, 1.0f, 0.0,
                                queryLength, 0, queryLength - 1, queryLength, 0, queryLength - 1, queryLength, backtrace);
                            appendAlignmentResult(alnResultBuffer, alnLineBuffer.data(), selfResult, par.addBacktrace);
                        }
                        continue;
                    }

                    if (loadAssignedCluster(assignedCluster, targetId) != DB_LOCAL_ID_INVALID) {
                        continue;
                    }
                    const bool isReverse = reversePrefilterResult && targetsWithDiagonal[targetIdx].second.prefScore < 0;
                    // the reverse line of a target on both strands aligns only if its forward line did not pass
                    if (isReverse && targetId == forwardAcceptedTarget) {
                        continue;
                    }

                    int diagonal = targetsWithDiagonal[targetIdx].second.diagonal;
                    // align the queued targets once they fill the lanes, within a rep unless member checks wait
                    if (memberChecks.isMemberCheckDeferred == false && swipeTargets.targetKeys.size() >= SwipeExtender::LANES * SwipeExtender::LANES) {
                        alignPendingResults(false);
                        for (size_t p = 0; p < swipePairs.size(); p++) {
                            if (swipePairs[p].repKey == queryKey) {
                                clusterResult.memberIds.push_back(getSeqId(swipePairs[p].memberKey));
                                if (includeAlignFiles) {
                                    appendAlignmentResult(swipeAln, alnLineBuffer.data(), swipeResults[p], par.addBacktrace);
                                }
                            }
                        }
                    }
                    // amino acid targets are aligned ungapped in lanes of the next targets
                    if (nucleotideAligners == NULL && targetIdx >= ungappedLanes.end) {
                        for (ungappedLanes.clear(targetIdx); ungappedLanes.end < targetsWithDiagonal.size() && ungappedLanes.isFull() == false; ungappedLanes.end++) {
                            size_t laneTargetId = targetsWithDiagonal[ungappedLanes.end].first;
                            if (laneTargetId == queryId || loadAssignedCluster(assignedCluster, laneTargetId) != DB_LOCAL_ID_INVALID) {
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
                        const char *targetSequence = seqDbr->getData(targetId, threadIdx);
                        size_t targetLength = seqDbr->getSeqLen(targetId);
                        if (nucleotideAligners != NULL) {
                            copyNucleotides(scoring.subMat, targetSequence, targetLength, false, targetSeqBuffer);
                            targetSequence = targetSeqBuffer.c_str();
                        }
                        target.mapSequence(targetId, targetKey, targetSequence, targetLength);
                    }
                    // without a prefilter strand, a nucleotide target not accepted forward, queued or not, also goes to the reverse complemented rep
                    bool isAccepted = alignTargetStrands(par, blockAligner, blockAlignerInitialized, nucleotideAligners, query, (laneTarget != NULL) ? *laneTarget : target, scoring,
                                                         diagonal, isReverse == false, isReverse || (nucleotideAligners != NULL && reversePrefilterResult == false),
                                                         assignedCluster, targetId, includeAlignFiles ? &targetResult : NULL, isSwipeEnabled ? &swipeTargets : NULL, swipeSeeds,
                                                         nucleotideAligners != NULL && par.diagonalMode == Parameters::DIAGONAL_MODE_KMER, ungappedResult);
                    if (isReverse == false) {
                        forwardAcceptedTarget = isAccepted ? targetId : SIZE_MAX;
                    }
                    if (isAccepted && memberChecks.isMemberCheckDeferred) {
                        acceptedTargets.push_back(std::make_pair(targetId, diagonal));
                        if (includeAlignFiles) {
                            acceptedTargetAln.emplace_back();
                            appendAlignmentResult(acceptedTargetAln.back(), alnLineBuffer.data(), targetResult, par.addBacktrace);
                        }
                    } else if (isAccepted && cluDbr != NULL) {
                        isAccepted = alignTargetMembers(par, blockAligner, matcher, matcherInitialized, query, element, cluDbr, cluSeqDbr, targetKey, targetId,
                                                        diagonal, swMode, threadIdx, includeAlignFiles ? &pendingMemberAln : NULL, alnLineBuffer.data(), memberChecks);
                    }
                    if (isAccepted) {
                        if (includeAlignFiles && memberChecks.isMemberCheckDeferred == false) {
                            appendAlignmentResult(alnResultBuffer, alnLineBuffer.data(), targetResult, par.addBacktrace);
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
                pendingResults.push_back(std::move(clusterResult));
                acceptedTargetOffsets.push_back(acceptedTargets.size());
                // after the rep, so its result does not wait
                if (isDeferring && hasSetsToFinish) {
                    alignPendingResults(false);
                    finishSets();
                }
            }
            windowBegin = windowEnd;
            if (isPrefBatched) {
                // a thread waiting for ring space may need these results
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

#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < dbSize; ++i) {
        if (loadAssignedCluster(assignedCluster, i) == DB_LOCAL_ID_INVALID) {
            storeAssignedCluster(assignedCluster, i, i);
        }
    }

    if (isPrefBatched) {
        alnDbr.releaseDataPages();
    }
    std::pair<DBKeyType, DBKeyType> *assignment = new std::pair<DBKeyType, DBKeyType>[dbSize];
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < dbSize; i++) {
        assignment[i].first = seqDbr->getDbKey(loadAssignedCluster(assignedCluster, i));
        assignment[i].second = seqDbr->getDbKey(i);
    }
    
    SORT_PARALLEL(assignment, assignment + dbSize);

    size_t clusterCount = (dbSize > 0) ? 1 : 0;
    for (size_t i = 1; i < dbSize; i++) {
        clusterCount += (assignment[i].first != assignment[i - 1].first);
    }

    Debug(Debug::INFO) << "Size of the alignment database: " << dbSize << "\n";
    Debug(Debug::INFO) << "Number of clusters: " << clusterCount << "\n";
    
    writeClustering(&resultWriter, assignment, dbSize);
    
    delete[] assignedCluster;
    delete[] assignment;
    delete[] keyBits;
    if (prefRepSizePair != NULL) {
        delete[] prefRepSizePair;
    }
    delete[] lengthOrder;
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
    installCrashReport();
    Parameters &par = Parameters::getInstance();
    par.parseParameters(argc, argv, command, true, 0, 0);
    if (par.filterCluDBFile.empty() != par.filterSeqDBFile.empty()) {
        Debug(Debug::ERROR)<< "Error: Both filterCluDBFile and filterSeqDBFile should be provided together.\n";
        EXIT(EXIT_FAILURE);
    }
    const int seqDbtype = FileUtil::parseDbType(par.db1.c_str());
    const bool isLinfinity = DBReader<DBKeyType>::getExtendedDbtype(seqDbtype) & Parameters::DBTYPE_EXTENDED_LINFINITY;
    if (isLinfinity) {
        if (par.clusteringMode != Parameters::SET_COVER && par.clusteringMode != Parameters::GREEDY && par.clusteringMode != Parameters::GREEDY_MEM) {
            Debug(Debug::ERROR) << "Align2clust supports only --cluster-mode " << Parameters::SET_COVER << ", " << Parameters::GREEDY << " and " << Parameters::GREEDY_MEM
                                << " for linfinity databases (--createdb-mode " << Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH << ")\n";
            EXIT(EXIT_FAILURE);
        }
        int prefDbtype = FileUtil::parseDbType(par.db2.c_str());
        if (Parameters::isEqualDbtype(prefDbtype, Parameters::DBTYPE_PREFILTER_RES) == false
            || (DBReader<DBKeyType>::getExtendedDbtype(prefDbtype) & Parameters::DBTYPE_EXTENDED_LINFINITY) == 0) {
            Debug(Debug::ERROR) << par.db2 << " is not a linfinity prefilter result (--createdb-mode " << Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH << ")\n";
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
        Debug(Debug::WARNING) << "--s3-tmp is only used with linfinity databases (--createdb-mode " << Parameters::SEQUENCE_SPLIT_MODE_LINFINITY_LENGTH << ")\n";
    }

    Timer timer;
    timer.reset();
    
    DBReader<DBKeyType> alnDbr(par.db2.c_str(), par.db2Index.c_str(), par.threads,
                                  DBReader<DBKeyType>::USE_INDEX | DBReader<DBKeyType>::USE_DATA);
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
