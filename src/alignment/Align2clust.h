#ifndef ALIGN2CLUST_H
#define ALIGN2CLUST_H

#include "Parameters.h"
#include "Matcher.h"
#include "DBReader.h"
#include "SubstitutionMatrix.h"
#include "BlockAligner.h"
#include "SwipeAligner.h"
#include "MMseqsNode.h"
#include "Util.h"
#include <atomic>
#include <string>
#include <vector>

#define MIN_SIZE 32

struct SetCoverCandidate {
    DBLocalId representativeId;
    size_t memberCount;
    size_t memberOffset;

    static bool compareByMemberOffset(const SetCoverCandidate &first, const SetCoverCandidate &second) {
        return first.memberOffset < second.memberOffset;
    }
};

struct SetCoverComparator {
    bool operator()(const SetCoverCandidate& a, const SetCoverCandidate& b) const {
        if (a.memberCount < b.memberCount) {
            return true;
        }
        if (b.memberCount < a.memberCount) {
            return false;
        }
        if (a.representativeId < b.representativeId) {
            return true;
        }
        if (b.representativeId < a.representativeId) {
            return false;
        }
        return false;
    }
};

typedef std::atomic<DBLocalId> ClusterAssignment;

struct AlignmentScoring {
    bool isNucleotide;
    int seqType;
    BaseMatrix *subMat;
    SubstitutionMatrix::FastMatrix fastMatrix;
    SwipeAligner::BiasTable biasTable;
    int gapOpen;
    int gapExtend;
    // the aligners count the first extend in open; nucleotide gaps cost open + k * extend as in ksw2 and the e-value statistics
    int alignerGapOpen;
    float scorePerColThreshold;
    EvalueComputation evaluer;
    // nucleotides: the final X-drop of blastn, 100 bits
    int xDrop;
    // nucleotides as blastn: cells below the X-drop die
    int floorDistance;
    // twice one past the longest gap within the X-drop
    int bandSide;
    // aligner buffers above the thread share are reserved against it
    size_t memoryLimit;
    int threads;

    AlignmentScoring(const Parameters &par, size_t dbResidues, int dbtype);

    ~AlignmentScoring() {
        delete[] fastMatrix.matrix;
        delete[] fastMatrix.matrixData;
        delete subMat;
    }
};

// printed on a crash
struct AlignmentTrace {
    enum Stage { NOT_ALIGNING, UNGAPPED, GAPPED, SWIPE, MEMBER_CHECK };
    Stage stage;
    DBKeyType repKey;
    int repLength;
    DBKeyType targetKey;
    int targetLength;
};
extern thread_local AlignmentTrace alignmentTrace;
extern thread_local int alignmentThread;

// SWIPE member alignments
struct SwipeBatch {
    SwipeAligner aligner;
    EvalueComputation &evaluer;
    bool isQueryInitialized;
    std::vector<unsigned char> sequences;
    std::vector<size_t> offsets;
    std::vector<const unsigned char *> targets;
    std::vector<int> lengths;
    std::vector<int> laneLengths;
    std::vector<int> diagonals;
    std::vector<int> columnEnds;
    std::vector<int> minScores;
    std::vector<s_align> aligns;
    std::vector<std::string> backtraces;
    std::vector<size_t> entries;
    std::vector<size_t> gapped;

    SwipeBatch(const Parameters &par, AlignmentScoring &scoring, size_t maxSeqLen)
        : aligner(scoring.subMat, &scoring.biasTable, maxSeqLen, par.compBiasCorrection, scoring.alignerGapOpen, scoring.gapExtend),
          evaluer(scoring.evaluer), isQueryInitialized(false) {}

    void startRep() {
        isQueryInitialized = false;
    }

    void clear() {
        gapped.clear();
        sequences.clear();
        offsets.clear();
        lengths.clear();
    }

    void release() {
        std::vector<unsigned char>().swap(sequences);
        std::vector<size_t>().swap(offsets);
        std::vector<const unsigned char *>().swap(targets);
        std::vector<int>().swap(lengths);
        std::vector<int>().swap(laneLengths);
        std::vector<int>().swap(diagonals);
        std::vector<int>().swap(columnEnds);
        std::vector<int>().swap(minScores);
        std::vector<s_align>().swap(aligns);
        std::vector<std::string>().swap(backtraces);
        std::vector<size_t>().swap(entries);
        std::vector<size_t>().swap(gapped);
        aligner.release();
    }

    void add(const Sequence &sequence) {
        offsets.push_back(sequences.size());
        sequences.insert(sequences.end(), sequence.numSequence, sequence.numSequence + sequence.L);
        lengths.push_back(sequence.L);
    }

    // start in 16 bit, most members saturate 8 bit
    void select(size_t count) {
        targets.resize(count);
        diagonals.resize(count);
        aligns.resize(count);
        for (size_t i = 0; i < count; i++) {
            targets[i] = sequences.data() + offsets[entries[i]];
            aligns[i].word = 1;
        }
    }

    void setQuery(Sequence &query) {
        if (isQueryInitialized == false) {
            aligner.initQuery(&query);
            isQueryInitialized = true;
        }
    }
};

// SWIPE target extensions
struct SwipeTargets {
    SwipeExtender extender;
    EvalueComputation &evaluer;
    DBKeyType repKey;
    bool isQueryInitialized;
    size_t queryId;
    std::vector<DBKeyType> repKeys;
    std::vector<char> repSeqData;
    std::vector<size_t> repOffsets;
    std::vector<int> repLengths;
    std::vector<bool> repIsReverse;
    std::vector<size_t> queryIds;
    std::vector<unsigned char> sequences;
    std::vector<size_t> offsets;
    std::vector<const unsigned char *> targets;
    std::vector<int> lengths;
    std::vector<s_align> aligns;
    std::string backtraceData;
    std::vector<SwipeExtender::Backtrace> backtraces;
    std::vector<DBKeyType> targetKeys;
    std::vector<char> seqData;
    std::vector<const char *> targetSequences;
    std::vector<int> seedQueries;
    std::vector<int> seedTargets;
    std::vector<s_align> backAligns;
    std::vector<SwipeExtender::Backtrace> backBacktraces;
    std::string gappedBacktrace;
    size_t targetPairs;
    AlignmentTrace firstTarget;
    bool isReverseQueryInitialized;
    size_t reverseQueryId;
    bool isReverse;
    int xDrop;
    int bandSide;

    SwipeTargets(AlignmentScoring &scoring)
        : extender(scoring.subMat, scoring.alignerGapOpen, scoring.gapExtend, scoring.floorDistance, scoring.memoryLimit, scoring.threads),
          evaluer(scoring.evaluer), repKey(0), isQueryInitialized(false), queryId(0), targetPairs(0), isReverseQueryInitialized(false), reverseQueryId(0),
          isReverse(false), xDrop(scoring.xDrop), bandSide(scoring.bandSide) {}

    void addTarget(Sequence &query, const int16_t *queryBias, Sequence &target, DBKeyType targetKey, int seedQuery, int seedTarget) {
        if (targetKeys.empty()) {
            firstTarget = alignmentTrace;
        }
        if (isQueryInitialized == false) {
            queryId = extender.addQuery(&query, queryBias);
            repKeys.push_back(repKey);
            repOffsets.push_back(repSeqData.size());
            const char *queryData = BlockAligner::getIdentityData(&query);
            repSeqData.insert(repSeqData.end(), queryData, queryData + query.L);
            repLengths.push_back(query.L);
            repIsReverse.push_back(isReverse);
            isQueryInitialized = true;
        }
        queryIds.push_back(queryId);
        offsets.push_back(sequences.size());
        sequences.insert(sequences.end(), target.numSequence, target.numSequence + target.L);
        lengths.push_back(target.L);
        targetKeys.push_back(targetKey);
        const char *targetData = BlockAligner::getIdentityData(&target);
        seqData.insert(seqData.end(), targetData, targetData + target.L);
        seedQueries.push_back(seedQuery);
        seedTargets.push_back(seedTarget);
    }

    void clearTargets() {
        extender.clearQueries();
        isQueryInitialized = false;
        isReverseQueryInitialized = false;
        repKeys.clear();
        repSeqData.clear();
        repOffsets.clear();
        repLengths.clear();
        repIsReverse.clear();
        queryIds.clear();
        sequences.clear();
        offsets.clear();
        lengths.clear();
        targetKeys.clear();
        seqData.clear();
        seedQueries.clear();
        seedTargets.clear();
    }

    void release() {
        clearTargets();
        std::vector<DBKeyType>().swap(repKeys);
        std::vector<char>().swap(repSeqData);
        std::vector<size_t>().swap(repOffsets);
        std::vector<int>().swap(repLengths);
        std::vector<bool>().swap(repIsReverse);
        std::vector<size_t>().swap(queryIds);
        std::vector<unsigned char>().swap(sequences);
        std::vector<size_t>().swap(offsets);
        std::vector<const unsigned char *>().swap(targets);
        std::vector<int>().swap(lengths);
        std::vector<s_align>().swap(aligns);
        std::string().swap(backtraceData);
        std::vector<SwipeExtender::Backtrace>().swap(backtraces);
        std::vector<DBKeyType>().swap(targetKeys);
        std::vector<char>().swap(seqData);
        std::vector<const char *>().swap(targetSequences);
        std::vector<int>().swap(seedQueries);
        std::vector<int>().swap(seedTargets);
        std::vector<s_align>().swap(backAligns);
        std::vector<SwipeExtender::Backtrace>().swap(backBacktraces);
        std::string().swap(gappedBacktrace);
        extender.release();
    }

    void startRep(DBKeyType key) {
        repKey = key;
        isQueryInitialized = false;
        isReverseQueryInitialized = false;
    }

    // the reverse complemented rep is a second query of the same rep
    void swapStrand() {
        std::swap(queryId, reverseQueryId);
        std::swap(isQueryInitialized, isReverseQueryInitialized);
        isReverse = !isReverse;
    }
};

struct SwipeSeed {
    DBLocalId targetId;
    int seedQuery;
    int seedTarget;
};

// nucleotides: the reverse complemented rep, and the strand state of the member checks
struct NucleotideAligners {
    Sequence reverseQuery;
    BlockAligner reverseBlockAligner;
    int strandCount;
    bool isReverseQueryMapped;
    bool memberBlockAlignerInitialized;
    bool reverseBlockAlignerInitialized;
    const AlignmentScoring &scoring;
    std::string reverseQuerySeqBuffer;
    std::vector<SwipeSeed> memberSeeds;

    NucleotideAligners(const Parameters &par, AlignmentScoring &scoring, size_t maxSeqLen, int strandCount)
        : reverseQuery(maxSeqLen, Parameters::DBTYPE_NUCLEOTIDES, scoring.subMat, 0, false, par.compBiasCorrection),
          reverseBlockAligner(Parameters::DBTYPE_NUCLEOTIDES, scoring.subMat, &scoring.fastMatrix, &scoring.biasTable,
                              &scoring.evaluer, par.compBiasCorrection, -scoring.alignerGapOpen, -scoring.gapExtend,
                              scoring.memoryLimit, scoring.threads),
          strandCount(strandCount), isReverseQueryMapped(false), memberBlockAlignerInitialized(false), reverseBlockAlignerInitialized(false),
          scoring(scoring) {}

    void startRep() {
        isReverseQueryMapped = false;
        memberBlockAlignerInitialized = false;
        reverseBlockAlignerInitialized = false;
    }

    void mapReverseQuery(Sequence &query);
};

// ungapped alignments of the next targets of a rep at once, in the SIMD lanes of the BlockAligner
struct UngappedLanes {
    const Parameters &par;
    const AlignmentScoring &scoring;
    BlockAligner &blockAligner;
    Sequence &query;
    Sequence *targets[BlockAligner::UNGAPPED_LANES];
    std::string sequences[BlockAligner::UNGAPPED_LANES];
    size_t targetIndices[BlockAligner::UNGAPPED_LANES];
    int diagonals[BlockAligner::UNGAPPED_LANES];
    BlockAligner::UngappedAln_res results[BlockAligner::UNGAPPED_LANES];
    size_t count;
    // target indices below end were added or skipped
    size_t end;

    UngappedLanes(const Parameters &par, const AlignmentScoring &scoring, BlockAligner &blockAligner, Sequence &query, size_t maxSeqLen);
    ~UngappedLanes();

    void clear(size_t index) {
        count = 0;
        end = index;
    }

    bool isFull() const {
        return count == BlockAligner::UNGAPPED_LANES;
    }

    void add(size_t index, size_t id, DBKeyType key, const char *data, size_t length, int diagonal);
    void align();
    // NULL if the target index has no lane
    Sequence *find(size_t index, int &diagonal, const BlockAligner::UngappedAln_res *&result);
};

struct MemberCheck {
    size_t targetId;
    short startDiagonal;
    std::vector<DBKeyType> memberKeys;
    // filled by linfinity
    std::vector<const char *> memberData;
    std::vector<size_t> order;
    std::vector<size_t> memberIds;
    std::vector<int> lengths;
    std::vector<std::string> records;
    std::string targetRecord;
    std::vector<unsigned char> isLaneMember;
    size_t nextMember;
    bool isPassing;
};

struct MemberChecks {
    std::vector<MemberCheck> checks;
    size_t checkCount;
    std::vector<size_t> gappedMemberChecks;
    std::vector<size_t> gappedMemberBatchIndices;
    SwipeBatch *swipeMembers;
    bool isMemberCheckDeferred;
    SwipeTargets *swipeTargets;
    std::vector<size_t> extendedMemberChecks;
    std::vector<size_t> gappedMembers;
    std::vector<ClusterPair> extendedPairs;
    std::vector<Matcher::result_t> extendedResults;
    NucleotideAligners *nucleotideAligners;

    MemberChecks(SwipeBatch *swipeMembers, bool isMemberCheckDeferred, SwipeTargets *swipeTargets = NULL, NucleotideAligners *nucleotideAligners = NULL)
        : checkCount(0), swipeMembers(swipeMembers), isMemberCheckDeferred(isMemberCheckDeferred), swipeTargets(swipeTargets), nucleotideAligners(nucleotideAligners) {}

    MemberCheck &addCheck(size_t targetId, short startDiagonal) {
        if (checkCount == checks.size()) {
            checks.emplace_back();
        }
        MemberCheck &check = checks[checkCount++];
        check.targetId = targetId;
        check.startDiagonal = startDiagonal;
        check.memberKeys.clear();
        check.memberData.clear();
        check.targetRecord.clear();
        check.isLaneMember.clear();
        return check;
    }

    void release() {
        std::vector<MemberCheck>().swap(checks);
        checkCount = 0;
        std::vector<size_t>().swap(gappedMemberChecks);
        std::vector<size_t>().swap(gappedMemberBatchIndices);
        std::vector<size_t>().swap(extendedMemberChecks);
        std::vector<size_t>().swap(gappedMembers);
        std::vector<ClusterPair>().swap(extendedPairs);
        std::vector<Matcher::result_t>().swap(extendedResults);
    }
};

void alignMembersSwipe(const Parameters &par, Matcher &matcher, bool &matcherInitialized, MemberChecks &memberChecks, Sequence &query, Sequence &element,
                       DBReader<DBKeyType> *cluSeqDbr, unsigned int swMode, unsigned int threadIdx, bool withRecords, char *alnLineBuffer);
bool canCoverMember(const Parameters &par, int queryLength, int memberLength);
bool isSwipeLaneMember(size_t position, size_t memberCount);
void prepareMemberChecks(const Parameters &par, Sequence &query, DBReader<DBKeyType> *cluSeqDbr, bool withRecords, MemberChecks &memberChecks, size_t checkBegin, size_t checkEnd);
bool alignNextMembers(const Parameters &par, BlockAligner &blockAligner, Matcher &matcher, bool &matcherInitialized, Sequence &query, Sequence &element,
                      DBReader<DBKeyType> *cluSeqDbr, unsigned int swMode, unsigned int threadIdx, bool withRecords, char *alnLineBuffer, MemberChecks &memberChecks,
                      size_t checkBegin, size_t checkEnd, size_t batchSize);
void alignClusterMembers(const Parameters &par, BlockAligner &blockAligner, Matcher &matcher, bool &matcherInitialized, Sequence &query, Sequence &element,
                         DBReader<DBKeyType> *cluSeqDbr, unsigned int swMode, unsigned int threadIdx, bool withRecords, char *alnLineBuffer,
                         MemberChecks &memberChecks);
bool alignNucleotideMember(const Parameters &par, BlockAligner &blockAligner, NucleotideAligners &nucleotideAligners, Sequence &query, Sequence &element,
                           const MemberCheck &check, size_t i, DBReader<DBKeyType> *cluSeqDbr, unsigned int threadIdx, Matcher::result_t *result,
                           std::vector<SwipeSeed> *memberSeeds);
bool alignTarget(const Parameters &par, BlockAligner &blockAligner, bool &blockAlignerInitialized, Sequence &query, Sequence &target,
                 const AlignmentScoring &scoring, int &diagonal, const ClusterAssignment *assignedCluster, size_t targetId, Matcher::result_t *result,
                 SwipeTargets *swipeTargets, std::vector<SwipeSeed> *swipeSeeds = NULL, bool isExactDiagonal = false,
                 const BlockAligner::UngappedAln_res *ungappedResult = NULL);
bool alignReverseTarget(const Parameters &par, NucleotideAligners &nucleotideAligners, Sequence &query, Sequence &target, const AlignmentScoring &scoring, int &diagonal,
                        const ClusterAssignment *assignedCluster, size_t targetId, Matcher::result_t *result, SwipeTargets *swipeTargets, std::vector<SwipeSeed> *swipeSeeds,
                        bool isExactDiagonal = false);
bool alignTargetStrands(const Parameters &par, BlockAligner &blockAligner, bool &blockAlignerInitialized, NucleotideAligners *nucleotideAligners, Sequence &query, Sequence &target,
                        const AlignmentScoring &scoring, int &diagonal, bool alignForward, bool alignReverse, const ClusterAssignment *assignedCluster, size_t targetId,
                        Matcher::result_t *result, SwipeTargets *swipeTargets, std::vector<SwipeSeed> *swipeSeeds, bool isExactDiagonal = false,
                        const BlockAligner::UngappedAln_res *ungappedResult = NULL);
bool doSwipeExtensionsPass(const Parameters &par, SwipeTargets &swipeTargets, size_t i, Matcher::result_t &result);
int align2clustLinfinity(Parameters &par);

template <typename Assigned>
void alignTargetsSwipe(const Parameters &par, SwipeTargets &swipeTargets, const Assigned &isAssigned, std::vector<ClusterPair> &pairs,
                       std::vector<Matcher::result_t> *results = NULL) {
    int32_t xDrop = swipeTargets.xDrop;
    int bandSide = swipeTargets.bandSide;
    size_t count = 0;
    for (size_t i = 0; i < swipeTargets.targetKeys.size(); i++) {
        if (isAssigned(swipeTargets.repKeys[swipeTargets.queryIds[i]]) || isAssigned(swipeTargets.targetKeys[i])) {
            continue;
        }
        swipeTargets.queryIds[count] = swipeTargets.queryIds[i];
        swipeTargets.offsets[count] = swipeTargets.offsets[i];
        swipeTargets.lengths[count] = swipeTargets.lengths[i];
        swipeTargets.seedQueries[count] = swipeTargets.seedQueries[i];
        swipeTargets.seedTargets[count] = swipeTargets.seedTargets[i];
        swipeTargets.targetKeys[count] = swipeTargets.targetKeys[i];
        count++;
    }
    if (count == 0) {
        return;
    }
    swipeTargets.targets.resize(count);
    swipeTargets.targetSequences.resize(count);
    swipeTargets.aligns.resize(count);
    swipeTargets.backtraceData.clear();
    swipeTargets.backtraces.resize(count);
    for (size_t i = 0; i < count; i++) {
        swipeTargets.targets[i] = swipeTargets.sequences.data() + swipeTargets.offsets[i];
        swipeTargets.targetSequences[i] = swipeTargets.seqData.data() + swipeTargets.offsets[i];
    }
    alignmentTrace = swipeTargets.firstTarget;
    if (alignmentTrace.stage != AlignmentTrace::MEMBER_CHECK) {
        alignmentTrace.stage = AlignmentTrace::SWIPE;
    }
    swipeTargets.extender.extendBanded(count, swipeTargets.queryIds.data(), swipeTargets.targets.data(), swipeTargets.lengths.data(), swipeTargets.seedQueries.data(), swipeTargets.seedTargets.data(), false, xDrop,
                               bandSide, swipeTargets.aligns.data(), swipeTargets.backtraceData, swipeTargets.backtraces.data());
    // keep the targets whose forward extension covers enough
    size_t passed = 0;
    for (size_t i = 0; i < count; i++) {
        const s_align &forward = swipeTargets.aligns[i];
        if (forward.score1 == 0 || Util::hasCoverage(par.covThr, par.covMode, SmithWaterman::computeCov(0, forward.qEndPos1, swipeTargets.repLengths[swipeTargets.queryIds[i]]),
                                                     SmithWaterman::computeCov(0, forward.dbEndPos1, swipeTargets.lengths[i])) == false) {
            continue;
        }
        swipeTargets.queryIds[passed] = swipeTargets.queryIds[i];
        swipeTargets.targets[passed] = swipeTargets.targets[i];
        swipeTargets.lengths[passed] = swipeTargets.lengths[i];
        swipeTargets.seedQueries[passed] = swipeTargets.seedQueries[i];
        swipeTargets.seedTargets[passed] = swipeTargets.seedTargets[i];
        swipeTargets.targetKeys[passed] = swipeTargets.targetKeys[i];
        swipeTargets.targetSequences[passed] = swipeTargets.targetSequences[i];
        swipeTargets.aligns[passed] = swipeTargets.aligns[i];
        swipeTargets.backtraces[passed] = swipeTargets.backtraces[i];
        passed++;
    }
    swipeTargets.targetPairs += count;
    count = passed;
    swipeTargets.backAligns.resize(count);
    swipeTargets.backBacktraces.resize(count);
    swipeTargets.extender.extendBanded(count, swipeTargets.queryIds.data(), swipeTargets.targets.data(), swipeTargets.lengths.data(), swipeTargets.seedQueries.data(), swipeTargets.seedTargets.data(), true, xDrop,
                               bandSide, swipeTargets.backAligns.data(), swipeTargets.backtraceData, swipeTargets.backBacktraces.data());
    Matcher::result_t result;
    for (size_t i = 0; i < count; i++) {
        if (swipeTargets.backAligns[i].score1 > 0 && doSwipeExtensionsPass(par, swipeTargets, i, result)) {
            ClusterPair pair = { swipeTargets.repKeys[swipeTargets.queryIds[i]], swipeTargets.targetKeys[i] };
            pairs.push_back(pair);
            if (results != NULL) {
                // as alignReverseTarget
                if (swipeTargets.repIsReverse[swipeTargets.queryIds[i]]) {
                    std::swap(result.dbStartPos, result.dbEndPos);
                }
                results->push_back(result);
            }
        }
    }
}

template <typename MapRep>
void alignMemberChecksSwipe(const Parameters &par, BlockAligner &blockAligner, Matcher &matcher, Sequence &query, Sequence &element, DBReader<DBKeyType> *cluSeqDbr,
                            unsigned int swMode, unsigned int threadIdx, MemberChecks &memberChecks, const std::vector<size_t> &repMemberCheckOffsets,
                            const std::vector<DBKeyType> &repKeys, const MapRep &mapRep, bool withRecords = false, char *alnLineBuffer = NULL) {
    SwipeTargets &swipeTargets = *memberChecks.swipeTargets;
    SwipeBatch &swipeMembers = *memberChecks.swipeMembers;
    bool matcherInitialized = false;
    for (size_t batchSize = 1; ; batchSize *= 2) {
        bool hasOpenCheck = false;
        memberChecks.extendedMemberChecks.clear();
        memberChecks.gappedMembers.clear();
        for (size_t rep = 0; rep < repKeys.size(); rep++) {
            bool repHasOpenCheck = (batchSize == 1);
            for (size_t g = repMemberCheckOffsets[rep]; g < repMemberCheckOffsets[rep + 1]; g++) {
                repHasOpenCheck = repHasOpenCheck || (memberChecks.checks[g].isPassing && memberChecks.checks[g].nextMember < memberChecks.checks[g].memberKeys.size());
            }
            if (repHasOpenCheck == false) {
                continue;
            }
            mapRep(query, blockAligner, repKeys[rep]);
            if (memberChecks.nucleotideAligners != NULL) {
                memberChecks.nucleotideAligners->startRep();
            }
            if (batchSize == 1) {
                prepareMemberChecks(par, query, cluSeqDbr, withRecords, memberChecks, repMemberCheckOffsets[rep], repMemberCheckOffsets[rep + 1]);
            }
            swipeTargets.startRep(repKeys[rep]);
            hasOpenCheck = alignNextMembers(par, blockAligner, matcher, matcherInitialized, query, element, cluSeqDbr, swMode, threadIdx, withRecords, alnLineBuffer, memberChecks,
                                            repMemberCheckOffsets[rep], repMemberCheckOffsets[rep + 1], batchSize) || hasOpenCheck;
        }
        if (hasOpenCheck == false) {
            break;
        }
        memberChecks.extendedPairs.clear();
        memberChecks.extendedResults.clear();
        alignTargetsSwipe(par, swipeTargets, [](DBKeyType) { return false; }, memberChecks.extendedPairs, withRecords ? &memberChecks.extendedResults : NULL);
        swipeTargets.clearTargets();
        for (size_t i = 0; i < memberChecks.extendedPairs.size(); i++) {
            size_t gapped = memberChecks.extendedPairs[i].memberKey;
            // a nucleotide member can pass on both strands
            if (withRecords && memberChecks.gappedMembers[gapped] != SIZE_MAX) {
                MemberCheck &check = memberChecks.checks[memberChecks.extendedMemberChecks[gapped]];
                memberChecks.extendedResults[i].dbKey = check.memberKeys[memberChecks.gappedMembers[gapped]];
                size_t len = Matcher::resultToBuffer(alnLineBuffer, memberChecks.extendedResults[i], par.addBacktrace);
                check.records[memberChecks.gappedMembers[gapped]].assign(alnLineBuffer, len);
            }
            memberChecks.gappedMembers[gapped] = SIZE_MAX;
        }
        // nucleotide members that the lanes do not pass align again on both strands in the block aligner
        if (memberChecks.nucleotideAligners != NULL) {
            Matcher::result_t result;
            for (size_t rep = 0, gapped = 0; rep < repKeys.size(); rep++) {
                bool isRepMapped = false;
                for (; gapped < memberChecks.extendedMemberChecks.size() && memberChecks.extendedMemberChecks[gapped] < repMemberCheckOffsets[rep + 1]; gapped++) {
                    size_t i = memberChecks.gappedMembers[gapped];
                    MemberCheck &check = memberChecks.checks[memberChecks.extendedMemberChecks[gapped]];
                    if (i == SIZE_MAX || check.isPassing == false) {
                        continue;
                    }
                    if (isRepMapped == false) {
                        mapRep(query, blockAligner, repKeys[rep]);
                        memberChecks.nucleotideAligners->startRep();
                        isRepMapped = true;
                    }
                    check.isPassing = alignNucleotideMember(par, blockAligner, *memberChecks.nucleotideAligners, query, element, check, i, cluSeqDbr, threadIdx,
                                                            withRecords ? &result : NULL, NULL);
                    if (withRecords && check.isPassing) {
                        size_t len = Matcher::resultToBuffer(alnLineBuffer, result, par.addBacktrace);
                        check.records[i].assign(alnLineBuffer, len);
                    }
                }
            }
            continue;
        }
        size_t gapped = 0;
        for (size_t rep = 0; rep < repKeys.size(); rep++) {
            swipeMembers.clear();
            memberChecks.gappedMemberChecks.clear();
            for (; gapped < memberChecks.extendedMemberChecks.size() && memberChecks.extendedMemberChecks[gapped] < repMemberCheckOffsets[rep + 1]; gapped++) {
                size_t i = memberChecks.gappedMembers[gapped];
                if (i == SIZE_MAX) {
                    continue;
                }
                size_t g = memberChecks.extendedMemberChecks[gapped];
                const MemberCheck &check = memberChecks.checks[g];
                DBKeyType elementKey = check.memberKeys[i];
                size_t elementId = check.memberIds[i];
                element.mapSequence(elementId, elementKey, check.memberData.empty() ? cluSeqDbr->getData(elementId, threadIdx) : check.memberData[i], check.lengths[i]);
                swipeMembers.add(element);
                swipeMembers.gapped.push_back(i);
                memberChecks.gappedMemberChecks.push_back(g);
            }
            if (swipeMembers.gapped.empty()) {
                continue;
            }
            mapRep(query, blockAligner, repKeys[rep]);
            swipeMembers.startRep();
            matcherInitialized = false;
            alignMembersSwipe(par, matcher, matcherInitialized, memberChecks, query, element, cluSeqDbr, swMode, threadIdx, withRecords, alnLineBuffer);
        }
    }
}

#endif
