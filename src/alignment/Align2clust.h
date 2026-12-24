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

struct SetCoverCandidate {
    DBLocalId representativeId;
    size_t memberCount;
    size_t memberOffset;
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
    // cost of the first gap residue, includes gapExtend for nucleotides as in ksw2
    int alignerGapOpen;
    float scorePerColThreshold;
    EvalueComputation evaluer;
    // nucleotides: the final X-drop of blastn, 100 bits
    int xDrop;
    // nucleotides: X-drop + 1 as blastn, proteins: an 8 bit floor that does not prune
    int floorDistance;
    // twice one past the longest gap within the X-drop
    int bandHalfWidth;
    size_t memoryLimit;
    int threads;

    AlignmentScoring(const Parameters &par, size_t dbResidues, int dbtype);

    ~AlignmentScoring() {
        delete[] fastMatrix.matrix;
        delete[] fastMatrix.matrixData;
        delete subMat;
    }
};

// SWIPE member alignments
struct SwipeBatch {
    SwipeAligner aligner;
    EvalueComputation &evaluer;
    std::vector<unsigned char> sequences;
    std::vector<size_t> offsets;
    std::vector<const unsigned char *> targets;
    std::vector<int> lengths;
    std::vector<int> laneLengths;
    std::vector<int> diagonals;
    std::vector<int> columnEnds;
    std::vector<int> minScores;
    std::vector<s_align> alignments;
    std::vector<std::string> backtraces;
    std::vector<size_t> laneMembers;
    std::vector<size_t> memberIndices;

    SwipeBatch(const Parameters &par, AlignmentScoring &scoring, size_t maxSeqLen)
        : aligner(scoring.subMat, &scoring.biasTable, maxSeqLen, par.compBiasCorrection && scoring.isNucleotide == false, scoring.alignerGapOpen, scoring.gapExtend),
          evaluer(scoring.evaluer) {}

    void clear() {
        memberIndices.clear();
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
        std::vector<s_align>().swap(alignments);
        std::vector<std::string>().swap(backtraces);
        std::vector<size_t>().swap(laneMembers);
        std::vector<size_t>().swap(memberIndices);
        aligner.release();
    }

    void add(const Sequence &sequence) {
        offsets.push_back(sequences.size());
        sequences.insert(sequences.end(), sequence.numSequence, sequence.numSequence + sequence.L);
        lengths.push_back(sequence.L);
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
    std::vector<unsigned char> targetNumSeqData;
    std::vector<size_t> offsets;
    std::vector<const unsigned char *> targetNumSeqs;
    std::vector<int> lengths;
    std::vector<s_align> alignments;
    std::string backtraceData;
    std::vector<SwipeExtender::Backtrace> backtraces;
    std::vector<DBKeyType> targetKeys;
    std::vector<char> targetSeqData;
    std::vector<const char *> targetSeqs;
    std::vector<int> seedQueryPositions;
    std::vector<int> seedTargetPositions;
    std::vector<s_align> backAlignments;
    std::vector<SwipeExtender::Backtrace> backBacktraces;
    std::string gappedBacktrace;
    bool isReverseQueryInitialized;
    size_t reverseQueryId;
    bool isReverse;
    int xDrop;
    int bandHalfWidth;

    SwipeTargets(AlignmentScoring &scoring)
        : extender(scoring.subMat, scoring.alignerGapOpen, scoring.gapExtend, scoring.floorDistance, scoring.memoryLimit, scoring.threads),
          evaluer(scoring.evaluer), repKey(0), isQueryInitialized(false), queryId(0), isReverseQueryInitialized(false), reverseQueryId(0),
          isReverse(false), xDrop(scoring.xDrop), bandHalfWidth(scoring.bandHalfWidth) {}

    void addTarget(Sequence &query, const int16_t *queryBias, Sequence &target, DBKeyType targetKey, int seedQueryPos, int seedTargetPos) {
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
        offsets.push_back(targetNumSeqData.size());
        targetNumSeqData.insert(targetNumSeqData.end(), target.numSequence, target.numSequence + target.L);
        lengths.push_back(target.L);
        targetKeys.push_back(targetKey);
        const char *targetData = BlockAligner::getIdentityData(&target);
        targetSeqData.insert(targetSeqData.end(), targetData, targetData + target.L);
        seedQueryPositions.push_back(seedQueryPos);
        seedTargetPositions.push_back(seedTargetPos);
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
        targetNumSeqData.clear();
        offsets.clear();
        lengths.clear();
        targetKeys.clear();
        targetSeqData.clear();
        seedQueryPositions.clear();
        seedTargetPositions.clear();
    }

    void release() {
        clearTargets();
        std::vector<DBKeyType>().swap(repKeys);
        std::vector<char>().swap(repSeqData);
        std::vector<size_t>().swap(repOffsets);
        std::vector<int>().swap(repLengths);
        std::vector<bool>().swap(repIsReverse);
        std::vector<size_t>().swap(queryIds);
        std::vector<unsigned char>().swap(targetNumSeqData);
        std::vector<size_t>().swap(offsets);
        std::vector<const unsigned char *>().swap(targetNumSeqs);
        std::vector<int>().swap(lengths);
        std::vector<s_align>().swap(alignments);
        std::string().swap(backtraceData);
        std::vector<SwipeExtender::Backtrace>().swap(backtraces);
        std::vector<DBKeyType>().swap(targetKeys);
        std::vector<char>().swap(targetSeqData);
        std::vector<const char *>().swap(targetSeqs);
        std::vector<int>().swap(seedQueryPositions);
        std::vector<int>().swap(seedTargetPositions);
        std::vector<s_align>().swap(backAlignments);
        std::vector<SwipeExtender::Backtrace>().swap(backBacktraces);
        std::string().swap(gappedBacktrace);
        extender.release();
    }

    void startRep(DBKeyType key) {
        repKey = key;
        isQueryInitialized = false;
        isReverseQueryInitialized = false;
    }

    // reverse complement as a second query
    void swapStrand() {
        std::swap(queryId, reverseQueryId);
        std::swap(isQueryInitialized, isReverseQueryInitialized);
        isReverse = !isReverse;
    }
};

struct SwipeSeed {
    DBLocalId targetId;
    int seedQueryPos;
    int seedTargetPos;
};

struct NucleotideAligners {
    Sequence reverseQuery;
    BlockAligner reverseBlockAligner;
    bool isReverseQueryMapped;
    bool isReverseBlockAlignerInitialized;
    std::string reverseQuerySeqBuffer;

    NucleotideAligners(const Parameters &par, AlignmentScoring &scoring, size_t maxSeqLen)
        : reverseQuery(maxSeqLen, Parameters::DBTYPE_NUCLEOTIDES, scoring.subMat, 0, false, par.compBiasCorrection),
          reverseBlockAligner(Parameters::DBTYPE_NUCLEOTIDES, scoring.subMat, &scoring.fastMatrix, &scoring.biasTable,
                              &scoring.evaluer, par.compBiasCorrection, -scoring.alignerGapOpen, -scoring.gapExtend,
                              scoring.memoryLimit, scoring.threads),
          isReverseQueryMapped(false), isReverseBlockAlignerInitialized(false) {}

    void startRep(bool isSameRep = false) {
        isReverseQueryMapped = isReverseQueryMapped && isSameRep;
        isReverseBlockAlignerInitialized = false;
    }

    void mapReverseQuery(Sequence &query);
};

inline void startNucleotideRep(NucleotideAligners *nucleotideAligners, bool isSameRep = false) {
    if (nucleotideAligners != NULL) {
        nucleotideAligners->startRep(isSameRep);
    }
}

// CD-HIT short word filter, above --min-seq-id 2/3
struct ShortWordFilter {
    static const int WORD_LENGTH = 3;
    static const int SHARE_SCALE = 1 << 16;
    std::vector<uint64_t> queryWords;
    DBKeyType queryKey;
    // share of the words times SHARE_SCALE rounded down, 0 turns the filter off
    int minWordShare;
    double minTargetCoverage;
    double minQueryCoverage;

    ShortWordFilter(const Parameters &par, bool isNucleotide);
    bool canPass(Sequence &query, const char *data, size_t length);
};

// ungapped alignment of several targets in SIMD lanes
struct UngappedLanes {
    // longer pairs alias diagonals modulo 2^16
    static const size_t MAX_PAIR_LENGTH = 65536;
    const Parameters &par;
    const AlignmentScoring &scoring;
    BlockAligner &blockAligner;
    Sequence &query;
    Sequence *targets[BlockAligner::UNGAPPED_LANES];
    std::string sequences[BlockAligner::UNGAPPED_LANES];
    size_t targetIndices[BlockAligner::UNGAPPED_LANES];
    int diagonals[BlockAligner::UNGAPPED_LANES];
    BlockAligner::UngappedAln_res results[BlockAligner::UNGAPPED_LANES];
    ShortWordFilter shortWordFilter;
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
    // for targets that add() skipped
    bool canPass(const char *data, size_t length);
};

struct KeyBits;

struct MemberCheck {
    size_t targetId;
    short startDiagonal;
    std::vector<DBKeyType> memberKeys;
    // filled by linfinity
    std::vector<const char *> memberData;
    std::vector<size_t> order;
    std::vector<size_t> memberIds;
    std::vector<int> memberLengths;
    std::vector<std::string> memberAln;
    std::string targetAln;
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
    std::vector<size_t> openMembers;
    NucleotideAligners *nucleotideAligners;
    const AlignmentScoring &scoring;
    const KeyBits *memberKeyBits;
    bool isBlockAlignerInitialized;

    MemberChecks(const AlignmentScoring &scoring, SwipeBatch *swipeMembers, bool isMemberCheckDeferred, SwipeTargets *swipeTargets = NULL, NucleotideAligners *nucleotideAligners = NULL,
                 const KeyBits *memberKeyBits = NULL)
        : checkCount(0), swipeMembers(swipeMembers), isMemberCheckDeferred(isMemberCheckDeferred), swipeTargets(swipeTargets), nucleotideAligners(nucleotideAligners),
          scoring(scoring), memberKeyBits(memberKeyBits), isBlockAlignerInitialized(false) {}

    MemberCheck &addCheck(size_t targetId, short startDiagonal) {
        if (checkCount == checks.size()) {
            checks.emplace_back();
        }
        MemberCheck &check = checks[checkCount++];
        check.targetId = targetId;
        check.startDiagonal = startDiagonal;
        check.memberKeys.clear();
        check.memberData.clear();
        check.targetAln.clear();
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
        std::vector<size_t>().swap(openMembers);
    }
};

void appendAlignmentResult(std::string &alnResultBuffer, const Matcher::result_t &result, bool addBacktrace);
void alignMembersSwipe(const Parameters &par, Matcher &matcher, bool &isMatcherInitialized, MemberChecks &memberChecks, Sequence &query, Sequence &element,
                       DBReader<DBKeyType> *cluSeqDbr, unsigned int swMode, unsigned int thread_idx, bool includeAlignFiles);
bool canCoverMember(const Parameters &par, int queryLength, int memberLength);
bool isSwipeLaneMember(size_t position, size_t memberCount);
void prepareMemberChecks(const Parameters &par, Sequence &query, DBReader<DBKeyType> *cluSeqDbr, bool includeAlignFiles, MemberChecks &memberChecks, size_t checkBegin, size_t checkEnd);
bool alignNextMembers(const Parameters &par, BlockAligner &blockAligner, Matcher &matcher, bool &isMatcherInitialized, Sequence &query, Sequence &element,
                      DBReader<DBKeyType> *cluSeqDbr, unsigned int swMode, unsigned int thread_idx, bool includeAlignFiles, MemberChecks &memberChecks,
                      size_t checkBegin, size_t checkEnd, size_t batchSize);
void alignClusterMembers(const Parameters &par, BlockAligner &blockAligner, Matcher &matcher, bool &isMatcherInitialized, Sequence &query, Sequence &element,
                         DBReader<DBKeyType> *cluSeqDbr, unsigned int swMode, unsigned int thread_idx, bool includeAlignFiles,
                         MemberChecks &memberChecks);
bool alignTargetStrands(const Parameters &par, BlockAligner &blockAligner, bool &isBlockAlignerInitialized, NucleotideAligners *nucleotideAligners, Sequence &query, Sequence &target,
                        const AlignmentScoring &scoring, int &diagonal, bool alignForward, bool alignReverse, const ClusterAssignment *assignedCluster, size_t targetId,
                        Matcher::result_t *result, SwipeTargets *swipeTargets, std::vector<SwipeSeed> *swipeSeeds, bool isExactDiagonal = false,
                        const BlockAligner::UngappedAln_res *ungappedResult = NULL);
bool checkSwipeExtensions(const Parameters &par, SwipeTargets &swipeTargets, size_t i, Matcher::result_t &result);
int align2clustLinfinity(Parameters &par);

template <typename Assigned>
void alignTargetsSwipe(const Parameters &par, SwipeTargets &swipeTargets, const Assigned &isAssigned, std::vector<ClusterPair> &pairs,
                       std::vector<Matcher::result_t> *results = NULL) {
    int32_t xDrop = swipeTargets.xDrop;
    int bandHalfWidth = swipeTargets.bandHalfWidth;
    swipeTargets.targetNumSeqs.resize(swipeTargets.targetKeys.size());
    swipeTargets.targetSeqs.resize(swipeTargets.targetKeys.size());
    size_t count = 0;
    for (size_t i = 0; i < swipeTargets.targetKeys.size(); i++) {
        if (isAssigned(swipeTargets.repKeys[swipeTargets.queryIds[i]]) || isAssigned(swipeTargets.targetKeys[i])) {
            continue;
        }
        swipeTargets.queryIds[count] = swipeTargets.queryIds[i];
        swipeTargets.targetNumSeqs[count] = swipeTargets.targetNumSeqData.data() + swipeTargets.offsets[i];
        swipeTargets.targetSeqs[count] = swipeTargets.targetSeqData.data() + swipeTargets.offsets[i];
        swipeTargets.lengths[count] = swipeTargets.lengths[i];
        swipeTargets.seedQueryPositions[count] = swipeTargets.seedQueryPositions[i];
        swipeTargets.seedTargetPositions[count] = swipeTargets.seedTargetPositions[i];
        swipeTargets.targetKeys[count] = swipeTargets.targetKeys[i];
        count++;
    }
    if (count == 0) {
        return;
    }
    swipeTargets.alignments.resize(count);
    swipeTargets.backtraceData.clear();
    swipeTargets.backtraces.resize(count);
    swipeTargets.extender.extendBanded(count, swipeTargets.queryIds.data(), swipeTargets.targetNumSeqs.data(), swipeTargets.lengths.data(), swipeTargets.seedQueryPositions.data(), swipeTargets.seedTargetPositions.data(), false, xDrop,
                               bandHalfWidth, swipeTargets.alignments.data(), swipeTargets.backtraceData, swipeTargets.backtraces.data());
    // keep the targets whose forward extension covers enough
    size_t passed = 0;
    for (size_t i = 0; i < count; i++) {
        const s_align &forward = swipeTargets.alignments[i];
        if (forward.score1 == 0 || Util::hasCoverage(par.covThr, par.covMode, SmithWaterman::computeCov(0, forward.qEndPos1, swipeTargets.repLengths[swipeTargets.queryIds[i]]),
                                                     SmithWaterman::computeCov(0, forward.dbEndPos1, swipeTargets.lengths[i])) == false) {
            continue;
        }
        swipeTargets.queryIds[passed] = swipeTargets.queryIds[i];
        swipeTargets.targetNumSeqs[passed] = swipeTargets.targetNumSeqs[i];
        swipeTargets.lengths[passed] = swipeTargets.lengths[i];
        swipeTargets.seedQueryPositions[passed] = swipeTargets.seedQueryPositions[i];
        swipeTargets.seedTargetPositions[passed] = swipeTargets.seedTargetPositions[i];
        swipeTargets.targetKeys[passed] = swipeTargets.targetKeys[i];
        swipeTargets.targetSeqs[passed] = swipeTargets.targetSeqs[i];
        swipeTargets.alignments[passed] = swipeTargets.alignments[i];
        swipeTargets.backtraces[passed] = swipeTargets.backtraces[i];
        passed++;
    }
    count = passed;
    swipeTargets.backAlignments.resize(count);
    swipeTargets.backBacktraces.resize(count);
    swipeTargets.extender.extendBanded(count, swipeTargets.queryIds.data(), swipeTargets.targetNumSeqs.data(), swipeTargets.lengths.data(), swipeTargets.seedQueryPositions.data(), swipeTargets.seedTargetPositions.data(), true, xDrop,
                               bandHalfWidth, swipeTargets.backAlignments.data(), swipeTargets.backtraceData, swipeTargets.backBacktraces.data());
    Matcher::result_t result;
    for (size_t i = 0; i < count; i++) {
        if (swipeTargets.backAlignments[i].score1 > 0 && checkSwipeExtensions(par, swipeTargets, i, result)) {
            ClusterPair pair = { swipeTargets.repKeys[swipeTargets.queryIds[i]], swipeTargets.targetKeys[i] };
            pairs.push_back(pair);
            if (results != NULL) {
                // as alignTargetStrands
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
                            unsigned int swMode, unsigned int thread_idx, MemberChecks &memberChecks, const std::vector<size_t> &repMemberCheckOffsets,
                            const std::vector<DBKeyType> &repKeys, const MapRep &mapRep, bool includeAlignFiles = false) {
    SwipeTargets &swipeTargets = *memberChecks.swipeTargets;
    SwipeBatch &swipeMembers = *memberChecks.swipeMembers;
    bool isMatcherInitialized = false;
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
            startNucleotideRep(memberChecks.nucleotideAligners);
            if (batchSize == 1) {
                prepareMemberChecks(par, query, cluSeqDbr, includeAlignFiles, memberChecks, repMemberCheckOffsets[rep], repMemberCheckOffsets[rep + 1]);
            }
            swipeTargets.startRep(repKeys[rep]);
            hasOpenCheck = alignNextMembers(par, blockAligner, matcher, isMatcherInitialized, query, element, cluSeqDbr, swMode, thread_idx, includeAlignFiles, memberChecks,
                                            repMemberCheckOffsets[rep], repMemberCheckOffsets[rep + 1], batchSize) || hasOpenCheck;
        }
        if (hasOpenCheck == false) {
            break;
        }
        memberChecks.extendedPairs.clear();
        memberChecks.extendedResults.clear();
        alignTargetsSwipe(par, swipeTargets, [](DBKeyType) { return false; }, memberChecks.extendedPairs, includeAlignFiles ? &memberChecks.extendedResults : NULL);
        swipeTargets.clearTargets();
        for (size_t i = 0; i < memberChecks.extendedPairs.size(); i++) {
            size_t extendedIdx = memberChecks.extendedPairs[i].memberKey;
            // a nucleotide member can pass on both strands
            if (includeAlignFiles && memberChecks.gappedMembers[extendedIdx] != SIZE_MAX) {
                MemberCheck &check = memberChecks.checks[memberChecks.extendedMemberChecks[extendedIdx]];
                memberChecks.extendedResults[i].dbKey = check.memberKeys[memberChecks.gappedMembers[extendedIdx]];
                appendAlignmentResult(check.memberAln[memberChecks.gappedMembers[extendedIdx]], memberChecks.extendedResults[i], par.addBacktrace);
            }
            memberChecks.gappedMembers[extendedIdx] = SIZE_MAX;
        }
        size_t extendedIdx = 0;
        for (size_t rep = 0; rep < repKeys.size(); rep++) {
            swipeMembers.clear();
            memberChecks.gappedMemberChecks.clear();
            for (; extendedIdx < memberChecks.extendedMemberChecks.size() && memberChecks.extendedMemberChecks[extendedIdx] < repMemberCheckOffsets[rep + 1]; extendedIdx++) {
                size_t memberIdx = memberChecks.gappedMembers[extendedIdx];
                size_t checkIdx = memberChecks.extendedMemberChecks[extendedIdx];
                const MemberCheck &check = memberChecks.checks[checkIdx];
                if (memberIdx == SIZE_MAX || check.isPassing == false) {
                    continue;
                }
                DBKeyType elementKey = check.memberKeys[memberIdx];
                size_t elementId = check.memberIds[memberIdx];
                element.mapSequence(elementId, elementKey, check.memberData.empty() ? cluSeqDbr->getData(elementId, thread_idx) : check.memberData[memberIdx], check.memberLengths[memberIdx]);
                swipeMembers.add(element);
                swipeMembers.memberIndices.push_back(memberIdx);
                memberChecks.gappedMemberChecks.push_back(checkIdx);
            }
            if (swipeMembers.memberIndices.empty()) {
                continue;
            }
            mapRep(query, blockAligner, repKeys[rep]);
            startNucleotideRep(memberChecks.nucleotideAligners);
            isMatcherInitialized = false;
            alignMembersSwipe(par, matcher, isMatcherInitialized, memberChecks, query, element, cluSeqDbr, swMode, thread_idx, includeAlignFiles);
        }
    }
}

#endif
