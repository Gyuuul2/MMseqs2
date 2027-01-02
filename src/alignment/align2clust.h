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

typedef std::atomic<DBLocalId> ClusterAssignment;

struct AlignmentScoring {
    bool isNucleotide;
    int seqType;
    BaseMatrix *subMat;
    SubstitutionMatrix::FastMatrix fastMatrix;
    BlockAligner::BiasTable biasTable;
    int gapOpen;
    int gapExtend;
    int alignerGapOpen;
    float scorePerColThreshold;
    EvalueComputation evaluer;
    int xDrop;
    int maxRelativeBest;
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
    std::vector<unsigned char> sequences;
    std::vector<size_t> offsets;
    std::vector<const unsigned char *> targets;
    std::vector<int> lengths;
    std::vector<int> laneLengths;
    std::vector<s_align> alignments;
    std::vector<std::string> backtraces;
    std::vector<size_t> laneMembers;
    std::vector<size_t> memberIndices;

    SwipeBatch(const Parameters &par, AlignmentScoring &scoring)
        : aligner(scoring.subMat, par.compBiasCorrection && scoring.isNucleotide == false, par.compBiasCorrectionScale, scoring.alignerGapOpen, scoring.gapExtend) {}

    void clear() {
        memberIndices.clear();
        sequences.clear();
        offsets.clear();
        lengths.clear();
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
    AlignmentScoring &scoring;
    DBKeyType queryKey;
    // forward and reverse, SIZE_MAX = not added
    size_t strandQueryIds[2];
    std::vector<DBKeyType> queryKeys;
    std::vector<char> querySeqData;
    std::vector<size_t> queryOffsets;
    std::vector<int> queryLengths;
    std::vector<bool> queryIsReverse;
    std::vector<SwipeExtender::Target> targets;
    std::vector<unsigned char> targetNumSeqData;
    std::vector<char> targetSeqData;
    std::vector<s_align> alignments;
    std::string backtraceData;
    std::vector<SwipeExtender::Backtrace> backtraces;
    std::vector<s_align> backwardAlignments;
    std::vector<SwipeExtender::Backtrace> backwardBacktraces;
    std::string gappedBacktrace;

    SwipeTargets(AlignmentScoring &scoring)
        : extender(scoring.subMat, scoring.alignerGapOpen, scoring.gapExtend, scoring.maxRelativeBest, scoring.memoryLimit, scoring.threads),
          scoring(scoring), queryKey(0), strandQueryIds{SIZE_MAX, SIZE_MAX} {}

    void addTarget(Sequence &query, const int16_t *queryBias, bool isReverse, Sequence &target, DBKeyType targetKey, int seedQueryPos, int seedTargetPos) {
        if (strandQueryIds[isReverse] == SIZE_MAX) {
            strandQueryIds[isReverse] = extender.addQuery(&query, queryBias);
            queryKeys.push_back(queryKey);
            queryOffsets.push_back(querySeqData.size());
            const char *queryData = BlockAligner::getIdentitySeq(&query);
            querySeqData.insert(querySeqData.end(), queryData, queryData + query.L);
            queryLengths.push_back(query.L);
            queryIsReverse.push_back(isReverse);
        }
        // the sequences move until all targets are added
        targets.push_back({ targetKey, strandQueryIds[isReverse], targetNumSeqData.size(), NULL, target.L, seedQueryPos, seedTargetPos });
        targetNumSeqData.insert(targetNumSeqData.end(), target.numSequence, target.numSequence + target.L);
        const char *targetData = BlockAligner::getIdentitySeq(&target);
        targetSeqData.insert(targetSeqData.end(), targetData, targetData + target.L);
    }

    void clearTargets() {
        extender.clearQueries();
        strandQueryIds[0] = strandQueryIds[1] = SIZE_MAX;
        queryKeys.clear();
        querySeqData.clear();
        queryOffsets.clear();
        queryLengths.clear();
        queryIsReverse.clear();
        targets.clear();
        targetNumSeqData.clear();
        targetSeqData.clear();
    }

    void startRep(DBKeyType key) {
        queryKey = key;
        strandQueryIds[0] = strandQueryIds[1] = SIZE_MAX;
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
    // key of the mapped query
    DBKeyType queryKey;
    std::string reverseQuerySeqBuffer;

    NucleotideAligners(const Parameters &par, AlignmentScoring &scoring, size_t maxSeqLen)
        : reverseQuery(maxSeqLen, Parameters::DBTYPE_NUCLEOTIDES, scoring.subMat, 0, false, par.compBiasCorrection),
          reverseBlockAligner(Parameters::DBTYPE_NUCLEOTIDES, scoring.subMat, &scoring.fastMatrix, &scoring.biasTable,
                              &scoring.evaluer, par.compBiasCorrection, scoring.memoryLimit, scoring.threads),
          queryKey(DB_KEY_INVALID) {}

    void mapReverseQuery(Sequence &query);
};

struct KmerFilter {
    static const int KMER_SIZE = 3;
    static const int SHARE_SCALE = 1 << 16;
    std::vector<uint64_t> queryKmers;
    DBKeyType queryKey;
    int minKmerShare;
    double minTargetCoverage;
    double minQueryCoverage;

    KmerFilter(const Parameters &par, bool isNucleotide);
    bool canPass(Sequence &query, const char *data, size_t length);
};

struct UngappedBatch {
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
    KmerFilter kmerFilter;
    size_t count;
    size_t end;

    UngappedBatch(const Parameters &par, const AlignmentScoring &scoring, BlockAligner &blockAligner, Sequence &query, size_t maxSeqLen);
    ~UngappedBatch();

    void clear(size_t index) {
        count = 0;
        end = index;
    }

    void add(size_t index, size_t id, DBKeyType key, const char *data, size_t length, int diagonal);
    void align();
    Sequence *find(size_t index, int &diagonal, const BlockAligner::UngappedAln_res *&result);
    // NULL if the skipped target cannot pass
    Sequence *mapSkipped(Sequence &target, size_t id, DBKeyType key, const char *data, size_t length);
};

struct KeyBits;

struct MemberCheck {
    size_t targetId;
    short startDiagonal;
    std::vector<DBKeyType> memberKeys;
    // optional, set by the caller
    std::vector<const char *> memberData;
    std::vector<std::pair<int, size_t>> order;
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
    std::vector<size_t> memberLanes;
    std::vector<size_t> extendedMemberChecks;
    std::vector<size_t> extendedMembers;
    std::vector<ClusterPair> extendedPairs;
    std::vector<Matcher::result_t> extendedResults;
    std::vector<size_t> remainingMembers;
    const KeyBits *memberKeyBits;

    MemberChecks(const KeyBits *memberKeyBits) : checkCount(0), memberKeyBits(memberKeyBits) {}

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
};

struct Aligners {
    AlignmentScoring &scoring;
    Sequence query;
    Sequence target;
    Sequence element;
    BlockAligner blockAligner;
    Matcher matcher;
    DBKeyType matcherQueryKey;
    // reverse hits use the reverse complemented rep
    NucleotideAligners *nucleotideAligners;
    SwipeBatch swipeMembers;
    SwipeTargets swipeTargets;
    SwipeTargets memberTargets;
    MemberChecks memberChecks;

    Aligners(const Parameters &par, AlignmentScoring &scoring, size_t maxSeqLen, const KeyBits *memberKeyBits)
        : scoring(scoring), query(maxSeqLen, scoring.seqType, scoring.subMat, 0, false, par.compBiasCorrection),
          target(maxSeqLen, scoring.seqType, scoring.subMat, 0, false, par.compBiasCorrection),
          element(maxSeqLen, scoring.seqType, scoring.subMat, 0, false, par.compBiasCorrection),
          blockAligner(scoring.seqType, scoring.subMat, &scoring.fastMatrix, &scoring.biasTable, &scoring.evaluer, par.compBiasCorrection,
                       scoring.memoryLimit, scoring.threads),
          matcher(scoring.seqType, maxSeqLen, scoring.subMat, &scoring.evaluer, par.compBiasCorrection, par.compBiasCorrectionScale, scoring.gapOpen, scoring.gapExtend, 0.0, par.zdrop),
          matcherQueryKey(DB_KEY_INVALID), nucleotideAligners(scoring.isNucleotide ? new NucleotideAligners(par, scoring, maxSeqLen) : NULL),
          swipeMembers(par, scoring), swipeTargets(scoring), memberTargets(scoring), memberChecks(memberKeyBits) {}

    ~Aligners() {
        delete nucleotideAligners;
    }

    void mapMember(const MemberCheck &check, size_t i, DBReader<DBKeyType> *cluSeqDbr, unsigned int thread_idx) {
        element.mapSequence(check.memberIds[i], check.memberKeys[i], check.memberData.empty() ? cluSeqDbr->getData(check.memberIds[i], thread_idx) : check.memberData[i], check.memberLengths[i]);
    }

    Aligners(const Aligners &) = delete;
    Aligners &operator=(const Aligners &) = delete;
};

void appendAlignmentResult(std::string &alnResultBuffer, const Matcher::result_t &result);
void alignMembersSwipe(const Parameters &par, Aligners &aligners, DBReader<DBKeyType> *cluSeqDbr, unsigned int thread_idx);
bool canCoverMember(const Parameters &par, int queryLength, int memberLength);
void rankLaneMembers(const std::vector<int> &lengths, int repLength, std::vector<std::pair<int, size_t>> &order, std::vector<unsigned char> *isLaneMember);
void prepareMemberChecks(const Parameters &par, Sequence &query, DBReader<DBKeyType> *cluSeqDbr, MemberChecks &memberChecks, size_t checkBegin, size_t checkEnd);
bool alignNextMembers(const Parameters &par, Aligners &aligners, DBReader<DBKeyType> *cluSeqDbr, unsigned int thread_idx,
                      size_t checkBegin, size_t checkEnd, size_t batchSize);
bool alignTargetStrands(const Parameters &par, Aligners &aligners, Sequence &target, int &diagonal, bool alignForward, bool alignReverse,
                        const ClusterAssignment *assignedCluster, size_t targetId, Matcher::result_t *result, std::vector<SwipeSeed> *swipeSeeds,
                        const BlockAligner::UngappedAln_res *ungappedResult);
bool checkSwipeExtensions(const Parameters &par, SwipeTargets &swipeTargets, size_t i, Matcher::result_t &result);
int align2clustLinfinity(Parameters &par);

inline bool isNeverAssigned(DBKeyType) {
    return false;
}

template <typename Assigned>
void alignTargetsSwipe(const Parameters &par, SwipeTargets &swipeTargets, const Assigned &isAssigned, std::vector<ClusterPair> &pairs,
                       std::vector<Matcher::result_t> *results = NULL) {
    std::vector<SwipeExtender::Target> &targets = swipeTargets.targets;
    size_t count = 0;
    for (size_t i = 0; i < targets.size(); i++) {
        if (isAssigned(swipeTargets.queryKeys[targets[i].queryId]) || isAssigned(targets[i].key)) {
            continue;
        }
        targets[count] = targets[i];
        targets[count].numSequence = swipeTargets.targetNumSeqData.data() + targets[i].offset;
        count++;
    }
    swipeTargets.alignments.resize(count);
    swipeTargets.backtraceData.clear();
    swipeTargets.backtraces.resize(count);
    swipeTargets.extender.extendBanded(targets.data(), count, false, swipeTargets.scoring.xDrop, swipeTargets.scoring.bandHalfWidth, swipeTargets.alignments.data(), swipeTargets.backtraceData, swipeTargets.backtraces.data());
    // keep the targets whose forward extension covers enough
    size_t passed = 0;
    for (size_t i = 0; i < count; i++) {
        const s_align &forward = swipeTargets.alignments[i];
        if (forward.score1 == 0 || Util::hasCoverage(par.covThr, par.covMode, SmithWaterman::computeCov(0, forward.qEndPos1, swipeTargets.queryLengths[targets[i].queryId]),
                                                     SmithWaterman::computeCov(0, forward.dbEndPos1, targets[i].length)) == false) {
            continue;
        }
        targets[passed] = targets[i];
        swipeTargets.alignments[passed] = swipeTargets.alignments[i];
        swipeTargets.backtraces[passed] = swipeTargets.backtraces[i];
        passed++;
    }
    count = passed;
    swipeTargets.backwardAlignments.resize(count);
    swipeTargets.backwardBacktraces.resize(count);
    swipeTargets.extender.extendBanded(targets.data(), count, true, swipeTargets.scoring.xDrop, swipeTargets.scoring.bandHalfWidth, swipeTargets.backwardAlignments.data(), swipeTargets.backtraceData, swipeTargets.backwardBacktraces.data());
    Matcher::result_t result;
    for (size_t i = 0; i < count; i++) {
        if (swipeTargets.backwardAlignments[i].score1 > 0 && checkSwipeExtensions(par, swipeTargets, i, result)) {
            pairs.push_back({ swipeTargets.queryKeys[targets[i].queryId], targets[i].key });
            if (results != NULL) {
                // as alignTargetStrands
                if (swipeTargets.queryIsReverse[targets[i].queryId]) {
                    std::swap(result.dbStartPos, result.dbEndPos);
                }
                results->push_back(result);
            }
        }
    }
    swipeTargets.clearTargets();
}

template <typename MapRep>
void alignMemberChecksSwipe(const Parameters &par, Aligners &aligners, DBReader<DBKeyType> *cluSeqDbr, unsigned int thread_idx, const std::vector<size_t> &repMemberCheckOffsets,
                            const std::vector<DBKeyType> &repKeys, const MapRep &mapRep) {
    MemberChecks &memberChecks = aligners.memberChecks;
    SwipeTargets &swipeTargets = aligners.memberTargets;
    SwipeBatch &swipeMembers = aligners.swipeMembers;
    for (size_t batchSize = 1; ; batchSize *= 2) {
        bool hasRemainingMembers = false;
        memberChecks.extendedMemberChecks.clear();
        memberChecks.extendedMembers.clear();
        for (size_t rep = 0; rep < repKeys.size(); rep++) {
            bool repHasRemainingMembers = (batchSize == 1);
            for (size_t g = repMemberCheckOffsets[rep]; g < repMemberCheckOffsets[rep + 1]; g++) {
                repHasRemainingMembers = repHasRemainingMembers || (memberChecks.checks[g].isPassing && memberChecks.checks[g].nextMember < memberChecks.checks[g].memberKeys.size());
            }
            if (repHasRemainingMembers == false) {
                continue;
            }
            mapRep(aligners.query, aligners.blockAligner, repKeys[rep]);
            if (batchSize == 1) {
                prepareMemberChecks(par, aligners.query, cluSeqDbr, memberChecks, repMemberCheckOffsets[rep], repMemberCheckOffsets[rep + 1]);
            }
            swipeTargets.startRep(repKeys[rep]);
            hasRemainingMembers = alignNextMembers(par, aligners, cluSeqDbr, thread_idx,
                                            repMemberCheckOffsets[rep], repMemberCheckOffsets[rep + 1], batchSize) || hasRemainingMembers;
        }
        if (hasRemainingMembers == false) {
            break;
        }
        memberChecks.extendedPairs.clear();
        memberChecks.extendedResults.clear();
        alignTargetsSwipe(par, swipeTargets, isNeverAssigned, memberChecks.extendedPairs, par.includeAlignFiles ? &memberChecks.extendedResults : NULL);
        for (size_t i = 0; i < memberChecks.extendedPairs.size(); i++) {
            size_t extendedIdx = memberChecks.extendedPairs[i].memberKey;
            // a nucleotide member can pass on both strands
            if (par.includeAlignFiles && memberChecks.extendedMembers[extendedIdx] != SIZE_MAX) {
                MemberCheck &check = memberChecks.checks[memberChecks.extendedMemberChecks[extendedIdx]];
                memberChecks.extendedResults[i].dbKey = check.memberKeys[memberChecks.extendedMembers[extendedIdx]];
                appendAlignmentResult(check.memberAln[memberChecks.extendedMembers[extendedIdx]], memberChecks.extendedResults[i]);
            }
            memberChecks.extendedMembers[extendedIdx] = SIZE_MAX;
        }
        size_t extendedIdx = 0;
        for (size_t rep = 0; rep < repKeys.size(); rep++) {
            swipeMembers.clear();
            memberChecks.gappedMemberChecks.clear();
            for (; extendedIdx < memberChecks.extendedMemberChecks.size() && memberChecks.extendedMemberChecks[extendedIdx] < repMemberCheckOffsets[rep + 1]; extendedIdx++) {
                size_t memberIdx = memberChecks.extendedMembers[extendedIdx];
                size_t checkIdx = memberChecks.extendedMemberChecks[extendedIdx];
                const MemberCheck &check = memberChecks.checks[checkIdx];
                if (memberIdx == SIZE_MAX || check.isPassing == false) {
                    continue;
                }
                aligners.mapMember(check, memberIdx, cluSeqDbr, thread_idx);
                swipeMembers.add(aligners.element);
                swipeMembers.memberIndices.push_back(memberIdx);
                memberChecks.gappedMemberChecks.push_back(checkIdx);
            }
            if (swipeMembers.memberIndices.empty()) {
                continue;
            }
            mapRep(aligners.query, aligners.blockAligner, repKeys[rep]);
            alignMembersSwipe(par, aligners, cluSeqDbr, thread_idx);
        }
    }
}

#endif
