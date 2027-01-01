#ifndef BLOCKALIGNER_H
#define BLOCKALIGNER_H

#include "StripedSmithWaterman.h"
#include "simd.h"
#include "DistanceCalculator.h"

class EvalueComputation;

class BlockAligner {
public:
    // composition bias per letter and window score sum
    struct BiasTable {
        std::vector<int8_t> bias;
        std::vector<int> offsets;
        // column of the substitution matrix for every letter
        std::vector<int16_t> letterScores;
    };
    static BiasTable createBiasTable(const BaseMatrix* subMat, float scale);

    BlockAligner(
        int dbtype,
        BaseMatrix *m, SubstitutionMatrix::FastMatrix* fastMatrix, const BiasTable* compBiasTable, EvalueComputation * evaluer,
        bool compBiasCorrection, size_t memoryLimit, int threads
    );

    ~BlockAligner();

    void initQuery(Sequence* query);
    const int16_t* getQueryCompBias();
    // nucleotides compare codes, letters may be IUPAC
    static const char* getIdentitySeq(Sequence* sequence) {
        return Parameters::isEqualDbtype(sequence->getSeqType(), Parameters::DBTYPE_NUCLEOTIDES) ? reinterpret_cast<const char*>(sequence->numSequence) : sequence->getSeqData();
    }

    typedef struct UngappedAln_res {
        int bitScore;
        float qcov;
        float tcov;
        double eval;
        int alnLen;
        int qStart;
        int tStart;
        int qEnd;
        int tEnd;
        int diagonalLen;
        int score;
        int diagonal;
        UngappedAln_res() : bitScore(0), qcov(0), tcov(0), eval(0), alnLen(0), qStart(0), tStart(0), qEnd(0), tEnd(0), diagonalLen(0), score(0), diagonal(0) {}
        UngappedAln_res(int bitScore, float qcov, float tcov, double eval, int alnLen, size_t qStart, size_t tStart, size_t qEnd, size_t tEnd, int diagonalLen, int score, int diagonal) :
            bitScore(bitScore), qcov(qcov), tcov(tcov), eval(eval), alnLen(alnLen), qStart(qStart), tStart(tStart), qEnd(qEnd), tEnd(tEnd), diagonalLen(diagonalLen), score(score), diagonal(diagonal) {}
    } UngappedAln_res;

    // without isExactDiagonal try all diagonals equal modulo 2^16
    BlockAligner::UngappedAln_res ungappedAlign(
        Sequence* target,
        int diagonal,
        bool isExactDiagonal
    );
    // at most UNGAPPED_LANES targets, pair length <= 65536
    void ungappedAlignTargets(Sequence** targets, const int* diagonals, size_t count, UngappedAln_res* results, bool isExactDiagonal);
    static const int UNGAPPED_LANES = VECSIZE_INT * 4;
    // heuristic best ungapped diagonal (queryPos - dbPos)
    int computeBestDiagonal(Sequence* target, int minDiag, int maxDiag);

private:
    // query buffers above threadMemory shrink with the next query
    size_t threadMemory;
    size_t queryCapacity;
    void allocQuery(size_t length);
    void freeQuery();

// holds values of the current active query
    Sequence * currentQuery;

    bool compBiasCorrection;

    // substitution matrix
    BaseMatrix* subMat=nullptr;
    SubstitutionMatrix::FastMatrix* fastMatrix ;
    // evalue
    EvalueComputation * evaluer;
    
    const char* querySeq;
    const unsigned char * queryNumSeq;
    int queryLength;
    int16_t* queryCompBias;
    const BiasTable* compBiasTable;
    DBKeyType compBiasQueryKey;

    UngappedAln_res getUngappedAlnRes(Sequence* target, const DistanceCalculator::LocalAlignment& alignment);
    std::vector<int16_t> laneScores;

    // ungappedAlignmentByDiagonal, in byte lanes if hasUngappedDiagonalTables
    DistanceCalculator::LocalAlignment ungappedAlignDiagonal(Sequence* target, int diagonal);
    struct UngappedDiagonalTables {
        int8_t rowOffsets[UNGAPPED_LANES];
        int8_t pairScores[2][UNGAPPED_LANES];
        int8_t transposeUp[4][UNGAPPED_LANES];
        int8_t transposeDown[4][UNGAPPED_LANES];
        int8_t transposeMask[4][UNGAPPED_LANES];
        int8_t laneGroupMask[VECSIZE_INT / 4][UNGAPPED_LANES];
    } ungappedDiagonalTables;
    bool hasUngappedDiagonalTables;

    // computeBestDiagonal
    int8_t* diagSubMatrix;
    int8_t* diagShuffleScores;
    int16_t* diagProfileWord;
    int8_t* diagProfileByte;
    bool isDiagProfileStale;
    bool isDiagWordProfileStale;
};

#endif
