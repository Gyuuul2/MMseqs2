#include "BlockAligner.h"
#include "Sequence.h"
#include "Parameters.h"
#include "SubstitutionMatrix.h"
#include "EvalueComputation.h"
#include "DistanceCalculator.h"
#include "SwipeAligner.h"
#include "simd.h"

#include <algorithm>
#include <climits>

static const int DIAG_GROUP = 6 * 2 * SSE_VECSIZE_INT;
static const int DIAG_MAX_STEP = 8;
static const int DIAG_MIN_SCORE = -2;
static const int DIAG_BYTE_SATURATED = 127 + DIAG_MIN_SCORE * DIAG_MAX_STEP;
static const int DIAG_WORD_SATURATED = 32767 + DIAG_MIN_SCORE * DIAG_MAX_STEP;
// targets per 16-bit vector
static const int UNGAPPED_VECTOR_LANES = VECSIZE_INT * 2;

// as SubstitutionMatrix::calcLocalAaBiasCorrection
static const int BIAS_WINDOW_SIZE = 40;

// float part of calcLocalAaBiasCorrection
__attribute__((noinline)) static int8_t computeLetterBias(const BaseMatrix *subMat, const short *subMatRow, int sumSubScores, int windowLength, float scale) {
    float deltaS_i = (float) sumSubScores;
    deltaS_i /= -1.0 * static_cast<float>(windowLength);
    for (int a = 0; a < subMat->alphabetSize; a++) {
        deltaS_i += subMat->pBack[a] * static_cast<float>(subMatRow[a]);
    }
    float compositionBias = scale * deltaS_i;
    return static_cast<int8_t>((compositionBias < 0.0) ? compositionBias - 0.5 : compositionBias + 0.5);
}

BlockAligner::BiasTable BlockAligner::createBiasTable(const BaseMatrix *subMat, float scale) {
    BiasTable biasTable;
    biasTable.offsets.resize((BIAS_WINDOW_SIZE + 1) * subMat->alphabetSize);
    biasTable.letterScores.resize(subMat->alphabetSize * SwipeAligner::MAX_LETTERS, 0);
    for (int a = 0; a < subMat->alphabetSize; a++) {
        for (int b = 0; b < subMat->alphabetSize; b++) {
            biasTable.letterScores[b * SwipeAligner::MAX_LETTERS + a] = subMat->subMatrix[a][b];
        }
    }
    for (int windowLength = 1; windowLength <= BIAS_WINDOW_SIZE; windowLength++) {
        const int otherLetters = windowLength - 1;
        for (int r = 0; r < subMat->alphabetSize; r++) {
            const short *subMatRow = subMat->subMatrix[r];
            int minScore = *std::min_element(subMatRow, subMatRow + subMat->alphabetSize);
            int maxScore = *std::max_element(subMatRow, subMatRow + subMat->alphabetSize);
            biasTable.offsets[windowLength * subMat->alphabetSize + r] = static_cast<int>(biasTable.bias.size()) - otherLetters * minScore;
            for (int sum = otherLetters * minScore; sum <= otherLetters * maxScore; sum++) {
                biasTable.bias.push_back(computeLetterBias(subMat, subMatRow, sum, windowLength, scale));
            }
        }
    }
    return biasTable;
}

BlockAligner::BlockAligner(
    int dbtype,
    BaseMatrix *m, SubstitutionMatrix::FastMatrix* fastMatrix, const BiasTable* compBiasTable, EvalueComputation * evaluer,
    bool compBiasCorrection, size_t memoryLimit, int threads
) : 
    threadMemory(memoryLimit / threads),
    compBiasCorrection(compBiasCorrection && Parameters::isEqualDbtype(dbtype, Parameters::DBTYPE_AMINO_ACIDS)),
    subMat((SubstitutionMatrix*) m),
    fastMatrix(fastMatrix),
    evaluer(evaluer),
    compBiasTable(compBiasTable) {
    diagSubMatrix = new int8_t[subMat->alphabetSize * subMat->alphabetSize];
    for (int a = 0; a < subMat->alphabetSize; a++) {
        for (int b = 0; b < subMat->alphabetSize; b++) {
            diagSubMatrix[a * subMat->alphabetSize + b] = static_cast<int8_t>(std::max(subMat->subMatrix[a][b], static_cast<short>(DIAG_MIN_SCORE)));
        }
    }
    const int vectorSize = VECSIZE_INT * 4;
    diagShuffleScores = new int8_t[subMat->alphabetSize * 2 * vectorSize];
    for (int a = 0; a < subMat->alphabetSize; a++) {
        for (int i = 0; i < 2 * vectorSize; i++) {
            const int b = i % 16 + (i / vectorSize) * 16;
            diagShuffleScores[a * 2 * vectorSize + i] = (b < subMat->alphabetSize) ? diagSubMatrix[a * subMat->alphabetSize + b] : 0;
        }
    }
    const int alphabetSize = subMat->alphabetSize;
    hasUngappedDiagonalTables = alphabetSize * alphabetSize <= 32;
    if (hasUngappedDiagonalTables) {
        for (int p = 0; p < UNGAPPED_LANES; p++) {
            const int k = p % 16;
            ungappedDiagonalTables.rowOffsets[p] = (k < alphabetSize) ? k * alphabetSize : 0;
            for (int half = 0; half < 2; half++) {
                const int pair = half * 16 + k;
                ungappedDiagonalTables.pairScores[half][p] = static_cast<int8_t>((pair < alphabetSize * alphabetSize) ? subMat->subMatrix[pair / alphabetSize][pair % alphabetSize] ^ 0x80 : 0x80);
            }
            for (int s = 0; s < 4; s++) {
                const int step = 1 << s;
                ungappedDiagonalTables.transposeUp[s][p] = (k & step) ? k - step : k;
                ungappedDiagonalTables.transposeDown[s][p] = (k & step) ? k : k + step;
                ungappedDiagonalTables.transposeMask[s][p] = (k & step) ? -1 : 0;
            }
            for (int group = 0; group < VECSIZE_INT / 4; group++) {
                ungappedDiagonalTables.laneGroupMask[group][p] = (p / 16 == group) ? -1 : 0;
            }
        }
    }
    allocQuery(0);
}

BlockAligner::~BlockAligner() {
    freeQuery();
    delete[] diagSubMatrix;
    delete[] diagShuffleScores;
}

void BlockAligner::allocQuery(size_t length) {
    queryCapacity = length;
    compBiasQueryKey = DB_KEY_INVALID;
    // zero, read even without compBiasCorrection
    queryCompBias = new int16_t[length]();
    diagProfileWord = new int16_t[subMat->alphabetSize * (length + 5 * DIAG_GROUP)];
    diagProfileByte = new int8_t[subMat->alphabetSize * (length + 5 * DIAG_GROUP)];
}

void BlockAligner::freeQuery() {
    delete[] queryCompBias;
    delete[] diagProfileWord;
    delete[] diagProfileByte;
}

void BlockAligner::initQuery(Sequence* query) {
    size_t length = query->L;
    // 2 bytes and 3 per letter per residue
    if (length > queryCapacity || (length < queryCapacity && queryCapacity * (2 + 3 * subMat->alphabetSize) > threadMemory)) {
        freeQuery();
        allocQuery(length);
    }
    currentQuery = query;
    querySeq = query->getSeqData();
    queryNumSeq = query->numSequence;
    queryLength = query->L;
    isDiagProfileStale = true;
}

const int16_t* BlockAligner::getQueryCompBias() {
    // reuse the bias of the same query
    if (compBiasCorrection == false || compBiasQueryKey == currentQuery->getDbKey()) {
        return queryCompBias;
    }
    compBiasQueryKey = currentQuery->getDbKey();
    // score sum of the window for every letter
    int16_t windowScores[SwipeAligner::MAX_LETTERS] = {0};
    int minPos = 0;
    int maxPos = 0;
    for (int i = 0; i < queryLength; i++) {
        for (; maxPos < std::min(queryLength, i + BIAS_WINDOW_SIZE / 2); maxPos++) {
            const int16_t* letterScores = compBiasTable->letterScores.data() + queryNumSeq[maxPos] * SwipeAligner::MAX_LETTERS;
            for (int a = 0; a < SwipeAligner::MAX_LETTERS; a++) {
                windowScores[a] += letterScores[a];
            }
        }
        for (; minPos < std::max(0, i - BIAS_WINDOW_SIZE / 2); minPos++) {
            const int16_t* letterScores = compBiasTable->letterScores.data() + queryNumSeq[minPos] * SwipeAligner::MAX_LETTERS;
            for (int a = 0; a < SwipeAligner::MAX_LETTERS; a++) {
                windowScores[a] -= letterScores[a];
            }
        }
        const unsigned char letter = queryNumSeq[i];
        int sumSubScores = windowScores[letter] - subMat->subMatrix[letter][letter];
        int windowLength = maxPos - minPos;
        queryCompBias[i] = compBiasTable->bias[compBiasTable->offsets[windowLength * subMat->alphabetSize + letter] + sumSubScores];
    }
    return queryCompBias;
}

template <typename T, int VectorCount = (DIAG_GROUP + VECSIZE_INT * 4 / sizeof(T) - 1) / (VECSIZE_INT * 4 / sizeof(T))>
static void computeDiagonalMaxScores(const T* queryProfile, const unsigned char* dbSequence, size_t profileStride, int j, int dbEnd, T* maxScores) {
    const int vectorSize = VECSIZE_INT * 4 / sizeof(T);
    const int vectorCount = VectorCount;
    simd_int vScore[vectorCount], vMaxScore[vectorCount];
    for (int c = 0; c < vectorCount; c++) {
        vScore[c] = vMaxScore[c] = (sizeof(T) == 1) ? simdi8_set(-128) : simdi16_set(-32768);
    }
    for (; j + DIAG_MAX_STEP <= dbEnd; j += DIAG_MAX_STEP) {
        for (int k = 0; k < DIAG_MAX_STEP; k++) {
            const T* profileRow = queryProfile + dbSequence[j + k] * profileStride + j + k;
            for (int c = 0; c < vectorCount; c++) {
                simd_int vP = simdi_loadu((const simd_int*) (profileRow + c * vectorSize));
                vScore[c] = (sizeof(T) == 1) ? simdi8_adds(vScore[c], vP) : simdi16_adds(vScore[c], vP);
            }
        }
        for (int c = 0; c < vectorCount; c++) {
            vMaxScore[c] = (sizeof(T) == 1) ? simdi8_max(vMaxScore[c], vScore[c]) : simdi16_max(vMaxScore[c], vScore[c]);
        }
    }
    for (; j < dbEnd; j++) {
        const T* profileRow = queryProfile + dbSequence[j] * profileStride + j;
        for (int c = 0; c < vectorCount; c++) {
            simd_int vP = simdi_loadu((const simd_int*) (profileRow + c * vectorSize));
            vScore[c] = (sizeof(T) == 1) ? simdi8_adds(vScore[c], vP) : simdi16_adds(vScore[c], vP);
            vMaxScore[c] = (sizeof(T) == 1) ? simdi8_max(vMaxScore[c], vScore[c]) : simdi16_max(vMaxScore[c], vScore[c]);
        }
    }
    for (int c = 0; c < vectorCount; c++) {
        simdi_storeu((simd_int*) (maxScores + c * vectorSize), vMaxScore[c]);
    }
}

// computeDiagonalMaxScores<int8_t> of two adjacent groups in one pass
static void computeDiagonalMaxScoresTwoGroups(const int8_t* queryProfile, const unsigned char* dbSequence, size_t profileStride, int j, int secondDbEnd, int dbEnd, int8_t* maxScores) {
    const int vectorSize = VECSIZE_INT * 4;
    const int vectorCount = (2 * DIAG_GROUP + vectorSize - 1) / vectorSize;
    simd_int vScore[vectorCount], vMaxScore[vectorCount];
    for (int c = 0; c < vectorCount; c++) {
        vScore[c] = vMaxScore[c] = simdi8_set(-128);
    }
    // an AVX2 vector covers lanes of both groups
    int8_t secondGroupBytes[VECSIZE_INT * 4];
    for (int lane = 0; lane < vectorSize; lane++) {
        secondGroupBytes[lane] = (lane >= DIAG_GROUP % vectorSize) ? -1 : 0;
    }
    simd_int secondGroupMask = simdi_loadu((const simd_int*) secondGroupBytes);
    int secondLastBlockEnd = j + std::max(0, secondDbEnd - j) / DIAG_MAX_STEP * DIAG_MAX_STEP;
    for (; j + DIAG_MAX_STEP <= secondLastBlockEnd; j += DIAG_MAX_STEP) {
        for (int k = 0; k < DIAG_MAX_STEP; k++) {
            const int8_t* profileRow = queryProfile + dbSequence[j + k] * profileStride + j + k;
            for (int c = 0; c < vectorCount; c++) {
                vScore[c] = simdi8_adds(vScore[c], simdi_loadu((const simd_int*) (profileRow + c * vectorSize)));
            }
        }
        for (int c = 0; c < vectorCount; c++) {
            vMaxScore[c] = simdi8_max(vMaxScore[c], vScore[c]);
        }
    }
    for (; j + DIAG_MAX_STEP <= dbEnd; j += DIAG_MAX_STEP) {
        for (int k = 0; k < DIAG_MAX_STEP; k++) {
            const int8_t* profileRow = queryProfile + dbSequence[j + k] * profileStride + j + k;
            for (int c = 0; c < vectorCount; c++) {
                vScore[c] = simdi8_adds(vScore[c], simdi_loadu((const simd_int*) (profileRow + c * vectorSize)));
            }
            for (int c = 0; c < vectorCount; c++) {
                if ((c + 1) * vectorSize <= DIAG_GROUP) {
                    continue;
                }
                simd_int candidate = simdi8_max(vMaxScore[c], vScore[c]);
                vMaxScore[c] = (c * vectorSize < DIAG_GROUP)
                    ? simdi8_blend(vMaxScore[c], candidate, secondGroupMask)
                    : candidate;
            }
        }
        for (int c = 0; c < vectorCount && c * vectorSize < DIAG_GROUP; c++) {
            vMaxScore[c] = simdi8_max(vMaxScore[c], vScore[c]);
        }
    }
    for (; j < dbEnd; j++) {
        const int8_t* profileRow = queryProfile + dbSequence[j] * profileStride + j;
        for (int c = 0; c < vectorCount; c++) {
            vScore[c] = simdi8_adds(vScore[c], simdi_loadu((const simd_int*) (profileRow + c * vectorSize)));
            vMaxScore[c] = simdi8_max(vMaxScore[c], vScore[c]);
        }
    }
    for (int c = 0; c < vectorCount; c++) {
        simdi_storeu((simd_int*) (maxScores + c * vectorSize), vMaxScore[c]);
    }
}

int BlockAligner::computeBestDiagonal(Sequence* currentTarget, int minDiag, int maxDiag) {
    const size_t profileStride = queryLength + 5 * DIAG_GROUP;
    if (isDiagProfileStale) {
        // locals avoid aliasing with the int8_t stores
        const unsigned char* querySequence = queryNumSeq;
        int queryLen = queryLength;
        const int vectorSize = VECSIZE_INT * 4;
        const int vectorEnd = queryLen - queryLen % vectorSize;
        const int8_t* shuffleScores = diagShuffleScores;
        int8_t* profile = diagProfileByte + 2 * DIAG_GROUP;
        // shuffle gives 0 for a set high bit
        for (int i = 0; i < vectorEnd; i += vectorSize) {
            const simd_int letters = simdi_loadu((const simd_int*) (querySequence + i));
            const simd_int indexLow = simdui8_adds(letters, simdi8_set(0x70));
            const simd_int indexHigh = simdi8_adds(letters, simdi8_set(-16));
            for (int a = 0; a < subMat->alphabetSize; a++) {
                const simd_int* rowScores = (const simd_int*) (shuffleScores + a * 2 * vectorSize);
                simdi_storeu((simd_int*) (profile + a * profileStride + i),
                             simdi_or(simdi8_shuffle(simdi_loadu(rowScores), indexLow), simdi8_shuffle(simdi_loadu(rowScores + 1), indexHigh)));
            }
        }
        for (int a = 0; a < subMat->alphabetSize; a++) {
            const int8_t* subScores = diagSubMatrix + a * subMat->alphabetSize;
            int8_t* profileRow = diagProfileByte + a * profileStride;
            std::fill(profileRow, profileRow + 2 * DIAG_GROUP, DIAG_MIN_SCORE);
            for (int i = vectorEnd; i < queryLen; i++) {
                profileRow[2 * DIAG_GROUP + i] = subScores[querySequence[i]];
            }
            std::fill(profileRow + 2 * DIAG_GROUP + queryLen, profileRow + profileStride, DIAG_MIN_SCORE);
        }
        isDiagProfileStale = false;
        isDiagWordProfileStale = true;
    }
    const unsigned char* dbSequence = currentTarget->numSequence;
    int dbLength = currentTarget->L;
    int endDiag = std::min(maxDiag + 1, queryLength);
    int64_t maxScore = -1;
    int maxDiagonal = 0;
    int8_t maxScoresByte[2 * DIAG_GROUP + VECSIZE_INT * 4];
    int16_t maxScoresWord[DIAG_GROUP + VECSIZE_INT * 2];
    for (int d0 = std::max(minDiag, -(dbLength - 1)); d0 < endDiag;) {
        // lane k holds diagonal d0 + k
        int dbStart = std::max(0, -(d0 + DIAG_GROUP - 1));
        int dbEnd = std::min(dbLength, queryLength - d0);
        int secondDbStart = std::max(0, -(d0 + 2 * DIAG_GROUP - 1));
        bool twoGroups = (d0 + DIAG_GROUP < endDiag) && ((dbStart - secondDbStart) % DIAG_MAX_STEP == 0);
        if (twoGroups) {
            int secondDbEnd = std::min(dbLength, queryLength - d0 - DIAG_GROUP);
            computeDiagonalMaxScoresTwoGroups(diagProfileByte + 2 * DIAG_GROUP + d0, dbSequence, profileStride, secondDbStart, secondDbEnd, dbEnd, maxScoresByte);
        } else {
            computeDiagonalMaxScores<int8_t>(diagProfileByte + 2 * DIAG_GROUP + d0, dbSequence, profileStride, dbStart, dbEnd, maxScoresByte);
        }
        for (int group = 0; group < (twoGroups ? 2 : 1); group++, d0 += DIAG_GROUP) {
            const int8_t* groupMaxScores = maxScoresByte + group * DIAG_GROUP;
            int diagonalCount = std::min(DIAG_GROUP, endDiag - d0);
            int groupDbBegin = std::max(0, -(d0 + DIAG_GROUP - 1));
            int groupDbEnd = std::min(dbLength, queryLength - d0);
            int8_t groupMaxScore = -128;
            for (int k = 0; k < diagonalCount; k++) {
                groupMaxScore = std::max(groupMaxScore, groupMaxScores[k]);
            }
            // no lane saturated, the first maximum is the best
            if (groupMaxScore < DIAG_BYTE_SATURATED) {
                if (groupMaxScore + 128 > maxScore) {
                    maxScore = groupMaxScore + 128;
                    maxDiagonal = d0 + (std::find(groupMaxScores, groupMaxScores + diagonalCount, groupMaxScore) - groupMaxScores);
                }
                continue;
            }
            // rerun the saturated vectors in 16 bit
            const int wordLanes = VECSIZE_INT * 2;
            unsigned int saturatedVectors = 0;
            for (int k = 0; k < diagonalCount; k++) {
                maxScoresWord[k] = groupMaxScores[k] + 128 - 32768;
                if (groupMaxScores[k] >= DIAG_BYTE_SATURATED) {
                    saturatedVectors |= 1u << (k / wordLanes);
                }
            }
            if (isDiagWordProfileStale) {
                std::copy(diagProfileByte, diagProfileByte + subMat->alphabetSize * profileStride, diagProfileWord);
                isDiagWordProfileStale = false;
            }
            if ((saturatedVectors & (saturatedVectors - 1)) != 0) {
                computeDiagonalMaxScores<int16_t>(diagProfileWord + 2 * DIAG_GROUP + d0, dbSequence, profileStride, groupDbBegin, groupDbEnd, maxScoresWord);
                saturatedVectors = 0;
            }
            for (int c = 0; (saturatedVectors >> c) != 0; c++) {
                if ((saturatedVectors >> c) & 1) {
                    computeDiagonalMaxScores<int16_t, 1>(diagProfileWord + 2 * DIAG_GROUP + d0 + c * wordLanes, dbSequence, profileStride,
                                              groupDbBegin, groupDbEnd, maxScoresWord + c * wordLanes);
                }
            }
            for (int k = 0; k < diagonalCount; k++) {
                int64_t score = static_cast<int>(maxScoresWord[k]) + 32768;
                if (maxScoresWord[k] >= DIAG_WORD_SATURATED) {
                    int tailBegin = groupDbBegin + (groupDbEnd - groupDbBegin) / DIAG_MAX_STEP * DIAG_MAX_STEP;
                    int64_t wideScore = 0;
                    score = 0;
                    for (int j = groupDbBegin; j < groupDbEnd; j++) {
                        int queryPos = d0 + k + j;
                        int residueScore = (queryPos < 0 || queryPos >= queryLength)
                            ? DIAG_MIN_SCORE
                            : diagSubMatrix[dbSequence[j] * subMat->alphabetSize + queryNumSeq[queryPos]];
                        wideScore = std::max(static_cast<int64_t>(0), wideScore + residueScore);
                        if ((j - groupDbBegin + 1) % DIAG_MAX_STEP == 0 || j >= tailBegin) {
                            score = std::max(score, wideScore);
                        }
                    }
                }
                if (score > maxScore) {
                    maxScore = score;
                    maxDiagonal = d0 + k;
                }
            }
        }
    }
    return maxDiagonal;
}

template <int VectorCount>
static void ungappedAlignLanes(const int16_t* scores, int length, int16_t* maxScores, int16_t* startPositions, int16_t* endPositions) {
    const simd_int vZero = simdi_setzero();
    const simd_int vOne = simdi16_set(1);
    simd_int vScore[VectorCount], vStart[VectorCount], vMaxScore[VectorCount], vMaxStart[VectorCount], vMaxEnd[VectorCount];
    for (int c = 0; c < VectorCount; c++) {
        vScore[c] = vStart[c] = vMaxScore[c] = vMaxStart[c] = vMaxEnd[c] = vZero;
    }
    simd_int vPosition = vZero;
    for (int j = 0; j < length; j++) {
        simd_int vNextPosition = simdi16_add(vPosition, vOne);
        for (int c = 0; c < VectorCount; c++) {
            vScore[c] = simdi16_adds(vScore[c], simdi_loadu((const simd_int*) (scores + (j * VectorCount + c) * UNGAPPED_VECTOR_LANES)));
            simd_int vIsPositive = simdi16_gt(vScore[c], vZero);
            vScore[c] = simdi16_max(vScore[c], vZero);
            vStart[c] = simdi8_blend(vNextPosition, vStart[c], vIsPositive);
            simd_int vIsNewMax = simdi16_gt(vScore[c], vMaxScore[c]);
            vMaxScore[c] = simdi16_max(vMaxScore[c], vScore[c]);
            vMaxStart[c] = simdi8_blend(vMaxStart[c], vStart[c], vIsNewMax);
            vMaxEnd[c] = simdi8_blend(vMaxEnd[c], vPosition, vIsNewMax);
        }
        vPosition = vNextPosition;
    }
    for (int c = 0; c < VectorCount; c++) {
        simdi_storeu((simd_int*) (maxScores + c * UNGAPPED_VECTOR_LANES), vMaxScore[c]);
        simdi_storeu((simd_int*) (startPositions + c * UNGAPPED_VECTOR_LANES), vMaxStart[c]);
        simdi_storeu((simd_int*) (endPositions + c * UNGAPPED_VECTOR_LANES), vMaxEnd[c]);
    }
}

struct UngappedLane {
    int diagonal;
    int queryStart;
    int targetStart;
    int length;
};

void BlockAligner::ungappedAlignTargets(Sequence** targets, const int* diagonals, size_t count, UngappedAln_res* results, bool isExactDiagonal) {
    const int16_t* compBias = getQueryCompBias();
    UngappedLane lanes[UNGAPPED_LANES];
    int length = 0;
    for (size_t i = 0; i < count; i++) {
        UngappedLane &lane = lanes[i];
        lane.diagonal = static_cast<unsigned short>(diagonals[i]);
        lane.diagonal -= (lane.diagonal < queryLength) ? 0 : 65536;
        lane.queryStart = std::max(lane.diagonal, 0);
        lane.targetStart = std::max(-lane.diagonal, 0);
        lane.length = std::max(0, std::min(queryLength - lane.queryStart, targets[i]->L - lane.targetStart));
        length = std::max(length, lane.length);
    }
    int vectorCount = (count > static_cast<size_t>(UNGAPPED_VECTOR_LANES)) ? 2 : 1;
    size_t stride = vectorCount * UNGAPPED_VECTOR_LANES;
    // SHRT_MIN resets lanes past their end
    laneScores.assign(length * stride, SHRT_MIN);
    for (size_t k = 0; k < count; k++) {
        const UngappedLane &lane = lanes[k];
        const char* laneQuery = querySeq + lane.queryStart;
        const char* laneTarget = targets[k]->getSeqData() + lane.targetStart;
        const int16_t* laneBias = compBias + lane.queryStart;
        for (int j = 0; j < lane.length; j++) {
            laneScores[j * stride + k] = fastMatrix->matrix[static_cast<unsigned char>(laneQuery[j])][static_cast<unsigned char>(laneTarget[j])] + laneBias[j];
        }
    }
    int16_t maxScores[UNGAPPED_LANES], startPositions[UNGAPPED_LANES], endPositions[UNGAPPED_LANES];
    if (vectorCount == 2) {
        ungappedAlignLanes<2>(laneScores.data(), length, maxScores, startPositions, endPositions);
    } else {
        ungappedAlignLanes<1>(laneScores.data(), length, maxScores, startPositions, endPositions);
    }
    for (size_t k = 0; k < count; k++) {
        const UngappedLane &lane = lanes[k];
        if (maxScores[k] == SHRT_MAX) {
            results[k] = ungappedAlign(targets[k], diagonals[k], isExactDiagonal);
            continue;
        }
        DistanceCalculator::LocalAlignment alignment;
        if (maxScores[k] > 0) {
            alignment = DistanceCalculator::LocalAlignment(static_cast<uint16_t>(startPositions[k]), static_cast<uint16_t>(endPositions[k]), maxScores[k]);
            alignment.diagonalLen = lane.length;
            alignment.distToDiagonal = std::abs(lane.diagonal);
            alignment.diagonal = lane.diagonal;
        }
        results[k] = getUngappedAlnRes(targets[k], alignment);
    }
}

// chunk to rescan with the scalar loop
struct UngappedDiagonalChunk {
    int begin;
    int end;
    DistanceCalculator::SubstitutionStartEndState beginState;

    UngappedDiagonalChunk() : begin(0), end(0) {}
};

DistanceCalculator::LocalAlignment BlockAligner::ungappedAlignDiagonal(Sequence* target, int diagonal) {
    const int queryStart = std::max(diagonal, 0);
    const int targetStart = std::max(-diagonal, 0);
    const int length = std::min(queryLength - queryStart, target->L - targetStart);
    if (hasUngappedDiagonalTables == false || length < UNGAPPED_LANES * 16) {
        return DistanceCalculator::ungappedAlignmentByDiagonal(querySeq, queryLength, target->getSeqData(), target->L,
                                                               diagonal, fastMatrix->matrix, Parameters::RESCORE_MODE_ALIGNMENT,
                                                               compBiasCorrection ? getQueryCompBias() : NULL);
    }
    const char* query = querySeq + queryStart;
    const char* targetSeq = target->getSeqData() + targetStart;
    const char** matrix = fastMatrix->matrix;
    DistanceCalculator::SubstitutionStartEndState state;
    int pos = 0;
    const unsigned char* queryNum = queryNumSeq + queryStart;
    const unsigned char* targetNum = target->numSequence + targetStart;
    const simd_int vRowOffsets = simdi_loadu((const simd_int*) ungappedDiagonalTables.rowOffsets);
    const simd_int vPairsLow = simdi_loadu((const simd_int*) ungappedDiagonalTables.pairScores[0]);
    const simd_int vPairsHigh = simdi_loadu((const simd_int*) ungappedDiagonalTables.pairScores[1]);
    const simd_int vFifteen = simdi8_set(15);
    const simd_int vLowByte = simdi16_set(0xff);
    const simd_int vByteOffset = simdi16_set(128);
    const simd_int vZero = simdi_setzero();
    UngappedDiagonalChunk resetChunk;
    UngappedDiagonalChunk maxChunk;
    UngappedDiagonalChunk maxResetChunk;
    while (length - pos >= UNGAPPED_LANES * 16) {
        // 64 int8 scores fit a 16 bit sum
        const int chunk = std::min(64, (length - pos) / UNGAPPED_LANES) / 16 * 16;
        simd_int vScore[2], vMaxScore[2], vSum[2], vMaxSum[2];
        for (int c = 0; c < 2; c++) {
            vScore[c] = vMaxScore[c] = vSum[c] = vZero;
            vMaxSum[c] = simdi16_set(SHRT_MIN);
        }
        for (int j = 0; j < chunk; j += 16) {
            // window 16*group+k in row k
            simd_int rows[16];
            for (int m = 0; m < 16; m++) {
                const unsigned char* rowQuery = queryNum + pos + m * chunk + j;
                const unsigned char* rowTarget = targetNum + pos + m * chunk + j;
                simd_int vQuery = simdi_loadu((const simd_int*) rowQuery);
                simd_int vTarget = simdi_loadu((const simd_int*) rowTarget);
                for (int group = 1; group < VECSIZE_INT / 4; group++) {
                    const simd_int vGroup = simdi_loadu((const simd_int*) ungappedDiagonalTables.laneGroupMask[group]);
                    const int offset = 16 * group * (chunk - 1);
                    vQuery = simdi8_blend(vQuery, simdi_loadu((const simd_int*) (rowQuery + offset)), vGroup);
                    vTarget = simdi8_blend(vTarget, simdi_loadu((const simd_int*) (rowTarget + offset)), vGroup);
                }
                simd_int vPair = simdi8_adds(simdi8_shuffle(vRowOffsets, vQuery), vTarget);
                rows[m] = simdi8_blend(simdi8_shuffle(vPairsLow, vPair), simdi8_shuffle(vPairsHigh, vPair), simdi8_gt(vPair, vFifteen));
            }
            // transpose 16 x 16 bytes per 128 bit lane
            for (int s = 0; s < 4; s++) {
                const int step = 1 << s;
                const simd_int vUp = simdi_loadu((const simd_int*) ungappedDiagonalTables.transposeUp[s]);
                const simd_int vDown = simdi_loadu((const simd_int*) ungappedDiagonalTables.transposeDown[s]);
                const simd_int vStep = simdi_loadu((const simd_int*) ungappedDiagonalTables.transposeMask[s]);
                for (int m = 0; m < 16; m++) {
                    if (m & step) {
                        continue;
                    }
                    simd_int vRow = rows[m];
                    rows[m] = simdi8_blend(vRow, simdi8_shuffle(rows[m + step], vUp), vStep);
                    rows[m + step] = simdi8_blend(simdi8_shuffle(vRow, vDown), rows[m + step], vStep);
                }
            }
            for (int k = 0; k < 16; k++) {
                // even and odd byte lanes to 16 bit
                simd_int vCells[2];
                vCells[0] = simdi16_sub(simdi_and(rows[k], vLowByte), vByteOffset);
                vCells[1] = simdi16_sub(simdi16_srli(rows[k], 8), vByteOffset);
                for (int c = 0; c < 2; c++) {
                    vScore[c] = simdi16_max(simdi16_add(vScore[c], vCells[c]), vZero);
                    vMaxScore[c] = simdi16_max(vMaxScore[c], vScore[c]);
                    vSum[c] = simdi16_add(vSum[c], vCells[c]);
                    vMaxSum[c] = simdi16_max(vMaxSum[c], vSum[c]);
                }
            }
        }
        int16_t scores[UNGAPPED_LANES], maxScores[UNGAPPED_LANES], sums[UNGAPPED_LANES], maxSums[UNGAPPED_LANES];
        for (int c = 0; c < 2; c++) {
            simdi_storeu((simd_int*) (scores + c * UNGAPPED_VECTOR_LANES), vScore[c]);
            simdi_storeu((simd_int*) (maxScores + c * UNGAPPED_VECTOR_LANES), vMaxScore[c]);
            simdi_storeu((simd_int*) (sums + c * UNGAPPED_VECTOR_LANES), vSum[c]);
            simdi_storeu((simd_int*) (maxSums + c * UNGAPPED_VECTOR_LANES), vMaxSum[c]);
        }
        // join the chunks in order
        for (int l = 0; l < UNGAPPED_LANES; l++) {
            const int lane = (l & 1) * UNGAPPED_VECTOR_LANES + (l >> 4) * 8 + ((l & 15) >> 1);
            const int begin = pos + l * chunk;
            const int chunkMaxScore = std::max(static_cast<int>(maxScores[lane]), state.score + maxSums[lane]);
            if (chunkMaxScore > state.maxScore) {
                maxChunk.begin = begin;
                maxChunk.end = begin + chunk;
                maxChunk.beginState = state;
                maxResetChunk = resetChunk;
                state.maxScore = chunkMaxScore;
            }
            if (scores[lane] >= state.score + sums[lane]) {
                // save window containing or following reset
                resetChunk.begin = begin;
                resetChunk.end = begin + chunk;
                resetChunk.beginState = state;
                resetChunk.beginState.minPos = begin - 1;
                state.score = scores[lane];
            } else {
                state.score += sums[lane];
            }
        }
        pos += UNGAPPED_LANES * chunk;
    }
    // get the positions from the scalar loop
    DistanceCalculator::extendSubstitutionStartEndDistance(query, targetSeq, maxResetChunk.begin, maxResetChunk.end, matrix, NULL, maxResetChunk.beginState);
    maxChunk.beginState.minPos = maxResetChunk.beginState.minPos;
    DistanceCalculator::extendSubstitutionStartEndDistance(query, targetSeq, maxChunk.begin, maxChunk.end, matrix, NULL, maxChunk.beginState);
    DistanceCalculator::extendSubstitutionStartEndDistance(query, targetSeq, resetChunk.begin, resetChunk.end, matrix, NULL, resetChunk.beginState);
    state.minPos = resetChunk.beginState.minPos;
    state.maxStartPos = maxChunk.beginState.maxStartPos;
    state.maxEndPos = maxChunk.beginState.maxEndPos;
    DistanceCalculator::extendSubstitutionStartEndDistance(query, targetSeq, pos, length, matrix, NULL, state);
    DistanceCalculator::LocalAlignment alignment(state.maxStartPos, state.maxEndPos, state.maxScore);
    alignment.diagonalLen = length;
    alignment.distToDiagonal = abs(diagonal);
    alignment.diagonal = diagonal;
    return alignment;
}

BlockAligner::UngappedAln_res BlockAligner::ungappedAlign(
    Sequence* target, int diagonal, bool isExactDiagonal)
{
    DistanceCalculator::LocalAlignment alignment;
    if (isExactDiagonal) {
        DistanceCalculator::LocalAlignment tmp = ungappedAlignDiagonal(target, diagonal);
        if (tmp.score > alignment.score) {
            alignment = tmp;
        }
    } else {
        // as computeUngappedAlignment
        for (unsigned int devisions = 1; devisions <= 1 + static_cast<unsigned int>(target->L) / 32768; devisions++) {
            DistanceCalculator::LocalAlignment tmp = ungappedAlignDiagonal(target, -devisions * 65536 + static_cast<unsigned short>(diagonal));
            if (tmp.score > alignment.score) {
                alignment = tmp;
            }
        }
        for (unsigned int devisions = 0; devisions <= static_cast<unsigned int>(queryLength) / 65536; devisions++) {
            DistanceCalculator::LocalAlignment tmp = ungappedAlignDiagonal(target, devisions * 65536 + static_cast<unsigned short>(diagonal));
            if (tmp.score > alignment.score) {
                alignment = tmp;
            }
        }
    }
    return getUngappedAlnRes(target, alignment);
}

BlockAligner::UngappedAln_res BlockAligner::getUngappedAlnRes(Sequence* target, const DistanceCalculator::LocalAlignment& alignment) {
    unsigned int distanceToDiagonal = alignment.distToDiagonal;
    int ungappedDiagonal = alignment.diagonal;
    int distance = alignment.score;

    int qUngappedStartPos, qUngappedEndPos, tUngappedStartPos, tUngappedEndPos;
    if (ungappedDiagonal >= 0) {
        qUngappedStartPos = alignment.startPos + distanceToDiagonal;
        qUngappedEndPos = alignment.endPos + distanceToDiagonal;
        tUngappedStartPos = alignment.startPos;
        tUngappedEndPos = alignment.endPos;
    } else {
        qUngappedStartPos = alignment.startPos;
        qUngappedEndPos = alignment.endPos;
        tUngappedStartPos = alignment.startPos + distanceToDiagonal;
        tUngappedEndPos = alignment.endPos + distanceToDiagonal;
    }

    //check ungapped criteria
    double evalue = evaluer->computeEvalue(alignment.score, currentQuery->L);
    int bitScore = static_cast<int>(evaluer->computeBitScore(distance) + 0.5);
    int alnLen = (qUngappedEndPos - qUngappedStartPos) + 1;

    float qCov = SmithWaterman::computeCov(qUngappedStartPos, qUngappedEndPos , queryLength);
    float tCov = SmithWaterman::computeCov(tUngappedStartPos, tUngappedEndPos , target->L);
    
    return UngappedAln_res(
        bitScore,
        qCov,
        tCov,
        evalue, 
        alnLen,
        qUngappedStartPos,
        tUngappedStartPos,
        qUngappedEndPos,
        tUngappedEndPos,
        alignment.diagonalLen,
        alignment.score,
        alignment.diagonal
    );
}
