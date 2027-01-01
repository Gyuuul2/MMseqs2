// the kernels are 128 or 256 bit wide, also in an AVX512 build
#define MMSEQS_FORCE_SIMD256 1

#include "simd.h"
#include "SwipeAligner.h"
#include "SubstitutionMatrix.h"
#include "Sequence.h"
#include "Parameters.h"
#include "Debug.h"
#include "FastSort.h"
#include "Util.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <type_traits>

// ARM Clang >= 20.1.5 may define AVX2 (32B SIMDe vectors) alongside NEON; only use 16B NEON intrinsics when vector width is 16B
#if defined(SIMDE_ARM_NEON_A64V8_NATIVE) && !defined(AVX2) && !defined(AVX512)
#define SWIPE_USE_NEON 1
#endif

static const int SWIPE_BLOCK_ROWS = 32;

// scores outside of a query or target
static const int8_t SWIPE_FLOOR_SCORES[16] = { -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128 };

struct alignas(ALIGN_INT) SwipeHePair {
    simd_int h;
    simd_int e;
};
static_assert(sizeof(SwipeHePair) == 2 * sizeof(simd_int), "SwipeHePair must be tightly packed");

struct SwipeAligner::SimdData {
    size_t capacity = 0;
    void *queryBuf = NULL;
    // interleaved [2*i] = lo (0..15), [2*i + 1] = hi (16..31), signed int8
    simd_int *pssm8 = NULL;
    SwipeHePair *heColumn = NULL;
    simd_int *hColPrev = NULL;
    size_t traceCapacity = 0;
    simd_int *trace = NULL;
#ifndef SWIPE_USE_NEON
    void *matrixBuf = NULL;
    simd_int *scoreLo8 = NULL;
    simd_int *scoreHi8 = NULL;
    simd_int *columnScores = NULL;
    simd_int *rowBias8 = NULL;
    simd_int *rowBias16 = NULL;
    std::vector<unsigned char> query;
    bool hasRowBias8 = false;
    bool hasRowBias16 = false;
#endif

    ~SimdData() {
        free(queryBuf);
        free(trace);
#ifndef SWIPE_USE_NEON
        free(matrixBuf);
#endif
    }
};

bool SwipeAligner::isSupported(const BaseMatrix *subMat, int gapOpen, int gapExtend, int querySeqType, int targetSeqType) {
    if (gapOpen < gapExtend || gapOpen > INT8_MAX || gapExtend > INT8_MAX || subMat->alphabetSize > MAX_LETTERS) {
        return false;
    }
    if (Parameters::isEqualDbtype(targetSeqType, Parameters::DBTYPE_AMINO_ACIDS) == false
        || (Parameters::isEqualDbtype(querySeqType, Parameters::DBTYPE_AMINO_ACIDS) == false
            && Parameters::isEqualDbtype(querySeqType, Parameters::DBTYPE_HMM_PROFILE) == false)) {
        return false;
    }
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
    return false;
#elif defined(SIMDE_X86_SSE2_NATIVE) && !defined(SIMDE_X86_SSE4_1_NATIVE)
    // Plain SSE2 lacks native pshufb (SSSE3), pmaxsb and pblendvb (SSE4.1); SIMDe emulation is slower than Farrar
    return false;
#else
    return true;
#endif
}

size_t SwipeAligner::minBatchSize() {
    // Below about 32 targets, lane underutilization makes SWIPE slower than striped Farrar
    // same for all CPUs since both break ties differently
    return 32;
}

struct LaneIdx {
    simd_int lo;
#ifndef SWIPE_USE_NEON
    simd_int hi;
#endif
};

template <typename T>
struct SwipeOpsBase {
    typedef typename std::make_unsigned<T>::type BlkT;
    static const int LANES = static_cast<int>(sizeof(simd_int) / sizeof(T));
    static const int FLOOR = (sizeof(T) == 1) ? -128 : 0;
    static const int OVERFLOW_SCORE = std::numeric_limits<T>::max();
    static const int BLK_WRAP = 1 << (8 * sizeof(T));
    static const int WORD = static_cast<int>(sizeof(T) - 1);

#ifndef SWIPE_USE_NEON
    static inline LaneIdx getLaneIndices(const unsigned char *letters) {
        unsigned char lo[sizeof(simd_int)], hi[sizeof(simd_int)];
        memset(lo, 0x80, sizeof(lo));
        memset(hi, 0x80, sizeof(hi));
        // For int16_t, place index in the high byte of each 16-bit lane so srai(8) sign-extends cleanly
        for (int l = 0; l < LANES; l++) {
            const size_t pos = static_cast<size_t>(l) * sizeof(T) + (sizeof(T) - 1);
            const unsigned char c = letters[l];
            if (c < 16) {
                lo[pos] = c;
            } else {
                hi[pos] = static_cast<unsigned char>(c - 16);
            }
        }
        return { simdi_loadu(reinterpret_cast<const simd_int *>(lo)),
                 simdi_loadu(reinterpret_cast<const simd_int *>(hi)) };
    }

    static inline simd_int rawLookup(simd_int lo, simd_int hi, LaneIdx idx) {
        return simdi_or(simdi8_shuffle(lo, idx.lo), simdi8_shuffle(hi, idx.hi));
    }
#endif
};

template <typename T>
struct SwipeOps;

// Signed int8 shifted by -128 (floor = -128 -> true 0, saturates at +127 -> true 255)
template <>
struct SwipeOps<int8_t> : SwipeOpsBase<int8_t> {
    static inline simd_int set(int x) { return simdi8_set(static_cast<char>(x)); }
    static inline simd_int max(simd_int a, simd_int b) { return simdi8_max(a, b); }
    static inline simd_int gt(simd_int a, simd_int b) { return simdi8_gt(a, b); }
    static inline simd_int eq(simd_int a, simd_int b) { return simdi8_eq(a, b); }
    static inline simd_int adds(simd_int a, simd_int b) { return simdi8_adds(a, b); }
    static inline simd_int gapSubs(simd_int a, simd_int b) { return simdi8_subs(a, b); }
    static inline simd_int addBias(simd_int s, simd_int rb) { return simdi8_adds(s, rb); }

#ifdef SWIPE_USE_NEON
    static inline LaneIdx getLaneIndices(const unsigned char *letters) {
        return { simdi_loadu(reinterpret_cast<const simd_int *>(letters)) };
    }

    static inline void lookupPssm2(const simd_int *pssmRow, LaneIdx i0, LaneIdx i1, simd_int &s0, simd_int &s1) {
        uint8x16x2_t tbl = vld1q_u8_x2(reinterpret_cast<const uint8_t *>(pssmRow));
        s0 = vreinterpretq_s64_u8(vqtbl2q_u8(tbl, vreinterpretq_u8_s64(i0.lo)));
        s1 = vreinterpretq_s64_u8(vqtbl2q_u8(tbl, vreinterpretq_u8_s64(i1.lo)));
    }
#else
    static inline simd_int lookupPair(simd_int lo, simd_int hi, LaneIdx idx) {
        return rawLookup(lo, hi, idx);
    }

    static inline void lookupPssm2(const simd_int *pssmRow, LaneIdx i0, LaneIdx i1, simd_int &s0, simd_int &s1) {
        const simd_int pLo = pssmRow[0], pHi = pssmRow[1];
        s0 = lookupPair(pLo, pHi, i0);
        s1 = lookupPair(pLo, pHi, i1);
    }
#endif
};

// Unshifted int16 (Nonnegative-e theorem: e >= 0 clamps max(adds(vHd, s), e) >= 0 automatically, range 0..32766)
// Reuses signed pssm8 / scoreLo8 / scoreHi8 directly via sign-extension
template <>
struct SwipeOps<int16_t> : SwipeOpsBase<int16_t> {
    static inline simd_int set(int x) { return simdi16_set(static_cast<short>(x)); }
    static inline simd_int max(simd_int a, simd_int b) { return simdi16_max(a, b); }
    static inline simd_int gt(simd_int a, simd_int b) { return simdi16_gt(a, b); }
    static inline simd_int eq(simd_int a, simd_int b) { return simdi16_eq(a, b); }
    static inline simd_int adds(simd_int a, simd_int b) { return simdi16_adds(a, b); }
    static inline simd_int gapSubs(simd_int a, simd_int b) { return simdui16_subs(a, b); }
    static inline simd_int addBias(simd_int s, simd_int rb) { return simdi16_add(s, rb); }

#ifdef SWIPE_USE_NEON
    static inline LaneIdx getLaneIndices(const unsigned char *letters) {
        return { vreinterpretq_s64_u8(vcombine_u8(vld1_u8(letters), vdup_n_u8(0))) };
    }

    static inline void lookupPssm2(const simd_int *pssmRow, LaneIdx i0, LaneIdx i1, simd_int &s0, simd_int &s1) {
        int8x16x2_t tbl = vld1q_s8_x2(reinterpret_cast<const int8_t *>(pssmRow));
        s0 = vreinterpretq_s64_s16(vmovl_s8(vqtbl2_s8(tbl, vget_low_u8(vreinterpretq_u8_s64(i0.lo)))));
        s1 = vreinterpretq_s64_s16(vmovl_s8(vqtbl2_s8(tbl, vget_low_u8(vreinterpretq_u8_s64(i1.lo)))));
    }
#else
    static inline simd_int lookupPair(simd_int lo, simd_int hi, LaneIdx idx) {
        return simdi16_srai(rawLookup(lo, hi, idx), 8);
    }

    static inline void lookupPssm2(const simd_int *pssmRow, LaneIdx i0, LaneIdx i1, simd_int &s0, simd_int &s1) {
        const simd_int pLo = pssmRow[0], pHi = pssmRow[1];
        s0 = lookupPair(pLo, pHi, i0);
        s1 = lookupPair(pLo, pHi, i1);
    }
#endif
};

template <typename T>
static inline T getLaneValue(const simd_int *v, int lane) {
    T value;
    memcpy(&value, reinterpret_cast<const char *>(v) + static_cast<size_t>(lane) * sizeof(T), sizeof(T));
    return value;
}

// scores[i] gets query position i of all lanes
template <typename T>
static inline void loadLaneScores(const int8_t *const *ptrs, simd_int *scores) {
    // transpose each 128 bit half
    const int lanes128 = 16 / sizeof(T);
    simd_int buf[2][lanes128];
    simd_int *in = buf[0];
    simd_int *out = buf[1];
    for (int l = 0; l < lanes128; l++) {
#ifdef AVX2
        const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ptrs[l]));
        const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ptrs[l + lanes128]));
        in[l] = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
#else
        in[l] = simdi_loadu(reinterpret_cast<const simd_int *>(ptrs[l]));
#endif
    }
    for (int n = lanes128; n > 1; n /= 2) {
        for (int l = 0; l < lanes128 / 2; l++) {
            out[2 * l] = simdi8_unpacklo(in[l], in[l + lanes128 / 2]);
            out[2 * l + 1] = simdi8_unpackhi(in[l], in[l + lanes128 / 2]);
        }
        std::swap(in, out);
    }
    for (int l = 0; l < lanes128; l++) {
        if (sizeof(T) == 1) {
            scores[l] = in[l];
        } else {
            scores[2 * l] = simdi16_srai(simdi8_unpacklo(in[l], in[l]), 8);
            scores[2 * l + 1] = simdi16_srai(simdi8_unpackhi(in[l], in[l]), 8);
        }
    }
}

static inline void packScoreTable(const int8_t scores[SwipeAligner::MAX_LETTERS], simd_int &lo, simd_int &hi) {
    int8_t lo8[sizeof(simd_int)], hi8[sizeof(simd_int)];
    for (size_t p = 0; p < sizeof(simd_int); p++) {
        lo8[p] = scores[p & 15];
        hi8[p] = scores[16 + (p & 15)];
    }
    lo = simdi_loadu(reinterpret_cast<const simd_int *>(lo8));
    hi = simdi_loadu(reinterpret_cast<const simd_int *>(hi8));
}

SwipeAligner::SwipeAligner(BaseMatrix *subMat, bool aaBiasCorrection, float aaBiasCorrectionScale, int gapOpen, int gapExtend)
    : subMat(subMat), alphabetSize(subMat->alphabetSize), aaBiasCorrection(aaBiasCorrection),
      aaBiasCorrectionScale(aaBiasCorrectionScale), gapOpen(gapOpen), gapExtend(gapExtend),
      isProfile(false), startWord(0), queryLength(0), minSub(0), maxSub(0), simd(new SimdData()) {
    if (alphabetSize > SwipeAligner::MAX_LETTERS) {
        Debug(Debug::ERROR) << "SWIPE supports alphabets of at most 32 letters\n";
        EXIT(EXIT_FAILURE);
    }
    for (int a = 0; a < alphabetSize; a++) {
        for (int b = 0; b < alphabetSize; b++) {
            int s = subMat->subMatrix[a][b];
            minSub = std::min(minSub, s);
            maxSub = std::max(maxSub, s);
        }
    }
#ifndef SWIPE_USE_NEON
    simd->matrixBuf = mem_align(ALIGN_INT, 4 * static_cast<size_t>(alphabetSize) * sizeof(simd_int));
    simd_int *matPtr = static_cast<simd_int *>(simd->matrixBuf);
    simd->scoreLo8 = matPtr;
    simd->scoreHi8 = matPtr + alphabetSize;
    simd->columnScores = matPtr + 2 * alphabetSize;
    for (int a = 0; a < alphabetSize; a++) {
        int8_t scores[MAX_LETTERS] = {0};
        for (int b = 0; b < alphabetSize; b++) {
            scores[b] = static_cast<int8_t>(subMat->subMatrix[b][a]);
        }
        packScoreTable(scores, simd->scoreLo8[a], simd->scoreHi8[a]);
    }
#endif
}

SwipeAligner::~SwipeAligner() {
    delete simd;
}

void SwipeAligner::resize(size_t length) {
    if (length <= simd->capacity) {
        return;
    }
    free(simd->queryBuf);
    const size_t cap = std::max(length, simd->capacity * 2);
    simd->capacity = cap;
#ifdef SWIPE_USE_NEON
    const size_t vecsPerRow = 5;
#else
    const size_t vecsPerRow = 7;
#endif
    simd->queryBuf = mem_align(ALIGN_INT, vecsPerRow * cap * sizeof(simd_int));
    simd_int *p = static_cast<simd_int *>(simd->queryBuf);
    simd->pssm8 = p;
    p += 2 * cap;
    simd->heColumn = reinterpret_cast<SwipeHePair *>(p);
    p += 2 * cap;
    simd->hColPrev = p;
#ifndef SWIPE_USE_NEON
    p += cap;
    simd->rowBias8 = p;
    p += cap;
    simd->rowBias16 = p;
#endif
}

bool SwipeAligner::calcBias(const Sequence *q) {
    bias.assign(q->L, 0);
    int minBias = 0;
    int maxBias = 0;
    if (aaBiasCorrection) {
        tmpBias.resize(q->L);
        SubstitutionMatrix::calcLocalAaBiasCorrection(subMat, q->numSequence, q->L, tmpBias.data(), aaBiasCorrectionScale);
        for (int i = 0; i < q->L; i++) {
            int8_t b = static_cast<int8_t>((tmpBias[i] < 0.0) ? tmpBias[i] - 0.5 : tmpBias[i] + 0.5);
            bias[i] = b;
            minBias = std::min(minBias, static_cast<int>(b));
            maxBias = std::max(maxBias, static_cast<int>(b));
        }
    }
    return minSub + minBias >= -128 && maxSub + maxBias <= 127;
}

void SwipeAligner::initQuery(const Sequence *q) {
    queryLength = q->L;
    isProfile = Parameters::isEqualDbtype(q->getSequenceType(), Parameters::DBTYPE_HMM_PROFILE);
    resize(static_cast<size_t>(queryLength));

    const bool gapsFitInt8 = (gapOpen <= 127 && gapExtend <= 127);
    if (isProfile) {
        startWord = gapsFitInt8 ? 0 : 1;
        const int8_t *mat = q->getAlignmentProfile();
        const int aaCount = static_cast<int>(Sequence::PROFILE_AA_SIZE);
        for (int i = 0; i < queryLength; i++) {
            int8_t scores[MAX_LETTERS] = {0};
            for (int b = 0; b < aaCount; b++) {
                scores[b] = mat[b * queryLength + i];
            }
            packScoreTable(scores, simd->pssm8[2 * i], simd->pssm8[2 * i + 1]);
        }
        return;
    }

    const bool pssmFitsInt8 = calcBias(q);
#ifdef SWIPE_USE_NEON
    // On NEON, vld1q_u8_x2/vld1q_s8_x2 + vqtbl2 lets both 8-bit and 16-bit AA share the pre-baked PSSM path
    if (!pssmFitsInt8) {
        startWord = 2;
        return;
    }
    startWord = gapsFitInt8 ? 0 : 1;
    for (int i = 0; i < queryLength; i++) {
        const int qa = q->numSequence[i];
        const int bi = bias[i];
        int8_t scores[MAX_LETTERS] = {0};
        for (int b = 0; b < alphabetSize; b++) {
            scores[b] = static_cast<int8_t>(subMat->subMatrix[b][qa] + bi);
        }
        packScoreTable(scores, simd->pssm8[2 * i], simd->pssm8[2 * i + 1]);
    }
#else
    if (minSub < -128 || maxSub > 127) {
        startWord = 2;
        return;
    }
    startWord = (pssmFitsInt8 && gapsFitInt8) ? 0 : 1;
    simd->query.assign(q->numSequence, q->numSequence + queryLength);
    simd->hasRowBias8 = false;
    simd->hasRowBias16 = false;
#endif
}

// Unified single-pass Block-Max (B=32) K=2 kernel for both signed 8-bit and unshifted 16-bit.
// Combines: fused vResetMask, AoS HE, exact S_min threshold, idle-lane sentinel, and sign-ext pssm8 reuse.
template <typename T, bool UsePssm, bool UsePairs>
void SwipeAligner::alignBlockMaxK2(const std::vector<size_t> &ids, const unsigned char *const *targets, const int *targetLengths, s_align *alignments, int minScore, const size_t *queryIds) {
    typedef SwipeOps<T> Op;
    typedef typename Op::BlkT BlkT;
    const int lanes = Op::LANES;
    int qLen = queryLength;
    const simd_int *pssm = simd->pssm8;
    SwipeHePair *heCol = simd->heColumn;
    simd_int *hColPrev = simd->hColPrev;
#ifndef SWIPE_USE_NEON
    const unsigned char *rowLetters = simd->query.data();
    const simd_int *rowBias = (sizeof(T) == 1) ? simd->rowBias8 : simd->rowBias16;
    const simd_int *scoreLo = simd->scoreLo8;
    const simd_int *scoreHi = simd->scoreHi8;
    simd_int *colScores = simd->columnScores;
#endif

    const simd_int vFloor = Op::set(Op::FLOOR);
    const simd_int vZero = simdi_setzero();
    const simd_int vGapO = Op::set(gapOpen);
    const simd_int vGapE = Op::set(gapExtend);

    for (int i = 0; i < qLen; i++) {
        heCol[i].h = vFloor;
        heCol[i].e = vFloor;
    }

    long laneTargetId[Op::LANES];
    int laneColumn[Op::LANES] = {};
    int laneColumns[Op::LANES];
    int laneBestCol[Op::LANES];
    int laneBestRow[Op::LANES];
    T laneBest[Op::LANES];
    const int8_t *laneProfile[2][Op::LANES];
    int laneQLen[Op::LANES];
    for (int l = 0; l < lanes; l++) {
        laneTargetId[l] = -1;
        laneBest[l] = static_cast<T>(Op::OVERFLOW_SCORE); // idle-lane sentinel
    }

    size_t next = 0;
    int active = 0;
    unsigned char letters[2][Op::LANES];
    T colMax[2][Op::LANES];
    BlkT colBlk[2][Op::LANES];
    T resetMaskArr[Op::LANES];
    LaneIdx idx[2];

    while (true) {
        bool anyReset = false;
        memset(resetMaskArr, 0, sizeof(resetMaskArr));
        for (int l = 0; l < lanes; l++) {
            while (laneTargetId[l] < 0 && next < ids.size()) {
                size_t id = ids[next++];
                if (targetLengths[id] <= 0) {
                    continue;
                }
                laneTargetId[l] = static_cast<long>(id);
                laneColumn[l] = 0;
                laneColumns[l] = targetLengths[id];
                const int sMin = UsePairs ? pairQueries[queryIds[id]].minScore : minScore;
                laneBest[l] = static_cast<T>(Op::FLOOR + std::min(std::max(0, sMin - 1), Op::OVERFLOW_SCORE - Op::FLOOR - 1));
                laneBestCol[l] = -1;
                laneBestRow[l] = -1;
                active++;
                resetMaskArr[l] = static_cast<T>(-1);
                anyReset = true;
            }
        }
        if (active == 0) {
            break;
        }

        for (int c = 0; c < 2; c++) {
            for (int l = 0; l < lanes; l++) {
                long id = laneTargetId[l];
                int col = laneColumn[l] + c;
                letters[c][l] = (id < 0 || col >= laneColumns[l]) ? 0 : targets[id][col];
            }
            idx[c] = Op::getLaneIndices(letters[c]);
#ifndef SWIPE_USE_NEON
            if (!UsePssm) {
                for (int a = 0; a < alphabetSize; a++) {
                    colScores[c * alphabetSize + a] = Op::lookupPair(scoreLo[a], scoreHi[a], idx[c]);
                }
            }
#endif
        }

        if (UsePairs) {
            qLen = 0;
            for (int l = 0; l < lanes; l++) {
                laneQLen[l] = 0;
                if (laneTargetId[l] >= 0) {
                    const PairQuery &query = pairQueries[queryIds[laneTargetId[l]]];
                    laneProfile[0][l] = pairProfiles.data() + query.profileOffset + letters[0][l] * query.stride;
                    laneProfile[1][l] = pairProfiles.data() + query.profileOffset + letters[1][l] * query.stride;
                    laneQLen[l] = query.length;
                    qLen = std::max(qLen, query.length);
                }
            }
        }

        const simd_int vResetMask = anyReset ? simdi_loadu(reinterpret_cast<const simd_int *>(resetMaskArr)) : vZero;
        const simd_int vLaneBest = simdi_loadu(reinterpret_cast<const simd_int *>(laneBest));
        simd_int vColMax0 = vLaneBest, vColMax1 = vLaneBest;
        simd_int vColBlk0 = vZero, vColBlk1 = vZero;
        simd_int vHd0 = vFloor, vHd1 = vFloor, vF0 = vFloor, vF1 = vFloor;
#ifndef SWIPE_USE_NEON
        const simd_int *W0 = colScores;
        const simd_int *W1 = colScores + alphabetSize;
#endif
        const LaneIdx idx0 = idx[0], idx1 = idx[1];

        for (int blk = 0, b0 = 0; b0 < qLen; blk++, b0 += SWIPE_BLOCK_ROWS) {
            const int b1 = std::min(b0 + SWIPE_BLOCK_ROWS, qLen);
            simd_int vBlkMax0 = vFloor, vBlkMax1 = vFloor;
            simd_int laneScores[2][SWIPE_BLOCK_ROWS];
            if (UsePairs) {
                for (int i = b0; i < b1; i += 16) {
                    for (int c = 0; c < 2; c++) {
                        const int8_t *ptrs[Op::LANES];
                        for (int l = 0; l < lanes; l++) {
                            ptrs[l] = (i < laneQLen[l]) ? laneProfile[c][l] + i : SWIPE_FLOOR_SCORES;
                        }
                        loadLaneScores<T>(ptrs, laneScores[c] + (i - b0));
                    }
                }
            }
            for (int i = b0; i < b1; i++) {
                simd_int s0, s1;
                if (UsePairs) {
                    s0 = laneScores[0][i - b0];
                    s1 = laneScores[1][i - b0];
                } else if (UsePssm) {
                    Op::lookupPssm2(pssm + 2 * i, idx0, idx1, s0, s1);
                } else {
#ifndef SWIPE_USE_NEON
                    const unsigned char qChar = rowLetters[i];
                    const simd_int rb = rowBias[i];
                    s0 = Op::addBias(W0[qChar], rb);
                    s1 = Op::addBias(W1[qChar], rb);
#endif
                }
                simd_int e = heCol[i].e;
                simd_int hl = heCol[i].h;
                if (anyReset) {
                    e = simdi8_blend(e, vFloor, vResetMask);
                    hl = simdi8_blend(hl, vFloor, vResetMask);
                }
                simd_int hBF0 = Op::max(Op::adds(vHd0, s0), e);
                simd_int h0 = Op::max(hBF0, vF0);
                simd_int e1 = Op::max(Op::gapSubs(e, vGapE), Op::gapSubs(h0, vGapO));
                vF0 = Op::max(Op::gapSubs(vF0, vGapE), Op::gapSubs(hBF0, vGapO));

                simd_int hBF1 = Op::max(Op::adds(vHd1, s1), e1);
                simd_int h1 = Op::max(hBF1, vF1);
                heCol[i].e = Op::max(Op::gapSubs(e1, vGapE), Op::gapSubs(h1, vGapO));
                heCol[i].h = h1;
                hColPrev[i] = h0;
                vF1 = Op::max(Op::gapSubs(vF1, vGapE), Op::gapSubs(hBF1, vGapO));

                vHd0 = hl;
                vHd1 = h0;
                vBlkMax0 = Op::max(vBlkMax0, h0);
                vBlkMax1 = Op::max(vBlkMax1, h1);
            }
            const simd_int vBlkId = Op::set(blk);
            vColBlk0 = simdi8_blend(vColBlk0, vBlkId, Op::gt(vBlkMax0, vColMax0));
            vColMax0 = Op::max(vColMax0, vBlkMax0);
            vColBlk1 = simdi8_blend(vColBlk1, vBlkId, Op::gt(vBlkMax1, vColMax1));
            vColMax1 = Op::max(vColMax1, vBlkMax1);
        }

        const bool imp0 = !simd_eq_all(vColMax0, vLaneBest);
        const bool imp1 = !simd_eq_all(vColMax1, vLaneBest);
        if (imp0) {
            simdi_storeu(reinterpret_cast<simd_int *>(colMax[0]), vColMax0);
            simdi_storeu(reinterpret_cast<simd_int *>(colBlk[0]), vColBlk0);
        }
        if (imp1) {
            simdi_storeu(reinterpret_cast<simd_int *>(colMax[1]), vColMax1);
            simdi_storeu(reinterpret_cast<simd_int *>(colBlk[1]), vColBlk1);
        }

        for (int c = 0; c < 2; c++) {
            const bool imp = (c == 0) ? imp0 : imp1;
            for (int l = 0; l < lanes; l++) {
                if (laneTargetId[l] < 0) {
                    continue;
                }
                if (imp && colMax[c][l] > laneBest[l]) {
                    const T cm = colMax[c][l];
                    laneBest[l] = cm;
                    laneBestCol[l] = laneColumn[l];
                    if (cm < Op::OVERFLOW_SCORE) {
                        int blk = static_cast<int>(colBlk[c][l]);
                        int found = -1;
                        while (blk * SWIPE_BLOCK_ROWS < qLen && found < 0) {
                            const int r0 = blk * SWIPE_BLOCK_ROWS;
                            const int r1 = std::min(r0 + SWIPE_BLOCK_ROWS, qLen);
                            for (int r = r0; r < r1; r++) {
                                const T hv = (c == 0)
                                    ? getLaneValue<T>(hColPrev + r, l)
                                    : getLaneValue<T>(&heCol[r].h, l);
                                if (hv == cm) {
                                    found = r;
                                    break;
                                }
                            }
                            blk += Op::BLK_WRAP;
                        }
                        laneBestRow[l] = found;
                    }
                }
                laneColumn[l]++;
                if (laneColumn[l] == laneColumns[l] || laneBest[l] >= Op::OVERFLOW_SCORE) {
                    s_align &a = alignments[laneTargetId[l]];
                    const int score = (laneBestCol[l] < 0) ? 0 : (static_cast<int>(laneBest[l]) - Op::FLOOR);
                    a.score1 = score;
                    a.dbEndPos1 = (score == 0) ? -1 : laneBestCol[l];
                    a.qEndPos1 = (score == 0) ? -1 : laneBestRow[l];
                    a.word = (laneBest[l] >= Op::OVERFLOW_SCORE) ? (Op::WORD + 1) : Op::WORD;
                    laneTargetId[l] = -1;
                    laneBest[l] = static_cast<T>(Op::OVERFLOW_SCORE);
                    active--;
                }
            }
        }
    }
}

void SwipeAligner::alignForward(size_t count, const unsigned char *const *targets, const int *targetLengths, s_align *alignments, int minScore, const size_t *queryIds) {
    s_align init = {};
    init.qStartPos1 = -1;
    init.dbStartPos1 = -1;
    init.qEndPos1 = -1;
    init.dbEndPos1 = -1;
    init.ref_end2 = -1;
    init.word = startWord;
    std::fill_n(alignments, count, init);
    if (queryIds != NULL) {
        startWord = 0;
        queryLength = 0;
        for (size_t i = 0; i < count; i++) {
            const PairQuery &query = pairQueries[queryIds[i]];
            alignments[i].word = query.startWord;
            queryLength = std::max(queryLength, query.length);
        }
        resize(static_cast<size_t>(queryLength));
    }

    for (int word = startWord; word < 2; word++) {
        targetIds.clear();
        for (size_t i = 0; i < count; i++) {
            if (alignments[i].word == word) {
                targetIds.push_back(i);
            }
        }
        if (targetIds.empty()) {
            continue;
        }
        const size_t lanes = static_cast<size_t>((word == 0) ? SwipeOps<int8_t>::LANES : SwipeOps<int16_t>::LANES);
        if (targetIds.size() > lanes) {
            // longest query first, a new target only resets rows up to qLen
            SORT_SERIAL(targetIds.begin(), targetIds.end(), [&](size_t a, size_t b) {
                if (queryIds != NULL && pairQueries[queryIds[a]].length != pairQueries[queryIds[b]].length) {
                    return pairQueries[queryIds[a]].length > pairQueries[queryIds[b]].length;
                }
                return targetLengths[a] > targetLengths[b];
            });
        }
        if (queryIds != NULL && word == 0) {
            alignBlockMaxK2<int8_t, true, true>(targetIds, targets, targetLengths, alignments, minScore, queryIds);
        } else if (queryIds != NULL) {
            alignBlockMaxK2<int16_t, true, true>(targetIds, targets, targetLengths, alignments, minScore, queryIds);
        } else if (word == 0) {
#ifdef SWIPE_USE_NEON
            alignBlockMaxK2<int8_t, true>(targetIds, targets, targetLengths, alignments, minScore);
#else
            if (isProfile) {
                alignBlockMaxK2<int8_t, true>(targetIds, targets, targetLengths, alignments, minScore);
            } else {
                if (!simd->hasRowBias8) {
                    for (int i = 0; i < queryLength; i++) {
                        simd->rowBias8[i] = simdi8_set(static_cast<char>(bias[i]));
                    }
                    simd->hasRowBias8 = true;
                }
                alignBlockMaxK2<int8_t, false>(targetIds, targets, targetLengths, alignments, minScore);
            }
#endif
        } else {
#ifdef SWIPE_USE_NEON
            alignBlockMaxK2<int16_t, true>(targetIds, targets, targetLengths, alignments, minScore);
#else
            if (isProfile) {
                alignBlockMaxK2<int16_t, true>(targetIds, targets, targetLengths, alignments, minScore);
            } else {
                if (!simd->hasRowBias16) {
                    for (int i = 0; i < queryLength; i++) {
                        simd->rowBias16[i] = simdi16_set(static_cast<short>(bias[i]));
                    }
                    simd->hasRowBias16 = true;
                }
                alignBlockMaxK2<int16_t, false>(targetIds, targets, targetLengths, alignments, minScore);
            }
#endif
        }
    }
}

// one alignment per lane, start positions stay -1 if the band is too narrow
template <typename T>
void SwipeAligner::alignBand(const size_t *ids, int count, int width, int columns, const unsigned char *const *targets, s_align *alignments, const size_t *queryIds, std::string *backtraces) {
    typedef SwipeOps<T> Op;
    // 4 bit per cell
    const int cellsPerLane = 2 * sizeof(T);
    const size_t traceWidth = width / cellsPerLane;
    const size_t traceSize = columns * traceWidth + 2 * (width + 1);
    if (traceSize > simd->traceCapacity) {
        free(simd->trace);
        simd->traceCapacity = traceSize;
        simd->trace = static_cast<simd_int *>(mem_align(ALIGN_INT, traceSize * sizeof(simd_int)));
    }
    simd_int *trace = simd->trace;
    SwipeHePair *band = reinterpret_cast<SwipeHePair *>(trace + columns * traceWidth);

    const simd_int vFloor = Op::set(Op::FLOOR);
    const simd_int vZero = simdi_setzero();
    const simd_int vGapO = Op::set(gapOpen);
    const simd_int vGapE = Op::set(gapExtend);
    const simd_int vOne = Op::set(1);
    const simd_int vTwo = Op::set(2);
    const simd_int vThree = Op::set(3);
    const simd_int vFour = Op::set(4);
    const simd_int vEight = Op::set(8);
    for (int k = 0; k <= width; k++) {
        band[k].h = vFloor;
        band[k].e = vFloor;
    }

    const int8_t *ptrs[Op::LANES];
    std::fill_n(ptrs, Op::LANES, SWIPE_FLOOR_SCORES);
    // c columns before the end position, which is at the band center, rows after it are not needed
    for (int c = columns - 1; c >= 0; c--) {
        const int8_t *laneProfile[Op::LANES];
        int laneRow[Op::LANES];
        for (int l = 0; l < count; l++) {
            const s_align &a = alignments[ids[l]];
            const PairQuery &query = pairQueries[queryIds[ids[l]]];
            const int column = a.dbEndPos1 - c;
            laneProfile[l] = (column < 0) ? NULL : pairProfiles.data() + query.profileOffset + targets[ids[l]][column] * query.stride;
            laneRow[l] = a.qEndPos1 - c - width / 2;
        }

        simd_int *traceColumn = trace + c * traceWidth;
        simd_int vHBF = vFloor;
        simd_int vF = vFloor;
        simd_int vCodes = vZero;
        for (int k0 = 0; k0 < width && k0 <= width / 2 + c; k0 += 16) {
            for (int l = 0; l < count; l++) {
                const int row = laneRow[l] + k0;
                ptrs[l] = (laneProfile[l] != NULL && row > -16) ? laneProfile[l] + row : SWIPE_FLOOR_SCORES;
            }
            simd_int scores[16];
            loadLaneScores<T>(ptrs, scores);
            for (int k = k0; k < k0 + 16; k++) {
                const simd_int vHd = Op::adds(band[k].h, scores[k - k0]);
                const simd_int vEe = Op::gapSubs(band[k + 1].e, vGapE);
                const simd_int vE = Op::max(vEe, Op::gapSubs(band[k + 1].h, vGapO));
                const simd_int vFe = Op::gapSubs(vF, vGapE);
                vF = Op::max(vFe, Op::gapSubs(vHBF, vGapO));
                vHBF = Op::max(vHd, vE);
                const simd_int vH = Op::max(vHBF, vF);
                band[k].h = vH;
                band[k].e = vE;
                // 0 start, 1 match, 2 from e, 3 from f, 4 extends e, 8 extends f
                simd_int vCode = simdi8_blend(vThree, vTwo, Op::eq(vH, vE));
                vCode = simdi8_blend(vCode, vOne, Op::eq(vH, vHd));
                vCode = simdi_andnot(Op::eq(vH, vFloor), vCode);
                vCode = simdi_or(vCode, simdi_and(Op::eq(vE, vEe), vFour));
                vCode = simdi_or(vCode, simdi_and(Op::eq(vF, vFe), vEight));
                vCodes = simdi_or(simdi16_slli(vCodes, 4), vCode);
                if ((k + 1) % cellsPerLane == 0) {
                    traceColumn[k / cellsPerLane] = vCodes;
                    vCodes = vZero;
                }
            }
        }
    }

    for (int l = 0; l < count; l++) {
        s_align &a = alignments[ids[l]];
        if (getLaneValue<T>(&band[width / 2].h, l) - Op::FLOOR != static_cast<int>(a.score1)) {
            continue;
        }
        const PairQuery &query = pairQueries[queryIds[ids[l]]];
        const int8_t *queryLetters = pairProfiles.data() + query.profileOffset + alphabetSize * query.stride;
        const unsigned char *target = targets[ids[l]];
        std::string &backtrace = backtraces[ids[l]];
        backtrace.clear();
        int k = width / 2;
        int gap = 0;
        for (int c = 0; c < columns; ) {
            const int codes = getLaneValue<T>(trace + c * traceWidth + k / cellsPerLane, l);
            const int code = codes >> (4 * (cellsPerLane - 1 - k % cellsPerLane));
            const int state = (gap != 0) ? gap : (code & 3);
            if (state == 0) {
                break;
            }
            if (state == 1) {
                backtrace.push_back('M');
                a.dbStartPos1 = a.dbEndPos1 - c;
                a.qStartPos1 = a.qEndPos1 - c + k - width / 2;
                a.identicalAACnt += (queryLetters[a.qStartPos1] == target[a.dbStartPos1]);
                c++;
            } else if (state == 2) {
                backtrace.push_back('D');
                gap = (code & 4) ? 2 : 0;
                c++;
                k++;
            } else {
                backtrace.push_back('I');
                gap = (code & 8) ? 3 : 0;
                k--;
            }
        }
        std::reverse(backtrace.begin(), backtrace.end());
    }
}

void SwipeAligner::alignBackward(size_t count, const unsigned char *const *targets, const int *targetLengths, s_align *alignments, const size_t *queryIds, int covMode, float covThr, std::string *backtraces) {
    targetIds.clear();
    for (size_t i = 0; i < count; i++) {
        s_align &a = alignments[i];
        const PairQuery &query = pairQueries[queryIds[i]];
        if (a.word < 2 && a.score1 > 0 && static_cast<int>(a.score1) >= query.minScore) {
            a.qCov = SmithWaterman::computeCov(0, a.qEndPos1, query.length);
            a.tCov = SmithWaterman::computeCov(0, a.dbEndPos1, targetLengths[i]);
            if (query.startWord < 2 && Util::hasCoverage(covThr, covMode, a.qCov, a.tCov)) {
                targetIds.push_back(i);
            }
        }
    }

    for (int width = MIN_BAND_WIDTH; targetIds.empty() == false; width *= 2) {
        const auto countColumns = [&](size_t id) {
            return std::min(alignments[id].dbEndPos1, alignments[id].qEndPos1 + width / 2) + 1;
        };
        SORT_SERIAL(targetIds.begin(), targetIds.end(), [&](size_t a, size_t b) {
            if (alignments[a].word != alignments[b].word) {
                return alignments[a].word < alignments[b].word;
            }
            return countColumns(a) > countColumns(b);
        });
        size_t remaining = 0;
        for (size_t start = 0, end = 0; start < targetIds.size(); start = end) {
            const int word = alignments[targetIds[start]].word;
            const size_t lanes = static_cast<size_t>((word == 0) ? SwipeOps<int8_t>::LANES : SwipeOps<int16_t>::LANES);
            const int columns = countColumns(targetIds[start]);
            end = start + 1;
            if (static_cast<size_t>(columns) * width > MAX_TRACE_CELLS) {
                continue;
            }
            while (end < targetIds.size() && end - start < lanes && alignments[targetIds[end]].word == word) {
                end++;
            }
            if (word == 0) {
                alignBand<int8_t>(&targetIds[start], end - start, width, columns, targets, alignments, queryIds, backtraces);
            } else {
                alignBand<int16_t>(&targetIds[start], end - start, width, columns, targets, alignments, queryIds, backtraces);
            }
            for (size_t i = start; i < end; i++) {
                s_align &a = alignments[targetIds[i]];
                if (a.qStartPos1 < 0) {
                    targetIds[remaining++] = targetIds[i];
                    continue;
                }
                a.qCov = SmithWaterman::computeCov(a.qStartPos1, a.qEndPos1, pairQueries[queryIds[targetIds[i]]].length);
                a.tCov = SmithWaterman::computeCov(a.dbStartPos1, a.dbEndPos1, targetLengths[targetIds[i]]);
            }
        }
        targetIds.resize(remaining);
    }
}

void SwipeAligner::removeQueries(size_t firstId) {
    pairProfiles.resize(pairQueries[firstId].profileOffset - 16);
    pairQueries.resize(firstId);
}

size_t SwipeAligner::addQuery(const Sequence *q, int minScore) {
    isProfile = Parameters::isEqualDbtype(q->getSequenceType(), Parameters::DBTYPE_HMM_PROFILE);
    const bool pssmFitsInt8 = isProfile || calcBias(q);
    const bool gapsFitInt8 = (gapOpen <= 127 && gapExtend <= 127);
    // 16 floor scores before every letter, query letters after the last one
    const size_t offset = pairProfiles.size() + 16;
    const size_t stride = (static_cast<size_t>(q->L) + 15) / 16 * 16 + 16;
    pairProfiles.resize(offset + (alphabetSize + 1) * stride, -128);
    memcpy(pairProfiles.data() + offset + alphabetSize * stride, q->numSequence, q->L);
    for (int a = 0; a < alphabetSize; a++) {
        int8_t *scores = pairProfiles.data() + offset + a * stride;
        if (isProfile == false) {
            for (int i = 0; i < q->L; i++) {
                scores[i] = static_cast<int8_t>(subMat->subMatrix[a][q->numSequence[i]] + bias[i]);
            }
        } else if (a < static_cast<int>(Sequence::PROFILE_AA_SIZE)) {
            memcpy(scores, q->getAlignmentProfile() + a * q->L, q->L);
        } else {
            memset(scores, 0, q->L);
        }
    }
    const int word = pssmFitsInt8 ? (gapsFitInt8 ? 0 : 1) : 2;
    pairQueries.push_back({offset, stride, q->L, minScore, word});
    return pairQueries.size() - 1;
}
