// the kernels are 128 or 256 bit wide, also in an AVX512 build
#define MMSEQS_FORCE_SIMD256 1

#include "simd.h"
#include "SwipeAligner.h"
#include "SubstitutionMatrix.h"
#include "Sequence.h"
#include "Parameters.h"
#include "Debug.h"
#include "Util.h"
#include "FastSort.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <type_traits>

// ARM Clang >= 20.1.5 may define AVX2 (32B SIMDe vectors) alongside NEON; only use 16B NEON intrinsics when vector width is 16B
#if defined(SIMDE_ARM_NEON_A64V8_NATIVE) && !defined(AVX2) && !defined(AVX512)
#define SWIPE_USE_NEON 1
#endif

static const int SWIPE_BLOCK_ROWS = 32;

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
    simd_int *ring = NULL;
    size_t ringCapacity = 0;
    simd_int *band = NULL;
    size_t bandCapacity = 0;
    simd_int *trace = NULL;
    size_t traceCapacity = 0;
    std::vector<unsigned char> query;
#ifndef SWIPE_USE_NEON
    void *matrixBuf = NULL;
    simd_int *scoreLo8 = NULL;
    simd_int *scoreHi8 = NULL;
    simd_int *columnScores = NULL;
    simd_int *rowBias8 = NULL;
    simd_int *rowBias16 = NULL;
    bool hasRowBias8 = false;
    bool hasRowBias16 = false;
#endif

    ~SimdData() {
        free(queryBuf);
        free(ring);
        free(band);
        free(trace);
#ifndef SWIPE_USE_NEON
        free(matrixBuf);
#endif
    }
};

bool SwipeAligner::isSupported() {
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
    // Below one full 8-bit vector of targets, lane underutilization makes SWIPE slower than striped Farrar
    return sizeof(simd_int);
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
    static inline simd_int sub(simd_int a, simd_int b) { return simdi8_sub(a, b); }
    static inline simd_int gapSubs(simd_int a, simd_int b) { return simdi8_subs(a, b); }
    static inline simd_int addBias(simd_int s, simd_int rb) { return simdi8_adds(s, rb); }

#ifdef SWIPE_USE_NEON
    static inline LaneIdx getLaneIndices(const unsigned char *letters) {
        return { simdi_loadu(reinterpret_cast<const simd_int *>(letters)) };
    }

    // (codes << 4) | (code & 15)
    static inline simd_int insertCode(simd_int codes, simd_int code) {
        return vreinterpretq_s64_u8(vsliq_n_u8(vreinterpretq_u8_s64(code), vreinterpretq_u8_s64(codes), 4));
    }

    static inline simd_int lookupPair(simd_int lo, simd_int hi, LaneIdx idx) {
        uint8x16x2_t tbl = {{vreinterpretq_u8_s64(lo), vreinterpretq_u8_s64(hi)}};
        return vreinterpretq_s64_u8(vqtbl2q_u8(tbl, vreinterpretq_u8_s64(idx.lo)));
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
    static inline simd_int sub(simd_int a, simd_int b) { return simdi16_sub(a, b); }
    static inline simd_int gapSubs(simd_int a, simd_int b) { return simdui16_subs(a, b); }
    static inline simd_int addBias(simd_int s, simd_int rb) { return simdi16_add(s, rb); }

#ifdef SWIPE_USE_NEON
    static inline LaneIdx getLaneIndices(const unsigned char *letters) {
        return { vreinterpretq_s64_u8(vcombine_u8(vld1_u8(letters), vdup_n_u8(0))) };
    }

    static inline simd_int insertCode(simd_int codes, simd_int code) {
        return vreinterpretq_s64_u16(vsliq_n_u16(vreinterpretq_u16_s64(code), vreinterpretq_u16_s64(codes), 4));
    }

    static inline simd_int lookupPair(simd_int lo, simd_int hi, LaneIdx idx) {
        int8x16x2_t tbl = {{vreinterpretq_s8_s64(lo), vreinterpretq_s8_s64(hi)}};
        return vreinterpretq_s64_s16(vmovl_s8(vqtbl2_s8(tbl, vget_low_u8(vreinterpretq_u8_s64(idx.lo)))));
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

    simd->query.assign(q->numSequence, q->numSequence + queryLength);
    bias.assign(queryLength, 0);
    int minBias = 0;
    int maxBias = 0;
    if (aaBiasCorrection) {
        tmpBias.resize(queryLength);
        SubstitutionMatrix::calcLocalAaBiasCorrection(subMat, q->numSequence, queryLength, tmpBias.data(), aaBiasCorrectionScale);
        for (int i = 0; i < queryLength; i++) {
            int8_t b = static_cast<int8_t>((tmpBias[i] < 0.0) ? tmpBias[i] - 0.5 : tmpBias[i] + 0.5);
            bias[i] = b;
            minBias = std::min(minBias, static_cast<int>(b));
            maxBias = std::max(maxBias, static_cast<int>(b));
        }
    }

    const bool pssmFitsInt8 = (minSub + minBias >= -128 && maxSub + maxBias <= 127);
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
    simd->hasRowBias8 = false;
    simd->hasRowBias16 = false;
#endif
}

// Unified single-pass Block-Max (B=32) K=2 kernel for both signed 8-bit and unshifted 16-bit.
// Combines: fused vResetMask, AoS HE, exact S_min threshold, idle-lane sentinel, and sign-ext pssm8 reuse.
template <typename T, bool UsePssm>
void SwipeAligner::alignBlockMaxK2(const std::vector<size_t> &ids, const unsigned char *const *targets, const int *targetLengths, s_align *alignments, int minScore) {
    typedef SwipeOps<T> Op;
    typedef typename Op::BlkT BlkT;
    const int lanes = Op::LANES;
    const int qLen = queryLength;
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

    const T initBest = static_cast<T>(Op::FLOOR + std::min(std::max(0, minScore - 1), Op::OVERFLOW_SCORE - Op::FLOOR - 1));
    const simd_int vFloor = Op::set(Op::FLOOR);
    const simd_int vZero = simdi_setzero();
    const simd_int vGapO = Op::set(gapOpen);
    const simd_int vGapE = Op::set(gapExtend);

    for (int i = 0; i < qLen; i++) {
        heCol[i].h = vFloor;
        heCol[i].e = vFloor;
    }

    long laneTargetId[Op::LANES];
    int laneColumn[Op::LANES];
    int laneColumns[Op::LANES];
    int laneBestCol[Op::LANES];
    int laneBestRow[Op::LANES];
    T laneBest[Op::LANES];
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
                laneBest[l] = initBest;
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
            for (int i = b0; i < b1; i++) {
                simd_int s0, s1;
#ifdef SWIPE_USE_NEON
                Op::lookupPssm2(pssm + 2 * i, idx0, idx1, s0, s1);
#else
                if (UsePssm) {
                    Op::lookupPssm2(pssm + 2 * i, idx0, idx1, s0, s1);
                } else {
                    const unsigned char qChar = rowLetters[i];
                    const simd_int rb = rowBias[i];
                    s0 = Op::addBias(W0[qChar], rb);
                    s1 = Op::addBias(W1[qChar], rb);
                }
#endif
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

void SwipeAligner::alignForward(size_t count, const unsigned char *const *targets, const int *targetLengths, s_align *alignments, int minScore) {
    s_align init = {};
    init.qStartPos1 = -1;
    init.dbStartPos1 = -1;
    init.qEndPos1 = -1;
    init.dbEndPos1 = -1;
    init.ref_end2 = -1;
    init.word = startWord;
    std::fill_n(alignments, count, init);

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
            SORT_SERIAL(targetIds.begin(), targetIds.end(), [targetLengths](size_t a, size_t b) {
                return targetLengths[a] > targetLengths[b];
            });
        }
        if (word == 0) {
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

// a where mask is set, else b
static inline simd_int laneSelect(simd_int mask, simd_int a, simd_int b) {
#ifdef SWIPE_USE_NEON
    return vreinterpretq_s64_u8(vbslq_u8(vreinterpretq_u8_s64(mask), vreinterpretq_u8_s64(a), vreinterpretq_u8_s64(b)));
#else
    return simdi8_blend(b, a, mask);
#endif
}

static void reserveVectors(simd_int *&buffer, size_t &capacity, size_t size) {
    if (size > capacity) {
        free(buffer);
        capacity = size;
        buffer = malloc_simd_int(capacity * sizeof(simd_int));
    }
}

template <typename T>
void SwipeAligner::fillRing(const TargetBand *bands, size_t bandCount, const unsigned char *const *targets, int ringSize, int m) {
    unsigned char letters[SwipeOps<T>::LANES];
    T valid[SwipeOps<T>::LANES];
    for (int l = 0; l < SwipeOps<T>::LANES; l++) {
        letters[l] = 0;
        valid[l] = 0;
        if (static_cast<size_t>(l) >= bandCount) {
            continue;
        }
        const TargetBand &targetBand = bands[l];
        int j = m + targetBand.offset;
        if (j >= 0 && j < targetBand.columnEnd) {
            letters[l] = targets[targetBand.id][j];
            valid[l] = static_cast<T>(-1);
        }
    }
    int idx = m & (ringSize - 1);
    simd->ring[idx] = simdi_loadu(reinterpret_cast<const simd_int *>(valid));
    reinterpret_cast<LaneIdx *>(simd->ring + ringSize)[idx] = SwipeOps<T>::getLaneIndices(letters);
}

template <typename T>
static inline int getTraceCode(const simd_int *trace, int traceWidth, int lane, int row, int column) {
    const int codesPerLane = 2 * sizeof(T);
    int codes = getLaneValue<T>(trace + static_cast<size_t>(row) * traceWidth + column / codesPerLane, lane);
    return (codes >> (4 * (codesPerLane - 1 - column % codesPerLane))) & 15;
}

template <typename T>
void SwipeAligner::alignBand(const TargetBand *bands, size_t bandCount, int width, const unsigned char *const *targets, s_align *alignments, std::string *backtraces) {
    typedef SwipeOps<T> Op;
    int ringSize = 1;
    while (ringSize < width) {
        ringSize *= 2;
    }
    int ringMask = ringSize - 1;
    reserveVectors(simd->ring, simd->ringCapacity, ringSize * (1 + sizeof(LaneIdx) / sizeof(simd_int)));
    const simd_int *ringValid = simd->ring;
    const LaneIdx *ringLetters = reinterpret_cast<const LaneIdx *>(simd->ring + ringSize);
    reserveVectors(simd->band, simd->bandCapacity, 2 * (width + 1));
    const simd_int vFloor = Op::set(Op::FLOOR);
    const simd_int vZero = simdi_setzero();
    const simd_int vGapO = Op::set(gapOpen);
    const simd_int vGapE = Op::set(gapExtend);

    int rowLo = INT_MAX;
    int rowHi = 0;
    for (size_t l = 0; l < bandCount; l++) {
        rowLo = std::min(rowLo, bands[l].rowBegin);
        rowHi = std::max(rowHi, bands[l].rowEnd);
    }
    // 4 bit trace codes
    const int codesPerLane = 2 * sizeof(T);
    int traceWidth = (width + codesPerLane - 1) / codesPerLane;
    reserveVectors(simd->trace, simd->traceCapacity, static_cast<size_t>(rowHi - rowLo) * traceWidth);
    simd_int *trace = simd->trace;
    simd_int *hRow = simd->band;
    simd_int *fRow = simd->band + width + 1;
    for (int k = 0; k <= width; k++) {
        hRow[k] = vFloor;
        fRow[k] = vFloor;
    }

    for (int m = rowLo; m < rowLo + width - 1; m++) {
        fillRing<T>(bands, bandCount, targets, ringSize, m);
    }

    const simd_int vOne = Op::set(1);
    const simd_int vTwo = Op::set(2);
    const simd_int vThree = Op::set(3);
    const simd_int vFour = Op::set(4);
    const simd_int vEight = Op::set(8);
    for (int r = rowLo; r < rowHi; r++) {
        fillRing<T>(bands, bandCount, targets, ringSize, r + width - 1);
#ifdef SWIPE_USE_NEON
        const simd_int scoreLo = simd->pssm8[2 * r];
        const simd_int scoreHi = simd->pssm8[2 * r + 1];
#else
        const simd_int scoreLo = simd->scoreLo8[simd->query[r]];
        const simd_int scoreHi = simd->scoreHi8[simd->query[r]];
        const simd_int rowBias = Op::set(bias[r]);
#endif
        simd_int vHl = vFloor;
        simd_int vE = vFloor;
        simd_int *traceRow = trace + static_cast<size_t>(r - rowLo) * traceWidth;
        simd_int codes = vZero;
        for (int k = 0; k < width; k++) {
            int ringIndex = (r + k) & ringMask;
            simd_int score = Op::lookupPair(scoreLo, scoreHi, ringLetters[ringIndex]);
#ifndef SWIPE_USE_NEON
            score = Op::addBias(score, rowBias);
#endif
            simd_int diag = Op::adds(hRow[k], score);
            // E from H before E of the left cell
            simd_int eo = Op::gapSubs(vHl, vGapO);
            simd_int ee = Op::gapSubs(vE, vGapE);
            vE = Op::max(eo, ee);
            simd_int fo = Op::gapSubs(hRow[k + 1], vGapO);
            simd_int fe = Op::gapSubs(fRow[k + 1], vGapE);
            simd_int f = Op::max(fo, fe);
            simd_int hBeforeE = laneSelect(ringValid[ringIndex], Op::max(diag, f), vFloor);
            simd_int h = laneSelect(ringValid[ringIndex], Op::max(hBeforeE, vE), vFloor);
            // 1 diagonal, 2 E, 3 F, +4/+8 extends E/F
            simd_int code = laneSelect(Op::eq(h, vE), vTwo, vThree);
            code = laneSelect(Op::eq(h, diag), vOne, code);
            code = simdi_andnot(Op::eq(h, vFloor), code);
            code = simdi_or(code, simdi_and(Op::eq(vE, ee), vFour));
            code = simdi_or(code, simdi_and(Op::eq(f, fe), vEight));
            codes = (k % codesPerLane == 0) ? code : simdi_or(simdi16_slli(codes, 4), code);
            if (k % codesPerLane == codesPerLane - 1) {
                traceRow[k / codesPerLane] = codes;
            }
            hRow[k] = h;
            fRow[k] = f;
            vHl = hBeforeE;
        }
        if (width % codesPerLane != 0) {
            for (int k = width; k % codesPerLane != 0; k++) {
                codes = simdi16_slli(codes, 4);
            }
            traceRow[width / codesPerLane] = codes;
        }
        // the forward pass ends at the band center
        for (size_t l = 0; l < bandCount; l++) {
            if (r == bands[l].rowEnd - 1) {
                alignments[bands[l].id].score1 = getLaneValue<T>(hRow + width / 2, l) - Op::FLOOR;
            }
        }
    }

    for (size_t l = 0; l < bandCount; l++) {
        s_align &a = alignments[bands[l].id];
        std::string &backtrace = backtraces[bands[l].id];
        backtrace.clear();
        // too narrow
        if (a.score1 < bands[l].minScore || a.score1 == 0) {
            continue;
        }
        const unsigned char *t = targets[bands[l].id];
        int offset = bands[l].offset;
        int r = a.qEndPos1;
        int k = width / 2;
        int state = 0;
        uint32_t identities = 0;
        while (true) {
            int code = getTraceCode<T>(trace, traceWidth, l, r - rowLo, k);
            if (state == 0) {
                if ((code & 3) == 1) {
                    backtrace.push_back('M');
                    identities += (simd->query[r] == t[r + offset + k]);
                    if (r == rowLo || (getTraceCode<T>(trace, traceWidth, l, r - 1 - rowLo, k) & 3) == 0) {
                        break;
                    }
                    r--;
                    continue;
                }
                state = ((code & 3) == 2) ? 1 : 2;
            }
            if (state == 1) {
                backtrace.push_back('D');
                state = (code & 4) ? 1 : 0;
                k--;
            } else {
                backtrace.push_back('I');
                state = (code & 8) ? 2 : 0;
                r--;
                k++;
            }
            if (r < rowLo || k < 0 || k >= width) {
                break;
            }
        }
        std::reverse(backtrace.begin(), backtrace.end());
        a.qStartPos1 = r;
        a.dbStartPos1 = r + offset + k;
        a.identicalAACnt = identities;
    }
}

void SwipeAligner::alignBanded(size_t count, const unsigned char *const *targets, s_align *alignments, std::string *backtraces) {
    targetBands.clear();
    for (size_t i = 0; i < count; i++) {
        const s_align &a = alignments[i];
        if (a.word < 2) {
            targetBands.push_back({ i, a.word, a.score1, 0, 0, a.qEndPos1 + 1, a.dbEndPos1 + 1 });
        }
    }
    // double the band until it reaches the forward score
    for (int width = MIN_BAND_WIDTH; targetBands.empty() == false; width = 2 * width - 1) {
        if (canTraceBack(queryLength, width) == false) {
            for (size_t i = 0; i < targetBands.size(); i++) {
                alignments[targetBands[i].id].word = 2;
            }
            break;
        }
        for (size_t i = 0; i < targetBands.size(); i++) {
            TargetBand &targetBand = targetBands[i];
            targetBand.offset = targetBand.columnEnd - targetBand.rowEnd - width / 2;
            targetBand.rowBegin = std::max(0, -targetBand.offset - (width - 1));
        }
        SORT_SERIAL(targetBands.begin(), targetBands.end(), TargetBand::compareByWordAndRow);
        size_t remaining = 0;
        size_t start = 0;
        while (start < targetBands.size()) {
            int word = targetBands[start].word;
            size_t lanes = (word == 0) ? SwipeOps<int8_t>::LANES : SwipeOps<int16_t>::LANES;
            size_t end = start + 1;
            while (end < targetBands.size() && end - start < lanes && targetBands[end].word == word) {
                end++;
            }
            if (word == 0) {
                alignBand<int8_t>(&targetBands[start], end - start, width, targets, alignments, backtraces);
            } else {
                alignBand<int16_t>(&targetBands[start], end - start, width, targets, alignments, backtraces);
            }
            for (size_t l = start; l < end; l++) {
                if (alignments[targetBands[l].id].score1 < targetBands[l].minScore) {
                    targetBands[remaining++] = targetBands[l];
                }
            }
            start = end;
        }
        targetBands.resize(remaining);
    }
}

static const size_t TRACE_PREFETCH_ROWS = 16;

template <typename T>
static inline void setLaneValue(simd_int *v, int lane, T value) {
    memcpy(reinterpret_cast<char *>(v) + static_cast<size_t>(lane) * sizeof(T), &value, sizeof(T));
}

// 1 from E, 2 from F, 4/8 opens E/F
template <typename T>
static inline simd_int addTraceCode(simd_int codes, simd_int fromE, simd_int fromF, simd_int openE, simd_int openF, bool first) {
    typedef SwipeOps<T> Op;
#ifdef SWIPE_USE_NEON
    simd_int code = laneSelect(Op::set(1), fromE, fromF);
    code = laneSelect(Op::set(3), code, openE);
    code = laneSelect(Op::set(7), code, openF);
    return first ? code : Op::insertCode(codes, code);
#else
    // masks sum to the negated code
    simd_int code = Op::adds(Op::adds(openF, openF), openE);
    code = Op::adds(Op::adds(code, code), fromF);
    code = Op::adds(Op::adds(code, code), fromE);
    return Op::sub(first ? simdi_setzero() : simdi16_slli(codes, 4), code);
#endif
}

template <typename T>
static inline void computeBandCell(simd_int *hRow, simd_int *fRow, int k, simd_int score, bool masked, bool first, simd_int vDropped, simd_int vGapO, simd_int vGapE,
                                   simd_int vGapOOffsetAdd, simd_int vGapEOffsetAdd, simd_int vMaskBegin, simd_int vColumnEnd, simd_int vFloor, simd_int vOne,
                                   simd_int &hDiag, simd_int &vHl, simd_int &vE, simd_int &codes, simd_int &vLive, simd_int &vRowMax, simd_int &vPos, simd_int &vK) {
    typedef SwipeOps<T> Op;
    simd_int hAbove = hRow[k + 1];
    // cells below the X-drop start no diagonal
    simd_int diag = laneSelect(Op::gt(hDiag, vDropped), Op::adds(hDiag, score), vFloor);
    // E from H before E of the left cell
    simd_int eo = Op::gapSubs(vHl, vGapO);
    simd_int ee = Op::gapSubs(vE, vGapE);
    vE = Op::max(eo, ee);
    simd_int fo = Op::gapSubs(hAbove, vGapOOffsetAdd);
    simd_int fe = Op::gapSubs(fRow[k + 1], vGapEOffsetAdd);
    simd_int f = Op::max(fo, fe);
    simd_int hBeforeE = Op::max(diag, f);
    simd_int h = Op::max(hBeforeE, vE);
    if (masked) {
        simd_int valid = simdi_andnot(Op::gt(vMaskBegin, vK), Op::gt(vColumnEnd, vK));
        hBeforeE = laneSelect(valid, hBeforeE, vFloor);
        h = laneSelect(valid, h, vFloor);
        fRow[k] = laneSelect(valid, f, vFloor);
    } else {
        fRow[k] = f;
    }
    // ties prefer gaps and gap opening, as the block aligner
    codes = addTraceCode<T>(codes, Op::eq(h, vE), Op::eq(h, f), Op::eq(vE, eo), Op::eq(f, fo), first);
    hRow[k] = h;
    vLive = Op::max(vLive, h);
    hDiag = hAbove;
    vHl = hBeforeE;
    simd_int cellMax = Op::max(vRowMax, h);
    vPos = laneSelect(Op::eq(cellMax, vRowMax), vPos, vK);
    vRowMax = cellMax;
    vK = Op::adds(vK, vOne);
}

#ifdef SWIPE_USE_NEON
#define SWIPE_ZIP(n, bits, a, b) vreinterpretq_s64_u##bits(vzip##n##q_u##bits(vreinterpretq_u##bits##_s64(a), vreinterpretq_u##bits##_s64(b)))
#define SWIPE_LO(bits, a, b) SWIPE_ZIP(1, bits, a, b)
#define SWIPE_HI(bits, a, b) SWIPE_ZIP(2, bits, a, b)
#elif defined(AVX2)
#define SWIPE_LO(bits, a, b) _mm256_unpacklo_epi##bits(a, b)
#define SWIPE_HI(bits, a, b) _mm256_unpackhi_epi##bits(a, b)
#else
#define SWIPE_LO(bits, a, b) _mm_unpacklo_epi##bits(a, b)
#define SWIPE_HI(bits, a, b) _mm_unpackhi_epi##bits(a, b)
#endif
#if defined(AVX2)
#define SWIPE_LOAD_LETTERS(p) _mm_loadu_si128((const __m128i *) (p))
#define SWIPE_WIDEN(x) _mm256_cvtepi8_epi16(x)
#define SWIPE_LOAD_LANES(a, b) _mm256_inserti128_si256(_mm256_castsi128_si256(SWIPE_LOAD_LETTERS(a)), SWIPE_LOAD_LETTERS(b), 1)
#else
#define SWIPE_LOAD_LANES(a, b) _mm_loadu_si128((const __m128i *) (a))
#define SWIPE_LOAD_LETTERS(p) _mm_loadl_epi64((const __m128i *) (p))
#define SWIPE_WIDEN(x) _mm_cvtepi8_epi16(x)
#endif

// transpose 8 x 8 words per 128 bit lane
static inline void transposeLanes8(simd_int *v) {
    simd_int a[8];
    for (int p = 0; p < 4; p++) {
        a[2 * p] = SWIPE_LO(16, v[2 * p], v[2 * p + 1]);
        a[2 * p + 1] = SWIPE_HI(16, v[2 * p], v[2 * p + 1]);
    }
    simd_int b[8];
    for (int p = 0; p < 2; p++) {
        b[4 * p] = SWIPE_LO(32, a[4 * p], a[4 * p + 2]);
        b[4 * p + 1] = SWIPE_HI(32, a[4 * p], a[4 * p + 2]);
        b[4 * p + 2] = SWIPE_LO(32, a[4 * p + 1], a[4 * p + 3]);
        b[4 * p + 3] = SWIPE_HI(32, a[4 * p + 1], a[4 * p + 3]);
    }
    for (int p = 0; p < 4; p++) {
        v[2 * p] = SWIPE_LO(64, b[p], b[p + 4]);
        v[2 * p + 1] = SWIPE_HI(64, b[p], b[p + 4]);
    }
}

// transpose 16 x 16 bytes per 128 bit lane
static inline void transposeLanes16(simd_int *v) {
    simd_int a[16];
    for (int p = 0; p < 8; p++) {
        a[2 * p] = SWIPE_LO(8, v[2 * p], v[2 * p + 1]);
        a[2 * p + 1] = SWIPE_HI(8, v[2 * p], v[2 * p + 1]);
    }
    simd_int b[16];
    for (int q = 0; q < 4; q++) {
        b[4 * q] = SWIPE_LO(16, a[4 * q], a[4 * q + 2]);
        b[4 * q + 1] = SWIPE_HI(16, a[4 * q], a[4 * q + 2]);
        b[4 * q + 2] = SWIPE_LO(16, a[4 * q + 1], a[4 * q + 3]);
        b[4 * q + 3] = SWIPE_HI(16, a[4 * q + 1], a[4 * q + 3]);
    }
#ifdef SWIPE_USE_NEON
    // st4 interleaves the last two rounds
    for (int j = 0; j < 4; j++) {
        uint32x4x4_t x = {{vreinterpretq_u32_s64(b[j]), vreinterpretq_u32_s64(b[j + 4]), vreinterpretq_u32_s64(b[j + 8]), vreinterpretq_u32_s64(b[j + 12])}};
        vst4q_u32(reinterpret_cast<uint32_t *>(v + 4 * j), x);
    }
#else
    for (int r = 0; r < 2; r++) {
        for (int j = 0; j < 4; j++) {
            a[8 * r + 2 * j] = SWIPE_LO(32, b[8 * r + j], b[8 * r + 4 + j]);
            a[8 * r + 2 * j + 1] = SWIPE_HI(32, b[8 * r + j], b[8 * r + 4 + j]);
        }
    }
    for (int m = 0; m < 8; m++) {
        v[2 * m] = SWIPE_LO(64, a[m], a[8 + m]);
        v[2 * m + 1] = SWIPE_HI(64, a[m], a[8 + m]);
    }
#endif
}

// scores[c][l] = rows[l][letters[l][kb + c]] + adds[l]
template <typename T>
static inline void computeCellScores(const unsigned char *const *letters, const int8_t *const *rows, const T *adds, int kb, bool hasHighLetters, simd_int *scores);

template <>
inline void computeCellScores<int16_t>(const unsigned char *const *letters, const int8_t *const *rows, const int16_t *adds, int kb, bool hasHighLetters, simd_int *scores) {
    int lanes = SwipeOps<int16_t>::LANES;
    for (int l = 0; l < lanes; l++) {
#ifdef SWIPE_USE_NEON
        uint8x8_t index = vld1_u8(letters[l] + kb);
        int8x8_t score;
        if (hasHighLetters) {
            int8x16x2_t row = {{vld1q_s8(rows[l]), vld1q_s8(rows[l] + 16)}};
            score = vqtbl2_s8(row, index);
        } else {
            score = vqtbl1_s8(vld1q_s8(rows[l]), index);
        }
        scores[l] = vreinterpretq_s64_s16(vaddq_s16(vmovl_s8(score), vdupq_n_s16(adds[l])));
#else
        __m128i index = SWIPE_LOAD_LETTERS(letters[l] + kb);
        __m128i score = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *) rows[l]), index);
        if (hasHighLetters) {
            __m128i hi = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *) (rows[l] + 16)), index);
            // letter bit 4 becomes blend bit 7
            score = _mm_blendv_epi8(score, hi, _mm_slli_epi16(index, 3));
        }
        scores[l] = SWIPE_WIDEN(score);
#endif
    }
    transposeLanes8(scores);
#if defined(AVX2)
    transposeLanes8(scores + 8);
    for (int c = 0; c < 8; c++) {
        simd_int low = scores[c];
        scores[c] = _mm256_permute2x128_si256(low, scores[c + 8], 0x20);
        scores[c + 8] = _mm256_permute2x128_si256(low, scores[c + 8], 0x31);
    }
#endif
#ifndef SWIPE_USE_NEON
    // add the bias after the transpose on x86
    simd_int vAdds = simdi_loadu((const simd_int *) adds);
    for (int c = 0; c < lanes; c++) {
        scores[c] = simdi16_add(scores[c], vAdds);
    }
#endif
}

// AVX2 loads lanes l and l + 16 together
template <>
inline void computeCellScores<int8_t>(const unsigned char *const *letters, const int8_t *const *rows, const int8_t *adds, int kb, bool hasHighLetters, simd_int *scores) {
#ifdef SWIPE_USE_NEON
    for (int l = 0; l < 16; l++) {
        uint8x16_t index = vld1q_u8(letters[l] + kb);
        int8x16_t score;
        if (hasHighLetters) {
            int8x16x2_t row = {{vld1q_s8(rows[l]), vld1q_s8(rows[l] + 16)}};
            score = vqtbl2q_s8(row, index);
        } else {
            score = vqtbl1q_s8(vld1q_s8(rows[l]), index);
        }
        scores[l] = vreinterpretq_s64_s8(vaddq_s8(score, vdupq_n_s8(adds[l])));
    }
    transposeLanes16(scores);
#else
    for (int l = 0; l < 16; l++) {
        simd_int index = SWIPE_LOAD_LANES(letters[l] + kb, letters[l + 16] + kb);
        scores[l] = simdi8_shuffle(SWIPE_LOAD_LANES(rows[l], rows[l + 16]), index);
        if (hasHighLetters) {
            simd_int hi = simdi8_shuffle(SWIPE_LOAD_LANES(rows[l] + 16, rows[l + 16] + 16), index);
            scores[l] = simdi8_blend(scores[l], hi, simdi16_slli(index, 3));
        }
    }
    transposeLanes16(scores);
    simd_int vAdds = simdi_loadu((const simd_int *) adds);
    for (int c = 0; c < 16; c++) {
        scores[c] = simdi8_add(scores[c], vAdds);
    }
#endif
}
#undef SWIPE_ZIP
#undef SWIPE_LO
#undef SWIPE_HI
#undef SWIPE_LOAD_LETTERS
#undef SWIPE_LOAD_LANES
#undef SWIPE_WIDEN

SwipeExtender::SwipeExtender(BaseMatrix *subMat, int gapOpen, int gapExtend, int maxRelativeBest, size_t memoryLimit, int threads)
    : gapOpen(gapOpen), gapExtend(gapExtend), maxRelativeBest(maxRelativeBest), memoryLimit(memoryLimit), threadMemory(memoryLimit / threads),
      band(NULL), bandCapacity(0), trace(NULL), traceCapacity(0), laneTargets(LANES), laneTraces(LANES), laneTraceStarts(LANES) {
    int alphabetSize = subMat->alphabetSize;
    hasHighLetters = alphabetSize > 16;
    const int maxLetters = SwipeAligner::MAX_LETTERS;
    scoreRows = new int8_t[maxLetters * maxLetters];
    for (int a = 0; a < maxLetters; a++) {
        for (int t = 0; t < maxLetters; t++) {
            scoreRows[a * maxLetters + t] = (a < alphabetSize && t < alphabetSize) ? static_cast<int8_t>(subMat->subMatrix[t][a]) : 0;
        }
    }
}

SwipeExtender::~SwipeExtender() {
    delete[] scoreRows;
    free(band);
    free(trace);
}

size_t SwipeExtender::addQuery(const Sequence *q, const int16_t *queryBias) {
    queryOffsets.push_back(queries.size());
    queryLengths.push_back(q->L);
    queries.insert(queries.end(), q->numSequence, q->numSequence + q->L);
    queries.insert(queries.end(), std::reverse_iterator<const unsigned char *>(q->numSequence + q->L), std::reverse_iterator<const unsigned char *>(q->numSequence));
    biases.insert(biases.end(), queryBias, queryBias + q->L);
    biases.insert(biases.end(), std::reverse_iterator<const int16_t *>(queryBias + q->L), std::reverse_iterator<const int16_t *>(queryBias));
    return queryLengths.size() - 1;
}

void SwipeExtender::clearQueries() {
    queries.clear();
    biases.clear();
    queryOffsets.clear();
    queryLengths.clear();
}

template <typename T>
void SwipeExtender::finishLane(const SeedExtension &extension, int l, T growLeft, T growRight, int bestRow, int bestColumn, int laneOffset, T laneBest, int scoreOffset,
                               size_t laneStart, bool backward, const Target *targets, size_t traceSteps, int traceWidth, s_align *alignments,
                               std::string &backtraceData, Backtrace *backtraces) {
    const int codesPerLane = 2 * sizeof(T);
    if (growLeft != 0 || growRight != 0) {
        SeedExtension wider = extension;
        wider.left *= (growLeft != 0) ? 2 : 1;
        wider.right *= (growRight != 0) ? 2 : 1;
        wider.isWordAlignment = extension.isWordAlignment || wider.left + wider.right + 1 > UINT8_MAX;
        if (wider.left + wider.right + 1 <= 4096) {
            nextExtensions.push_back(wider);
            return;
        }
    }
    s_align &a = alignments[extension.id];
    int column = bestRow + laneOffset + bestColumn;
    a.score1 = std::max(0, laneBest - SwipeOps<T>::FLOOR + scoreOffset);
    if (backward) {
        a.qStartPos1 = queryLengths[extension.queryId] - 1 - bestRow;
        a.dbStartPos1 = targets[extension.id].length - 1 - column;
    } else {
        a.qEndPos1 = bestRow;
        a.dbEndPos1 = column;
    }
    Backtrace &backtrace = backtraces[extension.id];
    backtrace.offset = backtraceData.size();
    backtrace.length = 0;
    if (a.score1 == 0) {
        return;
    }
    int i = bestRow;
    int k = bestColumn;
    int state = 0;
    const T *laneTrace = reinterpret_cast<const T *>(laneTraces[l].data());
    const ptrdiff_t *rowStarts = laneTraceStarts[l].data();
    size_t spilledRows = laneTraceStarts[l].size();
    // trace ring row of row i
    size_t ringRow = (laneStart + static_cast<size_t>(i - extension.seedRow)) % traceSteps;
    while (true) {
        size_t rowStep = static_cast<size_t>(i - extension.seedRow);
        if (rowStep >= TRACE_PREFETCH_ROWS) {
            size_t aheadStep = rowStep - TRACE_PREFETCH_ROWS;
            if (aheadStep < spilledRows) {
                __builtin_prefetch(laneTrace + (rowStarts[aheadStep] + k / codesPerLane));
            } else {
                size_t aheadRow = (ringRow >= TRACE_PREFETCH_ROWS) ? ringRow - TRACE_PREFETCH_ROWS : ringRow + traceSteps - TRACE_PREFETCH_ROWS;
                __builtin_prefetch(trace + aheadRow * traceWidth + k / codesPerLane);
            }
        }
        int codes;
        if (rowStep < spilledRows) {
            codes = laneTrace[rowStarts[rowStep] + k / codesPerLane];
        } else {
            codes = getLaneValue<T>(trace + ringRow * traceWidth + k / codesPerLane, l);
        }
        int code = (codes >> (4 * (codesPerLane - 1 - k % codesPerLane))) & 15;
        if (state == 0) {
            if ((code & 3) == 0) {
                backtraceData.push_back('M');
                if (i == extension.seedRow && k == extension.left) {
                    break;
                }
                i--;
                ringRow = (ringRow == 0) ? traceSteps - 1 : ringRow - 1;
                continue;
            }
            state = (code & 1) ? 1 : 2;
        }
        if (state == 1) {
            backtraceData.push_back('D');
            state = (code & 4) ? 0 : 1;
            k--;
        } else {
            backtraceData.push_back('I');
            state = (code & 8) ? 0 : 2;
            i--;
            ringRow = (ringRow == 0) ? traceSteps - 1 : ringRow - 1;
            k++;
        }
    }
    // a backward trace is already in alignment order
    if (backward == false) {
        std::reverse(backtraceData.begin() + backtrace.offset, backtraceData.end());
    }
    backtrace.length = backtraceData.size() - backtrace.offset;
}

// lane scores are relative to scoreOffsets
template <typename T>
void SwipeExtender::extendBand(const SeedExtension *extensions, size_t extensionCount, bool backward, int xDrop, const Target *targets,
                               s_align *alignments, std::string &backtraceData, Backtrace *backtraces) {
    typedef SwipeOps<T> Op;
    int lanes = Op::LANES;
    int block = (sizeof(T) == 1) ? 16 : lanes;
    int width = extensions[0].left + extensions[0].right + 1;
    int paddedWidth = (width + block - 1) / block * block;
    // 4 bit trace codes
    const int codesPerLane = 2 * sizeof(T);
    int traceWidth = (width + codesPerLane - 1) / codesPerLane;
    // older rows go to laneTraces
    size_t traceSteps = static_cast<size_t>(4 * 1024 * 1024) / (codesPerLane * traceWidth);
    reserveVectors(trace, traceCapacity, traceSteps * traceWidth);
    traceBegins.resize(traceSteps);
    traceEnds.resize(traceSteps);
    reserveVectors(band, bandCapacity, 2 * (width + 1));
    // reserve memory above threadMemory
    size_t laneBytes = 0;
    for (size_t j = 0; j < extensionCount; j++) {
        size_t rows = queryLengths[extensions[j].queryId] - extensions[j].seedRow;
        size_t spilledRows = (rows > traceSteps) ? rows - traceSteps : 0;
        laneBytes += 2 * spilledRows * (traceWidth * sizeof(T) + sizeof(ptrdiff_t)) + extensions[j].left + targets[extensions[j].id].length + paddedWidth;
    }
    if (laneBytes > threadMemory) {
        Util::reserveMemory(laneBytes, memoryLimit);
    }
    simd_int *hRow = band;
    simd_int *fRow = band + width + 1;
    simd_int vFloor = Op::set(Op::FLOOR);
    simd_int vLowest = Op::set(Op::FLOOR + 1);
    simd_int vGapO = Op::set(gapOpen);
    simd_int vGapE = Op::set(gapExtend);
    simd_int vXDrop = Op::set(xDrop);
    simd_int vOne = Op::set(1);
    simd_int vTop = Op::set(Op::OVERFLOW_SCORE);
    simd_int vWidth = Op::set(Op::FLOOR + width);
    simd_int vMaxRelativeBest = Op::set(Op::FLOOR + maxRelativeBest);
    // stop after 16 rows below the X-drop, as the block aligner
    simd_int vDropRows = Op::set(15);
    for (int k = 0; k <= width; k++) {
        hRow[k] = vFloor;
        fRow[k] = vFloor;
    }
    zeroLetters.assign(paddedWidth, 0);

    const SeedExtension *laneExtensions[LANES] = {};
    int laneOffsets[LANES];
    int laneRows[LANES] = {};
    int laneEnds[LANES];
    int columnEndRows[LANES];
    const unsigned char *laneQueries[LANES];
    const int8_t *laneBiases[LANES];
    const unsigned char *laneLetters[LANES];
    size_t laneStarts[LANES];
    int bestRows[LANES] = {};
    int bestColumns[LANES] = {};
    int scoreOffsets[LANES] = {};
    T laneBests[LANES] = {};
    T offsetAdds[LANES] = {};
    T droppedRows[LANES] = {};
    T growLefts[LANES] = {};
    T growRights[LANES] = {};
    T active[LANES];
    T maskBegins[LANES];
    T columnEnds[LANES];
    T scoreAdds[LANES];
    const int8_t *rows[LANES];
    const unsigned char *letters[LANES];
    size_t next = 0;
    size_t step = 0;

    T rowMax[LANES];
    T rowPos[LANES];
    T stops[LANES];
    T overflows[LANES];
    simd_int scores[LANES];
    // before fullStep the lanes only step on
    size_t fullStep = 0;
    size_t traceStep = SIZE_MAX;
    T columnEndSteps[LANES];
    int activeCount = 0;
    int endingCount = 0;
    int columnEnd = 0;
    int validBegin = 0;
    int validEnd = width;
    // live cells lie between these columns
    int liveBegin = width;
    int liveEnd = 0;
    while (true) {
        if (step >= fullStep) {
            // free lanes take the next extension
            fullStep = SIZE_MAX;
            traceStep = SIZE_MAX;
            activeCount = 0;
            endingCount = 0;
            columnEnd = 0;
            validBegin = 0;
            validEnd = width;
            for (int l = 0; l < lanes; l++) {
                while (true) {
                    if (laneExtensions[l] == NULL) {
                        if (next == extensionCount) {
                            break;
                        }
                        const SeedExtension &extension = extensions[next++];
                        int targetLength = targets[extension.id].length;
                        const unsigned char *target = targets[extension.id].numSequence;
                        std::vector<unsigned char> &laneTarget = laneTargets[l];
                        laneTarget.assign(extension.left + targetLength + paddedWidth, 0);
                        if (backward) {
                            std::reverse_copy(target, target + targetLength, laneTarget.begin() + extension.left);
                        } else {
                            std::copy(target, target + targetLength, laneTarget.begin() + extension.left);
                        }
                        size_t pos = queryOffsets[extension.queryId] + (backward ? queryLengths[extension.queryId] : 0);
                        laneExtensions[l] = &extension;
                        laneOffsets[l] = extension.seedColumn - extension.seedRow - extension.left;
                        laneRows[l] = extension.seedRow;
                        columnEndRows[l] = targetLength - laneOffsets[l];
                        laneEnds[l] = std::min(queryLengths[extension.queryId], columnEndRows[l]);
                        laneQueries[l] = queries.data() + pos;
                        laneBiases[l] = biases.data() + pos;
                        laneLetters[l] = laneTarget.data() + extension.seedColumn;
                        laneStarts[l] = step;
                        bestRows[l] = extension.seedRow;
                        bestColumns[l] = extension.left;
                        scoreOffsets[l] = -maxRelativeBest;
                        offsetAdds[l] = 0;
                        laneBests[l] = Op::FLOOR;
                        droppedRows[l] = 0;
                        growLefts[l] = 0;
                        growRights[l] = 0;
                        for (int k = 0; k <= width; k++) {
                            setLaneValue<T>(hRow + k, l, Op::FLOOR);
                            setLaneValue<T>(fRow + k, l, Op::FLOOR);
                        }
                        setLaneValue<T>(hRow + extension.left, l, Op::FLOOR + maxRelativeBest);
                        liveBegin = std::min(liveBegin, extension.left);
                        liveEnd = std::max(liveEnd, extension.left + 1);
                        laneTraces[l].clear();
                        laneTraceStarts[l].clear();
                    }
                    int i = laneRows[l];
                    if (i >= laneEnds[l]) {
                        finishLane<T>(*laneExtensions[l], l, growLefts[l], growRights[l], bestRows[l], bestColumns[l], laneOffsets[l], laneBests[l], scoreOffsets[l], laneStarts[l], backward,
                                      targets, traceSteps, traceWidth, alignments, backtraceData, backtraces);
                        laneExtensions[l] = NULL;
                        continue;
                    }
                    int hi = std::min(width, columnEndRows[l] - i);
                    bool first = (laneStarts[l] == step);
                    int maskBegin = first ? laneExtensions[l]->left : 0;
                    activeCount++;
                    endingCount += (hi < width);
                    columnEnd = std::max(columnEnd, hi);
                    validBegin = std::max(validBegin, maskBegin);
                    validEnd = std::min(validEnd, hi);
                    fullStep = std::min(fullStep, step + (first ? 1 : laneEnds[l] - i));
                    if (hi == width) {
                        fullStep = std::min(fullStep, step + (columnEndRows[l] - width + 1 - i));
                    }
                    traceStep = std::min(traceStep, laneStarts[l] + traceSteps);
                    active[l] = static_cast<T>(-1);
                    maskBegins[l] = static_cast<T>(Op::FLOOR + maskBegin);
                    columnEnds[l] = static_cast<T>(Op::FLOOR + hi);
                    columnEndSteps[l] = (hi < width);
                    scoreAdds[l] = laneBiases[l][i] - offsetAdds[l];
                    rows[l] = scoreRows + SwipeAligner::MAX_LETTERS * laneQueries[l][i];
                    letters[l] = laneLetters[l] + (step - laneStarts[l]);
                    break;
                }
                // free lanes compute unused cells
                if (laneExtensions[l] == NULL) {
                    active[l] = 0;
                    maskBegins[l] = static_cast<T>(Op::FLOOR);
                    columnEnds[l] = static_cast<T>(Op::FLOOR + width);
                    columnEndSteps[l] = 0;
                    scoreAdds[l] = 0;
                    rows[l] = scoreRows;
                    letters[l] = zeroLetters.data();
                }
            }
            if (activeCount == 0) {
                break;
            }
        } else {
            columnEnd -= (endingCount == activeCount);
            validEnd -= (endingCount > 0);
            simdi_storeu((simd_int *) columnEnds, Op::sub(simdi_loadu((const simd_int *) columnEnds), simdi_loadu((const simd_int *) columnEndSteps)));
            for (int l = 0; l < lanes; l++) {
                if (active[l]) {
                    int i = laneRows[l];
                    scoreAdds[l] = laneBiases[l][i] - offsetAdds[l];
                    rows[l] = scoreRows + SwipeAligner::MAX_LETTERS * laneQueries[l][i];
                    letters[l]++;
                }
            }
        }
        simd_int vActive = simdi_loadu((const simd_int *) active);
        simd_int vMaskBegin = simdi_loadu((const simd_int *) maskBegins);
        simd_int vColumnEnd = simdi_loadu((const simd_int *) columnEnds);
        simd_int vOffsetAdd = simdi_loadu((const simd_int *) offsetAdds);
        simd_int vDropped = Op::adds(vFloor, vOffsetAdd);
        simd_int vGapOOffsetAdd = Op::adds(vGapO, vOffsetAdd);
        simd_int vGapEOffsetAdd = Op::adds(vGapE, vOffsetAdd);
        simd_int vBest = simdi_loadu((const simd_int *) laneBests);
        simd_int vDroppedRows = simdi_loadu((const simd_int *) droppedRows);
        simd_int vGrowLeft = simdi_loadu((const simd_int *) growLefts);
        simd_int vGrowRight = simdi_loadu((const simd_int *) growRights);
        size_t ringRow = step % traceSteps;
        simd_int *traceRow = trace + ringRow * traceWidth;
        // save trace words before overwrite
        for (int l = 0; step >= traceStep && l < lanes; l++) {
            if (laneExtensions[l] != NULL && step - laneStarts[l] >= traceSteps) {
                std::vector<unsigned char> &laneTrace = laneTraces[l];
                int begin = traceBegins[ringRow];
                int end = traceEnds[ringRow];
                size_t traceEnd = laneTrace.size();
                laneTraceStarts[l].push_back(static_cast<ptrdiff_t>(traceEnd / sizeof(T)) - begin);
                laneTrace.resize(traceEnd + (end - begin) * sizeof(T));
                T *laneTraceRow = reinterpret_cast<T *>(laneTrace.data() + traceEnd);
                for (int w = begin; w < end; w++) {
                    laneTraceRow[w - begin] = getLaneValue<T>(traceRow + w, l);
                }
            }
        }
        simd_int codes = simdi_setzero();
        simd_int vHl = vFloor;
        simd_int vE = vFloor;
        simd_int vRowMax = vFloor;
        simd_int vLive = vFloor;
        // skip columns without live cells above or left
        int windowEnd = liveEnd;
        int kb = std::max(0, liveBegin - 1) / block * block;
        traceBegins[ringRow] = kb / codesPerLane;
        liveBegin = width;
        liveEnd = 0;
        simd_int vK = Op::set(Op::FLOOR + kb);
        simd_int vPos = vK;
        simd_int hDiag = hRow[kb];
        for (; kb < columnEnd && kb < windowEnd; kb += block) {
            computeCellScores<T>(letters, rows, scoreAdds, kb, hasHighLetters, scores);
            if (kb + block <= width) {
                bool masked = (kb < validBegin || kb + block > validEnd);
                for (int c = 0; c < block; c += codesPerLane) {
                    for (int d = 0; d < codesPerLane; d++) {
                        computeBandCell<T>(hRow, fRow, kb + c + d, scores[c + d], masked, d == 0, vDropped, vGapO, vGapE, vGapOOffsetAdd, vGapEOffsetAdd,
                                           vMaskBegin, vColumnEnd, vFloor, vOne, hDiag, vHl, vE, codes, vLive, vRowMax, vPos, vK);
                    }
                    simdi_stream(traceRow + (kb + c) / codesPerLane, codes);
                }
            } else {
                for (int k = kb; k < width; k++) {
                    computeBandCell<T>(hRow, fRow, k, scores[k - kb], true, k % codesPerLane == 0, vDropped, vGapO, vGapE, vGapOOffsetAdd, vGapEOffsetAdd,
                                       vMaskBegin, vColumnEnd, vFloor, vOne, hDiag, vHl, vE, codes, vLive, vRowMax, vPos, vK);
                    if (k % codesPerLane == codesPerLane - 1) {
                        simdi_stream(traceRow + k / codesPerLane, codes);
                    }
                }
                for (int k = width; k % codesPerLane != 0; k++) {
                    codes = simdi16_slli(codes, 4);
                }
                if (width % codesPerLane != 0) {
                    simdi_stream(traceRow + width / codesPerLane, codes);
                }
            }
            if (simd_any(simdi_and(Op::gt(vLive, vFloor), vActive))) {
                if (liveBegin == width) {
                    liveBegin = kb;
                    while (simd_any(simdi_and(Op::gt(hRow[liveBegin], vFloor), vActive)) == false) {
                        liveBegin++;
                    }
                }
                liveEnd = kb + block;
            }
            vLive = vFloor;
            // carry horizontal gaps across blocks
            if (kb + block >= windowEnd && simd_any(simdi_and(Op::gt(Op::max(Op::gapSubs(vHl, vGapO), Op::gapSubs(vE, vGapE)), vFloor), vActive))) {
                windowEnd = kb + block + 1;
            }
        }
        traceEnds[ringRow] = std::min(kb / codesPerLane, traceWidth);
        // ties end nearest the seed, as Farrar
        if (simd_any(simdi_andnot(Op::gt(vBest, vRowMax), vActive))) {
            simdi_storeu((simd_int *) rowMax, vRowMax);
            simdi_storeu((simd_int *) rowPos, vPos);
            for (int l = 0; l < lanes; l++) {
                int pos = rowPos[l] - Op::FLOOR;
                bool better = active[l] && (rowMax[l] > laneBests[l] || (rowMax[l] == laneBests[l] && laneRows[l] + pos < bestRows[l] + bestColumns[l]));
                bestRows[l] = better ? laneRows[l] : bestRows[l];
                bestColumns[l] = better ? pos : bestColumns[l];
            }
            vBest = Op::max(vBest, vRowMax);
        }
        // grow band sides with edges within the X-drop
        simd_int vAlive = Op::max(Op::gapSubs(vBest, vXDrop), vLowest);
        vGrowLeft = simdi_or(vGrowLeft, simdi_andnot(Op::gt(vAlive, hRow[0]), vActive));
        vGrowRight = simdi_or(vGrowRight, simdi_andnot(Op::gt(vAlive, hRow[width - 1]), simdi_and(Op::eq(vColumnEnd, vWidth), vActive)));
        vDroppedRows = simdi_and(Op::adds(vDroppedRows, vOne), simdi_and(Op::gt(vAlive, vRowMax), vActive));
        simd_int stop = simdi_or(simdi_or(Op::gt(vDroppedRows, vDropRows), Op::eq(vRowMax, vFloor)), simdi_and(vGrowLeft, vGrowRight));
        // 8 bit lanes that may have saturated
        simd_int overflow = (sizeof(T) == 1) ? simdi_and(Op::eq(vRowMax, vTop), vActive) : simdi_setzero();
        simd_int vNextOffsetAdd = Op::sub(Op::max(vBest, vMaxRelativeBest), vMaxRelativeBest);
        simdi_storeu((simd_int *) laneBests, Op::sub(vBest, vNextOffsetAdd));
        simdi_storeu((simd_int *) offsetAdds, vNextOffsetAdd);
        simdi_storeu((simd_int *) droppedRows, vDroppedRows);
        simdi_storeu((simd_int *) growLefts, vGrowLeft);
        simdi_storeu((simd_int *) growRights, vGrowRight);
        for (int l = 0; l < lanes; l++) {
            scoreOffsets[l] += offsetAdds[l];
            laneRows[l]++;
        }
        if (simd_any(simdi_and(simdi_or(stop, overflow), vActive))) {
            simdi_storeu((simd_int *) stops, stop);
            simdi_storeu((simd_int *) overflows, overflow);
            for (int l = 0; l < lanes; l++) {
                if (active[l] == 0) {
                    continue;
                }
                if (overflows[l] != 0) {
                    SeedExtension rerun = *laneExtensions[l];
                    rerun.isWordAlignment = true;
                    nextExtensions.push_back(rerun);
                    laneExtensions[l] = NULL;
                    fullStep = step + 1;
                } else if (stops[l] != 0) {
                    finishLane<T>(*laneExtensions[l], l, growLefts[l], growRights[l], bestRows[l], bestColumns[l], laneOffsets[l], laneBests[l], scoreOffsets[l], laneStarts[l], backward,
                                  targets, traceSteps, traceWidth, alignments, backtraceData, backtraces);
                    laneExtensions[l] = NULL;
                    fullStep = step + 1;
                }
            }
        }
        step++;
    }
    // cap retained memory per thread
    size_t laneCapacity = 0;
    for (size_t l = 0; l < laneTargets.size(); l++) {
        laneCapacity += laneTargets[l].capacity() + laneTraces[l].capacity() + laneTraceStarts[l].capacity() * sizeof(ptrdiff_t);
    }
    if (laneCapacity > threadMemory) {
        for (size_t l = 0; l < laneTargets.size(); l++) {
            std::vector<unsigned char>().swap(laneTargets[l]);
            std::vector<unsigned char>().swap(laneTraces[l]);
            std::vector<ptrdiff_t>().swap(laneTraceStarts[l]);
        }
    }
    if (laneBytes > threadMemory) {
        Util::releaseMemory(laneBytes);
    }
}

struct SwipeExtender::CompareSeedExtension {
    const std::vector<int> &queryLengths;
    const Target *targets;

    bool operator()(const SeedExtension &a, const SeedExtension &b) const {
        if (a.left + a.right != b.left + b.right) {
            return a.left + a.right < b.left + b.right;
        }
        if (a.isWordAlignment != b.isWordAlignment) {
            return b.isWordAlignment;
        }
        int rowsA = std::min(queryLengths[a.queryId] - a.seedRow, targets[a.id].length - a.seedColumn + a.left);
        int rowsB = std::min(queryLengths[b.queryId] - b.seedRow, targets[b.id].length - b.seedColumn + b.left);
        if (rowsA != rowsB) {
            return rowsA > rowsB;
        }
        return a.id < b.id;
    }
};

void SwipeExtender::extendBanded(const Target *targets, size_t count, bool backward, int xDrop, int bandHalfWidth, s_align *alignments, std::string &backtraceData, Backtrace *backtraces) {
    seedExtensions.clear();
    for (size_t i = 0; i < count; i++) {
        const Target &target = targets[i];
        SeedExtension extension;
        extension.id = i;
        extension.queryId = target.queryId;
        extension.seedRow = backward ? queryLengths[target.queryId] - 1 - target.seedQueryPos : target.seedQueryPos;
        extension.seedColumn = backward ? target.length - 1 - target.seedTargetPos : target.seedTargetPos;
        extension.left = bandHalfWidth;
        extension.right = bandHalfWidth;
        extension.isWordAlignment = 2 * bandHalfWidth + 1 > UINT8_MAX || maxRelativeBest > UINT8_MAX || gapOpen + xDrop > INT8_MAX;
        seedExtensions.push_back(extension);
    }
    while (seedExtensions.empty() == false) {
        CompareSeedExtension compare = { queryLengths, targets };
        SORT_SERIAL(seedExtensions.begin(), seedExtensions.end(), compare);
        nextExtensions.clear();
        for (size_t start = 0; start < seedExtensions.size(); ) {
            int width = seedExtensions[start].left + seedExtensions[start].right;
            bool isWordAlignment = seedExtensions[start].isWordAlignment;
            size_t end = start + 1;
            while (end < seedExtensions.size() && seedExtensions[end].left + seedExtensions[end].right == width && seedExtensions[end].isWordAlignment == isWordAlignment) {
                end++;
            }
            if (isWordAlignment) {
                extendBand<int16_t>(&seedExtensions[start], end - start, backward, xDrop, targets, alignments, backtraceData, backtraces);
            } else {
                extendBand<int8_t>(&seedExtensions[start], end - start, backward, xDrop, targets, alignments, backtraceData, backtraces);
            }
            start = end;
        }
        seedExtensions.swap(nextExtensions);
    }
}
