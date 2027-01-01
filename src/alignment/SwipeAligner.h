#ifndef SWIPE_ALIGNER_H
#define SWIPE_ALIGNER_H

#include "StripedSmithWaterman.h"
#include "simd.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

class BaseMatrix;
class Sequence;

// SWIPE: one query (sequence or HMM profile) against one target per SIMD lane
class SwipeAligner {
public:
    static const int MAX_LETTERS = 32;

    SwipeAligner(BaseMatrix *subMat, bool aaBiasCorrection, float aaBiasCorrectionScale, int gapOpen, int gapExtend);
    ~SwipeAligner();

    static bool isSupported();
    static size_t minBatchSize();

    void initQuery(const Sequence *query);

    // Computes forward Smith-Waterman score and end position for `count` targets.
    // Hits with score < minScore may skip exact end-position recovery (always returned with score < minScore).
    // Sets alignments[i].word = 0 (8-bit), 1 (16-bit), or 2 (overflowed 16-bit -> caller falls back to SSW).
    void alignForward(size_t count, const unsigned char *const *targets, const int *targetLengths, s_align *alignments, int minScore = 0);

    // start positions and backtraces after alignForward
    void alignBanded(size_t count, const unsigned char *const *targets, s_align *alignments, std::string *backtraces);

    // band fits in the trace buffer
    static bool canTraceBack(int queryLength, int width = MIN_BAND_WIDTH) {
        return static_cast<size_t>(queryLength + 1) * width <= MAX_TRACE_CELLS;
    }

private:
    static const int MIN_BAND_WIDTH = 33;
    static const size_t MAX_TRACE_CELLS = 1024 * 1024;

    struct SimdData;
    struct TargetBand {
        size_t id;
        int word;
        uint32_t minScore;
        int offset;
        int rowBegin;
        int rowEnd;
        int columnEnd;

        static bool compareByWordAndRow(const TargetBand &a, const TargetBand &b) {
            if (a.word != b.word) {
                return a.word < b.word;
            }
            if (a.rowBegin != b.rowBegin) {
                return a.rowBegin < b.rowBegin;
            }
            return a.id < b.id;
        }
    };

    template <typename T, bool UsePssm>
    void alignBlockMaxK2(const std::vector<size_t> &ids, const unsigned char *const *targets, const int *targetLengths, s_align *alignments, int minScore);

    template <typename T>
    void fillRing(const TargetBand *bands, size_t bandCount, const unsigned char *const *targets, int ringSize, int m);

    template <typename T>
    void alignBand(const TargetBand *bands, size_t bandCount, int width, const unsigned char *const *targets, s_align *alignments, std::string *backtraces);

    BaseMatrix *subMat;
    int alphabetSize;
    bool aaBiasCorrection;
    float aaBiasCorrectionScale;
    int gapOpen;
    int gapExtend;

    bool isProfile;
    int startWord;
    int queryLength;
    int minSub;
    int maxSub;

    std::vector<int8_t> bias;
    std::vector<float> tmpBias;

    SimdData *simd;
    std::vector<size_t> targetIds;
    std::vector<TargetBand> targetBands;

    void resize(size_t length);
};

class SwipeExtender {
public:
    static const int LANES = VECSIZE_INT * 4;

    struct Target {
        DBKeyType key;
        size_t queryId;
        size_t offset;
        const unsigned char *numSequence;
        int length;
        int seedQueryPos;
        int seedTargetPos;
    };
    struct Backtrace {
        size_t offset;
        size_t length;
    };

    SwipeExtender(BaseMatrix *subMat, int gapOpen, int gapExtend, int maxRelativeBest, size_t memoryLimit, int threads);
    ~SwipeExtender();

    size_t addQuery(const Sequence *query, const int16_t *queryBias);
    void clearQueries();

    void extendBanded(const Target *targets, size_t count, bool backward, int xDrop, int bandHalfWidth, s_align *alignments, std::string &backtraceData, Backtrace *backtraces);

    int getCellScore(size_t queryId, int queryPos, unsigned char targetLetter) const {
        size_t pos = queryOffsets[queryId] + queryPos;
        return scoreRows[queries[pos] * SwipeAligner::MAX_LETTERS + targetLetter] + biases[pos];
    }

private:
    struct SeedExtension {
        size_t id;
        size_t queryId;
        int seedRow;
        int seedColumn;
        int left;
        int right;
        bool isWordAlignment;
    };
    struct CompareSeedExtension;

    template <typename T>
    void extendBand(const SeedExtension *extensions, size_t extensionCount, bool backward, int xDrop, const Target *targets,
                    s_align *alignments, std::string &backtraceData, Backtrace *backtraces);
    template <typename T>
    void finishLane(const SeedExtension &extension, int l, T growLeft, T growRight, int bestRow, int bestColumn, int laneOffset, T laneBest, int scoreOffset, size_t laneStart,
                    bool backward, const Target *targets, size_t traceSteps, int traceWidth, s_align *alignments, std::string &backtraceData, Backtrace *backtraces);

    int gapOpen;
    int gapExtend;
    // higher lane scores move to the score offset
    int maxRelativeBest;
    size_t memoryLimit;
    size_t threadMemory;

    // forward then reversed
    std::vector<unsigned char> queries;
    std::vector<int8_t> biases;
    std::vector<size_t> queryOffsets;
    std::vector<int> queryLengths;

    int8_t *scoreRows;
    // letters above 15 use the second row half
    bool hasHighLetters;

    simd_int *band;
    size_t bandCapacity;
    simd_int *trace;
    size_t traceCapacity;
    // computed words of every trace row
    std::vector<int> traceBegins;
    std::vector<int> traceEnds;
    std::vector<std::vector<unsigned char>> laneTargets;
    std::vector<unsigned char> zeroLetters;
    // saved trace words stored as bytes
    std::vector<std::vector<unsigned char>> laneTraces;
    // word w of row r at laneTraceStarts[r] + w
    std::vector<std::vector<ptrdiff_t>> laneTraceStarts;

    std::vector<SeedExtension> seedExtensions;
    std::vector<SeedExtension> nextExtensions;
};

#endif
