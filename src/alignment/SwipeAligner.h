#ifndef SWIPE_ALIGNER_H
#define SWIPE_ALIGNER_H

#include "StripedSmithWaterman.h"

#include <cstddef>
#include <cstdint>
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
    // With queryIds, target i is aligned to the added query queryIds[i] and the added queries are removed.
    void alignForward(size_t count, const unsigned char *const *targets, const int *targetLengths, s_align *alignments, int minScore = 0, const size_t *queryIds = NULL);

    // Adds a query with its own minScore and returns its id, invalidates initQuery
    size_t addQuery(const Sequence *query, int minScore);

private:
    struct SimdData;
    struct PairQuery {
        size_t profileOffset;
        // padded length
        size_t stride;
        int length;
        int minScore;
        int startWord;
    };

    template <typename T, bool UsePssm, bool UsePairs = false>
    void alignBlockMaxK2(const std::vector<size_t> &ids, const unsigned char *const *targets, const int *targetLengths, s_align *alignments, int minScore, const size_t *queryIds = NULL);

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

    std::vector<PairQuery> pairQueries;
    std::vector<int8_t> pairProfiles;

    void resize(size_t length);
    bool calcBias(const Sequence *query);
};

#endif
