#ifndef SWIPE_ALIGNER_H
#define SWIPE_ALIGNER_H

#include "StripedSmithWaterman.h"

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

    static bool isSupported(const BaseMatrix *subMat, int gapOpen, int gapExtend, int querySeqType, int targetSeqType);
    static size_t minBatchSize();

    void initQuery(const Sequence *query);

    // Computes forward Smith-Waterman score and end position for `count` targets.
    // Hits with score < minScore may skip exact end-position recovery (always returned with score < minScore).
    // Sets alignments[i].word = 0 (8-bit), 1 (16-bit), or 2 (overflowed 16-bit -> caller falls back to SSW).
    // With queryIds, target i is aligned to the added query queryIds[i].
    void alignForward(size_t count, const unsigned char *const *targets, const int *targetLengths, s_align *alignments, int minScore = 0, const size_t *queryIds = NULL);

    // Computes start positions and backtraces of the alignForward results in a band around the end position.
    // Start positions stay -1 if score or coverage is too low or no band is wide enough.
    void alignBackward(size_t count, const unsigned char *const *targets, const int *targetLengths, s_align *alignments, const size_t *queryIds, int covMode, float covThr, std::string *backtraces);

    // Adds a query with its own minScore and returns its id, invalidates initQuery of other queries
    size_t addQuery(const Sequence *query, int minScore);

    // Removes the added query firstId and all later ones
    void removeQueries(size_t firstId);

private:
    static const int MIN_BAND_WIDTH = 32;
    static const int MAX_TRACE_CELLS = 1024 * 1024;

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

    template <typename T>
    void alignBand(const size_t *ids, int count, int width, int columns, const unsigned char *const *targets, s_align *alignments, const size_t *queryIds, std::string *backtraces);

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
