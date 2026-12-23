#ifndef FASTSORT_H
#define FASTSORT_H
#include <algorithm>

#ifdef ENABLE_IPS4O
# include "simde/hedley.h"
# if defined(HEDLEY_GCC_VERSION) && HEDLEY_GCC_VERSION_CHECK(0,0,0) && !HEDLEY_GCC_VERSION_CHECK(5,1,0) && defined(__cplusplus)
#  define is_trivially_default_constructible has_trivial_default_constructor
# endif
# pragma GCC system_header
# include "ips4o.hpp"
# undef is_trivially_default_constructible
# ifdef OPENMP
#  define SORT_PARALLEL ips4o::parallel::sort
# else
#  define SORT_PARALLEL ips4o::sort
# endif
# define SORT_SERIAL std::sort
#else
# define SORT_PARALLEL std::sort
# define SORT_SERIAL std::sort
#endif

// merge path split, ties from first as in std::merge
template <typename Pair, typename Compare>
size_t getMergeRank(const Pair *first, size_t firstCount, const Pair *second, size_t secondCount, size_t rank, Compare compare) {
    size_t low = rank - std::min(rank, secondCount);
    size_t high = std::min(rank, firstCount);
    while (low < high) {
        size_t mid = low + (high - low) / 2;
        if (compare(second[rank - mid - 1], first[mid])) {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    return low;
}

#endif
