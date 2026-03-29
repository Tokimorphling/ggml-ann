/// @file Utils.h
/// @brief Utility functions for ggml-ann.
///
/// Ported from faiss utils with adaptations for ggml-ann.

#pragma once

#include <ggml-ann/common.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace gann {

// ============================================================================
// Time utilities
// ============================================================================

/// ms elapsed since some arbitrary epoch
double getmillisecs();

// ============================================================================
// Random utilities
// ============================================================================

/// random permutation
void rand_perm(int* perm, size_t n, int64_t seed);
void rand_perm_splitmix64(int* perm, size_t n, int64_t seed);

// ============================================================================
// Vector utilities
// ============================================================================

/// L2-renormalize a set of vector. Nothing done if the vector is 0-normed
void fvec_renorm_L2(size_t d, size_t nx, float* x);

// ============================================================================
// Statistics utilities
// ============================================================================

/// a balanced assignment has a IF of 1, a completely unbalanced assignment has
/// an IF = k.
double imbalance_factor(int k, const int64_t* hist);

/// same, takes an assignment array as input
double imbalance_factor(int64_t n, int k, const int64_t* assign);

} // namespace gann
