/// @file IndexFlat.cc
/// @brief Implementation of IndexFlat — brute-force exhaustive search.
///
/// This is the Phase 1 core: correct, portable, and baseline for
/// validating all future index types.

#include <ggml-ann/GGMLCompute.h>
#include <ggml-ann/IndexFlat.h>

#include <algorithm>
#include <cstring>
#include <limits>

namespace gann {

namespace {

size_t next_storage_capacity(size_t current, size_t required) {
    size_t cap = current > 0 ? current : size_t{1024};
    while (cap < required) {
        GANN_THROW_IF_NOT(cap <= std::numeric_limits<size_t>::max() / 2);
        cap *= 2;
    }
    return cap;
}

} // namespace

// ============================================================================
// Construction
// ============================================================================

IndexFlat::IndexFlat(int d, MetricType metric) : Index(d, metric) {
    is_trained = true; // No training needed for flat index
}

// ============================================================================
// add
// ============================================================================

void IndexFlat::add(idx_t n, const float* x) {
    GANN_THROW_IF_NOT(is_trained);
    GANN_THROW_IF_NOT(n >= 0);

    if (n == 0)
        return;

    const size_t add_size = static_cast<size_t>(n) * d;
    const size_t required_size = xb.size() + add_size;
    if (required_size > xb.capacity()) {
        xb.reserve(next_storage_capacity(xb.capacity(), required_size));
    }
    xb.insert(xb.end(), x, x + add_size);
    ntotal += n;

    // Persist to GPU
    if (!compute_) {
        compute_ = std::make_unique<GGMLCompute>(d, metric_type);
    }
    compute_->set_database(xb.data(), ntotal);
}

// ============================================================================
// search
// ============================================================================

void IndexFlat::search(
        idx_t                   n,
        const float*            x,
        idx_t                   k,
        float*                  distances,
        idx_t*                  labels,
        const SearchParameters* params) const {
    (void)params; // No search parameters for flat index
    GANN_THROW_IF_NOT(is_trained);
    GANN_THROW_IF_NOT(k >= 0);

    if (ntotal == 0 || n == 0) {
        // Fill with sentinel values
        std::fill_n(distances, n * k, 0.0f);
        std::fill_n(labels, n * k, idx_t{-1});
        return;
    }

    if (!compute_)
        return;

    using enum MetricType;
    switch (metric_type) {
        case METRIC_L2:
            compute_->knn_L2sqr(x, n, k, distances, labels);
            break;
        case METRIC_INNER_PRODUCT:
            compute_->knn_inner_product(x, n, k, distances, labels);
            break;
    }
}

// ============================================================================
// reset
// ============================================================================

void IndexFlat::reset() {
    xb.clear();
    ntotal = 0;
    compute_.reset();
}

// ============================================================================
// reconstruct
// ============================================================================

void IndexFlat::reconstruct(idx_t key, float* recons) const {
    GANN_THROW_IF_NOT(key >= 0 && key < ntotal);
    std::memcpy(recons, xb.data() + key * d, sizeof(float) * d);
}

void IndexFlat::reconstruct_n(idx_t i0, idx_t ni, float* recons) const {
    GANN_THROW_IF_NOT(i0 >= 0 && i0 + ni <= ntotal);
    std::memcpy(recons, xb.data() + i0 * d, sizeof(float) * ni * d);
}

} // namespace gann
