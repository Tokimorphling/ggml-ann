/// @file IndexFlat.h
/// @brief Flat (brute-force) index — stores full vectors, exhaustive search.
///
/// Mirrors faiss::IndexFlat / IndexFlatL2 / IndexFlatIP.
/// This is the Phase 1 core implementation and serves as the baseline
/// for correctness validation of all other index types.

#pragma once

#include <ggml-ann/GGMLCompute.h>
#include <ggml-ann/Index.h>

#include <memory>
#include <vector>

namespace gann {

/// Flat index — stores raw float vectors and performs exhaustive search.
///
/// Usage:
/// ```cpp
///   gann::IndexFlatL2 index(128);  // 128-dim, L2 metric
///   index.add(1000, vectors);
///   index.search(10, queries, 5, distances, labels);
/// ```
struct IndexFlat : Index {
    /// Raw vector storage, size ntotal × d.
    std::vector<float> xb;

    /// Persistent GGML compute context
    std::unique_ptr<GGMLCompute> compute_;

    // -- constructors --------------------------------------------------------

    /// @param d       vector dimensionality
    /// @param metric  distance metric (default: L2)
    explicit IndexFlat(int d, MetricType metric = MetricType::METRIC_L2);

    IndexFlat() = default;

    // -- Index interface -----------------------------------------------------

    void add(idx_t n, const float* x) override;

    void search(
            idx_t                   n,
            const float*            x,
            idx_t                   k,
            float*                  distances,
            idx_t*                  labels,
            const SearchParameters* params = nullptr) const override;

    void reset() override;

    void reconstruct(idx_t key, float* recons) const override;

    void reconstruct_n(idx_t i0, idx_t ni, float* recons) const override;

    // -- data access ---------------------------------------------------------

    /// Get a pointer to the raw vector data.
    [[nodiscard]] float* get_xb() noexcept {
        return xb.data();
    }
    [[nodiscard]] const float* get_xb() const noexcept {
        return xb.data();
    }

    /// Get a span view of vector i.
    [[nodiscard]] std::span<const float> get_vector(idx_t i) const {
        GANN_THROW_IF_NOT(i >= 0 && i < ntotal);
        return {xb.data() + i * d, static_cast<size_t>(d)};
    }
};

// ============================================================================
// Convenience subclasses (mirrors faiss::IndexFlatIP / IndexFlatL2)
// ============================================================================

/// Flat index with inner product metric.
struct IndexFlatIP : IndexFlat {
    explicit IndexFlatIP(int d)
            : IndexFlat(d, MetricType::METRIC_INNER_PRODUCT) {}
    IndexFlatIP() = default;
};

/// Flat index with L2 (squared Euclidean) metric.
struct IndexFlatL2 : IndexFlat {
    explicit IndexFlatL2(int d) : IndexFlat(d, MetricType::METRIC_L2) {}
    IndexFlatL2() = default;
};

} // namespace gann
