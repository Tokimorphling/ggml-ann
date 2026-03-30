/// @file IndexPQ.h
/// @brief Index based on Product Quantization.
///
/// Mirrors faiss::IndexPQ — vectors are encoded using a ProductQuantizer
/// and search uses asymmetric distance computation via lookup tables.

#pragma once

#include <ggml-ann/Index.h>
#include <ggml-ann/ProductQuantizer.h>

#include <vector>

namespace gann {

/// Product Quantization index.
///
/// Vectors are compressed to M × nbits/8 bytes using PQ encoding.
/// Search uses asymmetric distance computation (ADC):
///   1. Build a distance lookup table (LUT) from query to all PQ centroids
///   2. Approximate query-to-database distance by summing LUT entries
///
/// This gives O(M) distance computation per candidate instead of O(d).
struct IndexPQ : Index {
    ProductQuantizer     pq;    ///< The product quantizer
    std::vector<uint8_t> codes; ///< Stored PQ codes, size ntotal × code_size

    // -- constructors --------------------------------------------------------

    /// @param d      vector dimensionality
    /// @param M      number of sub-quantizers
    /// @param nbits  bits per sub-quantizer (default 8)
    /// @param metric distance metric
    IndexPQ(int        d,
            size_t     M,
            size_t     nbits = 8,
            MetricType metric = MetricType::METRIC_L2);

    IndexPQ() = default;

    // -- Index interface (stubs) ---------------------------------------------

    void train(idx_t n, const float* x) override;
    void add(idx_t n, const float* x) override;

    void search(
            idx_t                   n,
            const float*            x,
            idx_t                   k,
            float*                  distances,
            idx_t*                  labels,
            const SearchParameters* params = nullptr) const override;

    void reset() override;

    // -- PQ-specific ---------------------------------------------------------

    /// Get the code size in bytes per vector.
    [[nodiscard]] size_t code_size_per_vector() const noexcept {
        return pq.code_size;
    }

    /// Encode vectors into PQ codes.
    void sa_encode(idx_t n, const float* x, uint8_t* bytes) const;

    /// Decode PQ codes back to approximate vectors.
    void sa_decode(idx_t n, const uint8_t* bytes, float* x) const;
};

} // namespace gann
