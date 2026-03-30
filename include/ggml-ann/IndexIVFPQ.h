/// @file IndexIVFPQ.h
/// @brief IVF index with Product Quantization compressed storage.
///
/// Mirrors faiss::IndexIVFPQ — the most commonly used Faiss index type.
/// Combines IVF coarse quantization with PQ residual compression for
/// scalable approximate nearest neighbor search.

#pragma once

#include <ggml-ann/IndexIVF.h>
#include <ggml-ann/ProductQuantizer.h>

namespace gann {

/// IVF index with PQ-compressed residual storage.
///
/// Workflow:
///   1. Train coarse quantizer (k-means on nlist centroids)
///   2. Train PQ on residuals (x - centroid)
///   3. Add: quantize x → cell, compute residual, PQ-encode residual
///   4. Search: quantize query, build PQ distance table per candidate list,
///      scan compressed codes with ADC
struct IndexIVFPQ : IndexIVF {
    ProductQuantizer pq; ///< PQ encoder for residual compression

    // -- constructors --------------------------------------------------------

    /// @param quantizer      coarse quantizer
    /// @param d              vector dimensionality
    /// @param nlist          number of inverted lists
    /// @param M              PQ sub-quantizers
    /// @param nbits_per_idx  bits per PQ sub-index (typically 8)
    /// @param metric         distance metric
    IndexIVFPQ(
            Index*     quantizer,
            int        d,
            size_t     nlist,
            size_t     M,
            size_t     nbits_per_idx = 8,
            MetricType metric = MetricType::METRIC_L2);

    IndexIVFPQ() = default;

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

    // -- IVF + PQ specific ---------------------------------------------------

    /// Encode residual vectors with PQ.
    void encode_vectors(
            idx_t        n,
            const float* x,
            const idx_t* list_nos,
            uint8_t*     codes) const override;

    /// Decode PQ codes + add back centroids.
    void decode_vectors(
            idx_t          n,
            const uint8_t* codes,
            const idx_t*   list_nos,
            float*         x) const;
};

} // namespace gann
