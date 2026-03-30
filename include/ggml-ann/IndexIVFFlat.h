/// @file IndexIVFFlat.h
/// @brief IVF index with flat (uncompressed) storage per inverted list.
///
/// Mirrors faiss::IndexIVFFlat — vectors are stored as raw floats
/// within each inverted list. The coarse quantizer pre-selects which
/// lists to search, but no further encoding is applied.

#pragma once

#include <ggml-ann/IndexIVF.h>

namespace gann {

/// IVF index with raw float vector storage.
///
/// Each inverted list stores the full float vectors assigned to that cell.
/// Search scans nprobe lists and computes exact distances within each.
struct IndexIVFFlat : IndexIVF {
    /// @param quantizer  coarse quantizer
    /// @param d          vector dimensionality
    /// @param nlist      number of inverted lists
    /// @param metric     distance metric
    IndexIVFFlat(
            Index*     quantizer,
            int        d,
            size_t     nlist,
            MetricType metric = MetricType::METRIC_L2);

    IndexIVFFlat() = default;

    // -- Index interface (stubs for now) --------------------------------------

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

    /// Encode vectors for storage — for IVFFlat, this is just a memcpy.
    void encode_vectors(
            idx_t        n,
            const float* x,
            const idx_t* list_nos,
            uint8_t*     codes) const override;
};

} // namespace gann
