/// @file IndexIVF.h
/// @brief Base class for Inverted File indices.
///
/// Mirrors faiss::IndexIVF — an index that uses a coarse quantizer
/// to partition the vector space into nlist Voronoi cells, then
/// stores vectors in per-cell inverted lists.

#pragma once

#include <ggml-ann/Index.h>
#include <ggml-ann/InvertedLists.h>

#include <memory>

namespace gann {

/// Search parameters specific to IVF indices.
struct IVFSearchParameters : SearchParameters {
    size_t nprobe = 1;    ///< Number of cells to visit at search time
    size_t max_codes = 0; ///< Max codes to evaluate (0 = unlimited)
};

/// Base class for all IVF-family indices.
///
/// The IVF index uses a coarse quantizer (itself an Index) to assign
/// each vector to one of `nlist` inverted lists. At search time,
/// `nprobe` lists are visited.
///
/// Sub-classes define how vectors are stored within each list:
///   - IndexIVFFlat:  raw float vectors
///   - IndexIVFPQ:    PQ-compressed residual codes
struct IndexIVF : Index {
    Index* quantizer = nullptr;   ///< Coarse quantizer (not owned by default)
    bool   own_quantizer = false; ///< If true, destructor deletes quantizer
    size_t nlist = 0;             ///< Number of inverted lists (Voronoi cells)
    size_t nprobe = 1;            ///< Default number of probes
    size_t code_size = 0;         ///< Bytes per stored vector code
    bool   by_residual = true;    ///< Store residuals instead of raw vectors

    /// The inverted list storage.
    std::unique_ptr<InvertedLists> invlists;

    // -- constructors --------------------------------------------------------

    /// @param quantizer  coarse quantizer (must be trained)
    /// @param d          vector dimensionality
    /// @param nlist      number of inverted lists
    /// @param code_size  bytes per stored code
    /// @param metric     distance metric
    IndexIVF(
            Index*     quantizer,
            int        d,
            size_t     nlist,
            size_t     code_size,
            MetricType metric = MetricType::METRIC_L2);

    IndexIVF() = default;
    ~IndexIVF() override;

    // -- Index interface (stubs) ---------------------------------------------

    void train(idx_t n, const float* x) override;
    void add(idx_t n, const float* x) override;
    void add_with_ids(idx_t n, const float* x, const idx_t* xids) override;

    void search(
            idx_t                   n,
            const float*            x,
            idx_t                   k,
            float*                  distances,
            idx_t*                  labels,
            const SearchParameters* params = nullptr) const override;

    void reset() override;

    // -- IVF-specific --------------------------------------------------------

    /// Quantize vectors to their nearest inverted list.
    /// @param n      number of vectors
    /// @param x      input vectors, size n × d
    /// @param labels output list assignments, size n
    void quantize(idx_t n, const float* x, idx_t* labels) const;

    /// Encode vectors for storage in inverted lists.
    /// Subclasses must implement this.
    virtual void encode_vectors(
            idx_t        n,
            const float* x,
            const idx_t* list_nos,
            uint8_t*     codes) const;
};

} // namespace gann
