/// @file Index.h
/// @brief Abstract base class for all ggml-ann indices.
///
/// Mirrors the core interface of faiss::Index:
///   train() / add() / add_with_ids() / search() / reset() / reconstruct()
///
/// All vector data follows Faiss convention: row-major float arrays
/// where component j of vector i is at  x[i * d + j].

#pragma once

#include <ggml-ann/common.h>

#include <cstddef>
#include <span>
#include <vector>

namespace gann {

/// Optional search-time parameters.
/// Subclasses may extend this for index-specific knobs (e.g., nprobe).
struct SearchParameters {
    virtual ~SearchParameters() = default;
};

/// Abstract base class for all vector indices.
///
/// Design notes:
///   - Pure-virtual: add(), search(), reset()
///   - Virtual with default: train() (no-op), add_with_ids() (throws),
///     reconstruct() (throws)
///   - Mirrors faiss::Index member layout for familiarity.
struct Index {
    // -- public state (Faiss-compatible layout) ------------------------------

    int        d = 0;             ///< Vector dimensionality
    idx_t      ntotal = 0;        ///< Number of indexed vectors
    bool       verbose = false;   ///< Verbosity flag
    bool       is_trained = true; ///< Whether training is done
    MetricType metric_type = MetricType::METRIC_L2; ///< Distance metric

    // -- lifecycle -----------------------------------------------------------

    /// Construct with dimensionality and metric.
    explicit Index(int d_in = 0, MetricType metric = MetricType::METRIC_L2)
            : d{d_in}, metric_type{metric} {}

    virtual ~Index() = default;

    // Non-copyable, movable
    Index(const Index&) = delete;
    Index& operator=(const Index&) = delete;
    Index(Index&&) = default;
    Index& operator=(Index&&) = default;

    // -- training ------------------------------------------------------------

    /// Train the index on representative data.
    /// Default implementation is a no-op (suitable for IndexFlat).
    /// @param n  number of training vectors
    /// @param x  training vectors, size n × d
    virtual void train(idx_t n, const float* x) {
        (void)n;
        (void)x;
        // No training required by default
    }

    // -- vector addition -----------------------------------------------------

    /// Add n vectors to the index.
    /// Vectors are assigned sequential IDs starting from ntotal.
    /// @param n  number of vectors to add
    /// @param x  input vectors, size n × d (row-major)
    virtual void add(idx_t n, const float* x) = 0;

    /// Add n vectors with explicit IDs.
    /// Default implementation throws — not all indices support custom IDs.
    virtual void add_with_ids(idx_t n, const float* x, const idx_t* xids) {
        (void)n;
        (void)x;
        (void)xids;
        GANN_THROW_MSG("add_with_ids not supported for this index type");
    }

    // -- search --------------------------------------------------------------

    /// Find the k nearest neighbors for each of n query vectors.
    ///
    /// @param n          number of query vectors
    /// @param x          query vectors, size n × d
    /// @param k          number of nearest neighbors to return
    /// @param distances  output distances, size n × k
    /// @param labels     output vector IDs, size n × k (−1 if not enough
    /// results)
    /// @param params     optional search parameters
    virtual void search(
            idx_t                   n,
            const float*            x,
            idx_t                   k,
            float*                  distances,
            idx_t*                  labels,
            const SearchParameters* params = nullptr) const = 0;

    // -- modification --------------------------------------------------------

    /// Remove all vectors from the index.
    virtual void reset() = 0;

    // -- reconstruction ------------------------------------------------------

    /// Reconstruct a stored vector by its ID.
    /// Default implementation throws.
    virtual void reconstruct(idx_t key, float* recons) const {
        (void)key;
        (void)recons;
        GANN_THROW_MSG("reconstruct not supported for this index type");
    }

    /// Reconstruct n contiguous vectors [i0, i0 + ni).
    virtual void reconstruct_n(idx_t i0, idx_t ni, float* recons) const {
        // Default: call reconstruct() in a loop
        for (idx_t i = 0; i < ni; ++i) {
            reconstruct(i0 + i, recons + i * d);
        }
    }

    // -- convenience ---------------------------------------------------------

    /// Span-based add (for ergonomic modern C++ usage).
    void add(std::span<const float> x) {
        GANN_THROW_IF_NOT(x.size() % d == 0);
        add(static_cast<idx_t>(x.size() / d), x.data());
    }
};

} // namespace gann
