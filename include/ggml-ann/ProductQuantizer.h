/// @file ProductQuantizer.h
/// @brief Product Quantizer for vector compression.
///
/// Mirrors the core interface of faiss::ProductQuantizer.
/// PQ splits a d-dimensional vector into M subvectors, each quantized
/// to one of ksub = 2^nbits centroids.

#pragma once

#include <ggml-ann/common.h>

#include <cstddef>
#include <span>
#include <vector>

namespace gann {

/// Product Quantizer — splits vectors into M sub-spaces and quantizes each.
///
/// Key properties:
///   - d:     input vector dimensionality
///   - M:     number of sub-quantizers (sub-spaces)
///   - nbits: bits per sub-quantizer index (typically 8)
///   - dsub:  sub-vector dimensionality = d / M
///   - ksub:  number of centroids per sub-quantizer = 2^nbits
///
/// Code layout: M bytes per vector (when nbits=8), where byte i is
/// the centroid index for sub-quantizer i.
struct ProductQuantizer {
    int    d = 0;         ///< Input vector dimension
    size_t M = 0;         ///< Number of sub-quantizers
    size_t nbits = 8;     ///< Bits per sub-quantizer index
    size_t dsub = 0;      ///< Sub-vector dimension = d / M
    size_t ksub = 256;    ///< Centroids per sub-quantizer = 2^nbits
    size_t code_size = 0; ///< Bytes per encoded vector

    /// Centroid table: M × ksub × dsub floats.
    /// centroids[m * ksub * dsub + k * dsub + j] is
    /// component j of centroid k for sub-quantizer m.
    std::vector<float> centroids;

    // -- constructors --------------------------------------------------------

    /// @param d      input vector dimensionality (must be divisible by M)
    /// @param M      number of sub-quantizers
    /// @param nbits  bits per sub-quantizer index (default 8)
    ProductQuantizer(int d, size_t M, size_t nbits = 8);

    ProductQuantizer() = default;

    // -- training ------------------------------------------------------------

    /// Train the product quantizer on training vectors.
    /// Runs k-means on each sub-space independently.
    /// @param n  number of training vectors
    /// @param x  training data, size n × d
    void train(idx_t n, const float* x);

    // -- encoding / decoding -------------------------------------------------

    /// Encode vectors into PQ codes.
    /// @param n      number of vectors
    /// @param x      input vectors, size n × d
    /// @param codes  output codes, size n × code_size
    void compute_codes(idx_t n, const float* x, uint8_t* codes) const;

    /// Decode PQ codes back to approximate vectors.
    /// @param n      number of codes
    /// @param codes  input codes, size n × code_size
    /// @param x      output vectors, size n × d
    void decode(idx_t n, const uint8_t* codes, float* x) const;

    // -- distance computation ------------------------------------------------

    /// Compute distance table for asymmetric distance computation.
    /// For a single query vector, compute distances to all centroids
    /// in each sub-space.
    /// @param x    query vector, size d
    /// @param dis_table  output table, size M × ksub
    void compute_distance_table(const float* x, float* dis_table) const;
};

} // namespace gann
