/// @file ProductQuantizer.cc
/// @brief Product Quantizer implementation stubs.
///
/// TODO(Phase 3): Implement PQ training (k-means per sub-space),
/// encoding, decoding, and distance table computation.

#include <ggml-ann/ProductQuantizer.h>

namespace gann {

ProductQuantizer::ProductQuantizer(int d, size_t M, size_t nbits)
        : d{d},
          M{M},
          nbits{nbits},
          dsub{static_cast<size_t>(d) / M},
          ksub{size_t{1} << nbits},
          code_size{(M * nbits + 7) / 8} {
    GANN_THROW_IF_NOT(d > 0);
    GANN_THROW_IF_NOT(M > 0);
    GANN_THROW_IF_NOT(static_cast<size_t>(d) % M == 0);
    GANN_THROW_IF_NOT(nbits > 0 && nbits <= 16);

    centroids.resize(M * ksub * dsub, 0.0f);
}

void ProductQuantizer::train(idx_t n, const float* x) {
    (void)n;
    (void)x;
    GANN_THROW_MSG("ProductQuantizer::train() not yet implemented");
}

void ProductQuantizer::compute_codes(idx_t n, const float* x, uint8_t* codes)
        const {
    (void)n;
    (void)x;
    (void)codes;
    GANN_THROW_MSG("ProductQuantizer::compute_codes() not yet implemented");
}

void ProductQuantizer::decode(idx_t n, const uint8_t* codes, float* x) const {
    (void)n;
    (void)codes;
    (void)x;
    GANN_THROW_MSG("ProductQuantizer::decode() not yet implemented");
}

void ProductQuantizer::compute_distance_table(const float* x, float* dis_table)
        const {
    (void)x;
    (void)dis_table;
    GANN_THROW_MSG(
            "ProductQuantizer::compute_distance_table() not yet implemented");
}

} // namespace gann
