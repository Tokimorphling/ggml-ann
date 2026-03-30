/// @file IndexIVFFlat.cc
/// @brief IndexIVFFlat implementation stubs.

#include <ggml-ann/IndexIVFFlat.h>

namespace gann {

IndexIVFFlat::IndexIVFFlat(
        Index*     quantizer,
        int        d,
        size_t     nlist,
        MetricType metric)
        : IndexIVF(
                  quantizer,
                  d,
                  nlist,
                  static_cast<size_t>(d) *
                          sizeof(float), // code_size = d floats
                  metric) {}

void IndexIVFFlat::train(idx_t n, const float* x) {
    (void)n;
    (void)x;
    GANN_THROW_MSG("IndexIVFFlat::train() not yet implemented");
}

void IndexIVFFlat::add(idx_t n, const float* x) {
    (void)n;
    (void)x;
    GANN_THROW_MSG("IndexIVFFlat::add() not yet implemented");
}

void IndexIVFFlat::search(
        idx_t                   n,
        const float*            x,
        idx_t                   k,
        float*                  distances,
        idx_t*                  labels,
        const SearchParameters* params) const {
    (void)n;
    (void)x;
    (void)k;
    (void)distances;
    (void)labels;
    (void)params;
    GANN_THROW_MSG("IndexIVFFlat::search() not yet implemented");
}

void IndexIVFFlat::reset() {
    IndexIVF::reset();
}

void IndexIVFFlat::encode_vectors(
        idx_t        n,
        const float* x,
        const idx_t* list_nos,
        uint8_t*     codes) const {
    (void)list_nos;
    // For IVFFlat, encoding is simply copying the raw float vectors.
    std::memcpy(codes, x, static_cast<size_t>(n) * code_size);
}

} // namespace gann
