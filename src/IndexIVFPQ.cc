/// @file IndexIVFPQ.cc
/// @brief IndexIVFPQ implementation stubs.

#include <ggml-ann/IndexIVFPQ.h>

#include <cstring>

namespace gann {

IndexIVFPQ::IndexIVFPQ(
        Index*     quantizer,
        int        d,
        size_t     nlist,
        size_t     M,
        size_t     nbits_per_idx,
        MetricType metric)
        : IndexIVF(quantizer, d, nlist, /*code_size=*/0, metric),
          pq(d, M, nbits_per_idx) {
    // Update code_size from the PQ
    code_size = pq.code_size;
    // Recreate inverted lists with the correct code size
    invlists = std::make_unique<ArrayInvertedLists>(nlist, code_size);
    is_trained = false;
}

void IndexIVFPQ::train(idx_t n, const float* x) {
    (void)n;
    (void)x;
    GANN_THROW_MSG("IndexIVFPQ::train() not yet implemented");
}

void IndexIVFPQ::add(idx_t n, const float* x) {
    (void)n;
    (void)x;
    GANN_THROW_MSG("IndexIVFPQ::add() not yet implemented");
}

void IndexIVFPQ::search(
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
    GANN_THROW_MSG("IndexIVFPQ::search() not yet implemented");
}

void IndexIVFPQ::reset() {
    IndexIVF::reset();
}

void IndexIVFPQ::encode_vectors(
        idx_t        n,
        const float* x,
        const idx_t* list_nos,
        uint8_t*     codes) const {
    (void)list_nos;
    // Encode residuals with PQ
    // TODO: compute residuals first (x - centroid[list_nos[i]])
    pq.compute_codes(n, x, codes);
}

void IndexIVFPQ::decode_vectors(
        idx_t          n,
        const uint8_t* codes,
        const idx_t*   list_nos,
        float*         x) const {
    (void)list_nos;
    // Decode PQ codes, then add back centroids
    // TODO: reconstruct centroid + decoded residual
    pq.decode(n, codes, x);
}

} // namespace gann
