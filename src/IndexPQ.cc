/// @file IndexPQ.cc
/// @brief IndexPQ implementation stubs.

#include <ggml-ann/IndexPQ.h>

namespace gann {

IndexPQ::IndexPQ(int d, size_t M, size_t nbits, MetricType metric)
        : Index(d, metric), pq(d, M, nbits) {
    is_trained = false; // PQ requires training
}

void IndexPQ::train(idx_t n, const float* x) {
    (void)n;
    (void)x;
    GANN_THROW_MSG("IndexPQ::train() not yet implemented");
}

void IndexPQ::add(idx_t n, const float* x) {
    (void)n;
    (void)x;
    GANN_THROW_MSG("IndexPQ::add() not yet implemented");
}

void IndexPQ::search(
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
    GANN_THROW_MSG("IndexPQ::search() not yet implemented");
}

void IndexPQ::reset() {
    codes.clear();
    ntotal = 0;
}

void IndexPQ::sa_encode(idx_t n, const float* x, uint8_t* bytes) const {
    pq.compute_codes(n, x, bytes);
}

void IndexPQ::sa_decode(idx_t n, const uint8_t* bytes, float* x) const {
    pq.decode(n, bytes, x);
}

} // namespace gann
