/// @file IndexIVF.cc
/// @brief IndexIVF base class implementation stubs.

#include <ggml-ann/IndexIVF.h>

namespace gann {

IndexIVF::IndexIVF(
        Index*     quantizer,
        int        d,
        size_t     nlist,
        size_t     code_size,
        MetricType metric)
        : Index(d, metric),
          quantizer{quantizer},
          nlist{nlist},
          code_size{code_size} {
    GANN_THROW_IF_NOT(quantizer != nullptr);
    GANN_THROW_IF_NOT(nlist > 0);
    is_trained = false; // IVF requires training

    // Create default inverted list storage
    invlists = std::make_unique<ArrayInvertedLists>(nlist, code_size);
}

IndexIVF::~IndexIVF() {
    if (own_quantizer) {
        delete quantizer;
    }
}

void IndexIVF::train(idx_t n, const float* x) {
    (void)n;
    (void)x;
    GANN_THROW_MSG("IndexIVF::train() not yet implemented");
}

void IndexIVF::add(idx_t n, const float* x) {
    (void)n;
    (void)x;
    GANN_THROW_MSG("IndexIVF::add() not yet implemented");
}

void IndexIVF::add_with_ids(idx_t n, const float* x, const idx_t* xids) {
    (void)n;
    (void)x;
    (void)xids;
    GANN_THROW_MSG("IndexIVF::add_with_ids() not yet implemented");
}

void IndexIVF::search(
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
    GANN_THROW_MSG("IndexIVF::search() not yet implemented");
}

void IndexIVF::reset() {
    if (invlists) {
        invlists->reset();
    }
    ntotal = 0;
}

void IndexIVF::quantize(idx_t n, const float* x, idx_t* labels) const {
    GANN_THROW_IF_NOT(quantizer != nullptr);
    GANN_THROW_IF_NOT(quantizer->is_trained);

    // Use the quantizer to find the nearest centroid for each vector
    std::vector<float> distances(n);
    quantizer->search(n, x, 1, distances.data(), labels);
}

void IndexIVF::encode_vectors(
        idx_t        n,
        const float* x,
        const idx_t* list_nos,
        uint8_t*     codes) const {
    (void)n;
    (void)x;
    (void)list_nos;
    (void)codes;
    GANN_THROW_MSG("IndexIVF::encode_vectors() not implemented in base class");
}

} // namespace gann
