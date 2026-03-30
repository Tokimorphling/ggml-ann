#pragma once

#include <ggml-ann/Clustering.h>

#include <cstddef>
#include <cstdint>

namespace gann::detail {

uint64_t get_actual_rng_seed(int seed);

idx_t    subsample_training_set(
           const Clustering& clus,
           idx_t             nx,
           const uint8_t*    x,
           size_t            line_size,
           const float*      weights,
           uint8_t**         x_out,
           float**           weights_out);

void compute_row_norms(const float* x, idx_t n, size_t d, float* norms);

void assign_indexflat_l2_top1(
        const float* x,
        idx_t        nx,
        size_t       d,
        const float* centroids,
        size_t       k,
        const float* x_norms,
        float*       distances,
        idx_t*       assign);

void compute_centroids(
        size_t         d,
        size_t         k,
        size_t         n,
        size_t         k_frozen,
        const uint8_t* x,
        const Index*   codec,
        const idx_t*   assign,
        const float*   weights,
        float*         hassign,
        float*         centroids);

int split_clusters(
        size_t d,
        size_t k,
        size_t n,
        size_t k_frozen,
        float* hassign,
        float* centroids);

} // namespace gann::detail
