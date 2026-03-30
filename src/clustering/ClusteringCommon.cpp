/// @file ClusteringCommon.cpp
/// @brief Shared clustering helpers and fast assignment kernels.

#include "ClusteringInternal.h"

#include <ggml-ann/Utils.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace gann {

Clustering::Clustering(int d_, int k_) : d(d_), k(k_) {}

Clustering::Clustering(int d_, int k_, const ClusteringParameters& cp)
        : ClusteringParameters(cp), d(d_), k(k_) {}

void Clustering::post_process_centroids() {
    if (spherical) {
        fvec_renorm_L2(d, k, centroids.data());
    }

    if (int_centroids) {
        for (size_t i = 0; i < centroids.size(); i++) {
            centroids[i] = std::round(centroids[i]);
        }
    }
}

void Clustering::train(
        idx_t        nx,
        const float* x_in,
        Index&       index,
        const float* weights) {
    train_encoded(
            nx,
            reinterpret_cast<const uint8_t*>(x_in),
            nullptr,
            index,
            weights);
}

namespace detail {

uint64_t get_actual_rng_seed(const int seed) {
    return (seed >= 0)
            ? static_cast<uint64_t>(seed)
            : static_cast<uint64_t>(std::chrono::high_resolution_clock::now()
                                            .time_since_epoch()
                                            .count());
}

idx_t subsample_training_set(
        const Clustering& clus,
        idx_t             nx,
        const uint8_t*    x,
        size_t            line_size,
        const float*      weights,
        uint8_t**         x_out,
        float**           weights_out) {
    if (clus.verbose) {
        printf("Sampling a subset of %zd / %" PRId64 " for training\n",
               clus.k * clus.max_points_per_centroid,
               nx);
    }

    const uint64_t   actual_seed = get_actual_rng_seed(clus.seed);

    std::vector<int> perm;
    if (clus.use_faster_subsampling) {
        const idx_t new_nx = clus.k * clus.max_points_per_centroid;
        perm.resize(new_nx);
        for (idx_t i = 0; i < new_nx; i++) {
            perm[i] = static_cast<int>(i) % static_cast<int>(nx);
        }
        rand_perm_splitmix64(perm.data(), new_nx, actual_seed);
    } else {
        perm.resize(nx);
        rand_perm(perm.data(), nx, actual_seed);
    }

    nx = static_cast<idx_t>(clus.k * clus.max_points_per_centroid);
    uint8_t* x_new = new uint8_t[nx * line_size];
    *x_out = x_new;

    for (idx_t i = 0; i < nx; i++) {
        memcpy(x_new + i * line_size, x + perm[i] * line_size, line_size);
    }
    if (weights) {
        float* weights_new = new float[nx];
        for (idx_t i = 0; i < nx; i++) {
            weights_new[i] = weights[perm[i]];
        }
        *weights_out = weights_new;
    } else {
        *weights_out = nullptr;
    }
    return nx;
}

void compute_row_norms(const float* x, idx_t n, size_t d, float* norms) {
#ifdef _OPENMP
#pragma omp parallel for if (n > 64)
#endif
    for (idx_t i = 0; i < n; ++i) {
        const float* row = x + i * d;
        float        acc = 0.0f;
        for (size_t j = 0; j < d; ++j) {
            acc += row[j] * row[j];
        }
        norms[i] = acc;
    }
}

void assign_indexflat_l2_top1(
        const float* x,
        idx_t        nx,
        size_t       d,
        const float* centroids,
        size_t       k,
        const float* x_norms,
        float*       distances,
        idx_t*       assign) {
    std::vector<float> centroid_norms(k);
    compute_row_norms(
            centroids, static_cast<idx_t>(k), d, centroid_norms.data());

    constexpr idx_t    kQueryBlock = 4096;
    std::vector<float> scores(
            static_cast<size_t>(std::min<idx_t>(nx, kQueryBlock)) * k);

    for (idx_t q0 = 0; q0 < nx; q0 += kQueryBlock) {
        const idx_t qn = std::min<idx_t>(kQueryBlock, nx - q0);
        float*      score_block = scores.data();

#if defined(__APPLE__)
        cblas_sgemm(
                CblasRowMajor,
                CblasNoTrans,
                CblasTrans,
                static_cast<int>(qn),
                static_cast<int>(k),
                static_cast<int>(d),
                1.0f,
                x + q0 * d,
                static_cast<int>(d),
                centroids,
                static_cast<int>(d),
                0.0f,
                score_block,
                static_cast<int>(k));
#else
        for (idx_t qi = 0; qi < qn; ++qi) {
            const float* query = x + (q0 + qi) * d;
            float*       out = score_block + qi * k;
            for (size_t ci = 0; ci < k; ++ci) {
                const float* centroid = centroids + ci * d;
                float        dot = 0.0f;
                for (size_t j = 0; j < d; ++j) {
                    dot += query[j] * centroid[j];
                }
                out[ci] = dot;
            }
        }
#endif

#ifdef _OPENMP
#pragma omp parallel for if (qn > 64)
#endif
        for (idx_t qi = 0; qi < qn; ++qi) {
            const float  q_norm = x_norms[q0 + qi];
            const float* row_scores = score_block + qi * k;

            float        best_distance = std::numeric_limits<float>::max();
            idx_t        best_index = -1;
            for (size_t ci = 0; ci < k; ++ci) {
                const float dist =
                        q_norm + centroid_norms[ci] - 2.0f * row_scores[ci];
                if (dist < best_distance) {
                    best_distance = dist;
                    best_index = static_cast<idx_t>(ci);
                }
            }

            distances[q0 + qi] = std::max(0.0f, best_distance);
            assign[q0 + qi] = best_index;
        }
    }
}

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
        float*         centroids) {
    k -= k_frozen;
    centroids += k_frozen * d;

    memset(centroids, 0, sizeof(*centroids) * d * k);

    const size_t line_size =
            codec ? codec->d * sizeof(float) : d * sizeof(float);

#ifdef _OPENMP
#pragma omp parallel
    {
        const int    nt = omp_get_num_threads();
        const int    rank = omp_get_thread_num();
        const size_t c0 = (k * rank) / nt;
        const size_t c1 = (k * (rank + 1)) / nt;
#else
    {
        const size_t c0 = 0;
        const size_t c1 = k;
#endif
        std::vector<float> decode_buffer(d);

        for (size_t i = 0; i < n; i++) {
            idx_t ci = assign[i];
            if (ci < 0 || ci >= static_cast<idx_t>(k + k_frozen)) {
                continue;
            }
            ci -= static_cast<idx_t>(k_frozen);
            if (ci >= static_cast<idx_t>(c0) && ci < static_cast<idx_t>(c1)) {
                float*       c = centroids + static_cast<size_t>(ci) * d;
                const float* xi = nullptr;
                if (!codec) {
                    xi = reinterpret_cast<const float*>(x + i * line_size);
                } else {
                    float* xif = decode_buffer.data();
                    codec->reconstruct(i, xif);
                    xi = xif;
                }
                if (weights) {
                    const float w = weights[i];
                    hassign[ci] += w;
                    for (size_t j = 0; j < d; j++) {
                        c[j] += xi[j] * w;
                    }
                } else {
                    hassign[ci] += 1.0f;
                    for (size_t j = 0; j < d; j++) {
                        c[j] += xi[j];
                    }
                }
            }
        }
    }

#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (idx_t ci = 0; ci < static_cast<idx_t>(k); ci++) {
        if (hassign[ci] == 0) {
            continue;
        }
        const float norm = 1.0f / hassign[ci];
        float*      c = centroids + static_cast<size_t>(ci) * d;
        for (size_t j = 0; j < d; j++) {
            c[j] *= norm;
        }
    }
}

int split_clusters(
        size_t d,
        size_t k,
        size_t n,
        size_t k_frozen,
        float* hassign,
        float* centroids) {
    constexpr float kSplitEps = 1.0f / 1024.0f;

    k -= k_frozen;
    centroids += k_frozen * d;

    size_t                                nsplit = 0;
    std::mt19937                          rng(1234);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    for (size_t ci = 0; ci < k; ci++) {
        if (hassign[ci] == 0) {
            size_t cj;
            for (cj = 0; true; cj = (cj + 1) % k) {
                const float p =
                        (hassign[cj] - 1.0f) / static_cast<float>(n - k);
                const float r = dist(rng);
                if (r < p) {
                    break;
                }
            }
            memcpy(centroids + ci * d,
                   centroids + cj * d,
                   sizeof(*centroids) * d);

            for (size_t j = 0; j < d; j++) {
                if (j % 2 == 0) {
                    centroids[ci * d + j] *= 1.0f + kSplitEps;
                    centroids[cj * d + j] *= 1.0f - kSplitEps;
                } else {
                    centroids[ci * d + j] *= 1.0f - kSplitEps;
                    centroids[cj * d + j] *= 1.0f + kSplitEps;
                }
            }

            hassign[ci] = hassign[cj] / 2.0f;
            hassign[cj] -= hassign[ci];
            nsplit++;
        }
    }

    return static_cast<int>(nsplit);
}

} // namespace detail
} // namespace gann
