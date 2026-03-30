/// @file ClusteringVariants.cpp
/// @brief Specialized clustering variants and progressive-dimension training.

#include "ClusteringInternal.h"

#include <ggml-ann/IndexFlat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

namespace gann {

Clustering1D::Clustering1D(int k_) : Clustering(1, k_) {}

Clustering1D::Clustering1D(int k_, const ClusteringParameters& cp)
        : Clustering(1, k_, cp) {}

void Clustering1D::train_exact(idx_t n, const float* x) {
    iteration_stats.clear();

    const float*               xt = x;
    std::unique_ptr<uint8_t[]> sampled_x_storage;
    if (static_cast<size_t>(n) > k * max_points_per_centroid) {
        uint8_t* x_new = nullptr;
        float*   weights_new = nullptr;
        n = detail::subsample_training_set(
                *this,
                n,
                reinterpret_cast<const uint8_t*>(x),
                sizeof(float) * d,
                nullptr,
                &x_new,
                &weights_new);
        sampled_x_storage.reset(x_new);
        xt = reinterpret_cast<float*>(x_new);
    }

    centroids.resize(k);

    std::vector<std::pair<float, size_t>> sorted_x(n);
    for (idx_t i = 0; i < n; i++) {
        sorted_x[i] = {xt[i], static_cast<size_t>(i)};
    }
    std::sort(sorted_x.begin(), sorted_x.end());

    for (size_t ci = 0; ci < k; ci++) {
        const idx_t start = (n * ci) / k;
        const idx_t end = (n * (ci + 1)) / k;
        float       sum = 0.0f;
        for (idx_t i = start; i < end; i++) {
            sum += sorted_x[i].first;
        }
        centroids[ci] = sum / static_cast<float>(end - start);
    }

    iteration_stats.push_back({0.0f, 0.0, 0.0, 1.0, 0});
}

ProgressiveDimClusteringParameters::ProgressiveDimClusteringParameters() {
    progressive_dim_steps = 10;
    apply_pca = true;
    niter = 10;
}

Index* ProgressiveDimIndexFactory::operator()(int dim) {
    return new IndexFlatL2(dim);
}

ProgressiveDimClustering::ProgressiveDimClustering(int d_, int k_)
        : d(d_), k(k_) {}

ProgressiveDimClustering::ProgressiveDimClustering(
        int                                       d_,
        int                                       k_,
        const ProgressiveDimClusteringParameters& cp)
        : ProgressiveDimClusteringParameters(cp), d(d_), k(k_) {}

namespace {

void copy_columns(idx_t n, idx_t d1, const float* src, idx_t d2, float* dest) {
    const idx_t d = std::min(d1, d2);
    for (idx_t i = 0; i < n; i++) {
        memcpy(dest, src, sizeof(float) * d);
        if (d2 > d) {
            memset(dest + d, 0, sizeof(float) * (d2 - d));
        }
        src += d1;
        dest += d2;
    }
}

} // namespace

void ProgressiveDimClustering::train(
        idx_t                       n,
        const float*                x,
        ProgressiveDimIndexFactory& factory) {
    iteration_stats.clear();

    int                d_prev = 0;
    std::vector<float> xbuf;
    if (apply_pca) {
        if (verbose) {
            printf("WARNING: PCA transform not implemented, using original data\n");
        }
        xbuf.resize(n * d);
        memcpy(xbuf.data(), x, sizeof(float) * n * d);
        x = xbuf.data();
    }

    for (int iter = 0; iter < progressive_dim_steps; iter++) {
        const int di = static_cast<int>(
                std::pow(d, (1.0 + iter) / progressive_dim_steps));
        if (verbose) {
            printf("Progressive dim step %d: cluster in dimension %d\n",
                   iter,
                   di);
        }
        std::unique_ptr<Index> clustering_index(factory(di));

        Clustering             clus(di, k, *this);
        if (d_prev > 0) {
            clus.centroids.resize(k * di);
            copy_columns(
                    k, d_prev, centroids.data(), di, clus.centroids.data());
        }
        std::vector<float> xsub(n * di);
        copy_columns(n, d, x, di, xsub.data());

        clus.train(n, xsub.data(), *clustering_index.get());

        centroids = clus.centroids;
        iteration_stats.insert(
                iteration_stats.end(),
                clus.iteration_stats.begin(),
                clus.iteration_stats.end());

        d_prev = di;
    }

    if (apply_pca && verbose) {
        printf("Revert PCA transform on centroids (skipped, no PCA applied)\n");
    }
}

} // namespace gann
