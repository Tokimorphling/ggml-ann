/// @file ClusteringTrain.cpp
/// @brief Main k-means training loop and convenience entrypoints.

#include "ClusteringInternal.h"

#include <ggml-ann/IndexFlat.h>
#include <ggml-ann/Utils.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace gann {

void Clustering::train_encoded(
        idx_t          nx,
        const uint8_t* x_in,
        const Index*   codec,
        Index&         index,
        const float*   weights) {
    iteration_stats.clear();

    GANN_THROW_IF_NOT_FMT(
            nx >= static_cast<idx_t>(k),
            "Number of training points (%" PRId64
            ") should be at least "
            "as large as number of clusters (%zd)",
            nx,
            k);

    GANN_THROW_IF_NOT_FMT(
            (!codec || static_cast<size_t>(codec->d) == d),
            "Codec dimension %d not the same as data dimension %d",
            int(codec->d),
            int(d));

    GANN_THROW_IF_NOT_FMT(
            static_cast<size_t>(index.d) == d,
            "Index dimension %d not the same as data dimension %d",
            int(index.d),
            int(d));
    GANN_THROW_IF_NOT_MSG(
            codec == nullptr,
            "encoded clustering with external codecs is not implemented");

    const double t0 = getmillisecs();

    if (!codec && check_input_data_for_NaNs) {
        const float* x = reinterpret_cast<const float*>(x_in);
        for (size_t i = 0; i < static_cast<size_t>(nx * d); i++) {
            GANN_THROW_IF_NOT_MSG(
                    std::isfinite(x[i]), "input contains NaN's or Inf's");
        }
    }

    const uint8_t*             x = x_in;
    std::unique_ptr<uint8_t[]> sampled_x_storage;
    std::unique_ptr<float[]>   sampled_weight_storage;
    const size_t               line_size =
            codec ? codec->d * sizeof(float) : sizeof(float) * d;

    if (static_cast<size_t>(nx) > k * max_points_per_centroid) {
        uint8_t* x_new = nullptr;
        float*   weights_new = nullptr;
        nx = detail::subsample_training_set(
                *this, nx, x, line_size, weights, &x_new, &weights_new);
        sampled_x_storage.reset(x_new);
        sampled_weight_storage.reset(weights_new);
        x = x_new;
        weights = weights_new;
    } else if (static_cast<size_t>(nx) < k * min_points_per_centroid) {
        fprintf(stderr,
                "WARNING clustering %" PRId64
                " points to %zd centroids: "
                "please provide at least %" PRId64 " training points\n",
                nx,
                k,
                idx_t(k) * min_points_per_centroid);
    }

    if (static_cast<size_t>(nx) == k) {
        if (verbose) {
            printf("Number of training points (%" PRId64
                   ") same as number of "
                   "clusters, just copying\n",
                   nx);
        }
        centroids.resize(d * k);
        if (!codec) {
            memcpy(centroids.data(), x_in, sizeof(float) * d * k);
        } else {
            for (idx_t i = 0; i < nx; i++) {
                codec->reconstruct(i, centroids.data() + i * d);
            }
        }

        iteration_stats.push_back({0.0f, 0.0, 0.0, 1.0, 0});

        index.reset();
        index.add(k, centroids.data());
        return;
    }

    if (verbose) {
        printf("Clustering %" PRId64
               " points in %zdD to %zd clusters, "
               "redo %d times, %d iterations\n",
               nx,
               d,
               k,
               nredo,
               niter);
        if (codec) {
            printf("Input data encoded in %zd bytes per vector\n",
                   codec->d * sizeof(float));
        }
        printf("  Preprocessing in %.2f s\n", (getmillisecs() - t0) / 1000.0);
    }

    std::unique_ptr<idx_t[]> assign(new idx_t[nx]);
    std::unique_ptr<float[]> dis(new float[nx]);

    const bool lower_is_better = !is_similarity_metric(index.metric_type);
    float      best_obj = lower_is_better ? std::numeric_limits<float>::max()
                                          : -std::numeric_limits<float>::max();
    std::vector<ClusteringIterationStats> best_iteration_stats;
    std::vector<float>                    best_centroids;

    GANN_THROW_IF_NOT_MSG(
            centroids.size() % d == 0,
            "size of provided input centroids not a multiple of dimension");

    const size_t n_input_centroids = centroids.size() / d;
    GANN_THROW_IF_NOT_FMT(
            n_input_centroids <= k,
            "Number of input centroids (%zu) exceeds k (%zu)",
            n_input_centroids,
            k);
    const std::vector<float> input_centroids = centroids;

    if (verbose && n_input_centroids > 0) {
        printf("  Using %zd centroids provided as input (%sfrozen)\n",
               n_input_centroids,
               frozen_centroids ? "" : "not ");
    }

    const uint64_t     actual_seed = detail::get_actual_rng_seed(seed);
    std::vector<float> decode_buffer(codec ? d * decode_block_size : 0);
    const bool         use_indexflat_l2_fastpath =
            codec == nullptr && dynamic_cast<IndexFlatL2*>(&index) != nullptr;
    std::vector<float> x_norms(
            use_indexflat_l2_fastpath ? static_cast<size_t>(nx) : 0);
    if (use_indexflat_l2_fastpath) {
        detail::compute_row_norms(
                reinterpret_cast<const float*>(x), nx, d, x_norms.data());
    }

    for (int redo = 0; redo < nredo; redo++) {
        std::vector<ClusteringIterationStats> redo_iteration_stats;
        const double                          redo_t0 = getmillisecs();
        double                                redo_search_tot = 0.0;

        if (verbose && nredo > 1) {
            printf("Outer iteration %d / %d\n", redo, nredo);
        }

        centroids.resize(d * k);
        if (!input_centroids.empty()) {
            std::copy(
                    input_centroids.begin(),
                    input_centroids.end(),
                    centroids.begin());
        }

        const size_t k_to_init = k - n_input_centroids;
        if (k_to_init > 0) {
            if (init_method == ClusteringInitMethod::RANDOM) {
                std::vector<int> perm(nx);
                rand_perm(perm.data(), nx, actual_seed + 1 + redo * 15486557L);
                for (size_t i = 0; i < k_to_init; i++) {
                    memcpy(centroids.data() + (n_input_centroids + i) * d,
                           x + perm[n_input_centroids + i] * line_size,
                           line_size);
                }
            } else {
                const float*       x_float = nullptr;
                std::vector<float> x_decoded;

                if (!codec) {
                    x_float = reinterpret_cast<const float*>(x);
                } else {
                    x_decoded.resize(nx * d);
                    for (size_t i = 0; i < static_cast<size_t>(nx); i++) {
                        codec->reconstruct(i, x_decoded.data() + i * d);
                    }
                    x_float = x_decoded.data();
                }

                ClusteringInitialization initializer(d, k_to_init);
                initializer.method = init_method;
                initializer.seed = actual_seed + 1 + redo * 15486557L;
                initializer.afkmc2_chain_length = afkmc2_chain_length;
                initializer.init_centroids(
                        nx,
                        x_float,
                        centroids.data() + n_input_centroids * d,
                        n_input_centroids,
                        n_input_centroids > 0 ? centroids.data() : nullptr);
            }
        }

        post_process_centroids();

        if (!use_indexflat_l2_fastpath) {
            if (index.ntotal != 0) {
                index.reset();
            }
            if (!index.is_trained) {
                index.train(k, centroids.data());
            }
            index.add(k, centroids.data());
        }

        float obj = 0.0f;
        for (int i = 0; i < niter; i++) {
            const double t0s = getmillisecs();

            if (use_indexflat_l2_fastpath) {
                detail::assign_indexflat_l2_top1(
                        reinterpret_cast<const float*>(x),
                        nx,
                        d,
                        centroids.data(),
                        k,
                        x_norms.data(),
                        dis.get(),
                        assign.get());
            } else if (!codec) {
                index.search(
                        nx,
                        reinterpret_cast<const float*>(x),
                        1,
                        dis.get(),
                        assign.get());
            } else {
                const size_t code_size = codec->d * sizeof(float);
                for (size_t i0 = 0; i0 < static_cast<size_t>(nx);
                     i0 += decode_block_size) {
                    size_t i1 = i0 + decode_block_size;
                    if (i1 > static_cast<size_t>(nx)) {
                        i1 = nx;
                    }
                    for (size_t j = i0; j < i1; j++) {
                        for (size_t l = 0; l < d; l++) {
                            decode_buffer[(j - i0) * d + l] =
                                    reinterpret_cast<const float*>(
                                            x + j * code_size)[l];
                        }
                    }
                    index.search(
                            static_cast<idx_t>(i1 - i0),
                            decode_buffer.data(),
                            1,
                            dis.get() + i0,
                            assign.get() + i0);
                }
            }

            redo_search_tot += getmillisecs() - t0s;

            obj = 0.0f;
            for (idx_t j = 0; j < nx; j++) {
                obj += dis[j];
            }

            std::vector<float> hassign(k);
            const size_t k_frozen = frozen_centroids ? n_input_centroids : 0;
            detail::compute_centroids(
                    d,
                    k,
                    nx,
                    k_frozen,
                    x,
                    codec,
                    assign.get(),
                    weights,
                    hassign.data(),
                    centroids.data());

            const int nsplit = detail::split_clusters(
                    d, k, nx, k_frozen, hassign.data(), centroids.data());

            ClusteringIterationStats stats = {
                    obj,
                    (getmillisecs() - redo_t0) / 1000.0,
                    redo_search_tot / 1000.0,
                    imbalance_factor(nx, k, assign.get()),
                    nsplit};
            redo_iteration_stats.push_back(stats);

            if (verbose) {
                printf("  Iteration %d (%.2f s, search %.2f s): "
                       "objective=%g imbalance=%.3f nsplit=%d       \r",
                       i,
                       stats.time,
                       stats.time_search,
                       stats.obj,
                       stats.imbalance_factor,
                       nsplit);
                fflush(stdout);
            }

            post_process_centroids();

            if (!use_indexflat_l2_fastpath) {
                index.reset();
                if (update_index) {
                    index.train(k, centroids.data());
                }
                index.add(k, centroids.data());
            }

            if (i > 0) {
                const float prev_obj =
                        redo_iteration_stats[redo_iteration_stats.size() - 2]
                                .obj;
                const double change = (prev_obj == 0)
                        ? std::numeric_limits<double>::max()
                        : std::abs(prev_obj - obj) / std::abs(prev_obj);

                if (change >= 0 && change <= early_stop_threshold) {
                    if (verbose) {
                        printf("\n  Converged at iteration %d: "
                               "objective did not change\n",
                               i);
                    }
                    break;
                }
            }
        }

        if (verbose) {
            printf("\n");
        }
        if (nredo > 1) {
            if ((lower_is_better && obj < best_obj) ||
                (!lower_is_better && obj > best_obj)) {
                if (verbose) {
                    printf("Objective improved: keep new clusters\n");
                }
                best_centroids = centroids;
                best_iteration_stats = redo_iteration_stats;
                best_obj = obj;
            }
            if (!use_indexflat_l2_fastpath) {
                index.reset();
            }
        } else {
            iteration_stats = std::move(redo_iteration_stats);
        }
    }

    if (nredo > 1) {
        centroids = best_centroids;
        iteration_stats = best_iteration_stats;
    }

    index.reset();
    if (update_index || !index.is_trained) {
        index.train(k, centroids.data());
    }
    index.add(k, centroids.data());
}

float kmeans_clustering(
        size_t       d,
        size_t       n,
        size_t       k,
        const float* x,
        float*       centroids) {
    Clustering clus(static_cast<int>(d), static_cast<int>(k));
    clus.verbose = d * n * k > (size_t(1) << 30);
    IndexFlatL2 index(static_cast<int>(d));
    clus.train(static_cast<idx_t>(n), x, index);
    memcpy(centroids, clus.centroids.data(), sizeof(*centroids) * d * k);
    return clus.iteration_stats.back().obj;
}

} // namespace gann
