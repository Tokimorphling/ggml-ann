/// @file Clustering.cpp
/// @brief Implementation of k-means clustering with many variants.
///
/// Ported from faiss::Clustering with adaptations for ggml-ann.

#include <ggml-ann/Clustering.h>
#include <ggml-ann/Utils.h>
#include <ggml-ann/IndexFlat.h>

#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <memory>
#include <vector>
#include <limits>
#include <random>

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
        idx_t nx,
        const float* x_in,
        Index& index,
        const float* weights) {
    train_encoded(
            nx,
            reinterpret_cast<const uint8_t*>(x_in),
            nullptr,
            index,
            weights);
}

namespace {

uint64_t get_actual_rng_seed(const int seed) {
    return (seed >= 0)
            ? static_cast<uint64_t>(seed)
            : static_cast<uint64_t>(std::chrono::high_resolution_clock::now()
                                            .time_since_epoch()
                                            .count());
}

idx_t subsample_training_set(
        const Clustering& clus,
        idx_t nx,
        const uint8_t* x,
        size_t line_size,
        const float* weights,
        uint8_t** x_out,
        float** weights_out) {
    if (clus.verbose) {
        printf("Sampling a subset of %zd / %" PRId64 " for training\n",
               clus.k * clus.max_points_per_centroid,
               nx);
    }

    const uint64_t actual_seed = get_actual_rng_seed(clus.seed);

    std::vector<int> perm;
    if (clus.use_faster_subsampling) {
        // use subsampling with splitmix64 rng
        const idx_t new_nx = clus.k * clus.max_points_per_centroid;
        perm.resize(new_nx);
        for (idx_t i = 0; i < new_nx; i++) {
            perm[i] = static_cast<int>(i) % static_cast<int>(nx);
        }
        rand_perm_splitmix64(perm.data(), new_nx, actual_seed);
    } else {
        // use subsampling with a default std rng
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

/** compute centroids as (weighted) sum of training points
 *
 * @param x            training vectors, size n * code_size (from codec)
 * @param codec        how to decode the vectors (if NULL then cast to float*)
 * @param weights      per-training vector weight, size n (or NULL)
 * @param assign       nearest centroid for each training vector, size n
 * @param k_frozen     do not update the k_frozen first centroids
 * @param centroids    centroid vectors (output only), size k * d
 * @param hassign      histogram of assignments per centroid (size k),
 *                     should be 0 on input
 *
 */

void compute_centroids(
        size_t d,
        size_t k,
        size_t n,
        size_t k_frozen,
        const uint8_t* x,
        const Index* codec,
        const int64_t* assign,
        const float* weights,
        float* hassign,
        float* centroids) {
    k -= k_frozen;
    centroids += k_frozen * d;

    memset(centroids, 0, sizeof(*centroids) * d * k);

    size_t line_size = codec ? codec->d * sizeof(float) : d * sizeof(float);

#ifdef _OPENMP
#pragma omp parallel
    {
        int nt = omp_get_num_threads();
        int rank = omp_get_thread_num();

        // this thread is taking care of centroids c0:c1
        size_t c0 = (k * rank) / nt;
        size_t c1 = (k * (rank + 1)) / nt;
#else
    {
        size_t c0 = 0;
        size_t c1 = k;
#endif
        std::vector<float> decode_buffer(d);

        for (size_t i = 0; i < n; i++) {
            int64_t ci = assign[i];
            if (ci < 0 || ci >= static_cast<int64_t>(k + k_frozen)) {
                continue;
            }
            ci -= k_frozen;
            if (ci >= static_cast<int64_t>(c0) &&
                ci < static_cast<int64_t>(c1)) {
                float* c = centroids + ci * d;
                const float* xi;
                if (!codec) {
                    xi = reinterpret_cast<const float*>(x + i * line_size);
                } else {
                    float* xif = decode_buffer.data();
                    codec->reconstruct(i, xif);
                    xi = xif;
                }
                if (weights) {
                    float w = weights[i];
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
        float norm = 1.0f / hassign[ci];
        float* c = centroids + ci * d;
        for (size_t j = 0; j < d; j++) {
            c[j] *= norm;
        }
    }
}

// a bit above machine epsilon for float16
#define EPS (1 / 1024.0)

/** Handle empty clusters by splitting larger ones.
 *
 * It works by slightly changing the centroids to make 2 clusters from
 * a single one. Takes the same arguments as compute_centroids.
 *
 * @return           nb of splitting operations (larger is worse)
 */
int split_clusters(
        size_t d,
        size_t k,
        size_t n,
        size_t k_frozen,
        float* hassign,
        float* centroids) {
    k -= k_frozen;
    centroids += k_frozen * d;

    /* Take care of void clusters */
    size_t nsplit = 0;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    
    for (size_t ci = 0; ci < k; ci++) {
        if (hassign[ci] == 0) { /* need to redefine a centroid */
            size_t cj;
            for (cj = 0; true; cj = (cj + 1) % k) {
                /* probability to pick this cluster for split */
                float p = (hassign[cj] - 1.0f) / static_cast<float>(n - k);
                float r = dist(rng);
                if (r < p) {
                    break; /* found our cluster to be split */
                }
            }
            memcpy(centroids + ci * d,
                   centroids + cj * d,
                   sizeof(*centroids) * d);

            /* small symmetric perturbation */
            for (size_t j = 0; j < d; j++) {
                if (j % 2 == 0) {
                    centroids[ci * d + j] *= 1.0f + EPS;
                    centroids[cj * d + j] *= 1.0f - EPS;
                } else {
                    centroids[ci * d + j] *= 1.0f - EPS;
                    centroids[cj * d + j] *= 1.0f + EPS;
                }
            }

            /* assume even split of the cluster */
            hassign[ci] = hassign[cj] / 2.0f;
            hassign[cj] -= hassign[ci];
            nsplit++;
        }
    }

    return nsplit;
}

} // namespace

void Clustering::train_encoded(
        idx_t nx,
        const uint8_t* x_in,
        const Index* codec,
        Index& index,
        const float* weights) {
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

    double t0 = getmillisecs();

    if (!codec && check_input_data_for_NaNs) {
        // Check for NaNs in input data. Normally it is the user's
        // responsibility, but it may spare us some hard-to-debug
        // reports.
        const float* x = reinterpret_cast<const float*>(x_in);
        for (size_t i = 0; i < static_cast<size_t>(nx * d); i++) {
            GANN_THROW_IF_NOT_MSG(
                    std::isfinite(x[i]), "input contains NaN's or Inf's");
        }
    }

    const uint8_t* x = x_in;
    std::unique_ptr<uint8_t[]> del1;
    std::unique_ptr<float[]> del3;
    size_t line_size = codec ? codec->d * sizeof(float) : sizeof(float) * d;

    if (static_cast<size_t>(nx) > k * max_points_per_centroid) {
        uint8_t* x_new;
        float* weights_new;
        nx = subsample_training_set(
                *this, nx, x, line_size, weights, &x_new, &weights_new);
        del1.reset(x_new);
        x = x_new;
        del3.reset(weights_new);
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
        // this is a corner case, just copy training set to clusters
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

        // one fake iteration...
        ClusteringIterationStats stats = {0.0f, 0.0, 0.0, 1.0, 0};
        iteration_stats.push_back(stats);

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
    }

    std::unique_ptr<idx_t[]> assign(new idx_t[nx]);
    std::unique_ptr<float[]> dis(new float[nx]);

    // remember best iteration for redo
    bool lower_is_better = !is_similarity_metric(index.metric_type);
    float best_obj = lower_is_better ? std::numeric_limits<float>::max() : -std::numeric_limits<float>::max();
    std::vector<ClusteringIterationStats> best_iteration_stats;
    std::vector<float> best_centroids;

    // support input centroids

    GANN_THROW_IF_NOT_MSG(
            centroids.size() % d == 0,
            "size of provided input centroids not a multiple of dimension");

    size_t n_input_centroids = centroids.size() / d;

    if (verbose && n_input_centroids > 0) {
        printf("  Using %zd centroids provided as input (%sfrozen)\n",
               n_input_centroids,
               frozen_centroids ? "" : "not ");
    }

    double t_search_tot = 0;
    if (verbose) {
        printf("  Preprocessing in %.2f s\n", (getmillisecs() - t0) / 1000.0);
    }
    t0 = getmillisecs();

    // initialize seed
    const uint64_t actual_seed = get_actual_rng_seed(seed);

    // temporary buffer to decode vectors during the optimization
    std::vector<float> decode_buffer(codec ? d * decode_block_size : 0);

    for (int redo = 0; redo < nredo; redo++) {
        if (verbose && nredo > 1) {
            printf("Outer iteration %d / %d\n", redo, nredo);
        }

        // initialize centroids using the selected method
        centroids.resize(d * k);

        size_t k_to_init = k - n_input_centroids;
        if (k_to_init > 0) {
            // Fast path for RANDOM initialization - preserves exact original
            // behavior
            if (init_method == ClusteringInitMethod::RANDOM) {
                std::vector<int> perm(nx);
                rand_perm(perm.data(), nx, actual_seed + 1 + redo * 15486557L);
                for (size_t i = 0; i < k_to_init; i++) {
                    if (!codec) {
                        memcpy(centroids.data() + (n_input_centroids + i) * d,
                               x + perm[n_input_centroids + i] * line_size,
                               line_size);
                    } else {
                        for (size_t j = 0; j < d; j++) {
                            centroids[(n_input_centroids + i) * d + j] = 
                                reinterpret_cast<const float*>(x + perm[n_input_centroids + i] * line_size)[j];
                        }
                    }
                }
            } else {
                // For k-means++ and AFK-MC², we need all vectors decoded
                const float* x_float = nullptr;
                std::vector<float> x_decoded;

                if (!codec) {
                    x_float = reinterpret_cast<const float*>(x);
                } else {
                    // Decode all vectors for initialization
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

        // prepare the index

        if (index.ntotal != 0) {
            index.reset();
        }

        if (!index.is_trained) {
            index.train(k, centroids.data());
        }

        index.add(k, centroids.data());

        // k-means iterations
        

        float obj = 0;
        for (int i = 0; i < niter; i++) {
            double t0s = getmillisecs();

            if (!codec) {
                index.search(
                        nx,
                        reinterpret_cast<const float*>(x),
                        1,
                        dis.get(),
                        assign.get());
            } else {
                // search by blocks of decode_block_size vectors
                size_t code_size = codec->d * sizeof(float);
                for (size_t i0 = 0; i0 < static_cast<size_t>(nx);
                     i0 += decode_block_size) {
                    size_t i1 = i0 + decode_block_size;
                    if (i1 > static_cast<size_t>(nx)) {
                        i1 = nx;
                    }
                    for (size_t j = i0; j < i1; j++) {
                        for (size_t l = 0; l < d; l++) {
                            decode_buffer[(j - i0) * d + l] = 
                                reinterpret_cast<const float*>(x + j * code_size)[l];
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

            t_search_tot += getmillisecs() - t0s;

            // accumulate objective
            obj = 0;
            for (idx_t j = 0; j < nx; j++) {
                obj += dis[j];
            }

            // update the centroids
            std::vector<float> hassign(k);

            size_t k_frozen = frozen_centroids ? n_input_centroids : 0;
            compute_centroids(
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

            int nsplit = split_clusters(
                    d, k, nx, k_frozen, hassign.data(), centroids.data());

            // collect statistics
            ClusteringIterationStats stats = {
                    obj,
                    (getmillisecs() - t0) / 1000.0,
                    t_search_tot / 1000,
                    imbalance_factor(nx, k, assign.get()),
                    nsplit};
            iteration_stats.push_back(stats);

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

            // add centroids to index for the next iteration (or for output)

            index.reset();
            if (update_index) {
                index.train(k, centroids.data());
            }

            index.add(k, centroids.data());

            // Early stopping: if objective didn't change, we've converged.
            // Safe to access iteration_stats[size - 2] because we push_back
            // above, so size >= i + 1, and when i > 0 we have size >= 2.
            if (i > 0) {
                float prev_obj =
                        iteration_stats[iteration_stats.size() - 2].obj;

                double change = (prev_obj == 0)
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
                best_iteration_stats = iteration_stats;
                best_obj = obj;
            }
            index.reset();
        }
    }
    if (nredo > 1) {
        centroids = best_centroids;
        iteration_stats = best_iteration_stats;
        index.reset();
        index.add(k, best_centroids.data());
    }
}

Clustering1D::Clustering1D(int k_) : Clustering(1, k_) {}

Clustering1D::Clustering1D(int k_, const ClusteringParameters& cp)
        : Clustering(1, k_, cp) {}

void Clustering1D::train_exact(idx_t n, const float* x) {
    const float* xt = x;

    std::unique_ptr<uint8_t[]> del;
    if (static_cast<size_t>(n) > k * max_points_per_centroid) {
        uint8_t* x_new;
        float* weights_new;
        n = subsample_training_set(
                *this,
                n,
                (uint8_t*)x,
                sizeof(float) * d,
                nullptr,
                &x_new,
                &weights_new);
        del.reset(x_new);
        xt = (float*)x_new;
    }

    centroids.resize(k);
    
    // Simple 1D k-means: sort and divide into k equal parts
    std::vector<std::pair<float, size_t>> sorted_x(n);
    for (idx_t i = 0; i < n; i++) {
        sorted_x[i] = {xt[i], i};
    }
    std::sort(sorted_x.begin(), sorted_x.end());
    
    // Compute centroids as mean of each partition
    for (size_t ci = 0; ci < k; ci++) {
        idx_t start = (n * ci) / k;
        idx_t end = (n * (ci + 1)) / k;
        float sum = 0.0f;
        for (idx_t i = start; i < end; i++) {
            sum += sorted_x[i].first;
        }
        centroids[ci] = sum / static_cast<float>(end - start);
    }

    // Compute imbalance factor (uniform factor for 1D)
    double uf = 1.0;

    ClusteringIterationStats stats = {0.0f, 0.0, 0.0, uf, 0};
    iteration_stats.push_back(stats);
}

ProgressiveDimClusteringParameters::ProgressiveDimClusteringParameters() {
    progressive_dim_steps = 10;
    apply_pca = true; // seems a good idea to do this by default
    niter = 10;       // reduce nb of iterations per step
}

Index* ProgressiveDimIndexFactory::operator()(int dim) {
    return new IndexFlatL2(dim);
}

ProgressiveDimClustering::ProgressiveDimClustering(int d_, int k_)
        : d(d_), k(k_) {}

ProgressiveDimClustering::ProgressiveDimClustering(
        int d_,
        int k_,
        const ProgressiveDimClusteringParameters& cp)
        : ProgressiveDimClusteringParameters(cp), d(d_), k(k_) {}

namespace {

void copy_columns(idx_t n, idx_t d1, const float* src, idx_t d2, float* dest) {
    idx_t d = std::min(d1, d2);
    for (idx_t i = 0; i < n; i++) {
        memcpy(dest, src, sizeof(float) * d);
        // Zero-pad if dest dimension is larger
        if (d2 > d) {
            memset(dest + d, 0, sizeof(float) * (d2 - d));
        }
        src += d1;
        dest += d2;
    }
}

} // namespace

void ProgressiveDimClustering::train(
        idx_t n,
        const float* x,
        ProgressiveDimIndexFactory& factory) {
    int d_prev = 0;

    // Simple PCA implementation placeholder
    // In a full implementation, this would use a proper PCA transform
    std::vector<float> xbuf;
    if (apply_pca) {
        if (verbose) {
            printf("WARNING: PCA transform not implemented, using original data\n");
        }
        // For now, just copy the data without PCA
        xbuf.resize(n * d);
        memcpy(xbuf.data(), x, sizeof(float) * n * d);
        x = xbuf.data();
    }

    for (int iter = 0; iter < progressive_dim_steps; iter++) {
        int di = static_cast<int>(std::pow(d, (1.0 + iter) / progressive_dim_steps));
        if (verbose) {
            printf("Progressive dim step %d: cluster in dimension %d\n",
                   iter,
                   di);
        }
        std::unique_ptr<Index> clustering_index(factory(di));

        Clustering clus(di, k, *this);
        if (d_prev > 0) {
            // copy warm-start centroids (padded with 0s)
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

    if (apply_pca) {
        if (verbose) {
            printf("Revert PCA transform on centroids (skipped, no PCA applied)\n");
        }
    }
}

float kmeans_clustering(
        size_t d,
        size_t n,
        size_t k,
        const float* x,
        float* centroids) {
    Clustering clus(static_cast<int>(d), static_cast<int>(k));
    clus.verbose = d * n * k > (size_t(1) << 30);
    // display logs if > 1Gflop per iteration
    IndexFlatL2 index(static_cast<int>(d));
    clus.train(static_cast<idx_t>(n), x, index);
    memcpy(centroids, clus.centroids.data(), sizeof(*centroids) * d * k);
    return clus.iteration_stats.back().obj;
}

} // namespace gann
