/// @file Utils.cpp
/// @brief Implementation of utility functions for ggml-ann.
///
/// Ported from faiss utils with adaptations for ggml-ann.

#include <ggml-ann/Utils.h>

#include <sys/time.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace gann {

// ============================================================================
// Time utilities
// ============================================================================

double getmillisecs() {
    struct timeval tv;
    gettimeofday(&tv, nullptr);
    return tv.tv_sec * 1e3 + tv.tv_usec * 1e-3;
}

// ============================================================================
// Random utilities
// ============================================================================

namespace {

/// Random generator for rand_perm
struct RandomGenerator {
    std::mt19937 mt;

    /// generate random integer between 0 and max-1
    int rand_int(int max) {
        std::uniform_int_distribution<int> dist(0, max - 1);
        return dist(mt);
    }

    explicit RandomGenerator(int64_t seed = 1234)
            : mt(static_cast<std::mt19937::result_type>(seed)) {}
};

/// Fast random generator based on splitmix64
struct SplitMix64RandomGenerator {
    uint64_t state;

    /// generate random integer between 0 and max-1
    int rand_int(int max) {
        return static_cast<int>(next() % static_cast<uint64_t>(max));
    }

    explicit SplitMix64RandomGenerator(int64_t seed = 1234)
            : state(static_cast<uint64_t>(seed)) {}

    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
        return z ^ (z >> 31);
    }
};

} // namespace

void rand_perm(int* perm, size_t n, int64_t seed) {
    for (size_t i = 0; i < n; i++) {
        perm[i] = static_cast<int>(i);
    }

    RandomGenerator rng(seed);

    for (size_t i = 0; i + 1 < n; i++) {
        int i2 = static_cast<int>(i) + rng.rand_int(static_cast<int>(n - i));
        std::swap(perm[i], perm[i2]);
    }
}

void rand_perm_splitmix64(int* perm, size_t n, int64_t seed) {
    for (size_t i = 0; i < n; i++) {
        perm[i] = static_cast<int>(i);
    }

    SplitMix64RandomGenerator rng(seed);

    for (size_t i = 0; i + 1 < n; i++) {
        int i2 = static_cast<int>(i) + rng.rand_int(static_cast<int>(n - i));
        std::swap(perm[i], perm[i2]);
    }
}

// ============================================================================
// Vector utilities
// ============================================================================

namespace {

void fvec_renorm_L2_noomp(size_t d, size_t nx, float* x) {
    for (size_t i = 0; i < nx; i++) {
        float* xi = x + i * d;
        float  nr = 0.0f;
        for (size_t j = 0; j < d; j++) {
            nr += xi[j] * xi[j];
        }
        if (nr > 0) {
            const float inv_nr = 1.0f / std::sqrt(nr);
            for (size_t j = 0; j < d; j++) {
                xi[j] *= inv_nr;
            }
        }
    }
}

void fvec_renorm_L2_omp(size_t d, size_t nx, float* x) {
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(nx); i++) {
        float* xi = x + i * d;
        float  nr = 0.0f;
        for (size_t j = 0; j < d; j++) {
            nr += xi[j] * xi[j];
        }
        if (nr > 0) {
            const float inv_nr = 1.0f / std::sqrt(nr);
            for (size_t j = 0; j < d; j++) {
                xi[j] *= inv_nr;
            }
        }
    }
}

} // namespace

void fvec_renorm_L2(size_t d, size_t nx, float* x) {
    if (nx <= 10000) {
        fvec_renorm_L2_noomp(d, nx, x);
    } else {
        fvec_renorm_L2_omp(d, nx, x);
    }
}

// ============================================================================
// Statistics utilities
// ============================================================================

double imbalance_factor(int k, const int64_t* hist) {
    double tot = 0, uf = 0;

    for (int i = 0; i < k; i++) {
        tot += hist[i];
        uf += hist[i] * static_cast<double>(hist[i]);
    }
    uf = uf * k / (tot * tot);

    return uf;
}

double imbalance_factor(int64_t n, int k, const int64_t* assign) {
    std::vector<int64_t> hist(k, 0);
    for (int64_t i = 0; i < n; i++) {
        hist[assign[i]]++;
    }

    return imbalance_factor(k, hist.data());
}

} // namespace gann
