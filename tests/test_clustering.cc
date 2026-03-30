/// @file test_clustering.cc
/// @brief Basic regression tests for Clustering state management.

#include <ggml-ann/Clustering.h>
#include <ggml-ann/IndexFlat.h>

#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

namespace {

std::vector<float> generate_random_vectors(int n, int d, unsigned seed = 42) {
    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float>                    data(static_cast<size_t>(n) * d);
    for (float& v : data) {
        v = dist(rng);
    }
    return data;
}

void test_iteration_stats_do_not_accumulate() {
    constexpr int    d = 16;
    constexpr int    k = 4;
    constexpr int    n = 512;

    auto             data = generate_random_vectors(n, d);

    gann::Clustering clus(d, k);
    clus.niter = 8;
    clus.nredo = 3;
    clus.seed = 1234;

    gann::IndexFlatL2 index(d);
    clus.train(n, data.data(), index);
    assert(!clus.iteration_stats.empty());
    assert(clus.iteration_stats.size() <= static_cast<size_t>(clus.niter));

    clus.train(n, data.data(), index);
    assert(!clus.iteration_stats.empty());
    assert(clus.iteration_stats.size() <= static_cast<size_t>(clus.niter));
}

void test_reject_too_many_input_centroids() {
    constexpr int    d = 8;
    constexpr int    k = 3;
    constexpr int    n = 128;

    auto             data = generate_random_vectors(n, d, 7);

    gann::Clustering clus(d, k);
    clus.centroids.resize(static_cast<size_t>(k + 1) * d, 0.0f);
    gann::IndexFlatL2 index(d);

    bool              threw = false;
    try {
        clus.train(n, data.data(), index);
    } catch (const gann::GannException&) {
        threw = true;
    }
    assert(threw);
}

void test_train_encoded_rejects_external_codec() {
    constexpr int     d = 8;
    constexpr int     k = 2;
    constexpr int     n = 64;

    auto              data = generate_random_vectors(n, d, 99);

    gann::Clustering  clus(d, k);
    gann::IndexFlatL2 codec(d);
    gann::IndexFlatL2 index(d);

    bool              threw = false;
    try {
        clus.train_encoded(
                n,
                reinterpret_cast<const uint8_t*>(data.data()),
                &codec,
                index);
    } catch (const gann::GannException&) {
        threw = true;
    }
    assert(threw);
}

} // namespace

int main() {
    std::puts("=== ggml-ann Clustering tests ===");

    test_iteration_stats_do_not_accumulate();
    test_reject_too_many_input_centroids();
    test_train_encoded_rejects_external_codec();

    std::puts("=== ALL TESTS PASSED ===");
    return 0;
}
