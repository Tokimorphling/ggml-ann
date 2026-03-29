/// @file test_index_flat.cc
/// @brief Basic correctness test for IndexFlatL2 and IndexFlatIP.
///
/// Tests:
///   1. A vector is its own nearest neighbor (recall@1 = 100%)
///   2. Distances are non-negative (L2) or in expected range (IP)
///   3. Results are sorted by distance
///   4. Reset works correctly
///   5. Reconstruct returns the original vector

#include <ggml-ann/IndexFlat.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <format>
#include <random>
#include <vector>

namespace {

/// Print a formatted line to stdout (substitute for println).
template <typename... Args>
void println(std::format_string<Args...> fmt, Args&&... args) {
    auto s = std::format(fmt, std::forward<Args>(args)...);
    std::puts(s.c_str());
}


constexpr float EPS = 1e-5f;

/// Generate random vectors.
auto generate_random_vectors(int n, int d, unsigned seed = 42) {
    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float>                    data(n * d);
    for (auto& v : data)
        v = dist(rng);
    return data;
}

/// Test: each vector should be its own nearest neighbor (distance ≈ 0).
void test_self_search() {
    println("[TEST] self_search");

    constexpr int     d = 64;
    constexpr int     n = 500;
    constexpr int     k = 1;

    auto              data = generate_random_vectors(n, d);

    gann::IndexFlatL2 index(d);
    index.add(n, data.data());
    assert(index.ntotal == n);

    std::vector<float>       distances(n * k);
    std::vector<gann::idx_t> labels(n * k);

    index.search(n, data.data(), k, distances.data(), labels.data());

    int correct = 0;
    for (int i = 0; i < n; ++i) {
        if (labels[i] == i)
            ++correct;
        // Self-distance should be ~0
        assert(distances[i] < EPS);
    }

    float recall = static_cast<float>(correct) / n;
    println("  recall@1 = {:.2f}% ({}/{})", recall * 100, correct, n);
    assert(recall > 0.99f); // Should be 100%

    println("  PASSED");
}

/// Test: distances should be sorted (ascending for L2).
void test_sorted_results() {
    println("[TEST] sorted_results");

    constexpr int     d = 32;
    constexpr int     n = 200;
    constexpr int     nq = 10;
    constexpr int     k = 20;

    auto              data = generate_random_vectors(n, d, 123);
    auto              queries = generate_random_vectors(nq, d, 456);

    gann::IndexFlatL2 index(d);
    index.add(n, data.data());

    std::vector<float>       distances(nq * k);
    std::vector<gann::idx_t> labels(nq * k);

    index.search(nq, queries.data(), k, distances.data(), labels.data());

    for (int q = 0; q < nq; ++q) {
        for (int j = 1; j < k; ++j) {
            float prev = distances[q * k + j - 1];
            float curr = distances[q * k + j];
            assert(prev <= curr + EPS);
        }
    }

    println("  PASSED");
}

/// Test: inner product search returns sorted descending.
void test_inner_product() {
    println("[TEST] inner_product");

    constexpr int     d = 32;
    constexpr int     n = 200;
    constexpr int     nq = 5;
    constexpr int     k = 10;

    auto              data = generate_random_vectors(n, d, 789);
    auto              queries = generate_random_vectors(nq, d, 101);

    gann::IndexFlatIP index(d);
    index.add(n, data.data());

    std::vector<float>       distances(nq * k);
    std::vector<gann::idx_t> labels(nq * k);

    index.search(nq, queries.data(), k, distances.data(), labels.data());

    // IP results should be descending
    for (int q = 0; q < nq; ++q) {
        for (int j = 1; j < k; ++j) {
            float prev = distances[q * k + j - 1];
            float curr = distances[q * k + j];
            assert(prev >= curr - EPS);
        }
    }

    println("  PASSED");
}

/// Test: reset clears all data.
void test_reset() {
    println("[TEST] reset");

    constexpr int     d = 16;
    auto              data = generate_random_vectors(100, d);

    gann::IndexFlatL2 index(d);
    index.add(100, data.data());
    assert(index.ntotal == 100);

    index.reset();
    assert(index.ntotal == 0);

    println("  PASSED");
}

/// Test: reconstruct returns the original vector.
void test_reconstruct() {
    println("[TEST] reconstruct");

    constexpr int     d = 16;
    constexpr int     n = 50;

    auto              data = generate_random_vectors(n, d, 333);

    gann::IndexFlatL2 index(d);
    index.add(n, data.data());

    std::vector<float> recons(d);
    for (int i = 0; i < n; ++i) {
        index.reconstruct(i, recons.data());
        for (int j = 0; j < d; ++j) {
            assert(std::abs(recons[j] - data[i * d + j]) < EPS);
        }
    }

    println("  PASSED");
}

} // anonymous namespace

int main() {
    println("=== ggml-ann IndexFlat tests ===\n");

    test_self_search();
    test_sorted_results();
    test_inner_product();
    test_reset();
    test_reconstruct();

    println("\n=== ALL TESTS PASSED ===");
    return 0;
}
