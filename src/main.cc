/// @file main.cc
/// @brief Demo application for ggml-ann.
///
/// Demonstrates basic usage of IndexFlatL2:
///   1. Create a 128-d L2 index
///   2. Add random vectors
///   3. Search for nearest neighbors
///   4. Print results

#include <ggml-ann/IndexFlat.h>

#include <algorithm>
#include <cstdio>
#include <format>
#include <random>
#include <vector>

/// Print a formatted line to stdout (substitute for std::println).
template <typename... Args>
void println(std::format_string<Args...> fmt, Args&&... args) {
    auto s = std::format(fmt, std::forward<Args>(args)...);
    std::puts(s.c_str());
}

int main() {
    constexpr int d = 128;    // Vector dimension
    constexpr int nb = 10000; // Database size
    constexpr int nq = 5;     // Number of queries
    constexpr int k = 4;      // Top-k neighbors

    println("=== ggml-ann demo ===");
    println("d={}, nb={}, nq={}, k={}", d, nb, nq, k);

    // Generate random database vectors
    std::mt19937                          rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    std::vector<float>                    database(nb * d);
    std::ranges::generate(database, [&] { return dist(rng); });

    std::vector<float> queries(nq * d);
    std::ranges::generate(queries, [&] { return dist(rng); });

    // Create index and add vectors
    gann::IndexFlatL2 index(d);
    println("\nIndex created: metric={}, d={}",
            gann::metric_name(index.metric_type),
            index.d);

    index.add(nb, database.data());
    println("Added {} vectors, ntotal={}", nb, index.ntotal);

    // Search
    std::vector<float>       distances(nq * k);
    std::vector<gann::idx_t> labels(nq * k);

    index.search(nq, queries.data(), k, distances.data(), labels.data());

    // Print results
    println("\nSearch results (top-{}):", k);
    for (int q = 0; q < nq; ++q) {
        println("  Query {}:", q);
        for (int j = 0; j < k; ++j) {
            auto idx = labels[q * k + j];
            auto dist_val = distances[q * k + j];
            println("    #{}: id={:>5}, L2={:.4f}", j + 1, idx, dist_val);
        }
    }

    // Test reconstruct
    std::vector<float> recons(d);
    index.reconstruct(labels[0], recons.data());
    println("\nReconstructed vector {} (first 4 dims): [{:.4f}, {:.4f}, {:.4f}, {:.4f}]",
            labels[0],
            recons[0],
            recons[1],
            recons[2],
            recons[3]);

    // Test reset
    index.reset();
    println("\nAfter reset: ntotal={}", index.ntotal);

    println("\n=== done ===");
    return 0;
}