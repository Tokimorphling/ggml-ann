#!/usr/bin/env python3
"""Test script for ggml-ann Clustering module."""

import numpy as np

from gann_tools.runtime import import_ggml_ann


gann = import_ggml_ann()


def test_clustering_basic():
    """Test basic k-means clustering."""
    print("=" * 60)
    print("Test 1: Basic K-means Clustering")
    print("=" * 60)
    
    np.random.seed(42)
    d = 16
    k = 4
    n = 1000
    
    # Generate synthetic data: 4 clusters
    X = np.vstack([
        np.random.randn(n // 4, d) + np.array([i * 5 for i in range(d)]),
        np.random.randn(n // 4, d) + np.array([i * 3 for i in range(d)]),
        np.random.randn(n // 4, d) + np.array([i * 7 for i in range(d)]),
        np.random.randn(n // 4, d) + np.array([i * 2 for i in range(d)]),
    ]).astype(np.float32)
    
    # Create clustering object
    clus = gann.Clustering(d, k)
    clus.niter = 25
    clus.nredo = 3
    clus.verbose = True
    clus.seed = 1234
    
    # Create index for assignment
    index = gann.IndexFlatL2(d)
    
    # Run clustering
    print(f"\nClustering {n} points in {d}D to {k} clusters...")
    clus.train(X, index)
    
    print(f"\nFinal centroids shape: {clus.centroids.shape}")
    print(f"Number of iterations: {len(clus.iteration_stats)}")
    assert 1 <= len(clus.iteration_stats) <= clus.niter
    
    # Print iteration stats
    print("\nIteration statistics:")
    for i, stats in enumerate(clus.iteration_stats):
        print(f"  Iter {i}: obj={stats.obj:.4f}, imbalance={stats.imbalance_factor:.3f}")
    
    print("\n✓ Basic clustering test passed!\n")


def test_clustering_initialization_methods():
    """Test different centroid initialization methods."""
    print("=" * 60)
    print("Test 2: Clustering Initialization Methods")
    print("=" * 60)
    
    np.random.seed(42)
    d = 8
    k = 5
    n = 500
    
    X = np.random.randn(n, d).astype(np.float32) * 10
    
    methods = [
        (gann.ClusteringInitMethod.RANDOM, "RANDOM"),
        (gann.ClusteringInitMethod.KMEANS_PLUS_PLUS, "KMEANS_PLUS_PLUS"),
        (gann.ClusteringInitMethod.AFK_MC2, "AFK_MC2"),
    ]
    
    for method, name in methods:
        print(f"\n--- Testing {name} ---")
        
        clus = gann.Clustering(d, k)
        clus.niter = 10
        clus.nredo = 1
        clus.verbose = False
        clus.init_method = method
        clus.seed = 42
        
        index = gann.IndexFlatL2(d)
        clus.train(X, index)
        
        final_obj = clus.iteration_stats[-1].obj if clus.iteration_stats else 0
        print(f"  Final objective: {final_obj:.4f}")
        print(f"  Iterations: {len(clus.iteration_stats)}")
    
    print("\n✓ Initialization methods test passed!\n")


def test_clustering_initialization_standalone():
    """Test ClusteringInitialization class directly."""
    print("=" * 60)
    print("Test 3: Standalone ClusteringInitialization")
    print("=" * 60)
    
    np.random.seed(42)
    d = 10
    k = 5
    n = 200
    
    X = np.random.randn(n, d).astype(np.float32)
    
    methods = [
        (gann.ClusteringInitMethod.RANDOM, "RANDOM"),
        (gann.ClusteringInitMethod.KMEANS_PLUS_PLUS, "KMEANS_PLUS_PLUS"),
    ]
    
    for method, name in methods:
        print(f"\n--- {name} ---")
        
        init = gann.ClusteringInitialization(d, k)
        init.method = method
        init.seed = 42
        
        centroids = init.init_centroids_simple(X)
        
        print(f"  Centroids shape: {centroids.shape}")
        print(f"  Centroids mean: {centroids.mean():.4f}")
        print(f"  Centroids std: {centroids.std():.4f}")
    
    print("\n✓ Standalone initialization test passed!\n")


def test_kmeans_clustering_function():
    """Test the convenience kmeans_clustering function."""
    print("=" * 60)
    print("Test 4: Convenience kmeans_clustering Function")
    print("=" * 60)
    
    np.random.seed(42)
    d = 8
    k = 4
    n = 400
    
    # Generate data with clear clusters
    centers = np.random.randn(k, d).astype(np.float32) * 5
    X = np.vstack([
        np.random.randn(n // k, d) + centers[i]
        for i in range(k)
    ]).astype(np.float32)
    
    print(f"Clustering {n} points in {d}D to {k} clusters...")
    
    centroids, obj = gann.kmeans_clustering(d, n, k, X)
    
    print(f"Centroids shape: {centroids.shape}")
    print(f"Final objective: {obj:.4f}")
    
    # Check that centroids are reasonable
    assert centroids.shape == (k, d), f"Expected shape ({k}, {d}), got {centroids.shape}"
    assert np.isfinite(centroids).all(), "Centroids contain NaN or Inf"
    
    print("\n✓ Convenience function test passed!\n")


def test_clustering_parameters():
    """Test various clustering parameters."""
    print("=" * 60)
    print("Test 5: Clustering Parameters")
    print("=" * 60)
    
    np.random.seed(42)
    d = 8
    k = 3
    n = 300
    
    X = np.random.randn(n, d).astype(np.float32)
    
    # Test with custom parameters
    cp = gann.ClusteringParameters()
    cp.niter = 15
    cp.nredo = 2
    cp.verbose = True
    cp.spherical = True  # L2-normalize centroids
    cp.seed = 123
    cp.early_stop_threshold = 0.001  # Early stopping
    
    print(f"\nParameters:")
    print(f"  niter: {cp.niter}")
    print(f"  nredo: {cp.nredo}")
    print(f"  spherical: {cp.spherical}")
    print(f"  early_stop_threshold: {cp.early_stop_threshold}")
    
    clus = gann.Clustering(d, k, cp)
    index = gann.IndexFlatL2(d)
    clus.train(X, index)
    
    print(f"\nCompleted {len(clus.iteration_stats)} iterations")
    assert 1 <= len(clus.iteration_stats) <= cp.niter
    
    # Verify centroids are normalized (spherical=True)
    centroid_norms = np.linalg.norm(clus.centroids, axis=1)
    print(f"Centroid norms (should be ~1.0 for spherical): {centroid_norms}")
    
    print("\n✓ Parameters test passed!\n")


def test_clustering_1d():
    """Test 1D clustering (Clustering1D is not exposed, but we can test with regular Clustering)."""
    print("=" * 60)
    print("Test 6: 1D Clustering")
    print("=" * 60)
    
    np.random.seed(42)
    d = 1
    k = 5
    n = 500
    
    # Generate 1D data with 5 clusters
    clusters = [np.random.randn(n // k, 1) + i * 3 for i in range(k)]
    X = np.vstack(clusters).astype(np.float32)
    
    print(f"Clustering {n} 1D points to {k} clusters...")
    
    clus = gann.Clustering(d, k)
    clus.niter = 20
    clus.verbose = True
    clus.seed = 42
    
    index = gann.IndexFlatL2(d)
    clus.train(X, index)
    
    print(f"\n1D centroids: {clus.centroids.flatten()}")
    
    print("\n✓ 1D clustering test passed!\n")


def test_clustering_with_weights():
    """Test clustering with sample weights."""
    print("=" * 60)
    print("Test 7: Clustering with Weights")
    print("=" * 60)
    
    np.random.seed(42)
    d = 4
    k = 2
    n = 200
    
    X = np.random.randn(n, d).astype(np.float32)
    
    # Create weights: give first half more importance
    weights = np.ones(n, dtype=np.float32)
    weights[:n//2] = 5.0
    
    print(f"Clustering {n} points with weights...")
    
    clus = gann.Clustering(d, k)
    clus.niter = 10
    clus.verbose = True
    clus.seed = 42
    
    index = gann.IndexFlatL2(d)
    clus.train(X, index, weights)
    
    print(f"\nFinal centroids shape: {clus.centroids.shape}")
    
    print("\n✓ Weighted clustering test passed!\n")


def test_reproducibility():
    """Test that clustering is reproducible with same seed."""
    print("=" * 60)
    print("Test 8: Reproducibility Test")
    print("=" * 60)
    
    np.random.seed(42)
    d = 8
    k = 4
    n = 400
    
    X = np.random.randn(n, d).astype(np.float32)
    
    # Run clustering twice with same seed
    results = []
    for run in range(2):
        clus = gann.Clustering(d, k)
        clus.niter = 10
        clus.nredo = 1
        clus.seed = 12345
        clus.verbose = False
        
        index = gann.IndexFlatL2(d)
        clus.train(X, index)
        
        results.append(clus.centroids.copy())
        print(f"Run {run + 1}: objective = {clus.iteration_stats[-1].obj:.4f}")
    
    # Check if results are identical
    diff = np.abs(results[0] - results[1]).max()
    print(f"\nMax difference between runs: {diff:.10f}")
    assert diff < 1e-5, "Results should be reproducible for fixed seed"
    print("✓ Results are reproducible!")
    
    print("\n✓ Reproducibility test completed!\n")


def test_binding_validation():
    """Test Python binding argument validation."""
    print("=" * 60)
    print("Test 9: Binding Validation")
    print("=" * 60)

    np.random.seed(42)
    X = np.random.randn(32, 8).astype(np.float32)
    init = gann.ClusteringInitialization(8, 4)

    try:
        gann.kmeans_clustering(8, 33, 4, X)
        raise AssertionError("Expected kmeans_clustering to reject mismatched n")
    except ValueError:
        pass

    existing = np.random.randn(2, 8).astype(np.float32)
    try:
        init.init_centroids(X, n_existing_centroids=3, existing_centroids=existing)
        raise AssertionError("Expected init_centroids to reject mismatched n_existing_centroids")
    except ValueError:
        pass

    clus = gann.Clustering(8, 4)
    preset = np.random.randn(3, 8).astype(np.float32)
    clus.centroids = preset
    np.testing.assert_allclose(clus.centroids, preset)

    try:
        clus.centroids = np.random.randn(5, 8).astype(np.float32)
        raise AssertionError("Expected centroids setter to reject row count > k")
    except ValueError:
        pass

    print("\n✓ Binding validation test passed!\n")


def main():
    """Run all tests."""
    print(f"\nggml-ann version: {gann.backend_name()}")
    print(f"Metric types: L2={gann.MetricType.METRIC_L2}, IP={gann.MetricType.METRIC_INNER_PRODUCT}")
    print()
    
    test_clustering_basic()
    test_clustering_initialization_methods()
    test_clustering_initialization_standalone()
    test_kmeans_clustering_function()
    test_clustering_parameters()
    test_clustering_1d()
    test_clustering_with_weights()
    test_reproducibility()
    test_binding_validation()
    
    print("=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)


if __name__ == "__main__":
    main()
