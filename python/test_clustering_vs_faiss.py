#!/usr/bin/env python3
"""
Compare ggml-ann clustering with faiss GPU clustering - Improved version.

This script benchmarks both clustering implementations for:
1. Clustering quality (objective function value)
2. Performance (time to cluster)

Note: Uses consistent parameters for fair comparison.
"""

import numpy as np
import time
import sys

# Import ggml-ann
sys.path.insert(0, '/home/asuka/codes/ggml-ann/build/python')
import ggml_ann as gann

# Import faiss (from conda base)
import faiss


def create_synthetic_data(n_samples=10000, n_features=64, n_clusters=16, seed=42):
    """Create synthetic clustered data for benchmarking."""
    np.random.seed(seed)
    
    # Generate cluster centers
    centers = np.random.randn(n_clusters, n_features).astype(np.float32) * 5
    
    # Generate samples around centers
    samples_per_cluster = n_samples // n_clusters
    X = []
    for i in range(n_clusters):
        cluster_samples = np.random.randn(samples_per_cluster, n_features).astype(np.float32)
        cluster_samples += centers[i]
        X.append(cluster_samples)
    
    # Handle remainder
    remainder = n_samples - samples_per_cluster * n_clusters
    if remainder > 0:
        extra_samples = np.random.randn(remainder, n_features).astype(np.float32)
        extra_samples += centers[0]
        X.append(extra_samples)
    
    X = np.vstack(X).astype(np.float32)
    return X, centers


def benchmark_ggml_ann(X, k, niter=25, nredo=5, verbose=False):
    """Benchmark ggml-ann clustering."""
    n, d = X.shape
    
    # Create clustering object with consistent parameters
    clus = gann.Clustering(d, k)
    clus.niter = niter
    clus.nredo = nredo
    clus.verbose = verbose
    clus.seed = 42
    clus.early_stop_threshold = 0.0  # Disable early stopping for fair comparison
    clus.max_points_per_centroid = 256  # Same as faiss default
    
    # Create index for assignment
    index = gann.IndexFlatL2(d)
    
    # Benchmark
    start = time.perf_counter()
    clus.train(X, index)
    elapsed = time.perf_counter() - start
    
    # Get results
    centroids = clus.centroids.copy()
    
    # Compute objective manually for fair comparison
    distances = np.zeros(n, dtype=np.float32)
    for i in range(k):
        diff = X - centroids[i]
        dist_i = np.sum(diff ** 2, axis=1)
        distances = np.minimum(distances, dist_i) if i > 0 else dist_i
    final_obj = float(np.sum(distances))
    
    return {
        'time': elapsed,
        'centroids': centroids,
        'objective': final_obj,
        'iterations': len(clus.iteration_stats),
    }


def benchmark_faiss_cpu(X, k, niter=25, nredo=5, verbose=False):
    """Benchmark faiss CPU clustering."""
    n, d = X.shape
    
    # Create clustering parameters
    clus = faiss.Clustering(d, k)
    clus.niter = niter
    clus.nredo = nredo
    clus.verbose = verbose
    clus.seed = 42
    clus.max_points_per_centroid = 256
    
    # Create index for assignment
    index = faiss.IndexFlatL2(d)
    
    # Benchmark
    start = time.perf_counter()
    clus.train(X, index)
    elapsed = time.perf_counter() - start
    
    # Get results
    centroids = faiss.vector_to_array(clus.centroids).reshape(k, d)
    
    # Compute objective (sum of squared distances)
    distances = np.zeros(n, dtype=np.float32)
    for i in range(k):
        diff = X - centroids[i]
        dist_i = np.sum(diff ** 2, axis=1)
        distances = np.minimum(distances, dist_i) if i > 0 else dist_i
    final_obj = float(np.sum(distances))
    
    return {
        'time': elapsed,
        'centroids': centroids,
        'objective': final_obj,
        'iterations': niter,
    }


def benchmark_faiss_gpu(X, k, niter=25, nredo=5, verbose=False):
    """Benchmark faiss GPU clustering."""
    n, d = X.shape
    
    # Check if GPU is available
    if not faiss.get_num_gpus():
        print("  WARNING: No GPU available, skipping GPU benchmark")
        return None
    
    # Create clustering parameters
    clus = faiss.Clustering(d, k)
    clus.niter = niter
    clus.nredo = nredo
    clus.verbose = verbose
    clus.seed = 42
    clus.max_points_per_centroid = 256
    
    # Create GPU index for assignment
    res = faiss.StandardGpuResources()
    index = faiss.GpuIndexFlatL2(res, d)
    
    # Make sure data is contiguous
    X = np.ascontiguousarray(X, dtype=np.float32)
    
    # Benchmark
    start = time.perf_counter()
    clus.train(X, index)
    elapsed = time.perf_counter() - start
    
    # Get results
    centroids = faiss.vector_to_array(clus.centroids).reshape(k, d)
    
    # Compute objective (sum of squared distances)
    distances = np.zeros(n, dtype=np.float32)
    for i in range(k):
        diff = X - centroids[i]
        dist_i = np.sum(diff ** 2, axis=1)
        distances = np.minimum(distances, dist_i) if i > 0 else dist_i
    final_obj = float(np.sum(distances))
    
    return {
        'time': elapsed,
        'centroids': centroids,
        'objective': final_obj,
        'iterations': niter,
    }


def compute_clustering_error(X, centroids, k):
    """Compute clustering error (sum of squared distances to nearest centroid)."""
    n = X.shape[0]
    distances = np.zeros((n, k), dtype=np.float32)
    for i in range(k):
        diff = X - centroids[i]
        distances[:, i] = np.sum(diff ** 2, axis=1)
    return float(np.sum(np.min(distances, axis=1)))


def compare_centroids(centroids1, centroids2, k, d):
    """
    Compare two sets of centroids using Hungarian-like matching.
    Returns similarity score (0-1) and matched centroid pairs.
    """
    from scipy.optimize import linear_sum_assignment
    
    # Compute distance matrix between centroids
    dist_matrix = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            dist_matrix[i, j] = np.sum((centroids1[i] - centroids2[j]) ** 2)
    
    # Find optimal assignment
    row_ind, col_ind = linear_sum_assignment(dist_matrix)
    
    # Compute average distance for matched pairs
    matched_distances = [dist_matrix[row_ind[i], col_ind[i]] for i in range(k)]
    avg_distance = np.mean(matched_distances)
    
    # Convert to similarity score
    similarity = 1.0 / (1.0 + avg_distance)
    
    return similarity, avg_distance, row_ind, col_ind


def run_comparison():
    """Run comprehensive comparison between ggml-ann and faiss."""
    print("=" * 80)
    print("ggml-ann vs faiss Clustering Comparison")
    print("=" * 80)
    print()
    
    # Print environment info
    print(f"ggml-ann backend: {gann.backend_name()}")
    print(f"faiss version: {faiss.__version__}")
    print(f"faiss GPUs available: {faiss.get_num_gpus()}")
    print()
    
    # Test configurations - using consistent parameters
    configs = [
        # (n_samples, n_features, n_clusters)
        (1000, 32, 8),
        (5000, 64, 16),
        (10000, 128, 32),
        (100000, 512, 128)
    ]
    
    # Parameters for fair comparison
    niter = 25
    nredo = 5
    
    results = []
    
    for n, d, k in configs:
        print("=" * 80)
        print(f"Configuration: n={n}, d={d}, k={k} (niter={niter}, nredo={nredo})")
        print("=" * 80)
        
        # Generate data
        X, true_centers = create_synthetic_data(n, d, k)
        print(f"Data shape: {X.shape}")
        print()
        
        # Run benchmarks
        print("Running benchmarks...")
        
        # ggml-ann
        print("  - ggml-ann (CPU)...", end=" ", flush=True)
        gann_result = benchmark_ggml_ann(X, k, niter=niter, nredo=nredo, verbose=False)
        print(f"{gann_result['time']:.3f}s, obj={gann_result['objective']:.2f}")
        
        # faiss CPU
        print("  - faiss (CPU)...", end=" ", flush=True)
        faiss_cpu_result = benchmark_faiss_cpu(X, k, niter=niter, nredo=nredo, verbose=False)
        print(f"{faiss_cpu_result['time']:.3f}s, obj={faiss_cpu_result['objective']:.2f}")
        
        # faiss GPU
        print("  - faiss (GPU)...", end=" ", flush=True)
        faiss_gpu_result = benchmark_faiss_gpu(X, k, niter=niter, nredo=nredo, verbose=False)
        if faiss_gpu_result:
            print(f"{faiss_gpu_result['time']:.3f}s, obj={faiss_gpu_result['objective']:.2f}")
        else:
            print("N/A")
        
        # Compare quality
        print()
        print("Quality Comparison (lower is better):")
        
        # Compute actual clustering error
        gann_error = compute_clustering_error(X, gann_result['centroids'], k)
        faiss_cpu_error = compute_clustering_error(X, faiss_cpu_result['centroids'], k)
        
        print(f"  ggml-ann clustering error: {gann_error:.2f}")
        print(f"  faiss CPU clustering error: {faiss_cpu_error:.2f}")
        
        if faiss_gpu_result:
            faiss_gpu_error = compute_clustering_error(X, faiss_gpu_result['centroids'], k)
            print(f"  faiss GPU clustering error: {faiss_gpu_error:.2f}")
        
        # Compare centroids similarity
        print()
        print("Centroid Similarity Analysis:")
        
        try:
            from scipy.optimize import linear_sum_assignment
            
            similarity_gann_cpu, avg_dist_gann_cpu, _, _ = compare_centroids(
                gann_result['centroids'], faiss_cpu_result['centroids'], k, d
            )
            print(f"  ggml-ann vs faiss CPU: {similarity_gann_cpu:.4f} (avg dist: {avg_dist_gann_cpu:.4f})")
            
            if faiss_gpu_result:
                similarity_gann_gpu, avg_dist_gann_gpu, _, _ = compare_centroids(
                    gann_result['centroids'], faiss_gpu_result['centroids'], k, d
                )
                print(f"  ggml-ann vs faiss GPU: {similarity_gann_gpu:.4f} (avg dist: {avg_dist_gann_gpu:.4f})")
                
                similarity_cpu_gpu, avg_dist_cpu_gpu, _, _ = compare_centroids(
                    faiss_cpu_result['centroids'], faiss_gpu_result['centroids'], k, d
                )
                print(f"  faiss CPU vs faiss GPU: {similarity_cpu_gpu:.4f} (avg dist: {avg_dist_cpu_gpu:.4f})")
        except ImportError:
            print("  (scipy not available, skipping centroid similarity analysis)")
        
        # Speed comparison
        print()
        print("Speed Comparison:")
        speedup_gann_vs_cpu = faiss_cpu_result['time'] / gann_result['time']
        print(f"  ggml-ann vs faiss CPU: {speedup_gann_vs_cpu:.2f}x")
        
        if faiss_gpu_result:
            speedup_gann_vs_gpu = faiss_gpu_result['time'] / gann_result['time']
            speedup_cpu_vs_gpu = faiss_cpu_result['time'] / faiss_gpu_result['time']
            print(f"  ggml-ann vs faiss GPU: {speedup_gann_vs_gpu:.2f}x")
            print(f"  faiss CPU vs faiss GPU: {speedup_cpu_vs_gpu:.2f}x")
        
        results.append({
            'config': (n, d, k),
            'gann': gann_result,
            'faiss_cpu': faiss_cpu_result,
            'faiss_gpu': faiss_gpu_result,
        })
        
        print()
    
    # Summary table
    print("=" * 80)
    print("Summary Table")
    print("=" * 80)
    print()
    print(f"{'Config (n,d,k)':<20} {'Method':<15} {'Time (s)':<12} {'Error':<15} {'Quality':<10}")
    print("-" * 80)
    
    for r in results:
        n, d, k = r['config']
        config_str = f"{n},{d},{k}"
        
        # Regenerate data for error computation (same seed)
        X_test, _ = create_synthetic_data(n, d, k)
        
        gann_error = compute_clustering_error(X_test, r['gann']['centroids'], k)
        faiss_cpu_error = compute_clustering_error(X_test, r['faiss_cpu']['centroids'], k)
        
        # Quality ratio (relative to best)
        best_error = min(gann_error, faiss_cpu_error)
        gann_quality = gann_error / best_error if best_error > 0 else 1.0
        faiss_cpu_quality = faiss_cpu_error / best_error if best_error > 0 else 1.0
        
        print(f"{config_str:<20} {'ggml-ann':<15} {r['gann']['time']:<12.4f} {gann_error:<15.2f} {gann_quality:<10.2f}x")
        print(f"{'':<20} {'faiss CPU':<15} {r['faiss_cpu']['time']:<12.4f} {faiss_cpu_error:<15.2f} {faiss_cpu_quality:<10.2f}x")
        
        if r['faiss_gpu']:
            faiss_gpu_error = compute_clustering_error(X_test, r['faiss_gpu']['centroids'], k)
            faiss_gpu_quality = faiss_gpu_error / best_error if best_error > 0 else 1.0
            print(f"{'':<20} {'faiss GPU':<15} {r['faiss_gpu']['time']:<12.4f} {faiss_gpu_error:<15.2f} {faiss_gpu_quality:<10.2f}x")
        
        print()
    
    print("=" * 80)
    print("Comparison Complete!")
    print("=" * 80)



if __name__ == "__main__":
    # run_comparison()
    X, true_centers = create_synthetic_data(1000000, 1024, 512)
    benchmark_ggml_ann(X, 512, verbose=True)
