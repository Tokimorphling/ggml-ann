from __future__ import annotations

import time

import faiss
import numpy as np

from .stats import summarize_samples


def parse_configs(raw: str) -> list[tuple[int, int, int]]:
    configs = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.lower().split("x")
        if len(parts) != 3:
            raise ValueError(f"Invalid config '{item}', expected nxdxk")
        configs.append(tuple(int(v) for v in parts))
    return configs


def create_synthetic_data(n_samples: int, n_features: int, n_clusters: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, n_features), dtype=np.float32) * 5.0

    samples_per_cluster = n_samples // n_clusters
    chunks = []
    for cluster_idx in range(n_clusters):
        points = rng.standard_normal((samples_per_cluster, n_features), dtype=np.float32)
        points += centers[cluster_idx]
        chunks.append(points)

    remainder = n_samples - samples_per_cluster * n_clusters
    if remainder > 0:
        extra = rng.standard_normal((remainder, n_features), dtype=np.float32)
        extra += centers[0]
        chunks.append(extra)

    return np.ascontiguousarray(np.vstack(chunks), dtype=np.float32)


def make_initial_centroids(x: np.ndarray, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(x.shape[0])[:k]
    return np.ascontiguousarray(x[perm], dtype=np.float32)


def compute_exact_error(x: np.ndarray, centroids: np.ndarray) -> float:
    best = None
    for centroid in centroids:
        dist = np.sum((x - centroid) ** 2, axis=1)
        best = dist if best is None else np.minimum(best, dist)
    return float(np.sum(best, dtype=np.float64))


def run_gann(x, k: int, niter: int, nredo: int, seed: int, init_centroids, max_points_per_centroid: int, ggml_ann):
    d = x.shape[1]
    clustering = ggml_ann.Clustering(d, k)
    clustering.niter = niter
    clustering.nredo = 1 if init_centroids is not None else nredo
    clustering.seed = seed
    clustering.max_points_per_centroid = max_points_per_centroid
    clustering.early_stop_threshold = -1.0
    clustering.verbose = False
    if init_centroids is not None:
        clustering.centroids = init_centroids

    index = ggml_ann.IndexFlatL2(d)
    start = time.perf_counter()
    clustering.train(x, index)
    elapsed_ms = float((time.perf_counter() - start) * 1000.0)

    centroids = np.ascontiguousarray(clustering.centroids.copy(), dtype=np.float32)
    iterations = len(clustering.iteration_stats)
    return {
        "time_ms": elapsed_ms,
        "iterations": int(iterations),
        "obj_last": float(clustering.iteration_stats[-1].obj),
        "error_full": compute_exact_error(x, centroids),
        "centroids": centroids,
    }


def run_faiss_cpu(x, k: int, niter: int, nredo: int, seed: int, init_centroids, max_points_per_centroid: int):
    d = x.shape[1]
    clustering = faiss.Clustering(d, k)
    clustering.niter = niter
    clustering.nredo = 1 if init_centroids is not None else nredo
    clustering.seed = seed
    clustering.max_points_per_centroid = max_points_per_centroid
    clustering.verbose = False
    if init_centroids is not None:
        faiss.copy_array_to_vector(init_centroids.ravel(), clustering.centroids)

    index = faiss.IndexFlatL2(d)
    start = time.perf_counter()
    clustering.train(x, index)
    elapsed_ms = float((time.perf_counter() - start) * 1000.0)

    centroids = faiss.vector_to_array(clustering.centroids).reshape(k, d)
    iterations = clustering.iteration_stats.size()
    return {
        "time_ms": elapsed_ms,
        "iterations": int(iterations),
        "obj_last": float(clustering.iteration_stats.at(iterations - 1).obj),
        "error_full": compute_exact_error(x, centroids),
        "centroids": centroids,
    }


def compare_config(n: int, d: int, k: int, seeds: list[int], dataset_seed: int, niter: int, nredo: int, same_init_mode: bool, max_points_per_centroid: int, ggml_ann) -> dict:
    x = create_synthetic_data(n, d, k, dataset_seed)
    runs = []

    for seed in seeds:
        init_centroids = make_initial_centroids(x, k, seed) if same_init_mode else None
        gann_result = run_gann(
            x,
            k,
            niter,
            nredo,
            seed,
            init_centroids,
            max_points_per_centroid,
            ggml_ann,
        )
        faiss_result = run_faiss_cpu(
            x,
            k,
            niter,
            nredo,
            seed,
            init_centroids,
            max_points_per_centroid,
        )
        runs.append({
            "seed": int(seed),
            "gann": {
                "time_ms": gann_result["time_ms"],
                "iterations": gann_result["iterations"],
                "obj_last": gann_result["obj_last"],
                "error_full": gann_result["error_full"],
                "ms_per_iter": gann_result["time_ms"] / max(1, gann_result["iterations"]),
            },
            "faiss": {
                "time_ms": faiss_result["time_ms"],
                "iterations": faiss_result["iterations"],
                "obj_last": faiss_result["obj_last"],
                "error_full": faiss_result["error_full"],
                "ms_per_iter": faiss_result["time_ms"] / max(1, faiss_result["iterations"]),
            },
        })

    gann_times = [run["gann"]["time_ms"] for run in runs]
    faiss_times = [run["faiss"]["time_ms"] for run in runs]
    gann_errors = [run["gann"]["error_full"] for run in runs]
    faiss_errors = [run["faiss"]["error_full"] for run in runs]
    gann_iterations = [run["gann"]["iterations"] for run in runs]
    faiss_iterations = [run["faiss"]["iterations"] for run in runs]
    gann_ms_per_iter = [run["gann"]["ms_per_iter"] for run in runs]
    faiss_ms_per_iter = [run["faiss"]["ms_per_iter"] for run in runs]

    return {
        "config": {"n": n, "d": d, "k": k},
        "runs": runs,
        "summary": {
            "gann": {
                "time_ms": summarize_samples(gann_times),
                "error_full": summarize_samples(gann_errors),
                "iterations": summarize_samples(gann_iterations),
                "ms_per_iter": summarize_samples(gann_ms_per_iter),
            },
            "faiss": {
                "time_ms": summarize_samples(faiss_times),
                "error_full": summarize_samples(faiss_errors),
                "iterations": summarize_samples(faiss_iterations),
                "ms_per_iter": summarize_samples(faiss_ms_per_iter),
            },
            "speedup_median": float(np.median(faiss_times) / (np.median(gann_times) + 1e-12)),
            "error_ratio_median": float(np.median(gann_errors) / (np.median(faiss_errors) + 1e-12)),
        },
    }
