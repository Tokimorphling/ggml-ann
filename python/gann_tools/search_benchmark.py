from __future__ import annotations

import time

import faiss
import numpy as np

from .stats import summarize_samples


_MIN_VALIDATION_KEYS = (
    "top1_match_rate",
    "exact_order_match_rate",
    "set_match_rate",
    "avg_topk_overlap",
)
_MAX_VALIDATION_KEYS = (
    "max_abs_distance_diff",
    "mean_abs_distance_diff",
)


def create_indexes(metric: str, d: int, ggml_ann):
    if metric == "IP":
        return faiss.IndexFlatIP(d), ggml_ann.IndexFlatIP(d)
    if metric == "L2":
        return faiss.IndexFlatL2(d), ggml_ann.IndexFlatL2(d)
    raise ValueError(f"unsupported metric: {metric}")


def validate_search_results(distances_ref, labels_ref, distances_test, labels_test) -> dict:
    nq, k = labels_ref.shape
    top1_match_rate = float((labels_ref[:, 0] == labels_test[:, 0]).mean())
    exact_order_match_rate = float(np.mean(np.all(labels_ref == labels_test, axis=1)))

    set_match_rows = 0
    overlaps = 0
    for row in range(nq):
        ref_set = set(labels_ref[row])
        test_set = set(labels_test[row])
        overlaps += len(ref_set.intersection(test_set))
        set_match_rows += int(ref_set == test_set)

    return {
        "top1_match_rate": top1_match_rate,
        "exact_order_match_rate": exact_order_match_rate,
        "set_match_rate": float(set_match_rows / nq),
        "avg_topk_overlap": float(overlaps / (nq * k)),
        "max_abs_distance_diff": float(np.max(np.abs(distances_ref - distances_test))),
        "mean_abs_distance_diff": float(np.mean(np.abs(distances_ref - distances_test))),
    }


def aggregate_validation(samples: list[dict]) -> dict:
    aggregated = {key: float(min(sample[key] for sample in samples)) for key in _MIN_VALIDATION_KEYS}
    aggregated.update({key: float(max(sample[key] for sample in samples)) for key in _MAX_VALIDATION_KEYS})
    aggregated["samples"] = samples
    return aggregated


def run_single_search_benchmark(xb, xq, k: int, metric: str, ggml_ann) -> dict:
    d = xb.shape[1]
    faiss_index, ggml_index = create_indexes(metric, d, ggml_ann)

    faiss_add_start = time.perf_counter()
    faiss_index.add(xb)
    faiss_add_ms = float((time.perf_counter() - faiss_add_start) * 1000.0)
    faiss_index.search(xq, k)
    faiss_search_start = time.perf_counter()
    distances_faiss, labels_faiss = faiss_index.search(xq, k)
    faiss_search_ms = float((time.perf_counter() - faiss_search_start) * 1000.0)

    ggml_add_start = time.perf_counter()
    ggml_index.add(xb)
    ggml_add_ms = float((time.perf_counter() - ggml_add_start) * 1000.0)
    ggml_index.search(xq, k)
    ggml_search_start = time.perf_counter()
    distances_ggml, labels_ggml = ggml_index.search(xq, k)
    ggml_search_ms = float((time.perf_counter() - ggml_search_start) * 1000.0)

    return {
        "faiss": {
            "add": faiss_add_ms,
            "search": faiss_search_ms,
        },
        "ggml": {
            "add": ggml_add_ms,
            "search": ggml_search_ms,
        },
        "validation": validate_search_results(
            distances_faiss,
            labels_faiss,
            distances_ggml,
            labels_ggml,
        ),
    }


def run_repeated_search_benchmark(xb, xq, k: int, metric: str, repeats: int, ggml_ann) -> dict:
    faiss_add = []
    faiss_search = []
    ggml_add = []
    ggml_search = []
    validations = []

    for _ in range(max(1, repeats)):
        result = run_single_search_benchmark(xb, xq, k, metric, ggml_ann)
        faiss_add.append(result["faiss"]["add"])
        faiss_search.append(result["faiss"]["search"])
        ggml_add.append(result["ggml"]["add"])
        ggml_search.append(result["ggml"]["search"])
        validations.append(result["validation"])

    return {
        "faiss": {
            "add": summarize_samples(faiss_add),
            "search": summarize_samples(faiss_search),
        },
        "ggml": {
            "add": summarize_samples(ggml_add),
            "search": summarize_samples(ggml_search),
        },
        "validation": aggregate_validation(validations),
    }
