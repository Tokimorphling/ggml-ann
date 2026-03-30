import argparse
import subprocess
import sys
import time

import faiss
import numpy as np

from gann_tools.runtime import import_ggml_ann
from gann_tools.search_benchmark import create_indexes, validate_search_results


ggml_ann = import_ggml_ann()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--d", type=int, default=512)
    parser.add_argument("--nb", type=int, default=1_000_000)
    parser.add_argument("--nq", type=int, default=5)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metric", choices=("L2", "IP"), default="L2")
    parser.add_argument(
        "--faiss-device",
        choices=("auto", "cpu", "gpu"),
        default="auto",
        help="Faiss backend used for comparison. 'auto' probes GPU in a subprocess first.",
    )
    return parser.parse_args()


def faiss_gpu_usable():
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import faiss; "
                "res = faiss.StandardGpuResources(); "
                "idx = faiss.index_cpu_to_gpu(res, 0, faiss.IndexFlatL2(16)); "
                "print(type(idx).__name__)"
            ),
        ],
        capture_output=True,
        text=True,
    )
    return probe.returncode == 0, probe.stderr.strip() or probe.stdout.strip()


def create_faiss_index(metric: str, d: int, device_mode: str):
    faiss_cpu_index, _ = create_indexes(metric, d, ggml_ann)
    if device_mode == "cpu":
        return "Faiss CPU", faiss_cpu_index

    if device_mode == "gpu":
        res = faiss.StandardGpuResources()
        return "Faiss GPU", faiss.index_cpu_to_gpu(res, 0, faiss_cpu_index)

    ok, detail = faiss_gpu_usable()
    if ok:
        res = faiss.StandardGpuResources()
        return "Faiss GPU", faiss.index_cpu_to_gpu(res, 0, faiss_cpu_index)

    if detail:
        print(f"Faiss GPU probe failed, fallback to CPU: {detail}")
    else:
        print("Faiss GPU probe failed, fallback to CPU")
    return "Faiss CPU", faiss_cpu_index


def create_ggml_index(metric: str, d: int):
    _, ggml_index = create_indexes(metric, d, ggml_ann)
    return ggml_index


def main():
    args = parse_args()

    print("=== Configuration ===")
    print(
        f"metric={args.metric}, d={args.d}, nb={args.nb}, "
        f"nq={args.nq}, k={args.k}, seed={args.seed}"
    )
    print(f"ggml backend={ggml_ann.backend_name()}")

    np.random.seed(args.seed)
    xb = np.random.rand(args.nb, args.d).astype(np.float32)
    xq = np.random.rand(args.nq, args.d).astype(np.float32)

    faiss_name, faiss_index = create_faiss_index(args.metric, args.d, args.faiss_device)

    print(f"\n=== {faiss_name} ===")
    t0 = time.perf_counter()
    faiss_index.add(xb)
    print(f"Add time: {(time.perf_counter() - t0) * 1000:.2f} ms")

    faiss_index.search(xq, args.k)
    t0 = time.perf_counter()
    distances_faiss, labels_faiss = faiss_index.search(xq, args.k)
    faiss_time = (time.perf_counter() - t0) * 1000
    print(f"Search time: {faiss_time:.2f} ms")

    print("\n=== ggml-ann ===")
    ggml_index = create_ggml_index(args.metric, args.d)

    t0 = time.perf_counter()
    ggml_index.add(xb)
    print(f"Add time: {(time.perf_counter() - t0) * 1000:.2f} ms")

    ggml_index.search(xq, args.k)
    t0 = time.perf_counter()
    distances_ggml, labels_ggml = ggml_index.search(xq, args.k)
    ggml_time = (time.perf_counter() - t0) * 1000
    print(f"Search time: {ggml_time:.2f} ms")

    validation = validate_search_results(
        distances_faiss,
        labels_faiss,
        distances_ggml,
        labels_ggml,
    )

    print("\n=== Comparison ===")
    top1_hits = int(validation["top1_match_rate"] * args.nq)
    print(f"Recall@1 vs Faiss:  {validation['top1_match_rate'] * 100:.2f}% ({top1_hits}/{args.nq})")
    print(f"Top-{args.k} overlap:   {validation['avg_topk_overlap'] * 100:.2f}%")
    print(f"Exact order match:   {validation['exact_order_match_rate'] * 100:.2f}%")
    print(f"Max distance diff:   {validation['max_abs_distance_diff']:.6e}")
    print(f"Mean distance diff:  {validation['mean_abs_distance_diff']:.6e}")
    print(f"\nSpeedup ({faiss_name} / ggml-ann): {faiss_time / ggml_time:.2f}x")


if __name__ == "__main__":
    main()
