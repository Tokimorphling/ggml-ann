import argparse
import os
import subprocess
import sys
import time

import faiss
import numpy as np

# Ensure the library can be found when running from the python directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.abspath(os.path.join(
    os.path.dirname(__file__), "../build/python")))
sys.path.append(os.getcwd())

try:
    import ggml_ann
except ImportError as e:
    print(f"Failed to import ggml_ann: {e}")
    sys.exit(1)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--d", type=int, default=512)
    parser.add_argument("--nb", type=int, default=1_000_000)
    parser.add_argument("--nq", type=int, default=500)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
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


def create_faiss_index(d, device_mode):
    if device_mode == "cpu":
        return "Faiss CPU", faiss.IndexFlatL2(d)

    if device_mode == "gpu":
        res = faiss.StandardGpuResources()
        return "Faiss GPU", faiss.index_cpu_to_gpu(res, 0, faiss.IndexFlatL2(d))

    ok, detail = faiss_gpu_usable()
    if ok:
        res = faiss.StandardGpuResources()
        return "Faiss GPU", faiss.index_cpu_to_gpu(res, 0, faiss.IndexFlatL2(d))

    if detail:
        print(f"Faiss GPU probe failed, fallback to CPU: {detail}")
    else:
        print("Faiss GPU probe failed, fallback to CPU")
    return "Faiss CPU", faiss.IndexFlatL2(d)


def main():
    args = parse_args()

    print("=== Configuration ===")
    print(f"d={args.d}, nb={args.nb}, nq={args.nq}, k={args.k}, seed={args.seed}")
    print(f"ggml backend={ggml_ann.backend_name()}")

    np.random.seed(args.seed)
    xb = np.random.rand(args.nb, args.d).astype(np.float32)
    xq = np.random.rand(args.nq, args.d).astype(np.float32)

    faiss_name, faiss_index = create_faiss_index(args.d, args.faiss_device)

    print(f"\n=== {faiss_name} ===")
    t0 = time.time()
    faiss_index.add(xb)
    t1 = time.time()
    print(f"Add time: {(t1 - t0) * 1000:.2f} ms")

    faiss_index.search(xq, args.k)

    t0 = time.time()
    D_faiss, I_faiss = faiss_index.search(xq, args.k)
    t1 = time.time()
    faiss_time = (t1 - t0) * 1000
    print(f"Search time: {faiss_time:.2f} ms")

    print("\n=== ggml-ann ===")
    ggml_index = ggml_ann.IndexFlatL2(args.d)

    t0 = time.time()
    ggml_index.add(xb)
    t1 = time.time()
    print(f"Add time: {(t1 - t0) * 1000:.2f} ms")

    ggml_index.search(xq, args.k)

    t0 = time.time()
    D_ggml, I_ggml = ggml_index.search(xq, args.k)
    t1 = time.time()
    ggml_time = (t1 - t0) * 1000
    print(f"Search time: {ggml_time:.2f} ms")

    print("\n=== Comparison ===")
    matches_1 = (I_faiss[:, 0] == I_ggml[:, 0]).sum()
    recall_1 = matches_1 / args.nq

    overlaps = 0
    for i in range(args.nq):
        overlaps += len(set(I_faiss[i]).intersection(set(I_ggml[i])))
    avg_overlap = overlaps / (args.nq * args.k)

    dist_diff_max = np.abs(D_faiss - D_ggml).max()
    dist_diff_mean = np.abs(D_faiss - D_ggml).mean()

    print(f"Recall@1 vs Faiss:  {recall_1 * 100:.2f}% ({matches_1}/{args.nq})")
    print(f"Top-{args.k} overlap:   {avg_overlap * 100:.2f}%")
    print(f"Max distance diff:   {dist_diff_max:.6e}")
    print(f"Mean distance diff:  {dist_diff_mean:.6e}")
    print(
        f"\nSpeedup ({faiss_name} / ggml-ann): {faiss_time / ggml_time:.2f}x")


if __name__ == "__main__":
    main()
