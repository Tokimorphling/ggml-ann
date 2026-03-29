# import ggml_ann
import os
import sys
import time
import faiss
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.abspath(os.path.join(
    os.path.dirname(__file__), "../build/python")))
sys.path.append(os.getcwd())

try:
    import ggml_ann
except ImportError as e:
    print(f"Failed to import ggml_ann: {e}")
    sys.exit(1)


def run_bench(xb, xq, d, nb, nq, k, metric):
    if metric == "IP":
        faiss_index = faiss.IndexFlatIP(d)
        ggml_idx = ggml_ann.IndexFlatIP(d)
    else:
        faiss_index = faiss.IndexFlatL2(d)
        ggml_idx = ggml_ann.IndexFlatL2(d)

    # Faiss
    faiss_index.add(xb)
    faiss_index.search(xq, k)  # warmup
    t0 = time.time()
    _, _ = faiss_index.search(xq, k)
    t1 = time.time()
    faiss_time = (t1 - t0) * 1000

    # GGML
    ggml_idx.add(xb)
    ggml_idx.search(xq, k)  # warmup
    t0 = time.time()
    _, _ = ggml_idx.search(xq, k)
    t1 = time.time()
    ggml_time = (t1 - t0) * 1000

    del ggml_idx
    del faiss_index
    return faiss_time, ggml_time


def main():
    d = 512
    nb = 500_000
    k = 100
    nqs = [1, 5, 10, 100, 200, 500, 1000]
    metrics = ["IP", "L2"]

    results = {m: {"faiss": [], "ggml": []} for m in metrics}

    print("Generating dataset...", flush=True)
    np.random.seed(42)
    xb = np.random.rand(nb, d).astype(np.float32)

    for m in metrics:
        print(f"Running sweep for {m}...", flush=True)
        for nq in nqs:
            print(f"  nq={nq}", flush=True)
            xq = np.random.rand(nq, d).astype(np.float32)
            ft, gt = run_bench(xb, xq, d, nb, nq, k, m)
            results[m]["faiss"].append(ft)
            results[m]["ggml"].append(gt)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for i, m in enumerate(metrics):
        ax = axes[i]
        x = np.arange(len(nqs))
        width = 0.35

        ax.bar(x - width/2, results[m]["faiss"], width,
               label='Faiss CPU', color='mediumpurple')
        ax.bar(x + width/2, results[m]["ggml"], width,
               label='GGML-ANN (Metal+CPU)', color='darkorange')

        ax.set_ylabel('Search Time (ms)')
        ax.set_title(f'Performance Comparison ({m})')
        ax.set_xticks(x)
        ax.set_xticklabels([f"nq={nq}" for nq in nqs])
        ax.legend()

        # Annotate speedups
        for j, (ft, gt) in enumerate(zip(results[m]["faiss"], results[m]["ggml"])):
            speedup = ft / gt
            ax.text(j + width/2, gt + 10, f"{speedup:.2f}x", ha='center',
                    va='bottom', fontsize=9, fontweight='bold', color='firebrick')

    plt.tight_layout()
    output_path = "benchmark_results.png"
    # os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150)
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()
