import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gann_tools.output import output_dir, timestamp_now, write_json
from gann_tools.runtime import import_ggml_ann
from gann_tools.search_benchmark import run_repeated_search_benchmark


ggml_ann = import_ggml_ann()


DEFAULT_D = 512
DEFAULT_NB = 500_000
DEFAULT_K = 100
DEFAULT_SEED = 42


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5,
                        help="Number of repeated measurements per (metric, nq)")
    parser.add_argument("--nqs", type=str, default="1,5,10,100,200,500,1000",
                        help="Comma-separated nq values to benchmark")
    parser.add_argument("--metrics", type=str, default="IP,L2",
                        help="Comma-separated metrics to benchmark")
    parser.add_argument("--d", type=int, default=DEFAULT_D)
    parser.add_argument("--nb", type=int, default=DEFAULT_NB)
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def plot_results(results, metrics, nqs, repeats, png_path):
    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 5), squeeze=False)
    axes = axes.ravel()

    for axis, metric in zip(axes, metrics):
        x = np.arange(len(nqs))
        width = 0.35
        faiss_search = results[metric]["faiss"]["search"]
        ggml_search = results[metric]["ggml"]["search"]

        axis.bar(x - width / 2, faiss_search, width, label="Faiss CPU", color="mediumpurple")
        axis.bar(x + width / 2, ggml_search, width, label="GGML-ANN median (Metal+CPU)", color="darkorange")
        axis.set_ylabel("Search Time Median (ms)")
        axis.set_title(f"Performance Comparison ({metric}, repeats={repeats})")
        axis.set_xticks(x)
        axis.set_xticklabels([f"nq={nq}" for nq in nqs])
        axis.legend()

        for idx, (faiss_time, ggml_time) in enumerate(zip(faiss_search, ggml_search)):
            speedup = faiss_time / (ggml_time + 1e-9)
            axis.text(
                idx + width / 2,
                ggml_time + max(10.0, ggml_time * 0.02),
                f"{speedup:.2f}x",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="firebrick",
            )

    plt.tight_layout()
    plt.savefig(png_path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    nqs = [int(value) for value in args.nqs.split(",") if value.strip()]
    metrics = [value.strip() for value in args.metrics.split(",") if value.strip()]
    repeats = max(1, args.repeats)

    results = {
        metric: {
            "faiss": {
                "add": [],
                "search": [],
                "add_p95": [],
                "search_p95": [],
                "add_mean": [],
                "search_mean": [],
                "add_samples": [],
                "search_samples": [],
            },
            "ggml": {
                "add": [],
                "search": [],
                "add_p95": [],
                "search_p95": [],
                "add_mean": [],
                "search_mean": [],
                "add_samples": [],
                "search_samples": [],
            },
            "validation": {
                "top1_match_rate": [],
                "exact_order_match_rate": [],
                "set_match_rate": [],
                "avg_topk_overlap": [],
                "max_abs_distance_diff": [],
                "mean_abs_distance_diff": [],
            },
        }
        for metric in metrics
    }

    full_data = {
        "metadata": {
            "d": args.d,
            "nb": args.nb,
            "k": args.k,
            "seed": args.seed,
            "nqs": nqs,
            "repeats": repeats,
            "backend": ggml_ann.backend_name(),
        },
        "metrics": results,
    }

    print(f"Generating dataset... repeats={repeats}", flush=True)
    np.random.seed(args.seed)
    xb = np.random.rand(args.nb, args.d).astype(np.float32)

    for metric in metrics:
        print(f"Running sweep for {metric}...", flush=True)
        for nq in nqs:
            print(f"  nq={nq}", flush=True)
            xq = np.random.rand(nq, args.d).astype(np.float32)
            bench = run_repeated_search_benchmark(xb, xq, args.k, metric, repeats, ggml_ann)

            for backend_name in ("faiss", "ggml"):
                backend_result = bench[backend_name]
                results[metric][backend_name]["add"].append(backend_result["add"]["median"])
                results[metric][backend_name]["search"].append(backend_result["search"]["median"])
                results[metric][backend_name]["add_p95"].append(backend_result["add"]["p95"])
                results[metric][backend_name]["search_p95"].append(backend_result["search"]["p95"])
                results[metric][backend_name]["add_mean"].append(backend_result["add"]["mean"])
                results[metric][backend_name]["search_mean"].append(backend_result["search"]["mean"])
                results[metric][backend_name]["add_samples"].append(backend_result["add"]["samples"])
                results[metric][backend_name]["search_samples"].append(backend_result["search"]["samples"])

            for key, value in bench["validation"].items():
                if key == "samples":
                    continue
                results[metric]["validation"][key].append(value)

            print(
                "    timing: "
                f"faiss median={bench['faiss']['search']['median']:.3f} ms p95={bench['faiss']['search']['p95']:.3f} ms | "
                f"ggml median={bench['ggml']['search']['median']:.3f} ms p95={bench['ggml']['search']['p95']:.3f} ms | "
                f"speedup={bench['faiss']['search']['median'] / (bench['ggml']['search']['median'] + 1e-9):.3f}x",
                flush=True,
            )
            print(
                "    validation: "
                f"top1={bench['validation']['top1_match_rate']:.4f}, "
                f"set_match={bench['validation']['set_match_rate']:.4f}, "
                f"overlap={bench['validation']['avg_topk_overlap']:.4f}, "
                f"max_diff={bench['validation']['max_abs_distance_diff']:.6e}",
                flush=True,
            )

    print("\nValidation summary:", flush=True)
    for metric in metrics:
        print(
            f"  {metric}: "
            f"min_top1={min(results[metric]['validation']['top1_match_rate']):.4f}, "
            f"min_set_match={min(results[metric]['validation']['set_match_rate']):.4f}, "
            f"min_overlap={min(results[metric]['validation']['avg_topk_overlap']):.4f}, "
            f"max_diff={max(results[metric]['validation']['max_abs_distance_diff']):.6e}",
            flush=True,
        )

    out_dir = output_dir()
    timestamp = timestamp_now()
    png_path = out_dir / f"benchmark_{timestamp}.png"
    json_path = out_dir / f"benchmark_{timestamp}.json"
    plot_results(results, metrics, nqs, repeats, png_path)
    write_json(json_path, full_data)

    print(f"Saved plot to {png_path}")
    print(f"Saved JSON data to {json_path}")


if __name__ == "__main__":
    main()
