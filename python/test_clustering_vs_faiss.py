#!/usr/bin/env python3
"""Benchmark ggml-ann clustering against Faiss with stricter controls."""

import argparse

from gann_tools.clustering_benchmark import compare_config, parse_configs
from gann_tools.output import output_dir, timestamp_now, write_json
from gann_tools.runtime import import_ggml_ann


gann = import_ggml_ann()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", default="5000x64x16,10000x128x32",
                        help="Comma-separated configs in nxdxk form")
    parser.add_argument("--seeds", default="42,123,456",
                        help="Comma-separated run seeds")
    parser.add_argument("--dataset-seed", type=int, default=42)
    parser.add_argument("--niter", type=int, default=25)
    parser.add_argument("--nredo", type=int, default=5)
    parser.add_argument("--max-points-per-centroid", type=int, default=256)
    parser.add_argument("--same-init", dest="same_init", action="store_true")
    parser.add_argument("--no-same-init", dest="same_init", action="store_false")
    parser.set_defaults(same_init=True)
    return parser.parse_args()


def main():
    args = parse_args()
    configs = parse_configs(args.configs)
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]

    if args.same_init and args.nredo != 1:
        print("same-init mode forces nredo=1 for both libraries", flush=True)

    print("=" * 80)
    print("Strict ggml-ann vs Faiss Clustering Benchmark")
    print("=" * 80)
    print(f"backend: {gann.backend_name()}")
    print(f"dataset_seed: {args.dataset_seed}")
    print(f"run_seeds: {seeds}")
    print(f"niter: {args.niter}")
    print(f"nredo: {1 if args.same_init else args.nredo}")
    print(f"max_points_per_centroid: {args.max_points_per_centroid}")
    print(f"same_init: {args.same_init}")
    print()

    results = {
        "metadata": {
            "backend": gann.backend_name(),
            "dataset_seed": args.dataset_seed,
            "run_seeds": seeds,
            "niter": args.niter,
            "nredo": 1 if args.same_init else args.nredo,
            "max_points_per_centroid": args.max_points_per_centroid,
            "same_init": args.same_init,
            "configs": configs,
        },
        "results": [],
    }

    for n, d, k in configs:
        print(f"Config n={n}, d={d}, k={k}", flush=True)
        case = compare_config(
            n=n,
            d=d,
            k=k,
            seeds=seeds,
            dataset_seed=args.dataset_seed,
            niter=args.niter,
            nredo=args.nredo,
            same_init_mode=args.same_init,
            max_points_per_centroid=args.max_points_per_centroid,
            ggml_ann=gann,
        )
        results["results"].append(case)

        summary = case["summary"]
        print(
            "  time median: "
            f"gann={summary['gann']['time_ms']['median']:.3f} ms, "
            f"faiss={summary['faiss']['time_ms']['median']:.3f} ms, "
            f"speedup={summary['speedup_median']:.3f}x",
            flush=True,
        )
        print(
            "  full-error median: "
            f"gann={summary['gann']['error_full']['median']:.3f}, "
            f"faiss={summary['faiss']['error_full']['median']:.3f}, "
            f"ratio={summary['error_ratio_median']:.3f}",
            flush=True,
        )
        print(
            "  ms/iter median: "
            f"gann={summary['gann']['ms_per_iter']['median']:.3f}, "
            f"faiss={summary['faiss']['ms_per_iter']['median']:.3f}",
            flush=True,
        )

    out_path = output_dir() / f"clustering_vs_faiss_{timestamp_now()}.json"
    write_json(out_path, results)
    print()
    print(f"Saved JSON to {out_path}", flush=True)


if __name__ == "__main__":
    main()
