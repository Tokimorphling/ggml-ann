# Python Layout

## Goals

- Keep the existing CLI entrypoints unchanged.
- Remove duplicated `sys.path` bootstrapping from every script.
- Separate reusable benchmark logic from one-off CLI formatting.
- Keep `python/` scripts thin so future benchmark changes land in one place.

## New Layout

- `python/gann_tools/runtime.py`
  - central import-path bootstrap
  - `import_ggml_ann()` helper for loading the built extension
- `python/gann_tools/stats.py`
  - shared sample summarization helpers
- `python/gann_tools/output.py`
  - timestamp and JSON output helpers
- `python/gann_tools/search_benchmark.py`
  - shared exact-search benchmark and validation logic
- `python/gann_tools/clustering_benchmark.py`
  - shared strict clustering-vs-Faiss benchmark logic

## Thin CLI Entrypoints

- `python/benchmark.py`
  - single-case exact-search comparison
- `python/benchmark_sweep.py`
  - repeated exact-search sweep + plotting
- `python/test_clustering_vs_faiss.py`
  - strict clustering benchmark driver
- `python/test_ggml_ann.py`
  - bindings smoke test
- `python/test_clustering.py`
  - clustering smoke/regression test

## Notes

- The scripts still run directly from the repo root with the same commands as before.
- Output files are still written to `output/`.
- The benchmark scripts now share the same search-result validation logic, so correctness metrics are computed in one place.
- The plotting path in `benchmark_sweep.py` now handles a single metric cleanly.

## Validation

The refactor was checked with:

```bash
conda run -n quant python -m py_compile \
  python/benchmark.py \
  python/benchmark_sweep.py \
  python/test_ggml_ann.py \
  python/test_clustering.py \
  python/test_clustering_vs_faiss.py \
  python/gann_tools/*.py

conda run -n quant python python/test_ggml_ann.py
conda run -n quant python python/test_clustering.py
conda run -n quant python python/benchmark.py --metric L2 --nb 10000 --nq 5 --k 10
conda run -n quant python python/benchmark_sweep.py --repeats 1 --nqs 1,10 --metrics IP,L2
conda run -n quant python python/test_clustering_vs_faiss.py \
  --configs 2000x32x8 --seeds 42 --niter 5 --nredo 1 --same-init \
  --max-points-per-centroid 1000000
ctest --test-dir build --output-on-failure
```
