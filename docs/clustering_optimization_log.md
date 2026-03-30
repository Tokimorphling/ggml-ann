# Clustering Optimization Log

Date: 2026-03-30

Task:
- Review newly merged `Clustering` implementation
- Fix correctness and API safety issues
- Make `ggml-ann` vs `Faiss` clustering benchmarks comparable

## Correctness Fixes

Issues fixed:
- Python bindings now validate row counts for:
  - `ClusteringInitialization.init_centroids(...)`
  - `kmeans_clustering(...)`
- `Clustering.centroids` is now an owner-backed NumPy property and also supports validated assignment from Python
- `train_encoded(...)` now fails fast when called with an external codec, because decode is not implemented in this tree
- `iteration_stats` and `time_search` no longer accumulate across redo runs
- Preloaded centroids are checked so `n_input_centroids <= k`

Result:
- `ctest --output-on-failure` passes
- `conda run -n quant python python/test_clustering.py` passes

## Major Optimization 1: Direct CPU Assignment Fast Path for `IndexFlatL2`

Problem:
- `Clustering` reused the generic `IndexFlat` flow for assignment
- Every iteration rebuilt the centroid index and then called a full search path:
  - `index.reset()`
  - `index.add(k, centroids)`
  - `index.search(nx, x, 1, ...)`
- This is the wrong abstraction for k-means assignment:
  - the database is tiny (`k` centroids)
  - only `top1` is needed
  - the assignment is repeated every iteration

Implementation:
- Added a `Clustering`-local fast path for:
  - `codec == nullptr`
  - `index` is `IndexFlatL2`
- Precompute query squared norms once
- Per iteration:
  - compute `X @ C^T` with `cblas_sgemm`
  - evaluate
    `||x-c||^2 = ||x||^2 + ||c||^2 - 2 * dot(x, c)`
  - take `argmin` directly
- Keep the generic index path as fallback for other index types

Why it works:
- It removes almost all framework overhead from the hot loop
- The clustering workload is dominated by repeated small-database top1 assignment, not by generic ANN search

## Major Benchmark Methodology Improvement: Strict `ggml-ann` vs `Faiss` Comparison

Problem:
- The earlier benchmark compared default runs from the two libraries
- That allowed differences in initialization, redo behavior, and stopping conditions to contaminate the result
- Timing was therefore real, but not strictly apples-to-apples

Implementation:
- Rewrote `python/test_clustering_vs_faiss.py`
- Added controls for:
  - identical dataset
  - identical initial centroids (`same_init`)
  - fixed `niter`
  - fixed `nredo`
  - multiple run seeds
- In strict mode:
  - `same_init=True`
  - `nredo=1`
  - `ggml-ann` disables early stopping
- Collected per-run and summary metrics:
  - total time
  - iterations
  - objective
  - full-dataset clustering error
  - time per iteration

Command used:

```bash
conda run -n quant python python/test_clustering_vs_faiss.py \
  --configs 5000x64x16,10000x128x32 \
  --seeds 42,123,456 \
  --niter 25 \
  --nredo 1 \
  --same-init
```

Result file:
- `output/clustering_vs_faiss_20260330_001645.json`

Strict benchmark summary:

| Config | ggml-ann median (ms) | Faiss median (ms) | Speedup | Error Ratio |
|---|---:|---:|---:|---:|
| `n=5000, d=64, k=16` | 1.889 | 5.220 | 2.763x | 0.9998 |
| `n=10000, d=128, k=32` | 7.103 | 12.347 | 1.738x | 1.0000 |

Interpretation:
- Once initialization and stopping are aligned, the new `IndexFlatL2` assignment fast path is consistently faster than Faiss CPU on these benchmark points
- Final clustering quality is effectively identical at this precision
- The earlier “sometimes much faster, sometimes much worse” pattern was largely a benchmark comparability issue

## Current Conclusion

- The biggest clustering regression was architectural, not numerical:
  - generic ANN search infrastructure was used in the inner loop where a direct assignment kernel was needed
- A CPU `sgemm + argmin` path fixes that mismatch
- For this workload, pursuing Metal before fixing assignment structure would have been the wrong order

## Wider Strict Sweep

To remove subsampling from the comparison, I added `--max-points-per-centroid` to the benchmark script and ran:

```bash
conda run -n quant python python/test_clustering_vs_faiss.py \
  --configs 2000x32x8,5000x64x16,10000x64x32,10000x128x32,20000x128x64,50000x128x64 \
  --seeds 42,123,456 \
  --niter 25 \
  --nredo 1 \
  --max-points-per-centroid 1000000 \
  --same-init
```

Result file:
- `output/clustering_vs_faiss_20260330_001931.json`

Median summary:

| Config | ggml-ann median (ms) | Faiss median (ms) | Speedup | Error Ratio |
|---|---:|---:|---:|---:|
| `n=2000, d=32, k=8` | 0.818 | 2.383 | 2.915x | 1.0000 |
| `n=5000, d=64, k=16` | 2.604 | 5.355 | 2.057x | 1.0000 |
| `n=10000, d=64, k=32` | 7.521 | 11.536 | 1.534x | 1.0000 |
| `n=10000, d=128, k=32` | 9.996 | 14.685 | 1.469x | 1.0000 |
| `n=20000, d=128, k=64` | 23.983 | 31.462 | 1.312x | 1.0000 |
| `n=50000, d=128, k=64` | 69.245 | 86.211 | 1.245x | 1.0000 |

Observation:
- The speedup shrinks as `n`, `d`, and `k` grow, which is expected once raw assignment compute starts to dominate and framework overhead matters less
- Even in the larger tested cases, the direct assignment path remains faster than Faiss CPU
- Final full-dataset clustering error stays effectively identical

## Code Cleanup and Layout

To make the clustering path easier to maintain after the optimization work, I split the former monolithic `src/Clustering.cpp` into:

- `src/clustering/ClusteringInternal.h`
- `src/clustering/ClusteringCommon.cpp`
- `src/clustering/ClusteringTrain.cpp`
- `src/clustering/ClusteringVariants.cpp`

What moved where:
- shared helpers and CPU assignment kernel:
  - `ClusteringCommon.cpp`
- main k-means training loop and convenience API:
  - `ClusteringTrain.cpp`
- `Clustering1D` and progressive-dimension variants:
  - `ClusteringVariants.cpp`

I also regrouped `src/CMakeLists.txt` source lists into:
- index sources
- runtime sources
- clustering sources

Why:
- The optimized `IndexFlatL2` assignment path is now isolated from the 1D/progressive variants
- The training loop no longer shares a file with all helper kernels and special-case variants
- Future work on clustering and future work on search backends now have a cleaner boundary

Validation after refactor:
- `cmake --build build -j8 --target ggml_ann test_clustering`
- `ctest --test-dir build --output-on-failure`
- `conda run -n quant python python/test_clustering.py`
- strict clustering benchmark rerun:
  - `output/clustering_vs_faiss_20260330_002617.json`

The strict benchmark remained consistent after the refactor, so the layout change did not regress clustering behavior or performance.
