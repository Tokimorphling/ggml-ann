# IndexFlat Optimization Log

Date: 2026-03-29

Task:
- Reference `thirdparties/ANE`
- Try to introduce ANE to accelerate `ggml-ann` `IndexFlat`
- Keep iterating against `conda run -n quant python python/benchmark_sweep.py`

## Baseline Understanding

Initial `IndexFlat` search path:
- Store the full database in host memory and GGML backend memory
- Use GGML/Metal to compute the score matrix and `top_k`
- Download both `top_k` indices and `top_k` database vectors back to CPU
- Recompute exact IP/L2 on CPU from the downloaded vectors

Observed issues from profiling:
- `download` and CPU `reorder` were significant
- Large-batch `top_k` on the GGML/Metal path could become the dominant cost

## Major Optimization 1: Stop Downloading Candidate Vectors

Idea:
- `IndexFlat` already owns the full host-side database
- We only need candidate indices from the device
- Exact rerank can read vectors directly from host memory instead of downloading `top_k` vectors

Implementation:
- `GGMLCompute::set_database()` now keeps a pointer to the host database
- CPU exact rerank reads `host_database_ + idx * d`
- Removed the host-side `top_k` vector download buffer

Result:
- Eliminated the large GPU-to-CPU candidate-vector transfer
- Reduced post-search `download` cost substantially

Note:
- I reintroduced the `topk_db` node into the GGML graph later, but only as a scheduler-placement hint.
- It is no longer downloaded to the host.

## Major Optimization 2: Reuse Precomputed Database Norms for L2

Idea:
- L2 rerank does not need to recompute `sum((q - d)^2)` elementwise every time
- We already compute database squared norms during `add`

Implementation:
- Persist host-side database norms in `host_database_norms_`
- Use:
  `||q-d||^2 = ||q||^2 + ||d||^2 - 2 * dot(q, d)`

Result:
- Simplified the L2 exact rerank path
- Removed redundant per-element diff/multiply work

## Major Optimization 3: Explicit SIMD-Friendly Exact Rerank

Idea:
- Exact rerank is still hot after removing downloads
- Dot-product style kernels should be explicit and predictable on Apple Silicon

Implementation:
- Added NEON-friendly dot helpers for exact rerank
- Kept scalar fallback for non-NEON builds

Result:
- Kept the exact rerank path simple and architecture-aware
- This was not the final dominant win, but it cleaned up the hot loop

## Major Optimization 4: Fix Python Module Resolution for Benchmarking

Problem:
- `python/benchmark_sweep.py` used `sys.path.append(...)`
- In practice, the `quant` environment could load an older compiled module instead of the fresh local build

Implementation:
- Switched Python entrypoints to `sys.path.insert(0, ...)`
- Ensured `build/python` is searched before site-packages

Files updated:
- `python/benchmark_sweep.py`
- `python/benchmark.py`
- `python/test_ggml_ann.py`

Result:
- Benchmark now measures the code in the current workspace, not a stale extension module

## Major Optimization 5: Experimental ANE Backend

Idea:
- Use `thirdparties/ANE/bridge/ane_bridge.m`
- Compile static 1x1 conv kernels on ANE, one tile of database rows per kernel
- Use ANE as a candidate generator for small batches

Implementation:
- Added optional ANE bridge integration to the build
- Added experimental ANE hybrid search path in `src/ANEHybrid.cc`
- Runtime is opt-in:
  - `GANN_ENABLE_ANE=1`
  - `GANN_ANE_TILE=...`
  - `GANN_ANE_SEQ_BUCKET=...`
  - `GANN_ANE_MAX_TILES=...`

What worked:
- Small toy/demo-scale databases could compile and run
- The MIL was made valid by matching the `thirdparties/ANE` weight blob offset convention (`offset = uint64(64)`)

What failed on the target-scale workload (`d=512`, `nb=500k`):
- Large tile sizes (`16384`, `8192`, `4096`) compiled but failed at eval time on the first tile
- Smaller tile sizes increased compile/load pressure and hit ANE program load failures
- The per-tile static-kernel approach is not stable enough for the target benchmark scale on this M4 setup

Conclusion:
- ANE support remains in-tree as an experimental, opt-in backend
- It is intentionally not part of the default hot path for the `500k` benchmark
- This preserves the research outcome without regressing the stable production path

## Major Optimization 6: Large-Batch CPU Blocked Scan

Problem:
- For large `nq`, the GGML/Metal `top_k` path regressed badly
- Profiling showed very large `compute` time in the GGML graph for big batches

Idea:
- For large `nq`, use host-side blocked GEMM + top-k instead of GGML/Metal `top_k`
- This keeps memory bounded and uses Accelerate well

Implementation:
- Added `try_cpu_blocked_search()` in `GGMLCompute`
- For `nq >= GANN_CPU_SCAN_MIN_NQ` (default `64`):
  - scan the database in blocks (default `4096`)
  - use `cblas_sgemm` to compute exact IP scores for each block
  - maintain exact top-k heaps per query
  - derive exact L2 from query norms + database norms + dot products

Config:
- `GANN_CPU_SCAN_MIN_NQ`
- `GANN_CPU_SCAN_BLOCK`

Reasoning:
- Small batches still favor GGML/Metal
- Large batches favor predictable blocked BLAS on CPU over the current GGML/Metal `top_k` path

## Major Optimization 7: Skip Wasted GGML Plan Build on CPU L2 Path

Problem:
- The first blocked-CPU implementation for L2 still built a full GGML search plan before returning through the CPU path
- On `nq=1000`, that wasted roughly another `250+ ms`

Implementation:
- Moved L2 query-norm computation ahead of the backend decision
- Try CPU / ANE first
- Build the GGML plan only if the search really falls back to the GGML path

Result:
- Removed a pure control-flow regression on the large-batch L2 path
- Large-batch L2 moved from roughly `~1.17 s` down to `~0.75 s` before the next optimization

## Major Optimization 8: Parallel Flat-Heap Top-k Merge

Problem:
- After moving to blocked GEMM, the new bottleneck became host-side top-k maintenance
- Profiling showed the `select` stage still took roughly `280-360 ms`

Idea:
- Replace many `std::priority_queue` objects with flat contiguous heap storage
- Reuse the block score buffer
- Parallelize the per-query merge stage after each GEMM block

Implementation:
- Replaced `std::priority_queue` with custom fixed-size binary heaps in flat arrays
- Reused the `scores` buffer across blocks
- Used `dispatch_apply_f` to shard the per-query merge across CPU workers on Apple

Result:
- `select` time dropped from roughly `~280-360 ms` to `~65-71 ms`
- End-to-end large-batch search dropped to roughly:
  - IP `nq=1000`: `~443 ms`
  - L2 `nq=1000`: `~446 ms`

## Major Optimization 9: Retune the Blocked Path Defaults

Observation:
- Once merge overhead was compressed, `sgemm` became dominant again
- The previous default block size (`4096`) was no longer optimal

Implementation:
- Retuned the blocked scan and moved the default block size to `16384`
- Re-evaluated the cutoff and settled on:
  - default CPU blocked threshold: `nq >= 10`
  - metric-specific overrides still supported through env vars

Result:
- Mid/large batch performance improved further without sacrificing small-batch GGML wins
- This produced the best overall sweep result

## Major Optimization 10: Dynamic ANE Matmul Prototype

Problem:
- The original ANE static-conv route failed at target scale mainly because it needed one compiled kernel per database tile
- `thirdparties/ANE` already contains a dynamic matmul pattern where activations and weights are packed into the same IOSurface input

Idea:
- Reuse one dynamic matmul kernel per tile shape instead of baking weights into the model
- Prebuild a per-tile input template that already contains the database weight block
- For each search, overwrite only the query prefix in the IOSurface input and run ANE eval

Initial attempt:
- I first implemented the graph with fp16 input/output surfaces directly
- That version compiled, but every tile size tested (`256` up to `8192`) failed at `eval` time on the first tile

Fix:
- Switched the graph to match `thirdparties/ANE/training/test_dynamic_matmul.m` more closely:
  - fp32 IOSurface input
  - graph-internal cast to fp16
  - fp16 matmul body
  - cast back to fp32 at output

Implementation:
- Added a dynamic MIL generator in `src/ANEHybrid.cc`
- Added a separate dynamic-plan mode alongside the static-conv mode
- Added per-tile reusable packed input buffers for weight tiles
- Added runtime opt-in:
  - `GANN_ENABLE_ANE=1`
  - `GANN_ANE_DYNAMIC_MATMUL=1`

What worked:
- Dynamic ANE matmul now compiles and evaluates successfully
- Demo output matches the baseline output
- `ctest` passes with dynamic ANE enabled
- Small-batch correctness stayed strong:
  - `top1_match_rate = 1.0`
  - `avg_topk_overlap = 1.0` on the focused prototype benchmark

Focused benchmark:
- Data shape:
  - `d=512`
  - `nb=500000`
  - `k=100`
  - `nq in {1, 5, 10}`
- Result file:
  - `output/benchmark_dynamic_matmul_20260329.json`

Prototype result vs current default small-batch path:

### Baseline vs Dynamic ANE

| Metric | nq | Baseline ggml-ann (ms) | Dynamic ANE (ms) |
|---|---:|---:|---:|
| IP | 1 | 16.313 | 73.710 |
| IP | 5 | 35.670 | 77.680 |
| IP | 10 | 32.828 | 82.961 |
| L2 | 1 | 14.074 | 73.567 |
| L2 | 5 | 36.861 | 77.540 |
| L2 | 10 | 33.388 | 81.738 |

Additional tuning:
- I swept:
  - `GANN_ANE_SEQ_BUCKET in {10, 16}`
  - `GANN_ANE_TILE in {4096, 8192, 16384, 32768}`
- Best observed dynamic result on this workload was still around:
  - IP `nq=10`: `~82.081 ms`
  - L2 `nq=10`: `~82.718 ms`
- That is still materially slower than the current default path at roughly `~33 ms`

Conclusion:
- Dynamic ANE matmul is now technically viable in-tree
- But it is still not a win for the target `IndexFlat` workload
- The core issue is structural:
  - every search still rewrites the packed weight+query input for every tile
  - the workload still produces a full score field that must be merged for top-k
  - this removes most of the theoretical benefit of “not recompiling weights”
- Therefore dynamic ANE also remains experimental and opt-in only

Support fixes landed while doing this:
- `ggml-ann-lib` now links `Accelerate` explicitly so the blocked CPU GEMM path links correctly in demo/tests
- Python CMake now prefers local `pybind11`, and the build can use the `quant` environment cleanly without hanging on `FetchContent`

## Major Optimization 11: Experimental Metal Streaming Block Scan

Problem:
- Once the default large-batch path moved to blocked CPU GEMM, the obvious remaining question was whether Metal could recover the large-`nq` lead with a more streaming shape
- The naive full-graph Metal path is not competitive at large `nq`, but it also materializes a very large score field

Idea:
- Keep the search exact, but stream over database blocks:
  - `scores_block = mul_mat(db_block, queries)` on Metal
  - `top_k(scores_block, k_local)` on Metal
  - download only per-block top-k indices
  - exact-merge the candidates on CPU against the host database
- This avoids downloading the full `nq x nb` score matrix and keeps the host-side exactness guarantee

Implementation:
- Added an experimental `try_metal_streaming_search(...)` fast path in `GGMLCompute`
- The path is explicit opt-in only:
  - `GANN_ENABLE_METAL_STREAMING=1`
- Tunables:
  - `GANN_METAL_STREAMING_MIN_NQ`
  - `GANN_METAL_STREAMING_BLOCK`
  - `GANN_METAL_STREAMING_K_LOCAL`
- The implementation builds one reusable GGML graph per block shape and updates the database view offset per streamed block
- Per-block top-k indices are merged exactly on CPU using the host database and cached norms

Correctness:
- The path remained exact enough for the same benchmark validation criteria as the default implementation:
  - `top1_match_rate = 1.0`
  - `avg_topk_overlap ~= 1.0`
- This is expected because each block only drops candidates outside that block's own top-k, which cannot be part of the global top-k

Focused benchmark:
- Commands:
```bash
GANN_ENABLE_METAL_STREAMING=1 GANN_PROFILE=1 \
  conda run -n quant python python/benchmark_sweep.py --repeats 1 --nqs 1000 --metrics IP

GANN_ENABLE_METAL_STREAMING=1 GANN_PROFILE=1 \
  conda run -n quant python python/benchmark_sweep.py --repeats 1 --nqs 1000 --metrics L2
```
- Result file from the first focused run:
  - `output/benchmark_20260329_212819.json`

IP block sweep at `nq=1000`, `k=100`:

| Block | Faiss (ms) | Metal streaming (ms) |
|---:|-----------:|---------------------:|
| 4096 | 416.873 | 1535.645 |
| 8192 | 430.987 | 1443.799 |
| 16384 | 414.845 | 1399.257 |
| 32768 | 425.253 | 1455.880 |
| 65536 | 427.454 | 1436.970 |

Additional L2 spot check:

| Metric | Block | Faiss (ms) | Metal streaming (ms) |
|---|---:|-----------:|---------------------:|
| L2 | 16384 | 487.145 | 2218.292 |

What the profiling showed:
- Allocation and upload costs were not the main issue after warm-up
- The dominant cost stayed inside GGML/Metal compute itself:
  - IP at `block=16384`: `compute ~= 1363 ms`
  - L2 at `block=16384`: `compute ~= 1895 ms`
- Download cost was tiny, which means the idea of only downloading per-block top-k did work
- The failure is instead that the current GGML/Metal combination of:
  - `mul_mat`
  - score postprocessing for L2
  - `top_k` implemented through argsort-style kernels
  is simply too expensive for this exact-search workload

Conclusion:
- The experimental Metal streaming path is technically functional and correctness is good
- It is not performance-competitive with the current blocked CPU exact path on this workload
- Therefore it remains experimental and opt-in only, and should not replace the large-batch CPU path
- If Metal is revisited again, the direction should be:
  - a different device-side top-k primitive
  - or a candidate-generation design that avoids full per-block exact scoring
  rather than more tuning of this exact `mul_mat + top_k` composition

## Major Optimization 12: Experimental Metal Device-Side Top-k First Pass

Problem:
- The previous streaming-Metal experiment showed that the bottleneck was not host/device transfer
- The dominant time was still inside Metal compute, and `GGML_OP_TOP_K` currently reuses argsort-style kernels

Idea:
- Keep the existing merge path, but replace only the first pass of Metal `TOP_K`
- Instead of bitonic-sorting each full chunk, try a more selection-oriented kernel:
  - each thread scans a stripe of the chunk
  - sorts only its own small local list
  - one thread performs a k-way merge across the per-thread local lists
- This keeps the integration risk low:
  - no new GGML op
  - no change to CPU semantics
  - no change to the existing merge kernel

Implementation:
- Added an experimental env-gated Metal path:
  - `GGML_METAL_TOP_K_SELECT=1`
- Added a new first-pass Metal kernel:
  - `kernel_top_k_select_f32_i32_desc`
- Only used for:
  - `TOP_K`
  - `src=f32`
  - `dst=i32`
  - `k <= 128`
- All other cases still use the original argsort-based implementation

Focused benchmark:
- Command:
```bash
GGML_METAL_TOP_K_SELECT=1 \
GANN_ENABLE_METAL_STREAMING=1 \
GANN_PROFILE=1 \
GANN_METAL_STREAMING_BLOCK=16384 \
conda run -n quant python python/benchmark_sweep.py --repeats 1 --nqs 1000 --metrics IP
```
- Result file:
  - `output/benchmark_20260329_214452.json`

Observed result:
- `IP, nq=1000, k=100`
  - Faiss: `410.068 ms`
  - streaming Metal + original top-k: about `1399 ms`
  - streaming Metal + experimental device-side top-k first pass: `2791.430 ms`

Correctness:
- Validation stayed strong:
  - `top1_match_rate = 1.0`
  - `set_match_rate = 0.9950`
  - `avg_topk_overlap = 1.0`

Conclusion:
- This prototype did hit the intended new kernel, but it made the workload materially slower
- The likely reason is structural:
  - the first-pass selection kernel still contains too much serial work inside one thread
  - replacing only the top-k first pass is not enough if the selection implementation itself is weak
- The result is still useful:
  - it rules out a very simple “drop-in selection kernel” as the next default optimization
  - it points to the more promising direction:
    - either a much stronger parallel selection kernel
    - or a fused `mul_mat + top-k` design, so scores never exist as a generic full block tensor

## Major Optimization 13: Project-Local Metal Fused Block Top-k Prototype

Problem:
- After deciding to stop modifying `ggml` itself, the next reasonable experiment was a project-local fast path
- The goal was to keep `ggml` only as the backend/buffer owner and write an `IndexFlat`-specific Metal kernel in `ggml-ann`

Idea:
- Bypass `ggml_mul_mat + ggml_top_k` entirely for the large-batch streaming path
- For each database block:
  - read the GGML-managed Metal database buffer directly
  - run one custom Metal kernel that computes dot products and keeps per-query top-k inside the kernel
  - return only block-local top-k indices
  - keep the same host-side exact merge as before

Implementation:
- Added a project-local Objective-C++ path:
  - `src/MetalFusedTopK.mm`
- The kernel is opt-in only:
  - `GANN_ENABLE_METAL_FUSED_TOPK=1`
- Important constraint:
  - `ggml` was not modified for this experiment
  - the kernel uses `ggml` only to access the active Metal device and the uploaded database buffer

Focused benchmark:
- Command:
```bash
GANN_ENABLE_METAL_STREAMING=1 \
GANN_ENABLE_METAL_FUSED_TOPK=1 \
GANN_PROFILE=1 \
GANN_METAL_STREAMING_BLOCK=16384 \
conda run -n quant python python/benchmark_sweep.py --repeats 1 --nqs 1000 --metrics IP
```
- Result file:
  - `output/benchmark_20260329_232020.json`

Observed result:
- `IP, nq=1000, k=100`
  - Faiss: `416.319 ms`
  - current blocked CPU path: about `405 ms`
  - previous GGML-based Metal streaming path: about `1399 ms`
  - project-local fused Metal top-k prototype: `7427.564 ms`

Correctness:
- Validation remained good:
  - `top1_match_rate = 1.0`
  - `set_match_rate = 0.9950`
  - `avg_topk_overlap = 1.0`

Conclusion:
- This prototype confirms that the disappointing Metal result is not only a `ggml`-integration artifact
- A naive custom GPU kernel that fuses dot-product computation and top-k selection is still far slower than the current blocked CPU/BLAS path
- Therefore the main lesson is:
  - “matrix work should be faster on Metal” is not enough on its own
  - for exact flat search, the winning implementation must also be highly optimized at the kernel level
  - otherwise Apple CPU BLAS remains the better choice for this workload
- This was the point where additional low-level Metal experimentation stopped looking like a good return on effort for the exact `IndexFlat` target

## Final Benchmark

Command:
```bash
conda run -n quant python python/benchmark_sweep.py
```

Latest result file:
- `output/benchmark_20260329_210520.json`

Summary:

### Inner Product

| nq | Faiss (ms) | ggml-ann (ms) | Faiss / ggml-ann |
|---:|-----------:|--------------:|-----------------:|
| 1 | 20.593 | 24.788 | 0.831x |
| 5 | 44.431 | 32.377 | 1.372x |
| 10 | 83.366 | 32.413 | 2.572x |
| 100 | 82.231 | 68.653 | 1.198x |
| 200 | 118.317 | 104.946 | 1.127x |
| 500 | 229.219 | 219.480 | 1.044x |
| 1000 | 429.502 | 408.948 | 1.050x |

### L2

| nq | Faiss (ms) | ggml-ann (ms) | Faiss / ggml-ann |
|---:|-----------:|--------------:|-----------------:|
| 1 | 18.009 | 13.708 | 1.314x |
| 5 | 44.768 | 34.886 | 1.283x |
| 10 | 82.523 | 32.717 | 2.522x |
| 100 | 97.694 | 75.895 | 1.287x |
| 200 | 139.986 | 109.022 | 1.284x |
| 500 | 265.595 | 226.062 | 1.175x |
| 1000 | 489.131 | 424.545 | 1.152x |

## Verification

- Build: `cmake --build . -j8 --target ggml_ann`
- Tests: `ctest --output-on-failure` passed
- Dynamic ANE prototype:
  - demo output matched the baseline output
  - `ctest` also passed with:
    `GANN_ENABLE_ANE=1 GANN_ANE_DYNAMIC_MATMUL=1 GANN_CPU_SCAN_MIN_NQ=1000000`

## Final Assessment

What is retained as the stable default:
- Host-side exact rerank without downloading candidate vectors
- Host-side cached database norms for L2
- CPU blocked scan with flat heaps and parallel merge
- Small-batch GGML/Metal path
- Default blocked settings tuned around `block=16384`, `min_nq=10`

What is retained as experimental:
- ANE backend through `thirdparties/ANE`
- Explicit opt-in only
- Static-conv ANE is not stable for the target `500k` workload
- Dynamic-matmul ANE is stable now, but still slower than the current default path
- Metal streaming block scan is correct, but much slower than the current blocked CPU path
- Project-local fused Metal top-k prototype is also much slower than the current blocked CPU path

Recommended next ANE direction if revisiting:
- Do not use “one static conv kernel per database tile” for `500k` rows
- Do not expect dynamic full-database matmul to win unless the top-k/candidate-generation problem is also redesigned
- If ANE is revisited, target a smaller coarse candidate stage first, then exact rerank elsewhere

## Code Cleanup and Layout

After the search path stabilized, I split the large implementation files to make future maintenance less risky.

New layout:
- `src/compute/`
  - `GGMLComputeInternal.h`
  - `GGMLComputeCommon.cpp`
  - `GGMLComputeCpu.cpp`
  - `GGMLComputeStreaming.cpp`
  - `GGMLComputeSearch.cpp`
- `src/ane/`
  - `ANEHybridInternal.h`
  - `ANEHybridPlan.cpp`
  - `ANEHybridSearch.cpp`

Why:
- The default exact-search path is no longer mixed with ANE experiment code
- CPU blocked scan, Metal streaming, graph/database lifecycle, and public search entrypoints now live in separate translation units
- The ANE planning logic is separated from ANE search execution

Validation after refactor:
- `cmake --build build -j8 --target ggml_ann test_index_flat test_clustering`
- `ctest --test-dir build --output-on-failure`
- `conda run -n quant python python/test_ggml_ann.py`
- `conda run -n quant python python/test_clustering.py`
- Search benchmark spot-check:
  - `conda run -n quant python python/benchmark_sweep.py --repeats 1 --nqs 1,10,100,1000`
  - result file: `output/benchmark_20260330_003542.json`

Spot-check result after refactor:
- IP:
  - `nq=1`: `14.792 ms` vs Faiss `18.199 ms`
  - `nq=10`: `33.309 ms` vs `88.515 ms`
  - `nq=100`: `73.186 ms` vs `82.712 ms`
  - `nq=1000`: `402.693 ms` vs `428.142 ms`
- L2:
  - `nq=1`: `15.490 ms` vs Faiss `20.564 ms`
  - `nq=10`: `33.396 ms` vs `87.381 ms`
  - `nq=100`: `70.772 ms` vs `97.763 ms`
  - `nq=1000`: `442.782 ms` vs `484.849 ms`

Conclusion:
- The refactor did not regress the validated search behavior
- The main search code is now organized by responsibility rather than by “everything in one file”
