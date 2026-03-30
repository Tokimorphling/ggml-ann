#include "ANEHybridInternal.h"

#include "../compute/GGMLComputeInternal.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace gann {

#if defined(GANN_USE_ANE)
namespace {

std::string build_conv_mil(int d, int oc, int seq_bucket) {
    std::string mil;
    mil += "program(1.3)\n";
    mil += "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
           "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
           "{\"coremltools-version\", \"9.0\"}})]\n";
    mil += "{\n";
    mil += "    func main<ios18>(tensor<fp16, [1, " + std::to_string(d) +
            ", 1, " + std::to_string(seq_bucket) + "]> x) {\n";
    mil += "        tensor<fp16, [" + std::to_string(oc) + ", " +
            std::to_string(d) +
            ", 1, 1]> W = const()[name = string(\"W\"), val = tensor<fp16, [" +
            std::to_string(oc) + ", " + std::to_string(d) +
            ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = "
            "uint64(64)))];\n";
    mil += "        string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n";
    mil += "        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, "
           "[2]>([1, 1])];\n";
    mil += "        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, "
           "[4]>([0, 0, 0, 0])];\n";
    mil += "        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, "
           "[2]>([1, 1])];\n";
    mil += "        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n";
    mil += "        tensor<fp16, [1, " + std::to_string(oc) + ", 1, " +
            std::to_string(seq_bucket) +
            "]> y = conv(dilations = dl, groups = gr, pad = pd, "
            "pad_type = pt, strides = st, weight = W, x = x)[name = string(\"cv\")];\n";
    mil += "    } -> (y);\n";
    mil += "}\n";
    return mil;
}

std::string build_dynamic_matmul_mil(int d, int oc, int seq_bucket) {
    const int   sp_total = seq_bucket + oc;
    std::string mil;
    mil += "program(1.3)\n";
    mil += "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
           "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
           "{\"coremltools-version\", \"9.0\"}})]\n";
    mil += "{\n";
    mil += "    func main<ios18>(tensor<fp32, [1, " + std::to_string(d) +
            ", 1, " + std::to_string(sp_total) + "]> x) {\n";
    mil += "        string to16 = const()[name = string(\"to16\"), val = string(\"fp16\")];\n";
    mil += "        tensor<fp16, [1, " + std::to_string(d) + ", 1, " +
            std::to_string(sp_total) +
            "]> xh = cast(dtype = to16, x = x)[name = string(\"cin\")];\n";
    mil += "        tensor<int32, [4]> ba = const()[name = string(\"ba\"), val = tensor<int32, "
           "[4]>([0, 0, 0, 0])];\n";
    mil += "        tensor<int32, [4]> sa = const()[name = string(\"sa\"), val = tensor<int32, "
           "[4]>([1, " +
            std::to_string(d) + ", 1, " + std::to_string(seq_bucket) + "])];\n";
    mil += "        tensor<fp16, [1, " + std::to_string(d) + ", 1, " +
            std::to_string(seq_bucket) +
            "]> act = slice_by_size(x = xh, begin = ba, size = sa)[name = string(\"act\")];\n";
    mil += "        tensor<int32, [4]> bw = const()[name = string(\"bw\"), val = tensor<int32, "
           "[4]>([0, 0, 0, " +
            std::to_string(seq_bucket) + "])];\n";
    mil += "        tensor<int32, [4]> sw = const()[name = string(\"sw\"), val = tensor<int32, "
           "[4]>([1, " +
            std::to_string(d) + ", 1, " + std::to_string(oc) + "])];\n";
    mil += "        tensor<fp16, [1, " + std::to_string(d) + ", 1, " +
            std::to_string(oc) +
            "]> wt = slice_by_size(x = xh, begin = bw, size = sw)[name = string(\"wt\")];\n";
    mil += "        tensor<int32, [4]> ra = const()[name = string(\"ra\"), val = tensor<int32, "
           "[4]>([1, 1, " +
            std::to_string(d) + ", " + std::to_string(seq_bucket) + "])];\n";
    mil += "        tensor<fp16, [1, 1, " + std::to_string(d) + ", " +
            std::to_string(seq_bucket) +
            "]> a2 = reshape(shape = ra, x = act)[name = string(\"a2\")];\n";
    mil += "        tensor<int32, [4]> pm = const()[name = string(\"pm\"), val = tensor<int32, "
           "[4]>([0, 1, 3, 2])];\n";
    mil += "        tensor<fp16, [1, 1, " + std::to_string(seq_bucket) + ", " +
            std::to_string(d) +
            "]> a3 = transpose(perm = pm, x = a2)[name = string(\"a3\")];\n";
    mil += "        tensor<int32, [4]> rw = const()[name = string(\"rw\"), val = tensor<int32, "
           "[4]>([1, 1, " +
            std::to_string(d) + ", " + std::to_string(oc) + "])];\n";
    mil += "        tensor<fp16, [1, 1, " + std::to_string(d) + ", " +
            std::to_string(oc) +
            "]> W = reshape(shape = rw, x = wt)[name = string(\"W\")];\n";
    mil += "        bool bF = const()[name = string(\"bF\"), val = bool(false)];\n";
    mil += "        tensor<fp16, [1, 1, " + std::to_string(seq_bucket) + ", " +
            std::to_string(oc) +
            "]> yh = matmul(transpose_x = bF, transpose_y = bF, x = a3, y = W)[name = "
            "string(\"mm\")];\n";
    mil += "        tensor<fp16, [1, 1, " + std::to_string(oc) + ", " +
            std::to_string(seq_bucket) +
            "]> yt = transpose(perm = pm, x = yh)[name = string(\"yt\")];\n";
    mil += "        tensor<int32, [4]> ro = const()[name = string(\"ro\"), val = tensor<int32, "
           "[4]>([1, " +
            std::to_string(oc) + ", 1, " + std::to_string(seq_bucket) +
            "])];\n";
    mil += "        tensor<fp16, [1, " + std::to_string(oc) + ", 1, " +
            std::to_string(seq_bucket) +
            "]> yr = reshape(shape = ro, x = yt)[name = string(\"yr\")];\n";
    mil += "        string to32 = const()[name = string(\"to32\"), val = string(\"fp32\")];\n";
    mil += "        tensor<fp32, [1, " + std::to_string(oc) + ", 1, " +
            std::to_string(seq_bucket) +
            "]> y = cast(dtype = to32, x = yr)[name = string(\"cout\")];\n";
    mil += "    } -> (y);\n";
    mil += "}\n";
    return mil;
}

template <typename T>
void fill_dynamic_weight_template(
        const float*    database_ptr,
        idx_t           count,
        int             d,
        int             seq_bucket,
        std::vector<T>& out) {
    const int sp_total = seq_bucket + static_cast<int>(count);
    out.assign(static_cast<size_t>(d) * sp_total, static_cast<T>(0));
    for (idx_t i = 0; i < count; ++i) {
        const float* row = database_ptr + i * d;
        for (int j = 0; j < d; ++j) {
            out[static_cast<size_t>(j) * sp_total + seq_bucket + i] =
                    static_cast<T>(row[j]);
        }
    }
}

} // namespace

GGMLCompute::ANESearch::ANESearch(int d_)
        : d(d_),
          seq_bucket(std::max(1, detail::env_int("GANN_ANE_SEQ_BUCKET", 16))),
          oversample(std::max(1, detail::env_int("GANN_ANE_OVERSAMPLE", 4))),
          preferred_tile(
                  std::max<idx_t>(256, detail::env_int("GANN_ANE_TILE", 8192))),
          max_tiles(std::max(1, detail::env_int("GANN_ANE_MAX_TILES", 16))),
          dynamic_matmul(detail::env_int("GANN_ANE_DYNAMIC_MATMUL", 0) != 0),
          dynamic_max_tiles(std::max(
                  1,
                  detail::env_int("GANN_ANE_DYNAMIC_MAX_TILES", 64))) {
    const bool requested = detail::env_int("GANN_ENABLE_ANE", 0) != 0;
    const bool disabled = std::getenv("GANN_DISABLE_ANE") != nullptr;
    enabled = requested && !disabled && ane_bridge_init() == 0;
    if (detail::profiling_enabled() && requested) {
        std::fprintf(
                stderr,
                "[ANESearch] init enabled=%d seq_bucket=%d oversample=%d preferred_tile=%lld "
                "max_tiles=%d dynamic=%d dynamic_max_tiles=%d\n",
                enabled ? 1 : 0,
                seq_bucket,
                oversample,
                static_cast<long long>(preferred_tile),
                max_tiles,
                dynamic_matmul ? 1 : 0,
                dynamic_max_tiles);
    }
}

GGMLCompute::ANESearch::~ANESearch() {
    clear();
}

void GGMLCompute::ANESearch::clear() {
    for (ANEKernelHandle* kernel : plan.owned_kernels) {
        if (kernel) {
            ane_bridge_free(kernel);
        }
    }
    plan = {};
    database = nullptr;
    nb = 0;
}

bool GGMLCompute::ANESearch::maybe_use(idx_t nq) const {
    return enabled && nq > 0 && nq <= seq_bucket;
}

bool GGMLCompute::ANESearch::ensure_dynamic_plan(
        const float* database_ptr,
        idx_t        nb_vectors) {
    std::vector<idx_t> tile_sizes;
    const auto         push_tile = [&tile_sizes](idx_t tile) {
        if (tile <= 0) {
            return;
        }
        if (std::find(tile_sizes.begin(), tile_sizes.end(), tile) ==
            tile_sizes.end()) {
            tile_sizes.push_back(tile);
        }
    };

    push_tile(preferred_tile);
    push_tile(16384);
    push_tile(8192);
    push_tile(4096);
    push_tile(2048);
    push_tile(1024);
    push_tile(512);

    for (const idx_t tile_size : tile_sizes) {
        const idx_t tiles_needed = (nb_vectors + tile_size - 1) / tile_size;
        if (tiles_needed > dynamic_max_tiles) {
            if (detail::profiling_enabled()) {
                std::fprintf(
                        stderr,
                        "[ANESearch] dynamic skip tile_size=%lld tiles=%lld > "
                        "dynamic_max_tiles=%d\n",
                        static_cast<long long>(tile_size),
                        static_cast<long long>(tiles_needed),
                        dynamic_max_tiles);
            }
            continue;
        }

        Plan candidate;
        candidate.mode = Mode::DYNAMIC_MATMUL;
        candidate.seq_bucket = seq_bucket;
        candidate.tile_size = tile_size;

        const std::string full_mil = build_dynamic_matmul_mil(
                d, static_cast<int>(tile_size), seq_bucket);
        const size_t full_input_bytes = static_cast<size_t>(d) *
                (candidate.seq_bucket + tile_size) * sizeof(float);
        const size_t full_output_bytes = static_cast<size_t>(tile_size) *
                candidate.seq_bucket * sizeof(float);
        ANEKernelHandle* full_kernel = ane_bridge_compile(
                full_mil.c_str(),
                full_mil.size(),
                nullptr,
                0,
                1,
                &full_input_bytes,
                1,
                &full_output_bytes);
        if (!full_kernel) {
            if (detail::profiling_enabled()) {
                std::fprintf(
                        stderr,
                        "[ANESearch] dynamic compile failed tile_size=%lld\n",
                        static_cast<long long>(tile_size));
            }
            continue;
        }
        candidate.owned_kernels.push_back(full_kernel);

        ANEKernelHandle* tail_kernel = full_kernel;
        const idx_t      tail_count = nb_vectors % tile_size;
        if (tail_count > 0) {
            const std::string tail_mil = build_dynamic_matmul_mil(
                    d, static_cast<int>(tail_count), seq_bucket);
            const size_t tail_input_bytes = static_cast<size_t>(d) *
                    (candidate.seq_bucket + tail_count) * sizeof(float);
            const size_t tail_output_bytes = static_cast<size_t>(tail_count) *
                    candidate.seq_bucket * sizeof(float);
            tail_kernel = ane_bridge_compile(
                    tail_mil.c_str(),
                    tail_mil.size(),
                    nullptr,
                    0,
                    1,
                    &tail_input_bytes,
                    1,
                    &tail_output_bytes);
            if (!tail_kernel) {
                if (detail::profiling_enabled()) {
                    std::fprintf(
                            stderr,
                            "[ANESearch] dynamic tail compile failed tile_size=%lld tail=%lld\n",
                            static_cast<long long>(tile_size),
                            static_cast<long long>(tail_count));
                }
                for (ANEKernelHandle* kernel : candidate.owned_kernels) {
                    ane_bridge_free(kernel);
                }
                continue;
            }
            candidate.owned_kernels.push_back(tail_kernel);
        }

        for (idx_t offset = 0; offset < nb_vectors; offset += tile_size) {
            const idx_t count = std::min(tile_size, nb_vectors - offset);
            TilePlan    tile;
            tile.offset = offset;
            tile.count = count;
            tile.kernel = count == tile_size ? full_kernel : tail_kernel;
            fill_dynamic_weight_template(
                    database_ptr + offset * d,
                    count,
                    d,
                    candidate.seq_bucket,
                    tile.dynamic_input);
            tile.dynamic_output.resize(
                    static_cast<size_t>(count) * candidate.seq_bucket);
            candidate.tiles.push_back(std::move(tile));
        }

        plan = std::move(candidate);
        if (detail::profiling_enabled()) {
            std::fprintf(
                    stderr,
                    "[ANESearch] dynamic enabled seq_bucket=%lld tile_size=%lld tiles=%zu\n",
                    static_cast<long long>(plan.seq_bucket),
                    static_cast<long long>(plan.tile_size),
                    plan.tiles.size());
        }
        return true;
    }

    return false;
}

bool GGMLCompute::ANESearch::ensure_static_plan(
        const float* database_ptr,
        idx_t        nb_vectors) {
    std::vector<idx_t> tile_sizes;
    const auto         push_tile = [&tile_sizes](idx_t tile) {
        if (tile <= 0) {
            return;
        }
        if (std::find(tile_sizes.begin(), tile_sizes.end(), tile) ==
            tile_sizes.end()) {
            tile_sizes.push_back(tile);
        }
    };

    push_tile(preferred_tile);
    push_tile(8192);
    push_tile(4096);
    push_tile(2048);
    push_tile(1024);

    for (const idx_t tile_size : tile_sizes) {
        const idx_t tiles_needed = (nb_vectors + tile_size - 1) / tile_size;
        if (tiles_needed > max_tiles) {
            if (detail::profiling_enabled()) {
                std::fprintf(
                        stderr,
                        "[ANESearch] skip tile_size=%lld tiles=%lld > max_tiles=%d\n",
                        static_cast<long long>(tile_size),
                        static_cast<long long>(tiles_needed),
                        max_tiles);
            }
            continue;
        }

        Plan candidate;
        candidate.mode = Mode::STATIC_CONV;
        candidate.seq_bucket = seq_bucket;
        candidate.tile_size = tile_size;

        bool ok = true;
        for (idx_t offset = 0; offset < nb_vectors; offset += tile_size) {
            const idx_t       count = std::min(tile_size, nb_vectors - offset);
            const std::string mil =
                    build_conv_mil(d, static_cast<int>(count), seq_bucket);

            size_t   weight_len = 0;
            uint8_t* weight_blob = ane_bridge_build_weight_blob(
                    database_ptr + offset * d,
                    static_cast<int>(count),
                    d,
                    &weight_len);
            GANN_THROW_IF_NOT(weight_blob != nullptr);

            const size_t input_bytes = static_cast<size_t>(d) *
                    candidate.seq_bucket * sizeof(_Float16);
            const size_t output_bytes = static_cast<size_t>(count) *
                    candidate.seq_bucket * sizeof(_Float16);
            ANEKernelHandle* kernel = ane_bridge_compile(
                    mil.c_str(),
                    mil.size(),
                    weight_blob,
                    weight_len,
                    1,
                    &input_bytes,
                    1,
                    &output_bytes);
            std::free(weight_blob);

            if (!kernel) {
                if (detail::profiling_enabled()) {
                    std::fprintf(
                            stderr,
                            "[ANESearch] compile failed tile_size=%lld offset=%lld count=%lld\n",
                            static_cast<long long>(tile_size),
                            static_cast<long long>(offset),
                            static_cast<long long>(count));
                }
                ok = false;
                break;
            }

            TilePlan tile;
            tile.offset = offset;
            tile.count = count;
            tile.kernel = kernel;
            tile.output.resize(
                    static_cast<size_t>(count) * candidate.seq_bucket);
            candidate.tiles.push_back(std::move(tile));
            candidate.owned_kernels.push_back(kernel);
        }

        if (ok) {
            plan = std::move(candidate);
            if (detail::profiling_enabled()) {
                std::fprintf(
                        stderr,
                        "[ANESearch] static enabled seq_bucket=%lld tile_size=%lld tiles=%zu\n",
                        static_cast<long long>(plan.seq_bucket),
                        static_cast<long long>(plan.tile_size),
                        plan.tiles.size());
            }
            return true;
        }

        for (ANEKernelHandle* kernel : candidate.owned_kernels) {
            if (kernel) {
                ane_bridge_free(kernel);
            }
        }
    }

    return false;
}

bool GGMLCompute::ANESearch::ensure_plan(
        const float* database_ptr,
        idx_t        nb_vectors) {
    if (!enabled) {
        if (detail::profiling_enabled()) {
            std::fprintf(stderr, "[ANESearch] runtime unavailable\n");
        }
        return false;
    }

    if (database == database_ptr && nb == nb_vectors && !plan.tiles.empty()) {
        return true;
    }

    clear();
    database = database_ptr;
    nb = nb_vectors;

    if (dynamic_matmul && ensure_dynamic_plan(database_ptr, nb_vectors)) {
        return true;
    }
    if (ensure_static_plan(database_ptr, nb_vectors)) {
        return true;
    }

    if (detail::profiling_enabled()) {
        std::fprintf(stderr, "[ANESearch] no viable plan\n");
    }
    enabled = false;
    return false;
}

#else

GGMLCompute::ANESearch::ANESearch(int d_)
        : d(d_),
          seq_bucket(1),
          oversample(1),
          preferred_tile(0),
          max_tiles(0) {}

GGMLCompute::ANESearch::~ANESearch() = default;

void GGMLCompute::ANESearch::clear() {}

bool GGMLCompute::ANESearch::maybe_use(idx_t) const {
    return false;
}

bool GGMLCompute::ANESearch::ensure_dynamic_plan(const float*, idx_t) {
    return false;
}

bool GGMLCompute::ANESearch::ensure_static_plan(const float*, idx_t) {
    return false;
}

bool GGMLCompute::ANESearch::ensure_plan(const float*, idx_t) {
    return false;
}

#endif

} // namespace gann
