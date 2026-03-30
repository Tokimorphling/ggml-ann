#pragma once

#include <ggml-ann/GGMLCompute.h>

#include <vector>

#if defined(GANN_USE_ANE)
#include <ane_bridge.h>
#endif

namespace gann {

struct GGMLCompute::ANESearch {
    enum class Mode {
        NONE,
        STATIC_CONV,
        DYNAMIC_MATMUL,
    };

    struct TilePlan {
        idx_t                 offset = 0;
        idx_t                 count = 0;
        ANEKernelHandle*      kernel = nullptr;
        std::vector<float>    dynamic_input;
        std::vector<float>    dynamic_output;
        std::vector<_Float16> output;
    };

    struct Plan {
        Mode                          mode = Mode::NONE;
        idx_t                         seq_bucket = 0;
        idx_t                         tile_size = 0;
        std::vector<TilePlan>         tiles;
        std::vector<ANEKernelHandle*> owned_kernels;
    };

    explicit ANESearch(int d_);
    ~ANESearch();

    void  clear();
    bool  maybe_use(idx_t nq) const;
    bool  ensure_dynamic_plan(const float* database_ptr, idx_t nb_vectors);
    bool  ensure_static_plan(const float* database_ptr, idx_t nb_vectors);
    bool  ensure_plan(const float* database_ptr, idx_t nb_vectors);

    int   d;
    int   seq_bucket;
    int   oversample;
    idx_t preferred_tile;
    int   max_tiles;
    bool  dynamic_matmul = false;
    int   dynamic_max_tiles = 64;
    bool  enabled = false;

    const float*          database = nullptr;
    idx_t                 nb = 0;
    Plan                  plan;
    std::vector<_Float16> query_buffer;
    std::vector<float>    dynamic_query_buffer;
};

} // namespace gann
