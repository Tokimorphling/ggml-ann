#pragma once

#include <ggml-ann/GGMLCompute.h>

namespace gann::detail {

constexpr size_t kGraphSlackBytes = 64 * 1024;

struct Candidate {
    float score = 0.0f;
    idx_t index = -1;
};

idx_t         next_capacity(idx_t current, idx_t required);
bool          profiling_enabled();
int           env_int(const char* name, int default_value);
int           default_cpu_scan_min_nq(MetricType metric);
int           cpu_scan_min_nq(MetricType metric);
bool          metal_streaming_enabled();
size_t        graph_ctx_size(size_t tensor_count, size_t graph_nodes);
ggml_context* make_graph_context(size_t tensor_count, size_t graph_nodes);
void          compute_squared_norms(const float* x, idx_t n, int d, float* out);
float         dot_product_f32(const float* a, const float* b, int d);
size_t        cpu_search_worker_count(idx_t nq);

void          min_heap_sift_up(float* scores, idx_t* indices, idx_t pos);
void min_heap_sift_down(float* scores, idx_t* indices, idx_t size, idx_t pos);
void max_heap_sift_up(float* scores, idx_t* indices, idx_t pos);
void max_heap_sift_down(float* scores, idx_t* indices, idx_t size, idx_t pos);

} // namespace gann::detail
