/// @file GGMLComputeCommon.cpp
/// @brief Shared helpers, backend context lifecycle, and GGML plan management.

#include "GGMLComputeInternal.h"

#include <ggml-alloc.h>

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace gann {

namespace detail {

idx_t next_capacity(idx_t current, idx_t required) {
    idx_t cap = current > 0 ? current : idx_t{1024};
    while (cap < required) {
        GANN_THROW_IF_NOT(cap <= std::numeric_limits<idx_t>::max() / 2);
        cap *= 2;
    }
    return cap;
}

bool profiling_enabled() {
    return std::getenv("GANN_PROFILE") != nullptr;
}

int env_int(const char* name, int default_value) {
    const char* raw = std::getenv(name);
    if (!raw || *raw == '\0') {
        return default_value;
    }

    char*      end = nullptr;
    const long value = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0') {
        return default_value;
    }
    return static_cast<int>(value);
}

int default_cpu_scan_min_nq(MetricType metric) {
    (void)metric;
    return 10;
}

int cpu_scan_min_nq(MetricType metric) {
    const int fallback = default_cpu_scan_min_nq(metric);
    if (std::getenv("GANN_CPU_SCAN_MIN_NQ") != nullptr) {
        return std::max(0, env_int("GANN_CPU_SCAN_MIN_NQ", fallback));
    }

    const char* metric_env = metric == MetricType::METRIC_INNER_PRODUCT
            ? "GANN_CPU_SCAN_MIN_NQ_IP"
            : "GANN_CPU_SCAN_MIN_NQ_L2";
    return std::max(0, env_int(metric_env, fallback));
}

bool metal_streaming_enabled() {
    return env_int("GANN_ENABLE_METAL_STREAMING", 0) != 0;
}

size_t graph_ctx_size(size_t tensor_count, size_t graph_nodes) {
    return ggml_tensor_overhead() * tensor_count +
            ggml_graph_overhead_custom(graph_nodes, false) + kGraphSlackBytes;
}

ggml_context* make_graph_context(size_t tensor_count, size_t graph_nodes) {
    ggml_init_params params = {
            .mem_size = graph_ctx_size(tensor_count, graph_nodes),
            .mem_buffer = nullptr,
            .no_alloc = true,
    };

    ggml_context* ctx = ggml_init(params);
    GANN_THROW_IF_NOT(ctx != nullptr);
    return ctx;
}

void        compute_squared_norms(const float* x, idx_t n, int d, float* out) {
#pragma omp parallel for if (n > 32)
    for (idx_t i = 0; i < n; ++i) {
        const float* row = x + i * d;
        float        acc = 0.0f;
        for (int j = 0; j < d; ++j) {
            acc += row[j] * row[j];
        }
        out[i] = acc;
    }
}

float dot_product_f32(const float* a, const float* b, int d) {
#if defined(__ARM_NEON)
    int         j = 0;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);

    for (; j + 15 < d; j += 16) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + j + 0), vld1q_f32(b + j + 0));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + j + 4), vld1q_f32(b + j + 4));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a + j + 8), vld1q_f32(b + j + 8));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a + j + 12), vld1q_f32(b + j + 12));
    }

    float acc =
            vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
    for (; j < d; ++j) {
        acc += a[j] * b[j];
    }
    return acc;
#else
    float acc = 0.0f;
    for (int j = 0; j < d; ++j) {
        acc += a[j] * b[j];
    }
    return acc;
#endif
}

size_t cpu_search_worker_count(idx_t nq) {
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    return std::min<size_t>(static_cast<size_t>(std::max<idx_t>(1, nq)), hw);
}

void min_heap_sift_up(float* scores, idx_t* indices, idx_t pos) {
    while (pos > 0) {
        const idx_t parent = (pos - 1) / 2;
        if (scores[parent] <= scores[pos]) {
            break;
        }
        std::swap(scores[parent], scores[pos]);
        std::swap(indices[parent], indices[pos]);
        pos = parent;
    }
}

void min_heap_sift_down(float* scores, idx_t* indices, idx_t size, idx_t pos) {
    while (true) {
        idx_t       best = pos;
        const idx_t left = pos * 2 + 1;
        const idx_t right = left + 1;
        if (left < size && scores[left] < scores[best]) {
            best = left;
        }
        if (right < size && scores[right] < scores[best]) {
            best = right;
        }
        if (best == pos) {
            break;
        }
        std::swap(scores[best], scores[pos]);
        std::swap(indices[best], indices[pos]);
        pos = best;
    }
}

void max_heap_sift_up(float* scores, idx_t* indices, idx_t pos) {
    while (pos > 0) {
        const idx_t parent = (pos - 1) / 2;
        if (scores[parent] >= scores[pos]) {
            break;
        }
        std::swap(scores[parent], scores[pos]);
        std::swap(indices[parent], indices[pos]);
        pos = parent;
    }
}

void max_heap_sift_down(float* scores, idx_t* indices, idx_t size, idx_t pos) {
    while (true) {
        idx_t       best = pos;
        const idx_t left = pos * 2 + 1;
        const idx_t right = left + 1;
        if (left < size && scores[left] > scores[best]) {
            best = left;
        }
        if (right < size && scores[right] > scores[best]) {
            best = right;
        }
        if (best == pos) {
            break;
        }
        std::swap(scores[best], scores[pos]);
        std::swap(indices[best], indices[pos]);
        pos = best;
    }
}

} // namespace detail

GGMLContext::GGMLContext() {
    backend_ = ggml_backend_init_best();
    if (!backend_) {
        backend_ = ggml_backend_init_by_type(
                GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    }
    GANN_THROW_IF_NOT(backend_ != nullptr);

    if (ggml_backend_dev_type(ggml_backend_get_device(backend_)) !=
        GGML_BACKEND_DEVICE_TYPE_CPU) {
        cpu_backend_ = ggml_backend_init_by_type(
                GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        GANN_THROW_IF_NOT(cpu_backend_ != nullptr);
        backends_ = {backend_, cpu_backend_};
    } else {
        cpu_backend_ = backend_;
        backends_ = {backend_};
    }

    n_backends_ = static_cast<int>(backends_.size());

    sched_ = ggml_backend_sched_new(
            backends_.data(),
            nullptr,
            n_backends_,
            GGML_DEFAULT_GRAPH_SIZE,
            false,
            true);
    GANN_THROW_IF_NOT(sched_ != nullptr);
}

GGMLContext::~GGMLContext() {
    if (sched_) {
        ggml_backend_sched_free(sched_);
    }

    if (backend_ && backend_ != cpu_backend_) {
        ggml_backend_free(backend_);
    }

    if (cpu_backend_) {
        ggml_backend_free(cpu_backend_);
    }
}

GGMLContext& GGMLContext::get_default() {
    static GGMLContext instance;
    return instance;
}

const char* GGMLContext::backend_name() const {
    return ggml_backend_name(backend_);
}

GGMLCompute::GGMLCompute(int d, MetricType metric) : d_(d), metric_(metric) {}

GGMLCompute::~GGMLCompute() {
    clear_ane_search();
    clear_search_plan();
    clear_database_views();

    if (buffer_db_) {
        ggml_backend_buffer_free(buffer_db_);
        buffer_db_ = nullptr;
    }

    if (ctx_db_) {
        ggml_free(ctx_db_);
        ctx_db_ = nullptr;
    }
}

void GGMLCompute::clear_search_plan() {
    if (!search_plan_.ctx) {
        return;
    }

    ggml_backend_sched_reset(GGMLContext::get_default().sched());
    ggml_free(search_plan_.ctx);
    search_plan_ = {};
}

void GGMLCompute::clear_database_views() {
    if (ctx_db_view_) {
        ggml_free(ctx_db_view_);
        ctx_db_view_ = nullptr;
    }

    t_db_ = nullptr;
    t_db_sq_trans_ = nullptr;
}

void GGMLCompute::rebuild_database_views() {
    clear_database_views();

    if (nb_ == 0 || t_db_storage_ == nullptr) {
        return;
    }

    ctx_db_view_ = detail::make_graph_context(
            metric_ == MetricType::METRIC_L2 ? 4 : 2, 4);

    t_db_ = ggml_view_2d(
            ctx_db_view_, t_db_storage_, d_, nb_, t_db_storage_->nb[1], 0);
    ggml_set_name(t_db_, "database");
    GANN_THROW_IF_NOT(ggml_backend_view_init(t_db_) == GGML_STATUS_SUCCESS);

    if (metric_ == MetricType::METRIC_L2) {
        GANN_THROW_IF_NOT(t_db_sq_storage_ != nullptr);
        t_db_sq_trans_ = ggml_view_2d(
                ctx_db_view_,
                t_db_sq_storage_,
                nb_,
                1,
                t_db_sq_storage_->nb[1],
                0);
        ggml_set_name(t_db_sq_trans_, "database_norms");
        GANN_THROW_IF_NOT(
                ggml_backend_view_init(t_db_sq_trans_) == GGML_STATUS_SUCCESS);
    }
}

void GGMLCompute::reserve_database(idx_t required_nb) {
    if (required_nb <= capacity_ && buffer_db_ != nullptr) {
        return;
    }

    clear_database_views();

    if (buffer_db_) {
        ggml_backend_buffer_free(buffer_db_);
        buffer_db_ = nullptr;
    }

    if (ctx_db_) {
        ggml_free(ctx_db_);
        ctx_db_ = nullptr;
    }

    capacity_ = detail::next_capacity(capacity_, required_nb);

    auto& ctx = GGMLContext::get_default();
    ctx_db_ = detail::make_graph_context(
            metric_ == MetricType::METRIC_L2 ? 4 : 2, 8);

    t_db_storage_ = ggml_new_tensor_2d(ctx_db_, GGML_TYPE_F32, d_, capacity_);
    ggml_set_name(t_db_storage_, "database_storage");

    t_db_sq_storage_ = nullptr;
    if (metric_ == MetricType::METRIC_L2) {
        t_db_sq_storage_ =
                ggml_new_tensor_2d(ctx_db_, GGML_TYPE_F32, capacity_, 1);
        ggml_set_name(t_db_sq_storage_, "database_norms_storage");
    }

    buffer_db_ = ggml_backend_alloc_ctx_tensors(ctx_db_, ctx.backend_);
    GANN_THROW_IF_NOT(buffer_db_ != nullptr);
    ggml_backend_buffer_set_usage(
            buffer_db_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
}

void GGMLCompute::ensure_search_plan(MetricType metric, idx_t nq, idx_t k) {
    GANN_THROW_IF_NOT(k >= 0);
    GANN_THROW_IF_NOT(k <= std::numeric_limits<int>::max());

    if (search_plan_.ctx && search_plan_.metric == metric &&
        search_plan_.nq == nq && search_plan_.k == k) {
        return;
    }

    const int64_t t0 = ggml_time_us();
    clear_search_plan();

    auto&      ctx = GGMLContext::get_default();
    SearchPlan plan;
    plan.metric = metric;
    plan.nq = nq;
    plan.k = k;
    plan.ctx = detail::make_graph_context(32, 64);

    ggml_context* gctx = plan.ctx;

    plan.t_q = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, d_, nq);
    ggml_set_name(plan.t_q, "queries");
    ggml_set_input(plan.t_q);

    if (metric == MetricType::METRIC_L2) {
        plan.t_q_sq = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 1, nq);
        ggml_set_name(plan.t_q_sq, "query_norms");
        ggml_set_input(plan.t_q_sq);
    }

    ggml_tensor* t_ip = ggml_mul_mat(gctx, t_db_, plan.t_q);
    ggml_set_name(t_ip, "ip_matrix");

    if (metric == MetricType::METRIC_INNER_PRODUCT) {
        plan.t_scores = t_ip;
    } else {
        GANN_THROW_IF_NOT(t_db_sq_trans_ != nullptr);
        ggml_tensor* t_ip_scaled = ggml_scale(gctx, t_ip, -2.0f);
        ggml_tensor* t_l2_pt1 = ggml_add(gctx, t_ip_scaled, t_db_sq_trans_);
        plan.t_scores = ggml_add(gctx, t_l2_pt1, plan.t_q_sq);
        ggml_set_name(plan.t_scores, "l2_matrix");
    }

    if (metric == MetricType::METRIC_L2) {
        plan.t_scores = ggml_scale(gctx, plan.t_scores, -1.0f);
        ggml_set_name(plan.t_scores, "l2_matrix_neg");
    }

    plan.t_topk_indices = ggml_top_k(gctx, plan.t_scores, k);
    ggml_set_name(plan.t_topk_indices, "topk_indices");

    ggml_tensor* t_flat_indices =
            ggml_view_1d(gctx, plan.t_topk_indices, k * nq, 0);
    plan.t_topk_db = ggml_get_rows(gctx, t_db_, t_flat_indices);
    ggml_set_name(plan.t_topk_db, "topk_db");

    ggml_set_output(plan.t_topk_indices);
    ggml_set_output(plan.t_topk_db);

    plan.graph = ggml_new_graph_custom(gctx, 64, false);
    ggml_build_forward_expand(plan.graph, plan.t_topk_indices);
    ggml_build_forward_expand(plan.graph, plan.t_topk_db);

    ggml_backend_sched_reset(ctx.sched());
    const bool alloc_ok =
            ggml_backend_sched_alloc_graph(ctx.sched(), plan.graph);
    GANN_THROW_IF_NOT(alloc_ok);

    search_plan_ = plan;

    if (detail::profiling_enabled()) {
        const char* metric_name =
                metric == MetricType::METRIC_INNER_PRODUCT ? "IP" : "L2";
        std::fprintf(
                stderr,
                "[GGMLCompute] build_search_plan metric=%s nq=%lld k=%lld took %.3f ms\n",
                metric_name,
                static_cast<long long>(nq),
                static_cast<long long>(k),
                (ggml_time_us() - t0) / 1000.0);
    }
}

void GGMLCompute::set_database(const float* database, idx_t nb) {
    const int64_t t0 = ggml_time_us();
    clear_search_plan();
    clear_ane_search();
    const idx_t prev_nb = nb_;
    host_database_ = database;

    if (nb == 0) {
        nb_ = 0;
        host_database_norms_.clear();
        clear_database_views();
        return;
    }

    const bool full_reupload =
            buffer_db_ == nullptr || nb < prev_nb || nb > capacity_;
    reserve_database(nb);

    const idx_t  upload_from = full_reupload ? 0 : prev_nb;
    const idx_t  upload_count = nb - upload_from;
    const size_t db_row_bytes = t_db_storage_->nb[1];

    if (upload_count > 0) {
        ggml_backend_tensor_set(
                t_db_storage_,
                database + upload_from * d_,
                static_cast<size_t>(upload_from) * db_row_bytes,
                static_cast<size_t>(upload_count) * db_row_bytes);
    }
    const int64_t t1 = ggml_time_us();

    int64_t       t2 = t1;
    int64_t       t3 = t1;
    if (metric_ == MetricType::METRIC_L2 && upload_count > 0) {
        std::vector<float> db_sq(static_cast<size_t>(upload_count));
        detail::compute_squared_norms(
                database + upload_from * d_, upload_count, d_, db_sq.data());
        if (host_database_norms_.size() < static_cast<size_t>(nb)) {
            host_database_norms_.resize(static_cast<size_t>(nb));
        }
        std::copy(
                db_sq.begin(),
                db_sq.end(),
                host_database_norms_.begin() + upload_from);
        t2 = ggml_time_us();
        ggml_backend_tensor_set(
                t_db_sq_storage_,
                db_sq.data(),
                static_cast<size_t>(upload_from) * sizeof(float),
                static_cast<size_t>(upload_count) * sizeof(float));
        t3 = ggml_time_us();
    }

    nb_ = nb;
    if (metric_ == MetricType::METRIC_L2) {
        host_database_norms_.resize(static_cast<size_t>(nb_));
    }
    rebuild_database_views();

    if (detail::profiling_enabled()) {
        std::fprintf(
                stderr,
                "[GGMLCompute] set_database nb=%lld cap=%lld d=%d metric=%s mode=%s "
                "total=%.3f ms upload_db=%.3f ms host_norms=%.3f ms upload_norms=%.3f ms\n",
                static_cast<long long>(nb_),
                static_cast<long long>(capacity_),
                d_,
                metric_ == MetricType::METRIC_INNER_PRODUCT ? "IP" : "L2",
                full_reupload ? "rebuild" : "append",
                (t3 - t0) / 1000.0,
                (t1 - t0) / 1000.0,
                (t2 - t1) / 1000.0,
                (t3 - t2) / 1000.0);
    }
}

} // namespace gann
