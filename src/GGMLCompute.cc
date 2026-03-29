/// @file GGMLCompute.cc
/// @brief GGML-backed compute implementation.

#include <ggml-ann/GGMLCompute.h>

#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>
#include <utility>

namespace gann {

namespace {

constexpr size_t kGraphSlackBytes = 64 * 1024;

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

size_t graph_ctx_size(size_t tensor_count, size_t graph_nodes) {
    return ggml_tensor_overhead() * tensor_count +
           ggml_graph_overhead_custom(graph_nodes, false) +
           kGraphSlackBytes;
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

void compute_squared_norms(const float* x, idx_t n, int d, float* out) {
    #pragma omp parallel for if(n > 32)
    for (idx_t i = 0; i < n; ++i) {
        const float* row = x + i * d;
        float acc = 0.0f;
        for (int j = 0; j < d; ++j) {
            acc += row[j] * row[j];
        }
        out[i] = acc;
    }
}

void sort_topk_row(float* distances, idx_t* labels, idx_t k, bool descending) {
    for (idx_t i = 1; i < k; ++i) {
        const float distance = distances[i];
        const idx_t label = labels[i];

        idx_t j = i;
        while (j > 0) {
            const bool out_of_order =
                descending ? (distances[j - 1] < distance) : (distances[j - 1] > distance);
            if (!out_of_order) {
                break;
            }

            distances[j] = distances[j - 1];
            labels[j] = labels[j - 1];
            --j;
        }

        distances[j] = distance;
        labels[j] = label;
    }
}

} // namespace

// ============================================================================
// GGMLContext — backend lifecycle management
// ============================================================================

GGMLContext::GGMLContext() {
    backend_ = ggml_backend_init_best();
    if (!backend_) {
        backend_ = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    }
    GANN_THROW_IF_NOT(backend_ != nullptr);

    if (ggml_backend_dev_type(ggml_backend_get_device(backend_)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        cpu_backend_ = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        GANN_THROW_IF_NOT(cpu_backend_ != nullptr);
        backends_ = {backend_, cpu_backend_};
    } else {
        cpu_backend_ = backend_;
        backends_ = {backend_};
    }

    n_backends_ = static_cast<int>(backends_.size());

    sched_ = ggml_backend_sched_new(
        backends_.data(),
        /* bufts = */ nullptr,
        n_backends_,
        GGML_DEFAULT_GRAPH_SIZE,
        /* parallel = */ false,
        /* op_offload = */ true
    );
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

// ============================================================================
// GGMLCompute
// ============================================================================

GGMLCompute::GGMLCompute(int d, MetricType metric) : d_(d), metric_(metric) {}

GGMLCompute::~GGMLCompute() {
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

    ctx_db_view_ = make_graph_context(metric_ == MetricType::METRIC_L2 ? 4 : 2, 4);

    t_db_ = ggml_view_2d(ctx_db_view_, t_db_storage_, d_, nb_, t_db_storage_->nb[1], 0);
    ggml_set_name(t_db_, "database");
    GANN_THROW_IF_NOT(ggml_backend_view_init(t_db_) == GGML_STATUS_SUCCESS);

    if (metric_ == MetricType::METRIC_L2) {
        GANN_THROW_IF_NOT(t_db_sq_storage_ != nullptr);
        t_db_sq_trans_ = ggml_view_2d(ctx_db_view_, t_db_sq_storage_, nb_, 1, t_db_sq_storage_->nb[1], 0);
        ggml_set_name(t_db_sq_trans_, "database_norms");
        GANN_THROW_IF_NOT(ggml_backend_view_init(t_db_sq_trans_) == GGML_STATUS_SUCCESS);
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

    capacity_ = next_capacity(capacity_, required_nb);

    auto& ctx = GGMLContext::get_default();
    ctx_db_ = make_graph_context(metric_ == MetricType::METRIC_L2 ? 4 : 2, 8);

    t_db_storage_ = ggml_new_tensor_2d(ctx_db_, GGML_TYPE_F32, d_, capacity_);
    ggml_set_name(t_db_storage_, "database_storage");

    t_db_sq_storage_ = nullptr;
    if (metric_ == MetricType::METRIC_L2) {
        t_db_sq_storage_ = ggml_new_tensor_2d(ctx_db_, GGML_TYPE_F32, capacity_, 1);
        ggml_set_name(t_db_sq_storage_, "database_norms_storage");
    }

    buffer_db_ = ggml_backend_alloc_ctx_tensors(ctx_db_, ctx.backend_);
    GANN_THROW_IF_NOT(buffer_db_ != nullptr);
    ggml_backend_buffer_set_usage(buffer_db_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
}

void GGMLCompute::ensure_search_plan(MetricType metric, idx_t nq, idx_t k) {
    GANN_THROW_IF_NOT(k >= 0);
    GANN_THROW_IF_NOT(k <= std::numeric_limits<int>::max());

    if (search_plan_.ctx &&
        search_plan_.metric == metric &&
        search_plan_.nq == nq &&
        search_plan_.k == k) {
        return;
    }

    const int64_t t0 = ggml_time_us();
    clear_search_plan();

    auto& ctx = GGMLContext::get_default();
    SearchPlan plan;
    plan.metric = metric;
    plan.nq = nq;
    plan.k = k;
    plan.ctx = make_graph_context(/* tensor_count = */ 16, /* graph_nodes = */ 32);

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

    ggml_set_output(plan.t_scores);

    plan.graph = ggml_new_graph_custom(gctx, /* size = */ 32, /* grads = */ false);
    ggml_build_forward_expand(plan.graph, plan.t_scores);

    ggml_backend_sched_reset(ctx.sched());
    const bool alloc_ok = ggml_backend_sched_alloc_graph(ctx.sched(), plan.graph);
    GANN_THROW_IF_NOT(alloc_ok);

    search_plan_ = plan;

    if (profiling_enabled()) {
        const char* metric_name = metric == MetricType::METRIC_INNER_PRODUCT ? "IP" : "L2";
        std::fprintf(stderr,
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
    const idx_t prev_nb = nb_;

    if (nb == 0) {
        nb_ = 0;
        clear_database_views();
        return;
    }

    const bool full_reupload = buffer_db_ == nullptr || nb < prev_nb || nb > capacity_;
    reserve_database(nb);

    const idx_t upload_from = full_reupload ? 0 : prev_nb;
    const idx_t upload_count = nb - upload_from;
    const size_t db_row_bytes = t_db_storage_->nb[1];

    if (upload_count > 0) {
        ggml_backend_tensor_set(
            t_db_storage_,
            database + upload_from * d_,
            static_cast<size_t>(upload_from) * db_row_bytes,
            static_cast<size_t>(upload_count) * db_row_bytes);
    }
    const int64_t t1 = ggml_time_us();

    int64_t t2 = t1;
    int64_t t3 = t1;
    if (metric_ == MetricType::METRIC_L2 && upload_count > 0) {
        std::vector<float> db_sq(static_cast<size_t>(upload_count));
        compute_squared_norms(database + upload_from * d_, upload_count, d_, db_sq.data());
        t2 = ggml_time_us();
        ggml_backend_tensor_set(
            t_db_sq_storage_,
            db_sq.data(),
            static_cast<size_t>(upload_from) * sizeof(float),
            static_cast<size_t>(upload_count) * sizeof(float));
        t3 = ggml_time_us();
    }

    nb_ = nb;
    rebuild_database_views();

    if (profiling_enabled()) {
        std::fprintf(stderr,
                "[GGMLCompute] set_database nb=%lld cap=%lld d=%d metric=%s mode=%s total=%.3f ms upload_db=%.3f ms host_norms=%.3f ms upload_norms=%.3f ms\n",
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

void GGMLCompute::knn_inner_product(
        const float* queries, idx_t nq,
        idx_t k,
        float* distances, idx_t* labels) {

    if (nq == 0 || nb_ == 0 || !t_db_) {
        return;
    }

    std::fill_n(distances, nq * k, 0.0f);
    std::fill_n(labels, nq * k, idx_t{-1});

    const idx_t k_eff = std::min(k, nb_);
    if (k_eff == 0) {
        return;
    }

    const int64_t t0 = ggml_time_us();
    ensure_search_plan(MetricType::METRIC_INNER_PRODUCT, nq, k_eff);
    const int64_t t1 = ggml_time_us();

    auto& ctx = GGMLContext::get_default();
    ggml_backend_tensor_set(search_plan_.t_q, queries, 0, sizeof(float) * d_ * nq);
    const int64_t t2 = ggml_time_us();

    const auto status = ggml_backend_sched_graph_compute(ctx.sched(), search_plan_.graph);
    GANN_THROW_IF_NOT(status == GGML_STATUS_SUCCESS);
    const int64_t t3 = ggml_time_us();

    host_scores_.resize(static_cast<size_t>(nq * nb_));
    ggml_backend_tensor_get(search_plan_.t_scores, host_scores_.data(), 0, sizeof(float) * nq * nb_);
    const int64_t t4 = ggml_time_us();

    #pragma omp parallel
    {
        std::vector<std::pair<float, idx_t>> heap;
        heap.reserve(k_eff);

        #pragma omp for
        for (idx_t q = 0; q < nq; ++q) {
            float* out_distances = distances + q * k;
            idx_t* out_labels = labels + q * k;

            const float* row_scores = host_scores_.data() + q * nb_;

            auto cmp = [](const std::pair<float, idx_t>& a, const std::pair<float, idx_t>& b) {
                return a.first > b.first;
            };

            heap.clear();
            for (idx_t i = 0; i < k_eff; ++i) {
                heap.push_back({row_scores[i], i});
            }
            std::make_heap(heap.begin(), heap.end(), cmp);
            
            float threshold = heap.front().first;

            for (idx_t i = k_eff; i < nb_; ++i) {
                if (row_scores[i] > threshold) {
                    std::pop_heap(heap.begin(), heap.end(), cmp);
                    heap.back() = {row_scores[i], i};
                    std::push_heap(heap.begin(), heap.end(), cmp);
                    threshold = heap.front().first;
                }
            }

            for (idx_t i = k_eff; i > 0; --i) {
                out_distances[i - 1] = heap.front().first;
                out_labels[i - 1] = heap.front().second;
                std::pop_heap(heap.begin(), heap.begin() + i, cmp);
            }
        }
    }
    const int64_t t5 = ggml_time_us();

    if (profiling_enabled()) {
        std::fprintf(stderr,
                "[GGMLCompute] search_ip nq=%lld k=%lld total=%.3f ms plan=%.3f ms upload_q=%.3f ms compute=%.3f ms download=%.3f ms reorder=%.3f ms\n",
                static_cast<long long>(nq),
                static_cast<long long>(k_eff),
                (t5 - t0) / 1000.0,
                (t1 - t0) / 1000.0,
                (t2 - t1) / 1000.0,
                (t3 - t2) / 1000.0,
                (t4 - t3) / 1000.0,
                (t5 - t4) / 1000.0);
    }
}

void GGMLCompute::knn_L2sqr(
        const float* queries, idx_t nq,
        idx_t k,
        float* distances, idx_t* labels) {

    if (nq == 0 || nb_ == 0 || !t_db_) {
        return;
    }

    std::fill_n(distances, nq * k, 0.0f);
    std::fill_n(labels, nq * k, idx_t{-1});

    const idx_t k_eff = std::min(k, nb_);
    if (k_eff == 0) {
        return;
    }

    const int64_t t0 = ggml_time_us();
    ensure_search_plan(MetricType::METRIC_L2, nq, k_eff);
    const int64_t t1 = ggml_time_us();

    host_query_norms_.resize(static_cast<size_t>(nq));
    compute_squared_norms(queries, nq, d_, host_query_norms_.data());
    const int64_t t2 = ggml_time_us();

    auto& ctx = GGMLContext::get_default();
    ggml_backend_tensor_set(search_plan_.t_q, queries, 0, sizeof(float) * d_ * nq);
    ggml_backend_tensor_set(search_plan_.t_q_sq, host_query_norms_.data(), 0, sizeof(float) * nq);
    const int64_t t3 = ggml_time_us();

    const auto status = ggml_backend_sched_graph_compute(ctx.sched(), search_plan_.graph);
    GANN_THROW_IF_NOT(status == GGML_STATUS_SUCCESS);
    const int64_t t4 = ggml_time_us();

    host_scores_.resize(static_cast<size_t>(nq * nb_));
    ggml_backend_tensor_get(search_plan_.t_scores, host_scores_.data(), 0, sizeof(float) * nq * nb_);
    const int64_t t5 = ggml_time_us();

    #pragma omp parallel
    {
        std::vector<std::pair<float, idx_t>> heap;
        heap.reserve(k_eff);

        #pragma omp for
        for (idx_t q = 0; q < nq; ++q) {
            float* out_distances = distances + q * k;
            idx_t* out_labels = labels + q * k;

            const float* row_scores = host_scores_.data() + q * nb_;

            auto cmp = [](const std::pair<float, idx_t>& a, const std::pair<float, idx_t>& b) {
                return a.first < b.first;
            };

            heap.clear();
            for (idx_t i = 0; i < k_eff; ++i) {
                heap.push_back({row_scores[i], i});
            }
            std::make_heap(heap.begin(), heap.end(), cmp);
            
            float threshold = heap.front().first;

            for (idx_t i = k_eff; i < nb_; ++i) {
                if (row_scores[i] < threshold) {
                    std::pop_heap(heap.begin(), heap.end(), cmp);
                    heap.back() = {row_scores[i], i};
                    std::push_heap(heap.begin(), heap.end(), cmp);
                    threshold = heap.front().first;
                }
            }

            for (idx_t i = k_eff; i > 0; --i) {
                out_distances[i - 1] = std::max(0.0f, heap.front().first);
                out_labels[i - 1] = heap.front().second;
                std::pop_heap(heap.begin(), heap.begin() + i, cmp);
            }
        }
    }
    const int64_t t6 = ggml_time_us();

    if (profiling_enabled()) {
        std::fprintf(stderr,
                "[GGMLCompute] search_l2 nq=%lld k=%lld total=%.3f ms plan=%.3f ms host_norms=%.3f ms upload=%.3f ms compute=%.3f ms download=%.3f ms reorder=%.3f ms\n",
                static_cast<long long>(nq),
                static_cast<long long>(k_eff),
                (t6 - t0) / 1000.0,
                (t1 - t0) / 1000.0,
                (t2 - t1) / 1000.0,
                (t3 - t2) / 1000.0,
                (t4 - t3) / 1000.0,
                (t5 - t4) / 1000.0,
                (t6 - t5) / 1000.0);
    }
}

} // namespace gann
