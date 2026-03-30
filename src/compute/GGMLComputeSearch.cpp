/// @file GGMLComputeSearch.cpp
/// @brief Public exact-search entrypoints built on GGML and fast paths.

#include "GGMLComputeInternal.h"

#include <algorithm>
#include <cstdio>

namespace gann {

void GGMLCompute::knn_inner_product(
        const float* queries,
        idx_t        nq,
        idx_t        k,
        float*       distances,
        idx_t*       labels) {
    if (nq == 0 || nb_ == 0 || !t_db_) {
        return;
    }
    GANN_THROW_IF_NOT(host_database_ != nullptr);

    std::fill_n(distances, nq * k, 0.0f);
    std::fill_n(labels, nq * k, idx_t{-1});

    const idx_t k_eff = std::min(k, nb_);
    if (k_eff == 0) {
        return;
    }

    if (try_metal_streaming_search(queries, nq, k_eff, distances, labels)) {
        return;
    }
    if (try_cpu_blocked_search(queries, nq, k_eff, distances, labels)) {
        return;
    }
    if (try_ane_search(queries, nq, k_eff, distances, labels)) {
        return;
    }

    const int64_t t0 = ggml_time_us();
    ensure_search_plan(MetricType::METRIC_INNER_PRODUCT, nq, k_eff);
    const int64_t t1 = ggml_time_us();

    auto&         ctx = GGMLContext::get_default();
    ggml_backend_tensor_set(
            search_plan_.t_q, queries, 0, sizeof(float) * d_ * nq);
    const int64_t t2 = ggml_time_us();

    const auto    status =
            ggml_backend_sched_graph_compute(ctx.sched(), search_plan_.graph);
    GANN_THROW_IF_NOT(status == GGML_STATUS_SUCCESS);
    const int64_t t3 = ggml_time_us();

    host_topk_indices_.resize(static_cast<size_t>(nq * k_eff));
    ggml_backend_tensor_get(
            search_plan_.t_topk_indices,
            host_topk_indices_.data(),
            0,
            sizeof(int32_t) * nq * k_eff);
    const int64_t t4 = ggml_time_us();

#pragma omp parallel for
    for (idx_t q = 0; q < nq; ++q) {
        float*       out_distances = distances + q * k;
        idx_t*       out_labels = labels + q * k;

        const float* query_vec = queries + q * d_;

        for (idx_t i = 0; i < k_eff; ++i) {
            const idx_t  global_idx = host_topk_indices_[q * k_eff + i];
            const float* db_vec = host_database_ + global_idx * d_;

            out_distances[i] = detail::dot_product_f32(query_vec, db_vec, d_);
            out_labels[i] = global_idx;
        }
    }
    const int64_t t5 = ggml_time_us();

    if (detail::profiling_enabled()) {
        std::fprintf(
                stderr,
                "[GGMLCompute] search_ip nq=%lld k=%lld total=%.3f ms plan=%.3f ms "
                "upload_q=%.3f ms compute=%.3f ms download=%.3f ms reorder=%.3f ms\n",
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
        const float* queries,
        idx_t        nq,
        idx_t        k,
        float*       distances,
        idx_t*       labels) {
    if (nq == 0 || nb_ == 0 || !t_db_) {
        return;
    }
    GANN_THROW_IF_NOT(host_database_ != nullptr);

    std::fill_n(distances, nq * k, 0.0f);
    std::fill_n(labels, nq * k, idx_t{-1});

    const idx_t k_eff = std::min(k, nb_);
    if (k_eff == 0) {
        return;
    }

    const int64_t t0 = ggml_time_us();
    host_query_norms_.resize(static_cast<size_t>(nq));
    detail::compute_squared_norms(queries, nq, d_, host_query_norms_.data());
    const int64_t t1 = ggml_time_us();

    if (try_metal_streaming_search(queries, nq, k_eff, distances, labels)) {
        return;
    }
    if (try_cpu_blocked_search(queries, nq, k_eff, distances, labels)) {
        return;
    }
    if (try_ane_search(queries, nq, k_eff, distances, labels)) {
        return;
    }

    ensure_search_plan(MetricType::METRIC_L2, nq, k_eff);
    const int64_t t2 = ggml_time_us();

    auto&         ctx = GGMLContext::get_default();
    ggml_backend_tensor_set(
            search_plan_.t_q, queries, 0, sizeof(float) * d_ * nq);
    ggml_backend_tensor_set(
            search_plan_.t_q_sq,
            host_query_norms_.data(),
            0,
            sizeof(float) * nq);
    const int64_t t3 = ggml_time_us();

    const auto    status =
            ggml_backend_sched_graph_compute(ctx.sched(), search_plan_.graph);
    GANN_THROW_IF_NOT(status == GGML_STATUS_SUCCESS);
    const int64_t t4 = ggml_time_us();

    host_topk_indices_.resize(static_cast<size_t>(nq * k_eff));
    ggml_backend_tensor_get(
            search_plan_.t_topk_indices,
            host_topk_indices_.data(),
            0,
            sizeof(int32_t) * nq * k_eff);
    const int64_t t5 = ggml_time_us();

#pragma omp parallel for
    for (idx_t q = 0; q < nq; ++q) {
        float*       out_distances = distances + q * k;
        idx_t*       out_labels = labels + q * k;

        const float* query_vec = queries + q * d_;
        const float  query_norm = host_query_norms_[q];

        for (idx_t i = 0; i < k_eff; ++i) {
            const idx_t  global_idx = host_topk_indices_[q * k_eff + i];
            const float* db_vec = host_database_ + global_idx * d_;

            const float  ip = detail::dot_product_f32(query_vec, db_vec, d_);
            const float  l2 =
                    query_norm + host_database_norms_[global_idx] - 2.0f * ip;
            out_distances[i] = std::max(0.0f, l2);
            out_labels[i] = global_idx;
        }
    }
    const int64_t t6 = ggml_time_us();

    if (detail::profiling_enabled()) {
        std::fprintf(
                stderr,
                "[GGMLCompute] search_l2 nq=%lld k=%lld total=%.3f ms plan=%.3f ms host_norms=%.3f "
                "ms upload=%.3f ms compute=%.3f ms download=%.3f ms reorder=%.3f ms\n",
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
