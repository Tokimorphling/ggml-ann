/// @file GGMLComputeStreaming.cpp
/// @brief Streaming Metal search path for large-batch queries.

#include "GGMLComputeInternal.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

namespace gann {

#if defined(__APPLE__)
namespace {

struct IPExactMergeShardContext {
    const int32_t* block_indices = nullptr;
    const float*   queries = nullptr;
    const float*   database = nullptr;
    idx_t          nq = 0;
    idx_t          k = 0;
    idx_t          k_local = 0;
    idx_t          count = 0;
    idx_t          offset = 0;
    idx_t          shard_queries = 0;
    int            d = 0;
    float*         heap_scores = nullptr;
    idx_t*         heap_indices = nullptr;
    idx_t*         heap_sizes = nullptr;
};

void ip_exact_merge_shard(void* raw, size_t shard_idx) {
    const auto& ctx = *static_cast<const IPExactMergeShardContext*>(raw);
    const idx_t q_begin = static_cast<idx_t>(shard_idx) * ctx.shard_queries;
    const idx_t q_end = std::min(ctx.nq, q_begin + ctx.shard_queries);
    for (idx_t q = q_begin; q < q_end; ++q) {
        const int32_t* row_indices_local = ctx.block_indices + q * ctx.k_local;
        const float*   query = ctx.queries + q * ctx.d;
        float*         row_scores = ctx.heap_scores + q * ctx.k;
        idx_t*         row_indices = ctx.heap_indices + q * ctx.k;
        idx_t&         heap_size = ctx.heap_sizes[q];
        for (idx_t i = 0; i < ctx.k_local; ++i) {
            const int32_t local_idx = row_indices_local[i];
            if (local_idx < 0 || local_idx >= ctx.count) {
                continue;
            }
            const idx_t global_idx = ctx.offset + static_cast<idx_t>(local_idx);
            const float exact_score = detail::dot_product_f32(
                    query, ctx.database + global_idx * ctx.d, ctx.d);
            if (heap_size < ctx.k) {
                row_scores[heap_size] = exact_score;
                row_indices[heap_size] = global_idx;
                detail::min_heap_sift_up(row_scores, row_indices, heap_size);
                ++heap_size;
            } else if (exact_score > row_scores[0]) {
                row_scores[0] = exact_score;
                row_indices[0] = global_idx;
                detail::min_heap_sift_down(
                        row_scores, row_indices, heap_size, 0);
            }
        }
    }
}

struct L2ExactMergeShardContext {
    const int32_t* block_indices = nullptr;
    const float*   queries = nullptr;
    const float*   query_norms = nullptr;
    const float*   database = nullptr;
    const float*   database_norms = nullptr;
    idx_t          nq = 0;
    idx_t          k = 0;
    idx_t          k_local = 0;
    idx_t          count = 0;
    idx_t          offset = 0;
    idx_t          shard_queries = 0;
    int            d = 0;
    float*         heap_scores = nullptr;
    idx_t*         heap_indices = nullptr;
    idx_t*         heap_sizes = nullptr;
};

void l2_exact_merge_shard(void* raw, size_t shard_idx) {
    const auto& ctx = *static_cast<const L2ExactMergeShardContext*>(raw);
    const idx_t q_begin = static_cast<idx_t>(shard_idx) * ctx.shard_queries;
    const idx_t q_end = std::min(ctx.nq, q_begin + ctx.shard_queries);
    for (idx_t q = q_begin; q < q_end; ++q) {
        const int32_t* row_indices_local = ctx.block_indices + q * ctx.k_local;
        const float*   query = ctx.queries + q * ctx.d;
        const float    query_norm = ctx.query_norms[q];
        float*         row_scores = ctx.heap_scores + q * ctx.k;
        idx_t*         row_indices = ctx.heap_indices + q * ctx.k;
        idx_t&         heap_size = ctx.heap_sizes[q];
        for (idx_t i = 0; i < ctx.k_local; ++i) {
            const int32_t local_idx = row_indices_local[i];
            if (local_idx < 0 || local_idx >= ctx.count) {
                continue;
            }
            const idx_t global_idx = ctx.offset + static_cast<idx_t>(local_idx);
            const float ip = detail::dot_product_f32(
                    query, ctx.database + global_idx * ctx.d, ctx.d);
            const float l2 = std::max(
                    0.0f,
                    query_norm + ctx.database_norms[global_idx] - 2.0f * ip);
            if (heap_size < ctx.k) {
                row_scores[heap_size] = l2;
                row_indices[heap_size] = global_idx;
                detail::max_heap_sift_up(row_scores, row_indices, heap_size);
                ++heap_size;
            } else if (l2 < row_scores[0]) {
                row_scores[0] = l2;
                row_indices[0] = global_idx;
                detail::max_heap_sift_down(
                        row_scores, row_indices, heap_size, 0);
            }
        }
    }
}

void set_view_offset(ggml_tensor* tensor, size_t offset) {
    GANN_THROW_IF_NOT(tensor != nullptr);
    GANN_THROW_IF_NOT(tensor->op == GGML_OP_VIEW);
    tensor->view_offs = offset;
    std::memcpy(tensor->op_params, &offset, sizeof(offset));
    if (tensor->view_src != nullptr && tensor->view_src->data != nullptr) {
        tensor->data = static_cast<char*>(tensor->view_src->data) + offset;
    }
}

} // namespace
#endif

bool GGMLCompute::try_metal_streaming_search(
        const float* queries,
        idx_t        nq,
        idx_t        k,
        float*       distances,
        idx_t*       labels) {
#if defined(__APPLE__)
    const bool enabled = detail::metal_streaming_enabled();
    auto&      ctx = GGMLContext::get_default();
    const bool is_metal = ctx.backend_ != nullptr &&
            ctx.cpu_backend_ != nullptr && ctx.backend_ != ctx.cpu_backend_;
    if (detail::profiling_enabled()) {
        std::fprintf(
                stderr,
                "[GGMLCompute] metal_streaming probe enabled=%d backend=%s is_metal=%d "
                "nq=%lld nb=%lld\n",
                enabled ? 1 : 0,
                ctx.backend_name(),
                is_metal ? 1 : 0,
                static_cast<long long>(nq),
                static_cast<long long>(nb_));
    }
    if (!enabled || !is_metal) {
        return false;
    }
    if (nq <= 0 || nb_ <= 0 || !host_database_ || !t_db_storage_) {
        return false;
    }

    const int min_nq =
            std::max(0, detail::env_int("GANN_METAL_STREAMING_MIN_NQ", 128));
    if (nq < min_nq) {
        return false;
    }

    const idx_t block_size = std::max<idx_t>(
            256, detail::env_int("GANN_METAL_STREAMING_BLOCK", 16384));
    const idx_t k_local_default = std::min(block_size, k);
    const idx_t k_local = std::max<idx_t>(
            k,
            std::min<idx_t>(
                    block_size,
                    detail::env_int(
                            "GANN_METAL_STREAMING_K_LOCAL",
                            static_cast<int>(k_local_default))));
    if (k_local <= 0) {
        return false;
    }
    if (metric_ == MetricType::METRIC_L2 &&
        (host_query_norms_.size() < static_cast<size_t>(nq) ||
         host_database_norms_.empty() || t_db_sq_storage_ == nullptr)) {
        return false;
    }

    struct BlockPlan {
        idx_t         count = 0;
        idx_t         k_local = 0;
        ggml_context* ctx = nullptr;
        ggml_cgraph*  graph = nullptr;
        ggml_tensor*  t_q = nullptr;
        ggml_tensor*  t_q_sq = nullptr;
        ggml_tensor*  t_db_block = nullptr;
        ggml_tensor*  t_db_sq_block = nullptr;
        ggml_tensor*  t_scores = nullptr;
        ggml_tensor*  t_topk_indices = nullptr;

        void          clear() {
            if (ctx) {
                ggml_free(ctx);
            }
            *this = {};
        }
    };

    auto build_plan = [&](idx_t count) {
        BlockPlan plan;
        plan.count = count;
        plan.k_local = std::min<idx_t>(count, k_local);
        plan.ctx = detail::make_graph_context(24, 48);
        ggml_context* gctx = plan.ctx;

        plan.t_q = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, d_, nq);
        ggml_set_name(plan.t_q, "stream_queries");
        ggml_set_input(plan.t_q);

        plan.t_db_block = ggml_view_2d(
                gctx, t_db_storage_, d_, count, t_db_storage_->nb[1], 0);
        ggml_set_name(plan.t_db_block, "stream_db_block");
        GANN_THROW_IF_NOT(
                ggml_backend_view_init(plan.t_db_block) == GGML_STATUS_SUCCESS);

        if (metric_ == MetricType::METRIC_L2) {
            plan.t_q_sq = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 1, nq);
            ggml_set_name(plan.t_q_sq, "stream_query_norms");
            ggml_set_input(plan.t_q_sq);

            plan.t_db_sq_block = ggml_view_2d(
                    gctx,
                    t_db_sq_storage_,
                    count,
                    1,
                    t_db_sq_storage_->nb[1],
                    0);
            ggml_set_name(plan.t_db_sq_block, "stream_db_norms_block");
            GANN_THROW_IF_NOT(
                    ggml_backend_view_init(plan.t_db_sq_block) ==
                    GGML_STATUS_SUCCESS);
        }

        ggml_tensor* t_ip = ggml_mul_mat(gctx, plan.t_db_block, plan.t_q);
        ggml_set_name(t_ip, "stream_ip_block");

        if (metric_ == MetricType::METRIC_INNER_PRODUCT) {
            plan.t_scores = t_ip;
        } else {
            ggml_tensor* t_ip_scaled = ggml_scale(gctx, t_ip, -2.0f);
            ggml_tensor* t_l2_pt1 =
                    ggml_add(gctx, t_ip_scaled, plan.t_db_sq_block);
            plan.t_scores = ggml_add(gctx, t_l2_pt1, plan.t_q_sq);
            ggml_set_name(plan.t_scores, "stream_l2_block");
            plan.t_scores = ggml_scale(gctx, plan.t_scores, -1.0f);
            ggml_set_name(plan.t_scores, "stream_l2_block_neg");
        }

        plan.t_topk_indices = ggml_top_k(
                gctx, plan.t_scores, static_cast<int32_t>(plan.k_local));
        ggml_set_name(plan.t_topk_indices, "stream_topk_indices");
        ggml_set_output(plan.t_topk_indices);

        plan.graph = ggml_new_graph_custom(gctx, 48, false);
        ggml_build_forward_expand(plan.graph, plan.t_topk_indices);
        return plan;
    };

    BlockPlan   full_plan = build_plan(std::min(block_size, nb_));
    BlockPlan   tail_plan;
    const idx_t tail_count = nb_ % block_size;
    if (tail_count > 0 && tail_count != full_plan.count) {
        tail_plan = build_plan(tail_count);
    }

    std::vector<float>   heap_scores(static_cast<size_t>(nq * k));
    std::vector<idx_t>   heap_indices(static_cast<size_t>(nq * k), idx_t{-1});
    std::vector<idx_t>   heap_sizes(static_cast<size_t>(nq), 0);
    std::vector<int32_t> block_indices(static_cast<size_t>(nq * k_local));
    const size_t         worker_count = detail::cpu_search_worker_count(nq);
    const idx_t          shard_queries = std::max<idx_t>(
            1,
            (nq + static_cast<idx_t>(worker_count) - 1) /
                    static_cast<idx_t>(worker_count));

    int64_t       total_alloc_us = 0;
    int64_t       total_upload_us = 0;
    int64_t       total_compute_us = 0;
    int64_t       total_download_us = 0;
    int64_t       total_merge_us = 0;
    const int64_t t0 = ggml_time_us();

    for (idx_t offset = 0; offset < nb_; offset += block_size) {
        const idx_t      count = std::min(block_size, nb_ - offset);
        const BlockPlan& plan =
                (count == full_plan.count) ? full_plan : tail_plan;
        GANN_THROW_IF_NOT(plan.ctx != nullptr);

        const size_t db_offset =
                static_cast<size_t>(offset) * t_db_storage_->nb[1];
        set_view_offset(plan.t_db_block, db_offset);
        if (metric_ == MetricType::METRIC_L2) {
            set_view_offset(
                    plan.t_db_sq_block,
                    static_cast<size_t>(offset) * sizeof(float));
        }

        const int64_t ta0 = ggml_time_us();
        ggml_backend_sched_reset(ctx.sched());
        const bool alloc_ok =
                ggml_backend_sched_alloc_graph(ctx.sched(), plan.graph);
        GANN_THROW_IF_NOT(alloc_ok);
        total_alloc_us += (ggml_time_us() - ta0);

        const int64_t tu0 = ggml_time_us();
        ggml_backend_tensor_set(plan.t_q, queries, 0, sizeof(float) * d_ * nq);
        if (metric_ == MetricType::METRIC_L2) {
            ggml_backend_tensor_set(
                    plan.t_q_sq,
                    host_query_norms_.data(),
                    0,
                    sizeof(float) * nq);
        }
        total_upload_us += (ggml_time_us() - tu0);

        const int64_t tc0 = ggml_time_us();
        const auto    status =
                ggml_backend_sched_graph_compute(ctx.sched(), plan.graph);
        GANN_THROW_IF_NOT(status == GGML_STATUS_SUCCESS);
        total_compute_us += (ggml_time_us() - tc0);

        const int64_t td0 = ggml_time_us();
        ggml_backend_tensor_get(
                plan.t_topk_indices,
                block_indices.data(),
                0,
                sizeof(int32_t) * nq * plan.k_local);
        total_download_us += (ggml_time_us() - td0);

        const int64_t tm0 = ggml_time_us();
        if (metric_ == MetricType::METRIC_INNER_PRODUCT) {
            IPExactMergeShardContext merge_ctx{
                    .block_indices = block_indices.data(),
                    .queries = queries,
                    .database = host_database_,
                    .nq = nq,
                    .k = k,
                    .k_local = plan.k_local,
                    .count = count,
                    .offset = offset,
                    .shard_queries = shard_queries,
                    .d = d_,
                    .heap_scores = heap_scores.data(),
                    .heap_indices = heap_indices.data(),
                    .heap_sizes = heap_sizes.data(),
            };
            dispatch_apply_f(
                    worker_count,
                    dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                    &merge_ctx,
                    ip_exact_merge_shard);
        } else {
            L2ExactMergeShardContext merge_ctx{
                    .block_indices = block_indices.data(),
                    .queries = queries,
                    .query_norms = host_query_norms_.data(),
                    .database = host_database_,
                    .database_norms = host_database_norms_.data(),
                    .nq = nq,
                    .k = k,
                    .k_local = plan.k_local,
                    .count = count,
                    .offset = offset,
                    .shard_queries = shard_queries,
                    .d = d_,
                    .heap_scores = heap_scores.data(),
                    .heap_indices = heap_indices.data(),
                    .heap_sizes = heap_sizes.data(),
            };
            dispatch_apply_f(
                    worker_count,
                    dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                    &merge_ctx,
                    l2_exact_merge_shard);
        }
        total_merge_us += (ggml_time_us() - tm0);
    }

    const int64_t tf0 = ggml_time_us();
    for (idx_t q = 0; q < nq; ++q) {
        std::vector<detail::Candidate> candidates;
        const idx_t                    heap_size = heap_sizes[q];
        candidates.reserve(static_cast<size_t>(heap_size));
        const float* row_scores = heap_scores.data() + q * k;
        const idx_t* row_indices = heap_indices.data() + q * k;
        for (idx_t i = 0; i < heap_size; ++i) {
            candidates.push_back({row_scores[i], row_indices[i]});
        }

        std::sort(
                candidates.begin(),
                candidates.end(),
                [this](const detail::Candidate& lhs,
                       const detail::Candidate& rhs) {
                    return metric_ == MetricType::METRIC_INNER_PRODUCT
                            ? lhs.score > rhs.score
                            : lhs.score < rhs.score;
                });

        const idx_t out_count = std::min<idx_t>(k, candidates.size());
        float*      out_distances = distances + q * k;
        idx_t*      out_labels = labels + q * k;
        for (idx_t i = 0; i < out_count; ++i) {
            out_distances[i] = candidates[i].score;
            out_labels[i] = candidates[i].index;
        }
    }
    total_merge_us += (ggml_time_us() - tf0);

    if (detail::profiling_enabled()) {
        std::fprintf(
                stderr,
                "[GGMLCompute] search_%s_metal_streaming nq=%lld k=%lld block=%lld total=%.3f ms "
                "alloc=%.3f ms upload=%.3f ms compute=%.3f ms download=%.3f ms merge=%.3f ms\n",
                metric_ == MetricType::METRIC_INNER_PRODUCT ? "ip" : "l2",
                static_cast<long long>(nq),
                static_cast<long long>(k),
                static_cast<long long>(block_size),
                (ggml_time_us() - t0) / 1000.0,
                total_alloc_us / 1000.0,
                total_upload_us / 1000.0,
                total_compute_us / 1000.0,
                total_download_us / 1000.0,
                total_merge_us / 1000.0);
    }

    full_plan.clear();
    tail_plan.clear();
    return true;
#else
    (void)queries;
    (void)nq;
    (void)k;
    (void)distances;
    (void)labels;
    return false;
#endif
}

} // namespace gann
