/// @file GGMLComputeCpu.cpp
/// @brief CPU blocked exact-search path for large-batch queries.

#include "GGMLComputeInternal.h"

#include <algorithm>
#include <cstdio>
#include <vector>

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#endif

namespace gann {

#if defined(__APPLE__)
namespace {

struct IPSelectShardContext {
    const float* scores = nullptr;
    idx_t        nq = 0;
    idx_t        count = 0;
    idx_t        k = 0;
    idx_t        offset = 0;
    idx_t        shard_queries = 0;
    float*       heap_scores = nullptr;
    idx_t*       heap_indices = nullptr;
    idx_t*       heap_sizes = nullptr;
};

void ip_select_shard(void* raw, size_t shard_idx) {
    const auto& ctx = *static_cast<const IPSelectShardContext*>(raw);
    const idx_t q_begin = static_cast<idx_t>(shard_idx) * ctx.shard_queries;
    const idx_t q_end = std::min(ctx.nq, q_begin + ctx.shard_queries);
    for (idx_t q = q_begin; q < q_end; ++q) {
        const float* row = ctx.scores + q * ctx.count;
        float*       row_scores = ctx.heap_scores + q * ctx.k;
        idx_t*       row_indices = ctx.heap_indices + q * ctx.k;
        idx_t&       heap_size = ctx.heap_sizes[q];
        for (idx_t i = 0; i < ctx.count; ++i) {
            const float candidate_score = row[i];
            const idx_t candidate_index = ctx.offset + i;
            if (heap_size < ctx.k) {
                row_scores[heap_size] = candidate_score;
                row_indices[heap_size] = candidate_index;
                detail::min_heap_sift_up(row_scores, row_indices, heap_size);
                ++heap_size;
            } else if (candidate_score > row_scores[0]) {
                row_scores[0] = candidate_score;
                row_indices[0] = candidate_index;
                detail::min_heap_sift_down(
                        row_scores, row_indices, heap_size, 0);
            }
        }
    }
}

struct L2SelectShardContext {
    const float* scores = nullptr;
    const float* query_norms = nullptr;
    const float* database_norms = nullptr;
    idx_t        nq = 0;
    idx_t        count = 0;
    idx_t        k = 0;
    idx_t        offset = 0;
    idx_t        shard_queries = 0;
    float*       heap_scores = nullptr;
    idx_t*       heap_indices = nullptr;
    idx_t*       heap_sizes = nullptr;
};

void l2_select_shard(void* raw, size_t shard_idx) {
    const auto& ctx = *static_cast<const L2SelectShardContext*>(raw);
    const idx_t q_begin = static_cast<idx_t>(shard_idx) * ctx.shard_queries;
    const idx_t q_end = std::min(ctx.nq, q_begin + ctx.shard_queries);
    for (idx_t q = q_begin; q < q_end; ++q) {
        const float* row = ctx.scores + q * ctx.count;
        const float  query_norm = ctx.query_norms[q];
        float*       row_scores = ctx.heap_scores + q * ctx.k;
        idx_t*       row_indices = ctx.heap_indices + q * ctx.k;
        idx_t&       heap_size = ctx.heap_sizes[q];
        for (idx_t i = 0; i < ctx.count; ++i) {
            const float l2 = query_norm + ctx.database_norms[ctx.offset + i] -
                    2.0f * row[i];
            const idx_t candidate_index = ctx.offset + i;
            if (heap_size < ctx.k) {
                row_scores[heap_size] = l2;
                row_indices[heap_size] = candidate_index;
                detail::max_heap_sift_up(row_scores, row_indices, heap_size);
                ++heap_size;
            } else if (l2 < row_scores[0]) {
                row_scores[0] = l2;
                row_indices[0] = candidate_index;
                detail::max_heap_sift_down(
                        row_scores, row_indices, heap_size, 0);
            }
        }
    }
}

} // namespace
#endif

bool GGMLCompute::try_cpu_blocked_search(
        const float* queries,
        idx_t        nq,
        idx_t        k,
        float*       distances,
        idx_t*       labels) {
#if defined(__APPLE__)
    const int64_t t0 = ggml_time_us();
    const int     min_nq = detail::cpu_scan_min_nq(metric_);
    if (nq < min_nq || nb_ <= 0 || !host_database_) {
        return false;
    }

    const idx_t block_size =
            std::max<idx_t>(256, detail::env_int("GANN_CPU_SCAN_BLOCK", 16384));
    int64_t total_gemm_us = 0;
    int64_t total_select_us = 0;

    if (metric_ == MetricType::METRIC_INNER_PRODUCT) {
        std::vector<float> heap_scores(static_cast<size_t>(nq * k));
        std::vector<idx_t> heap_indices(static_cast<size_t>(nq * k), idx_t{-1});
        std::vector<idx_t> heap_sizes(static_cast<size_t>(nq), 0);
        std::vector<float> scores(static_cast<size_t>(nq * block_size));
        const size_t       worker_count = detail::cpu_search_worker_count(nq);
        const idx_t        shard_queries = std::max<idx_t>(
                1,
                (nq + static_cast<idx_t>(worker_count) - 1) /
                        static_cast<idx_t>(worker_count));

        for (idx_t offset = 0; offset < nb_; offset += block_size) {
            const idx_t   count = std::min(block_size, nb_ - offset);
            const int64_t tg0 = ggml_time_us();
            cblas_sgemm(
                    CblasRowMajor,
                    CblasNoTrans,
                    CblasTrans,
                    static_cast<int>(nq),
                    static_cast<int>(count),
                    d_,
                    1.0f,
                    queries,
                    d_,
                    host_database_ + offset * d_,
                    d_,
                    0.0f,
                    scores.data(),
                    static_cast<int>(count));
            const int64_t tg1 = ggml_time_us();
            total_gemm_us += (tg1 - tg0);

            const int64_t        ts0 = ggml_time_us();
            IPSelectShardContext ctx{
                    .scores = scores.data(),
                    .nq = nq,
                    .count = count,
                    .k = k,
                    .offset = offset,
                    .shard_queries = shard_queries,
                    .heap_scores = heap_scores.data(),
                    .heap_indices = heap_indices.data(),
                    .heap_sizes = heap_sizes.data(),
            };
            dispatch_apply_f(
                    worker_count,
                    dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                    &ctx,
                    ip_select_shard);
            total_select_us += (ggml_time_us() - ts0);
        }

        const int64_t ts1 = ggml_time_us();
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
                    [](const detail::Candidate& lhs,
                       const detail::Candidate& rhs) {
                        return lhs.score > rhs.score;
                    });

            const idx_t out_count = std::min<idx_t>(k, candidates.size());
            float*      out_distances = distances + q * k;
            idx_t*      out_labels = labels + q * k;
            for (idx_t i = 0; i < out_count; ++i) {
                out_distances[i] = candidates[i].score;
                out_labels[i] = candidates[i].index;
            }
        }
        total_select_us += (ggml_time_us() - ts1);

        if (detail::profiling_enabled()) {
            std::fprintf(
                    stderr,
                    "[GGMLCompute] search_ip_cpu_blocked nq=%lld k=%lld block=%lld total=%.3f "
                    "ms gemm=%.3f ms select=%.3f ms\n",
                    static_cast<long long>(nq),
                    static_cast<long long>(k),
                    static_cast<long long>(block_size),
                    (ggml_time_us() - t0) / 1000.0,
                    total_gemm_us / 1000.0,
                    total_select_us / 1000.0);
        }
        return true;
    }

    if (host_query_norms_.size() < static_cast<size_t>(nq) ||
        host_database_norms_.empty()) {
        return false;
    }

    std::vector<float> heap_scores(static_cast<size_t>(nq * k));
    std::vector<idx_t> heap_indices(static_cast<size_t>(nq * k), idx_t{-1});
    std::vector<idx_t> heap_sizes(static_cast<size_t>(nq), 0);
    std::vector<float> scores(static_cast<size_t>(nq * block_size));
    const size_t       worker_count = detail::cpu_search_worker_count(nq);
    const idx_t        shard_queries = std::max<idx_t>(
            1,
            (nq + static_cast<idx_t>(worker_count) - 1) /
                    static_cast<idx_t>(worker_count));

    for (idx_t offset = 0; offset < nb_; offset += block_size) {
        const idx_t   count = std::min(block_size, nb_ - offset);
        const int64_t tg0 = ggml_time_us();
        cblas_sgemm(
                CblasRowMajor,
                CblasNoTrans,
                CblasTrans,
                static_cast<int>(nq),
                static_cast<int>(count),
                d_,
                1.0f,
                queries,
                d_,
                host_database_ + offset * d_,
                d_,
                0.0f,
                scores.data(),
                static_cast<int>(count));
        const int64_t tg1 = ggml_time_us();
        total_gemm_us += (tg1 - tg0);

        const int64_t        ts0 = ggml_time_us();
        L2SelectShardContext ctx{
                .scores = scores.data(),
                .query_norms = host_query_norms_.data(),
                .database_norms = host_database_norms_.data(),
                .nq = nq,
                .count = count,
                .k = k,
                .offset = offset,
                .shard_queries = shard_queries,
                .heap_scores = heap_scores.data(),
                .heap_indices = heap_indices.data(),
                .heap_sizes = heap_sizes.data(),
        };
        dispatch_apply_f(
                worker_count,
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                &ctx,
                l2_select_shard);
        total_select_us += (ggml_time_us() - ts0);
    }

    const int64_t ts1 = ggml_time_us();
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
                [](const detail::Candidate& lhs, const detail::Candidate& rhs) {
                    return lhs.score < rhs.score;
                });

        const idx_t out_count = std::min<idx_t>(k, candidates.size());
        float*      out_distances = distances + q * k;
        idx_t*      out_labels = labels + q * k;
        for (idx_t i = 0; i < out_count; ++i) {
            out_distances[i] = std::max(0.0f, candidates[i].score);
            out_labels[i] = candidates[i].index;
        }
    }
    total_select_us += (ggml_time_us() - ts1);

    if (detail::profiling_enabled()) {
        std::fprintf(
                stderr,
                "[GGMLCompute] search_l2_cpu_blocked nq=%lld k=%lld block=%lld total=%.3f ms "
                "gemm=%.3f ms select=%.3f ms\n",
                static_cast<long long>(nq),
                static_cast<long long>(k),
                static_cast<long long>(block_size),
                (ggml_time_us() - t0) / 1000.0,
                total_gemm_us / 1000.0,
                total_select_us / 1000.0);
    }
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
