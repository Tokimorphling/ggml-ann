#include "ANEHybridInternal.h"

#include "../compute/GGMLComputeInternal.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <queue>
#include <vector>

namespace gann {

#if defined(GANN_USE_ANE)
namespace {

template <typename T>
void convert_queries_to_planar(
        const float*    queries,
        idx_t           nq,
        int             d,
        int             seq_bucket,
        std::vector<T>& out) {
    out.assign(static_cast<size_t>(d) * seq_bucket, static_cast<T>(0));
    for (idx_t q = 0; q < nq; ++q) {
        const float* query = queries + q * d;
        for (int j = 0; j < d; ++j) {
            out[static_cast<size_t>(j) * seq_bucket + q] =
                    static_cast<T>(query[j]);
        }
    }
}

template <typename T>
void write_dynamic_queries(
        const std::vector<T>& query_buffer,
        int                   d,
        int                   seq_bucket,
        int                   sp_total,
        std::vector<T>&       io_buffer) {
    for (int j = 0; j < d; ++j) {
        std::memcpy(
                io_buffer.data() + static_cast<size_t>(j) * sp_total,
                query_buffer.data() + static_cast<size_t>(j) * seq_bucket,
                static_cast<size_t>(seq_bucket) * sizeof(T));
    }
}

struct HeapIPCompare {
    bool operator()(const detail::Candidate& lhs, const detail::Candidate& rhs)
            const {
        return lhs.score > rhs.score;
    }
};

struct HeapL2Compare {
    bool operator()(const detail::Candidate& lhs, const detail::Candidate& rhs)
            const {
        return lhs.score < rhs.score;
    }
};

} // namespace
#endif

void GGMLCompute::clear_ane_search() {
    delete ane_search_;
    ane_search_ = nullptr;
}

bool GGMLCompute::try_ane_search(
        const float* queries,
        idx_t        nq,
        idx_t        k,
        float*       distances,
        idx_t*       labels) {
#if defined(GANN_USE_ANE)
    if (nq <= 0 || nb_ <= 0 || !host_database_) {
        return false;
    }

    if (!ane_search_) {
        ane_search_ = new ANESearch(d_);
    }

    if (!ane_search_->maybe_use(nq) ||
        !ane_search_->ensure_plan(host_database_, nb_)) {
        return false;
    }

    const idx_t k_scan = std::min<idx_t>(
            nb_, static_cast<idx_t>(ane_search_->oversample) * k);
    if (ane_search_->plan.mode == ANESearch::Mode::DYNAMIC_MATMUL) {
        convert_queries_to_planar(
                queries,
                nq,
                d_,
                ane_search_->seq_bucket,
                ane_search_->dynamic_query_buffer);
    } else {
        convert_queries_to_planar(
                queries,
                nq,
                d_,
                ane_search_->seq_bucket,
                ane_search_->query_buffer);
    }

    if (metric_ == MetricType::METRIC_INNER_PRODUCT) {
        std::vector<std::priority_queue<
                detail::Candidate,
                std::vector<detail::Candidate>,
                HeapIPCompare>>
                heaps(static_cast<size_t>(nq));

        for (auto& tile : ane_search_->plan.tiles) {
            size_t input_bytes = 0;
            if (ane_search_->plan.mode == ANESearch::Mode::DYNAMIC_MATMUL) {
                const int sp_total =
                        ane_search_->seq_bucket + static_cast<int>(tile.count);
                write_dynamic_queries(
                        ane_search_->dynamic_query_buffer,
                        d_,
                        ane_search_->seq_bucket,
                        sp_total,
                        tile.dynamic_input);
                input_bytes =
                        static_cast<size_t>(d_) * sp_total * sizeof(float);
                ane_bridge_write_input(
                        tile.kernel, 0, tile.dynamic_input.data(), input_bytes);
            } else {
                input_bytes = static_cast<size_t>(d_) *
                        ane_search_->seq_bucket * sizeof(_Float16);
                ane_bridge_write_input(
                        tile.kernel,
                        0,
                        ane_search_->query_buffer.data(),
                        input_bytes);
            }
            if (!ane_bridge_eval(tile.kernel)) {
                if (detail::profiling_enabled()) {
                    std::fprintf(
                            stderr,
                            "[ANESearch] eval failed metric=IP offset=%lld count=%lld\n",
                            static_cast<long long>(tile.offset),
                            static_cast<long long>(tile.count));
                }
                ane_search_->preferred_tile =
                        std::max<idx_t>(1024, tile.count / 2);
                ane_search_->clear();
                return false;
            }

            const size_t output_bytes = static_cast<size_t>(tile.count) *
                    ane_search_->seq_bucket *
                    (ane_search_->plan.mode == ANESearch::Mode::DYNAMIC_MATMUL
                             ? sizeof(float)
                             : sizeof(_Float16));
            if (ane_search_->plan.mode == ANESearch::Mode::DYNAMIC_MATMUL) {
                ane_bridge_read_output(
                        tile.kernel,
                        0,
                        tile.dynamic_output.data(),
                        output_bytes);
            } else {
                ane_bridge_read_output(
                        tile.kernel, 0, tile.output.data(), output_bytes);
            }

            for (idx_t q = 0; q < nq; ++q) {
                auto& heap = heaps[q];
                for (idx_t i = 0; i < tile.count; ++i) {
                    const float             approx = ane_search_->plan.mode ==
                                    ANESearch::Mode::DYNAMIC_MATMUL
                                        ? tile.dynamic_output
                                      [static_cast<size_t>(i) *
                                               ane_search_->seq_bucket +
                                       q]
                                        : static_cast<float>(
                                      tile.output
                                              [static_cast<size_t>(i) *
                                                       ane_search_->seq_bucket +
                                               q]);
                    const detail::Candidate candidate{approx, tile.offset + i};

                    if (static_cast<idx_t>(heap.size()) < k_scan) {
                        heap.push(candidate);
                    } else if (candidate.score > heap.top().score) {
                        heap.pop();
                        heap.push(candidate);
                    }
                }
            }
        }

        for (idx_t q = 0; q < nq; ++q) {
            std::vector<detail::Candidate> candidates;
            auto&                          heap = heaps[q];
            candidates.reserve(heap.size());
            while (!heap.empty()) {
                candidates.push_back(heap.top());
                heap.pop();
            }

            const float* query = queries + q * d_;
            for (detail::Candidate& candidate : candidates) {
                candidate.score = detail::dot_product_f32(
                        query, host_database_ + candidate.index * d_, d_);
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
        return true;
    }

    if (host_database_norms_.empty() ||
        host_query_norms_.size() < static_cast<size_t>(nq)) {
        return false;
    }

    std::vector<std::priority_queue<
            detail::Candidate,
            std::vector<detail::Candidate>,
            HeapL2Compare>>
            heaps(static_cast<size_t>(nq));

    for (auto& tile : ane_search_->plan.tiles) {
        size_t input_bytes = 0;
        if (ane_search_->plan.mode == ANESearch::Mode::DYNAMIC_MATMUL) {
            const int sp_total =
                    ane_search_->seq_bucket + static_cast<int>(tile.count);
            write_dynamic_queries(
                    ane_search_->dynamic_query_buffer,
                    d_,
                    ane_search_->seq_bucket,
                    sp_total,
                    tile.dynamic_input);
            input_bytes = static_cast<size_t>(d_) * sp_total * sizeof(float);
            ane_bridge_write_input(
                    tile.kernel, 0, tile.dynamic_input.data(), input_bytes);
        } else {
            input_bytes = static_cast<size_t>(d_) * ane_search_->seq_bucket *
                    sizeof(_Float16);
            ane_bridge_write_input(
                    tile.kernel,
                    0,
                    ane_search_->query_buffer.data(),
                    input_bytes);
        }
        if (!ane_bridge_eval(tile.kernel)) {
            if (detail::profiling_enabled()) {
                std::fprintf(
                        stderr,
                        "[ANESearch] eval failed metric=L2 offset=%lld count=%lld\n",
                        static_cast<long long>(tile.offset),
                        static_cast<long long>(tile.count));
            }
            ane_search_->preferred_tile = std::max<idx_t>(1024, tile.count / 2);
            ane_search_->clear();
            return false;
        }

        const size_t output_bytes = static_cast<size_t>(tile.count) *
                ane_search_->seq_bucket *
                (ane_search_->plan.mode == ANESearch::Mode::DYNAMIC_MATMUL
                         ? sizeof(float)
                         : sizeof(_Float16));
        if (ane_search_->plan.mode == ANESearch::Mode::DYNAMIC_MATMUL) {
            ane_bridge_read_output(
                    tile.kernel, 0, tile.dynamic_output.data(), output_bytes);
        } else {
            ane_bridge_read_output(
                    tile.kernel, 0, tile.output.data(), output_bytes);
        }

        for (idx_t q = 0; q < nq; ++q) {
            auto&       heap = heaps[q];
            const float query_norm = host_query_norms_[q];
            for (idx_t i = 0; i < tile.count; ++i) {
                const idx_t global_idx = tile.offset + i;
                const float ip = ane_search_->plan.mode ==
                                ANESearch::Mode::DYNAMIC_MATMUL
                        ? tile.dynamic_output
                                  [static_cast<size_t>(i) *
                                           ane_search_->seq_bucket +
                                   q]
                        : static_cast<float>(
                                  tile.output
                                          [static_cast<size_t>(i) *
                                                   ane_search_->seq_bucket +
                                           q]);
                const float approx = query_norm +
                        host_database_norms_[global_idx] - 2.0f * ip;
                const detail::Candidate candidate{approx, global_idx};

                if (static_cast<idx_t>(heap.size()) < k_scan) {
                    heap.push(candidate);
                } else if (candidate.score < heap.top().score) {
                    heap.pop();
                    heap.push(candidate);
                }
            }
        }
    }

    for (idx_t q = 0; q < nq; ++q) {
        std::vector<detail::Candidate> candidates;
        auto&                          heap = heaps[q];
        candidates.reserve(heap.size());
        while (!heap.empty()) {
            candidates.push_back(heap.top());
            heap.pop();
        }

        const float* query = queries + q * d_;
        const float  query_norm = host_query_norms_[q];
        for (detail::Candidate& candidate : candidates) {
            const float ip = detail::dot_product_f32(
                    query, host_database_ + candidate.index * d_, d_);
            candidate.score = std::max(
                    0.0f,
                    query_norm + host_database_norms_[candidate.index] -
                            2.0f * ip);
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
            out_distances[i] = candidates[i].score;
            out_labels[i] = candidates[i].index;
        }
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
