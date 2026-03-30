/// @file GGMLCompute.h
/// @brief GGML-backed compute layer for distance evaluation and top-k
/// selection.
///
/// Uses GGML's backend scheduler to automatically dispatch computation
/// to the best available device (CPU, CUDA, Vulkan, Metal, etc.).
///
/// Architecture:
///   GGMLContext (singleton-like) manages backend initialization.
///   All distance computation is done via ggml_mul_mat on a GGML graph.

#pragma once

#include <ggml-ann/common.h>

#include <memory>
#include <vector>

#include <ggml-backend.h>
#include <ggml.h>

namespace gann {

/// RAII wrapper managing GGML backend lifecycle.
///
/// On construction, discovers the best available backend (GPU > CPU)
/// and initializes a scheduler. All compute methods use this scheduler
/// to execute GGML graphs on the appropriate device.
///
/// Thread safety: NOT thread-safe. Use one GGMLContext per thread,
/// or externally synchronize access.
class GGMLContext {
   public:
    GGMLContext();
    ~GGMLContext();

    // Non-copyable, non-movable (owns raw GGML pointers)
    GGMLContext(const GGMLContext&) = delete;
    GGMLContext& operator=(const GGMLContext&) = delete;

    /// Get the global default context (lazy-initialized).
    static GGMLContext& get_default();

    /// Get a human-readable name for the active backend.
    [[nodiscard]] const char* backend_name() const;

    /// Get the backend scheduler.
    ggml_backend_sched* sched() const {
        return sched_;
    }

   private:
    friend class GGMLCompute;

    ggml_backend*       backend_ = nullptr;     ///< Primary compute backend
    ggml_backend*       cpu_backend_ = nullptr; ///< CPU fallback
    ggml_backend_sched* sched_ = nullptr;       ///< Backend scheduler

    /// Number of backends in the scheduler
    int                        n_backends_ = 0;
    std::vector<ggml_backend*> backends_;
};

/// Compute backend for distance calculations.
///
/// Uses GGML graph computation under the hood:
///   - Inner product: result = queries × database^T  (via ggml_mul_mat)
///   - L2 distance:   ||q-d||² = ||q||² + ||d||² - 2·q·d
///
/// The computation automatically runs on GPU if available (CUDA/Vulkan/Metal),
/// falling back to CPU otherwise.
class GGMLCompute {
   public:
    explicit GGMLCompute(int d, MetricType metric);
    ~GGMLCompute();

    GGMLCompute(const GGMLCompute&) = delete;
    GGMLCompute& operator=(const GGMLCompute&) = delete;

    /// Synchronize the logical database to the first `nb` vectors in
    /// `database`. May append only the tail when existing capacity is
    /// sufficient.
    void set_database(const float* database, idx_t nb);

    /// Compute k-nearest neighbors using squared L2 distance.
    void knn_L2sqr(
            const float* queries,
            idx_t        nq,
            idx_t        k,
            float*       distances,
            idx_t*       labels);

    /// Compute k-nearest neighbors using inner product (maximum IP).
    void knn_inner_product(
            const float* queries,
            idx_t        nq,
            idx_t        k,
            float*       distances,
            idx_t*       labels);

   private:
    struct SearchPlan {
        MetricType    metric = MetricType::METRIC_L2;
        idx_t         nq = 0;
        idx_t         k = 0;

        ggml_context* ctx = nullptr;
        ggml_cgraph*  graph = nullptr;

        ggml_tensor*  t_q = nullptr;
        ggml_tensor*  t_q_sq = nullptr;
        ggml_tensor*  t_scores = nullptr;
        ggml_tensor*  t_topk_indices = nullptr;
        ggml_tensor*  t_topk_db = nullptr;
    };
    struct ANESearch;

    void clear_search_plan();
    void ensure_search_plan(MetricType metric, idx_t nq, idx_t k);
    void clear_database_views();
    void rebuild_database_views();
    void reserve_database(idx_t required_nb);
    void clear_ane_search();
    bool try_metal_streaming_search(
            const float* queries,
            idx_t        nq,
            idx_t        k,
            float*       distances,
            idx_t*       labels);
    bool try_cpu_blocked_search(
            const float* queries,
            idx_t        nq,
            idx_t        k,
            float*       distances,
            idx_t*       labels);
    bool try_ane_search(
            const float* queries,
            idx_t        nq,
            idx_t        k,
            float*       distances,
            idx_t*       labels);

    int                  d_;
    MetricType           metric_;
    idx_t                nb_ = 0;
    idx_t                capacity_ = 0;
    const float*         host_database_ = nullptr;

    ggml_context*        ctx_db_ = nullptr;
    ggml_context*        ctx_db_view_ = nullptr;
    ggml_backend_buffer* buffer_db_ = nullptr;

    ggml_tensor*         t_db_storage_ = nullptr;
    ggml_tensor*         t_db_sq_storage_ = nullptr;
    ggml_tensor*         t_db_ = nullptr;
    ggml_tensor*         t_db_sq_trans_ = nullptr;

    SearchPlan           search_plan_;
    ANESearch*           ane_search_ = nullptr;
    std::vector<float>   host_query_norms_;
    std::vector<float>   host_database_norms_;
    std::vector<int32_t> host_topk_indices_;
};

} // namespace gann
