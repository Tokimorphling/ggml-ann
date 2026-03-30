/// @file common.h
/// @brief Common type definitions and utilities for ggml-ann.
///
/// Mirrors Faiss's fundamental types (idx_t, MetricType) to ensure
/// familiar API surface and ease of porting Faiss index algorithms.

#pragma once

#include <cstdint>
#include <format>
#include <source_location>
#include <span>
#include <stdexcept>
#include <string_view>

namespace gann {

// ============================================================================
// Version
// ============================================================================

inline constexpr int VERSION_MAJOR = 0;
inline constexpr int VERSION_MINOR = 1;
inline constexpr int VERSION_PATCH = 0;

// ============================================================================
// Fundamental types  (Faiss-compatible)
// ============================================================================

/// Vector index type — same as faiss::idx_t
using idx_t = int64_t;

// ============================================================================
// Metric types
// ============================================================================

/// Distance metric for vector comparison.
/// Intentionally uses the same numeric values as faiss::MetricType.
enum class MetricType : int {
    METRIC_INNER_PRODUCT = 0, ///< Maximum inner product search
    METRIC_L2 = 1,            ///< Squared L2 (Euclidean) distance
};

/// Returns true if the metric is a similarity (higher = better).
[[nodiscard]] constexpr bool is_similarity_metric(MetricType mt) noexcept {
    return mt == MetricType::METRIC_INNER_PRODUCT;
}

/// Returns a human-readable name for the metric.
[[nodiscard]] constexpr std::string_view metric_name(MetricType mt) noexcept {
    switch (mt) {
        using enum MetricType;
        case METRIC_INNER_PRODUCT:
            return "InnerProduct";
        case METRIC_L2:
            return "L2";
    }
    return "Unknown";
}

// ============================================================================
// Error handling
// ============================================================================

/// Exception type for ggml-ann errors.
struct GannException : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// Throw a formatted GannException.
template <typename... Args>
[[noreturn]] inline void gann_throw(
        std::format_string<Args...> fmt,
        Args&&... args,
        std::source_location loc = std::source_location::current()) {
    auto msg = std::format(
                       "{}:{} [{}] ",
                       loc.file_name(),
                       loc.line(),
                       loc.function_name()) +
            std::format(fmt, std::forward<Args>(args)...);
    throw GannException(std::move(msg));
}

/// Assertion macro — throws GannException on failure.
#define GANN_THROW_IF_NOT(cond)                            \
    do {                                                   \
        if (!(cond)) {                                     \
            throw ::gann::GannException(std::format(       \
                    "{}:{} [{}] assertion failed: " #cond, \
                    __FILE__,                              \
                    __LINE__,                              \
                    __func__));                            \
        }                                                  \
    } while (0)

#define GANN_THROW_IF_NOT_FMT(cond, ...)                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            throw ::gann::GannException(                                       \
                    std::format("{}:{} [{}] ", __FILE__, __LINE__, __func__) + \
                    std::format(__VA_ARGS__));                                 \
        }                                                                      \
    } while (0)

#define GANN_THROW_IF_NOT_MSG(cond, msg)                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            throw ::gann::GannException(                                       \
                    std::format("{}:{} [{}] ", __FILE__, __LINE__, __func__) + \
                    std::string(msg));                                         \
        }                                                                      \
    } while (0)

#define GANN_THROW_MSG(msg)      \
    throw ::gann::GannException( \
            std::format("{}:{} [{}] {}", __FILE__, __LINE__, __func__, msg))

// ============================================================================
// Utility concepts
// ============================================================================

/// Concept for floating-point vector data.
template <typename T>
concept FloatLike = std::is_floating_point_v<T>;

} // namespace gann
