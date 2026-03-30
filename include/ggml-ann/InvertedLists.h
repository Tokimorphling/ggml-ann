/// @file InvertedLists.h
/// @brief Inverted list storage for IVF-family indices.
///
/// Mirrors the core interface of faiss::InvertedLists.
/// The inverted list stores (code, id) pairs grouped by list number.

#pragma once

#include <ggml-ann/common.h>

#include <cstddef>
#include <cstring>
#include <memory>
#include <vector>

namespace gann {

/// Abstract base for inverted list storage.
///
/// Each inverted list `list_no` stores a set of (code, id) pairs,
/// where code is a byte array of `code_size` bytes.
struct InvertedLists {
    size_t nlist;     ///< Number of inverted lists
    size_t code_size; ///< Size of each stored code in bytes

    InvertedLists(size_t nlist, size_t code_size)
            : nlist{nlist}, code_size{code_size} {}

    virtual ~InvertedLists() = default;

    // Non-copyable
    InvertedLists(const InvertedLists&) = delete;
    InvertedLists& operator=(const InvertedLists&) = delete;

    /// Return the number of entries in list `list_no`.
    [[nodiscard]] virtual size_t list_size(size_t list_no) const = 0;

    /// Get a pointer to the codes stored in list `list_no`.
    /// Returns nullptr if the list is empty.
    [[nodiscard]] virtual const uint8_t* get_codes(size_t list_no) const = 0;

    /// Get a pointer to the IDs stored in list `list_no`.
    [[nodiscard]] virtual const idx_t* get_ids(size_t list_no) const = 0;

    /// Add entries to list `list_no`.
    /// @param n      number of entries to add
    /// @param codes  encoded vectors, size n × code_size
    /// @param ids    vector IDs, size n
    virtual void add_entries(
            size_t         list_no,
            size_t         n,
            const uint8_t* codes,
            const idx_t*   ids) = 0;

    /// Reset (clear) all lists.
    virtual void reset();

    /// Total number of entries across all lists.
    [[nodiscard]] size_t compute_ntotal() const;
};

/// Simple array-based inverted list storage.
/// Each list is a pair of (codes_vector, ids_vector).
struct ArrayInvertedLists : InvertedLists {
    std::vector<std::vector<uint8_t>> codes; ///< codes[list_no]
    std::vector<std::vector<idx_t>>   ids;   ///< ids[list_no]

    ArrayInvertedLists(size_t nlist, size_t code_size);

    [[nodiscard]] size_t         list_size(size_t list_no) const override;
    [[nodiscard]] const uint8_t* get_codes(size_t list_no) const override;
    [[nodiscard]] const idx_t*   get_ids(size_t list_no) const override;

    void                         add_entries(
                                    size_t         list_no,
                                    size_t         n,
                                    const uint8_t* codes,
                                    const idx_t*   ids) override;

    void reset() override;
};

} // namespace gann
