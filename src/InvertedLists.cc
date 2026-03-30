/// @file InvertedLists.cc
/// @brief Implementation of InvertedLists and ArrayInvertedLists.

#include <ggml-ann/InvertedLists.h>

#include <cstring>

namespace gann {

// ============================================================================
// InvertedLists (base)
// ============================================================================

void InvertedLists::reset() {
    // Default: subclass must override if needed
    GANN_THROW_MSG("InvertedLists::reset() not implemented in base class");
}

size_t InvertedLists::compute_ntotal() const {
    size_t total = 0;
    for (size_t i = 0; i < nlist; ++i) {
        total += list_size(i);
    }
    return total;
}

// ============================================================================
// ArrayInvertedLists
// ============================================================================

ArrayInvertedLists::ArrayInvertedLists(size_t nlist, size_t code_size)
        : InvertedLists(nlist, code_size), codes(nlist), ids(nlist) {}

size_t ArrayInvertedLists::list_size(size_t list_no) const {
    GANN_THROW_IF_NOT(list_no < nlist);
    return ids[list_no].size();
}

const uint8_t* ArrayInvertedLists::get_codes(size_t list_no) const {
    GANN_THROW_IF_NOT(list_no < nlist);
    if (codes[list_no].empty())
        return nullptr;
    return codes[list_no].data();
}

const idx_t* ArrayInvertedLists::get_ids(size_t list_no) const {
    GANN_THROW_IF_NOT(list_no < nlist);
    if (ids[list_no].empty())
        return nullptr;
    return ids[list_no].data();
}

void ArrayInvertedLists::add_entries(
        size_t         list_no,
        size_t         n,
        const uint8_t* new_codes,
        const idx_t*   new_ids) {
    GANN_THROW_IF_NOT(list_no < nlist);

    if (n == 0)
        return;

    auto&  c = codes[list_no];
    auto&  i = ids[list_no];

    size_t old_code_size = c.size();
    c.resize(old_code_size + n * code_size);
    std::memcpy(c.data() + old_code_size, new_codes, n * code_size);

    size_t old_id_size = i.size();
    i.resize(old_id_size + n);
    std::memcpy(i.data() + old_id_size, new_ids, n * sizeof(idx_t));
}

void ArrayInvertedLists::reset() {
    for (size_t i = 0; i < nlist; ++i) {
        codes[i].clear();
        ids[i].clear();
    }
}

} // namespace gann
