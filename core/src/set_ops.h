#pragma once

#include <algorithm>
#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

// Minimal sorted-vector set used to keep the student package free of Boost.
// Parent sets are typically small, so binary search plus contiguous storage is
// enough for the BOSS local-score cache keys used here.
#ifndef FLATSET_INLINE_CAPACITY
#define FLATSET_INLINE_CAPACITY 0
#endif
class FlatSet {
public:
    using container_type = std::vector<int>;
    using iterator = container_type::iterator;
    using const_iterator = container_type::const_iterator;

    bool empty() const { return values.empty(); }
    std::size_t size() const { return values.size(); }
    void clear() { values.clear(); }

    iterator begin() { return values.begin(); }
    iterator end() { return values.end(); }
    const_iterator begin() const { return values.begin(); }
    const_iterator end() const { return values.end(); }

    bool contains(int value) const {
        return std::binary_search(values.begin(), values.end(), value);
    }

    iterator find(int value) {
        auto it = std::lower_bound(values.begin(), values.end(), value);
        return it != values.end() && *it == value ? it : values.end();
    }

    const_iterator find(int value) const {
        auto it = std::lower_bound(values.begin(), values.end(), value);
        return it != values.end() && *it == value ? it : values.end();
    }

    std::pair<iterator, bool> insert(int value) {
        auto it = std::lower_bound(values.begin(), values.end(), value);
        if (it != values.end() && *it == value) {
            return {it, false};
        }
        return {values.insert(it, value), true};
    }

    std::size_t erase(int value) {
        auto it = std::lower_bound(values.begin(), values.end(), value);
        if (it == values.end() || *it != value) {
            return 0;
        }
        values.erase(it);
        return 1;
    }

    bool operator==(const FlatSet& other) const {
        return values == other.values;
    }

private:
    container_type values;
};


template<typename T>
bool is_subset(const T &a, const T &b) {
    return std::includes(b.begin(), b.end(), a.begin(), a.end());
}

template<typename T>
bool have_overlap(const T &a, const T &b) {
    if (a.empty() || b.empty()) { return false; }
    if (a.size() > b.size()) { return have_overlap(b, a); }
    for (auto &i: a) {
        if (b.find(i) != b.end()) { return true; }
    }
    return false;
}


template<typename T>
bool a_equals_union_b1_b2(const T &a, const T &b1, const T &b2) {
    // Iterate over a and check that each element is in b1 or b2
    auto itb1 = b1.begin();
    auto itb2 = b2.begin();
    auto ita = a.begin();

    while (ita != a.end()) {
        if (itb1 != b1.end() && *itb1 == *ita) {
            if (itb2 != b2.end() && *itb2 == *ita) { ++itb2; }
            ++itb1;
            ++ita;
        } else if (itb2 != b2.end() && *itb2 == *ita) {
            ++itb2;
            ++ita;
        } else {
            return false;
        }
    }
    if (itb1 != b1.end() || itb2 != b2.end()) { return false; }
    return true;
}

template<typename T, typename U>
bool a_equals_union_b1_b2_and_singleton(const T &a, const T &b1, const T &b2,
                                        const U b3_singleton) {
    // Iterate over a and check that each element is in b1 or b2
    auto itb1 = b1.begin();
    auto itb2 = b2.begin();
    auto ita = a.begin();
    bool singleton_found = false;

    while (ita != a.end()) {
        if (itb1 != b1.end() && *itb1 == *ita) {
            if (itb2 != b2.end() && *itb2 == *ita) { ++itb2; }
            if (*ita == b3_singleton) { singleton_found = true; }
            ++itb1;
            ++ita;
        } else if (itb2 != b2.end() && *itb2 == *ita) {
            if (*ita == b3_singleton) { singleton_found = true; }
            ++itb2;
            ++ita;
        } else if (*ita == b3_singleton) {
            singleton_found = true;
            ++ita;
        } else {
            return false;
        }
    }
    if (itb1 != b1.end() || itb2 != b2.end() || !singleton_found) { return false; }
    return true;
}

void union_with_single_element(const FlatSet &a, int b, FlatSet &out);
