/**
 * @file disjoint_sets.hpp
 * @brief Disjoint-set forest (union-find) for labelling connected strong
 * pixels.
 *
 * Each element stores one 32-bit parent index; a join keeps the lower
 * root, so every parent precedes its element. Labelling is therefore a
 * single forward pass, and sets are numbered in order of their lowest
 * element, matching boost::connected_components. A forest holds at most
 * 2³² - 1 elements.
 *
 * Follows the DisjointSets class in DIALS (dials/dials#3293).
 */
#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

class DisjointSets {
  public:
    /// The labels of every element and the number of distinct sets.
    struct Labelling {
        std::vector<uint32_t> labels;
        uint32_t num_labels;
    };

    DisjointSets() = default;

    /**
     * @brief Start with n elements, each in a set of its own.
     * @param n The number of elements
     */
    explicit DisjointSets(size_t n) : parent_(checked_size(n)) {
        for (size_t i = 0; i < n; ++i) {
            parent_[i] = static_cast<uint32_t>(i);
        }
    }

    /// @return The number of elements.
    size_t size() const {
        return parent_.size();
    }

    /**
     * @brief Add an element in a set of its own.
     * @return The index of the new element
     */
    uint32_t add() {
        uint32_t index = static_cast<uint32_t>(checked_size(parent_.size() + 1) - 1);
        parent_.push_back(index);
        return index;
    }

    /**
     * @brief Allocate room for n elements in total.
     * @param n The number of elements to allocate for
     */
    void reserve(size_t n) {
        parent_.reserve(checked_size(n));
    }

    /**
     * @brief Add the elements and sets of another forest after these.
     *
     * Element i of other becomes element size() + i. Shifting every
     * parent by the same offset keeps each parent before its element.
     *
     * @param other The forest to add
     */
    void append(const DisjointSets &other) {
        size_t offset = parent_.size();
        checked_size(offset + other.parent_.size());
        for (uint32_t parent : other.parent_) {
            parent_.push_back(static_cast<uint32_t>(parent + offset));
        }
    }

    /**
     * @brief Join the sets containing a and b, keeping the lower root.
     * @param a Index of an element
     * @param b Index of an element
     */
    void join(uint32_t a, uint32_t b) {
        uint32_t root_a = find(a);
        uint32_t root_b = find(b);
        if (root_a < root_b) {
            parent_[root_b] = root_a;
        } else if (root_b < root_a) {
            parent_[root_a] = root_b;
        }
    }

    /**
     * @brief Label every element with the number of its set.
     * @return The labels, numbered from 0 in order of each set's lowest
     * element, and the number of sets
     */
    Labelling labels() const {
        Labelling result{std::vector<uint32_t>(parent_.size()), 0};
        for (size_t i = 0; i < parent_.size(); ++i) {
            // A root opens a new set; any other element takes the label
            // already given to its parent, which lies before it
            assert(parent_[i] <= i);
            result.labels[i] =
              (parent_[i] == i) ? result.num_labels++ : result.labels[parent_[i]];
        }
        return result;
    }

  private:
    /// @return The root of the set containing i, halving the path on the way.
    uint32_t find(uint32_t i) {
        while (parent_[i] != i) {
            parent_[i] = parent_[parent_[i]];
            i = parent_[i];
        }
        return i;
    }

    /// @return n, if a forest of n elements is addressable by 32-bit parents.
    static size_t checked_size(size_t n) {
        if (n > std::numeric_limits<uint32_t>::max()) {
            throw std::length_error("DisjointSets: more than 2^32 - 1 elements");
        }
        return n;
    }

    std::vector<uint32_t> parent_;
};
