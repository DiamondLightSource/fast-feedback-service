/**
 * @file test_disjoint_sets.cc
 * @brief Unit tests for the DisjointSets union-find.
 *
 * The labels must match boost::connected_components exactly, not just
 * describe the same partition: spots are emitted in label order, so any
 * difference in numbering would reorder the spotfinder output. The
 * parity tests label random masks both ways over the same right and
 * below neighbour connectivity the spotfinder uses.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/connected_components.hpp>
#include <cstdint>
#include <random>
#include <vector>

#include "disjoint_sets.hpp"

namespace {

/// Strong pixels of a random width x height mask, in raster order.
std::vector<uint8_t> random_mask(uint32_t width,
                                 uint32_t height,
                                 double fill,
                                 uint32_t seed) {
    std::mt19937 rng(seed);
    std::bernoulli_distribution strong(fill);
    std::vector<uint8_t> mask(width * height);
    for (auto &m : mask) {
        m = strong(rng);
    }
    return mask;
}

/// Vertex index of each strong pixel, or -1 for a weak pixel.
std::vector<int64_t> vertex_indices(const std::vector<uint8_t> &mask) {
    std::vector<int64_t> vertex(mask.size(), -1);
    int64_t next = 0;
    for (size_t k = 0; k < mask.size(); ++k) {
        if (mask[k]) vertex[k] = next++;
    }
    return vertex;
}

/// Call f(a, b) for each pair of strong pixels joined right or below.
template <typename F>
void for_each_edge(const std::vector<uint8_t> &mask,
                   const std::vector<int64_t> &vertex,
                   uint32_t width,
                   uint32_t height,
                   F f) {
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            size_t k = y * width + x;
            if (!mask[k]) continue;
            if (x + 1 < width && mask[k + 1]) f(vertex[k], vertex[k + 1]);
            if (y + 1 < height && mask[k + width]) f(vertex[k], vertex[k + width]);
        }
    }
}

}  // namespace

// Elements never joined -> each is its own set, labelled by its index.
// The baseline for the numbering rule.
TEST(DisjointSets, SingletonsAreLabelledInOrder) {
    DisjointSets sets(5);
    auto [labels, num_labels] = sets.labels();

    EXPECT_EQ(num_labels, 5u) << "every element should be its own set";
    EXPECT_EQ(labels, (std::vector<uint32_t>{0, 1, 2, 3, 4}))
      << "singleton labels should follow element order";
}

// Sets joined in an arbitrary order and direction are still numbered
// by their lowest element. Joining {4, 1} before {1, 3} makes 4 point at
// 1 first, exercising a parent that is not yet a root.
TEST(DisjointSets, SetsAreNumberedByLowestElement) {
    DisjointSets sets(6);
    sets.join(4, 1);
    sets.join(3, 1);
    sets.join(5, 2);
    auto [labels, num_labels] = sets.labels();

    EXPECT_EQ(num_labels, 3u) << "expected sets {0}, {1, 3, 4}, {2, 5}";
    EXPECT_EQ(labels, (std::vector<uint32_t>{0, 1, 2, 1, 1, 2}))
      << "sets should be numbered in order of their lowest element";
}

// A chain whose links arrive out of order (all even links, then all odd
// ones) must still collapse to one set. Two partial chains have to be
// merged at their roots for this to hold.
TEST(DisjointSets, ChainJoinedOutOfOrderIsOneSet) {
    constexpr uint32_t n = 10;
    DisjointSets sets(n);
    for (uint32_t i = 0; i + 1 < n; i += 2) sets.join(i, i + 1);
    for (uint32_t i = 1; i + 1 < n; i += 2) sets.join(i + 1, i);
    auto [labels, num_labels] = sets.labels();

    EXPECT_EQ(num_labels, 1u) << "the full chain should be one set";
    EXPECT_EQ(labels, std::vector<uint32_t>(n, 0)) << "every element labelled 0";
}

// Joining an element to itself, or two already joined elements again,
// changes nothing. Neighbour scans revisit pairs, so this must be safe.
TEST(DisjointSets, RepeatedJoinsAreHarmless) {
    DisjointSets sets(3);
    sets.join(1, 1);
    sets.join(0, 2);
    sets.join(2, 0);
    auto [labels, num_labels] = sets.labels();

    EXPECT_EQ(num_labels, 2u) << "expected sets {0, 2} and {1}";
    EXPECT_EQ(labels, (std::vector<uint32_t>{0, 1, 0}))
      << "repeated joins should not alter the sets";
}

// Elements added one at a time start as singletons and join like those
// made by the constructor. The raster scan builds its forest this way.
TEST(DisjointSets, AddedElementsStartAlone) {
    DisjointSets sets;
    EXPECT_EQ(sets.add(), 0u) << "first element should have index 0";
    EXPECT_EQ(sets.add(), 1u) << "second element should have index 1";
    EXPECT_EQ(sets.add(), 2u) << "third element should have index 2";
    sets.join(2, 0);
    auto [labels, num_labels] = sets.labels();

    EXPECT_EQ(sets.size(), 3u) << "three elements were added";
    EXPECT_EQ(num_labels, 2u) << "expected sets {0, 2} and {1}";
    EXPECT_EQ(labels, (std::vector<uint32_t>{0, 1, 0}))
      << "added elements should join like constructed ones";
}

// Two forests appended end to end keep their own sets, with the second
// forest's elements shifted past the first, and can then be joined
// across the boundary. The 3D pass stacks image forests this way.
TEST(DisjointSets, AppendedForestKeepsItsSets) {
    DisjointSets first(3);
    first.join(1, 0);
    DisjointSets second(3);
    second.join(2, 1);

    DisjointSets stacked;
    stacked.append(first);
    stacked.append(second);
    auto [labels, num_labels] = stacked.labels();

    EXPECT_EQ(stacked.size(), 6u) << "stacked forest should hold both";
    EXPECT_EQ(num_labels, 4u) << "expected {0, 1}, {2}, {3}, {4, 5}";
    EXPECT_EQ(labels, (std::vector<uint32_t>{0, 0, 1, 2, 3, 3}))
      << "appended sets should keep their shape, shifted by 3";

    // Join element 2 of the first forest to element 1 of the second
    stacked.join(4, 2);
    auto [joined, num_joined] = stacked.labels();

    EXPECT_EQ(num_joined, 3u) << "expected {0, 1}, {2, 4, 5}, {3}";
    EXPECT_EQ(joined, (std::vector<uint32_t>{0, 0, 1, 2, 1, 1}))
      << "a join across the boundary should merge into the lower set";
}

// An empty forest labels nothing. An image with no strong pixels
// produces one.
TEST(DisjointSets, EmptyForestHasNoLabels) {
    auto [labels, num_labels] = DisjointSets().labels();

    EXPECT_TRUE(labels.empty()) << "no elements, so no labels";
    EXPECT_EQ(num_labels, 0u) << "no elements, so no sets";
}

// Random masks labelled by union-find and by boost::connected_components
// over the same edges -> identical labels and counts. Fill fractions run
// from sparse isolated pixels, through spots of a few pixels, to the
// fully strong mask where one set spans the image. 0.6 sits just above
// the site percolation threshold of the square grid (~0.593), where
// sets are long and branching and the trees grow deepest.
class DisjointSetsBoostParity : public ::testing::TestWithParam<double> {};

TEST_P(DisjointSetsBoostParity, LabelsMatchBoost) {
    constexpr uint32_t width = 97;
    constexpr uint32_t height = 61;
    auto mask = random_mask(width, height, GetParam(), 20261204);
    auto vertex = vertex_indices(mask);
    size_t n = std::count(mask.begin(), mask.end(), 1);

    // Reference labels from boost
    boost::adjacency_list<boost::vecS, boost::vecS, boost::undirectedS> graph(n);
    for_each_edge(mask, vertex, width, height, [&](int64_t a, int64_t b) {
        boost::add_edge(a, b, graph);
    });
    std::vector<int> boost_labels(n);
    int boost_num = boost::connected_components(graph, boost_labels.data());

    // Union-find labels over the same edges
    DisjointSets sets(n);
    for_each_edge(
      mask, vertex, width, height, [&](int64_t a, int64_t b) { sets.join(a, b); });
    auto [labels, num_labels] = sets.labels();

    ASSERT_EQ(num_labels, static_cast<uint32_t>(boost_num))
      << "number of spots differs from boost";
    for (size_t i = 0; i < n; ++i) {
        ASSERT_EQ(labels[i], static_cast<uint32_t>(boost_labels[i]))
          << "label of strong pixel " << i << " differs from boost";
    }
}

INSTANTIATE_TEST_SUITE_P(FillFractions,
                         DisjointSetsBoostParity,
                         ::testing::Values(0.02, 0.25, 0.5, 0.6, 1.0));
