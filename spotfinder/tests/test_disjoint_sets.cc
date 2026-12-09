/**
 * @file test_disjoint_sets.cc
 * @brief Unit tests for the DisjointSets union-find.
 *
 * The labels must match the numbering exactly, not just describe the
 * same partition: spots are emitted in label order, so any difference in
 * numbering would reorder the spotfinder output. The drawn tests join
 * the pixels of each drawing in drawn_spots.hpp with the connectivity
 * the spotfinder uses and compare against the drawn labels.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "disjoint_sets.hpp"
#include "drawn_spots.hpp"

namespace {

/// Joins each strong pixel of a drawn stack to its right, lower and
/// next-frame strong neighbours, numbering elements in mask order.
DisjointSets join_neighbours(const DrawnStack &stack) {
    const size_t frame = static_cast<size_t>(stack.width) * stack.height;
    std::vector<uint32_t> element(stack.mask.size());
    uint32_t n = 0;
    for (size_t k = 0; k < stack.mask.size(); ++k) {
        if (stack.mask[k]) element[k] = n++;
    }
    DisjointSets sets(n);
    for (size_t k = 0; k < stack.mask.size(); ++k) {
        if (!stack.mask[k]) continue;
        uint32_t x = k % stack.width;
        uint32_t y = (k % frame) / stack.width;
        uint32_t z = k / frame;
        if (x + 1 < stack.width && stack.mask[k + 1]) {
            sets.join(element[k], element[k + 1]);
        }
        if (y + 1 < stack.height && stack.mask[k + stack.width]) {
            sets.join(element[k], element[k + stack.width]);
        }
        if (z + 1 < stack.depth && stack.mask[k + frame]) {
            sets.join(element[k], element[k + frame]);
        }
    }
    return sets;
}

/// Every drawing, single-frame and multi-frame.
std::vector<Drawing> all_drawings() {
    std::vector<Drawing> all = drawings_2d;
    all.insert(all.end(), drawings_3d.begin(), drawings_3d.end());
    return all;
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

// Each drawing's pixels joined directly -> exactly the drawn labels, in
// the drawn order. This is the numbering the spotfinder's spot order
// depends on, checked without the spotfinder around it.
class DisjointSetsDrawn : public ::testing::TestWithParam<Drawing> {};

TEST_P(DisjointSetsDrawn, LabelsMatchDrawing) {
    DrawnStack stack = read_drawing(GetParam());
    auto [labels, num_labels] = join_neighbours(stack).labels();

    EXPECT_EQ(num_labels, stack.num_spots) << "number of sets differs from drawing";
    EXPECT_EQ(labels, stack.labels) << "labels differ from drawing";
}

INSTANTIATE_TEST_SUITE_P(Drawings,
                         DisjointSetsDrawn,
                         ::testing::ValuesIn(all_drawings()),
                         [](const auto &info) { return std::string(info.param.name); });
