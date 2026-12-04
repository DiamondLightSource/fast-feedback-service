/**
 * @file test_connected_components.cc
 * @brief Unit tests for 2D spot labelling and Reflection3D peak selection
 * (connected_components).
 *
 * Tests that 2D labelling joins pixels only to neighbours on the
 * detector, not to neighbours in raster order, and that 3D labelling
 * gives the same spots, in the same order, as boost::connected_components
 * over the same pixels.
 *
 * Tests tie-breaking in peak_centroid_distance(): when several pixels
 * share the maximum intensity, the peak is the pixel nearest the
 * centroid rather than the first in z, y, x order (see
 * https://github.com/dials/dials/issues/3014). The selected peak is
 * read back through the returned peak-centroid distance.
 */

#include <gtest/gtest.h>

#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/connected_components.hpp>
#include <cmath>
#include <memory>
#include <optional>
#include <random>
#include <vector>

#include "connected_components.hpp"

namespace {

/// Build a single-frame signal (z = 0) at integer pixel (x, y).
Signal make_signal(uint32_t x, uint32_t y, pixel_t intensity) {
    return Signal{x, y, std::optional<int>(0), intensity, 0};
}

/// Euclidean distance from a pixel centre to the given centroid.
float distance_to_com(uint32_t x,
                      uint32_t y,
                      int z,
                      float com_x,
                      float com_y,
                      float com_z) {
    float dx = (static_cast<float>(x) + 0.5f) - com_x;
    float dy = (static_cast<float>(y) + 0.5f) - com_y;
    float dz = (static_cast<float>(z) + 0.5f) - com_z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

}  // namespace

// Single brightest pixel -> the peak is that pixel and the reported
// distance is its distance to the centroid. Covers the common untied
// path.
TEST(ReflectionPeakSelection, UniqueMaximum) {
    Reflection3D reflection;
    reflection.add_signal(make_signal(0, 0, 2));
    reflection.add_signal(make_signal(3, 0, 8));  // unique maximum

    auto [com_x, com_y, com_z] = reflection.center_of_mass();
    float expected = distance_to_com(3, 0, 0, com_x, com_y, com_z);

    EXPECT_FLOAT_EQ(reflection.peak_centroid_distance(), expected);
}

// Two pixels share the maximum value. The intensity mass (and so the
// centroid) sits in the high-x, high-y corner, so the tie breaks to the
// pixel nearest the centroid, not the (0, 0) pixel that wins the old z,
// y, x ordering. See https://github.com/dials/dials/issues/3014.
TEST(ReflectionPeakSelection, TieResolvedByCentroid) {
    Reflection3D reflection;

    // Blob of intensity in the high-x, high-y corner so the centroid sits there.
    for (uint32_t y = 3; y <= 5; ++y) {
        for (uint32_t x = 3; x <= 5; ++x) {
            reflection.add_signal(make_signal(x, y, 5));
        }
    }
    reflection.add_signal(make_signal(0, 0, 10));  // far, z/y/x-first maximum
    reflection.add_signal(make_signal(5, 5, 10));  // near the centroid

    auto [com_x, com_y, com_z] = reflection.center_of_mass();
    float near_distance = distance_to_com(5, 5, 0, com_x, com_y, com_z);
    float far_distance = distance_to_com(0, 0, 0, com_x, com_y, com_z);

    // Check the near pixel is the closer of the two.
    ASSERT_LT(near_distance, far_distance);

    // The near-centroid pixel is selected, not the (0, 0) corner.
    EXPECT_FLOAT_EQ(reflection.peak_centroid_distance(), near_distance);
}

// One strong pixel at the end of row 0 and one at the start of row 1.
// They are adjacent in raster order but not on the detector, so they
// are two spots. Joining by linear index + 1 without a bound on x
// would merge them into one spot spanning the whole image width.
TEST(ConnectedComponents2D, RowEndDoesNotJoinNextRowStart) {
    constexpr uint32_t width = 4;
    constexpr uint32_t height = 3;
    // clang-format off
    const uint8_t mask[width * height] = {
        0, 0, 0, 1,
        1, 0, 0, 0,
        0, 0, 0, 0,
    };
    // clang-format on
    std::vector<pixel_t> image(width * height, 1);

    ConnectedComponents components(mask, image.data(), width, height, 0);
    const auto &boxes = components.get_boxes();

    ASSERT_EQ(boxes.size(), 2u) << "row-end and row-start pixels were joined";
    EXPECT_EQ(boxes[0].l, 3u) << "first spot should be the row 0 pixel";
    EXPECT_EQ(boxes[0].t, 0u) << "first spot should be the row 0 pixel";
    EXPECT_EQ(boxes[1].l, 0u) << "second spot should be the row 1 pixel";
    EXPECT_EQ(boxes[1].t, 1u) << "second spot should be the row 1 pixel";
}

// Random stacks of images labelled in 3D -> the same spots, in the same
// order, as boost::connected_components over every strong pixel joined
// to its right, lower and next-slice neighbours. Spot order is the
// output order, so each spot's size, bounding box and total intensity
// are compared position by position. Fill fractions cover isolated
// pixels, small spots, and spots long enough to span several slices.
class ConnectedComponents3DBoostParity : public ::testing::TestWithParam<double> {};

TEST_P(ConnectedComponents3DBoostParity, SpotsMatchBoost) {
    constexpr uint32_t width = 23;
    constexpr uint32_t height = 17;
    constexpr uint32_t depth = 6;
    constexpr size_t frame = width * height;

    // Random mask and intensities for the whole stack, z-major
    std::mt19937 rng(20261204);
    std::bernoulli_distribution strong(GetParam());
    std::uniform_int_distribution<int> value(1, 100);
    std::vector<uint8_t> mask(frame * depth);
    std::vector<pixel_t> image(frame * depth);
    for (size_t k = 0; k < mask.size(); ++k) {
        mask[k] = strong(rng);
        image[k] = value(rng);
    }

    // Reference spots from boost, with vertices in z-major raster order
    std::vector<int64_t> vertex(mask.size(), -1);
    int64_t n = 0;
    for (size_t k = 0; k < mask.size(); ++k) {
        if (mask[k]) vertex[k] = n++;
    }
    boost::adjacency_list<boost::vecS, boost::vecS, boost::undirectedS> graph(n);
    for (size_t k = 0; k < mask.size(); ++k) {
        if (!mask[k]) continue;
        uint32_t x = k % width;
        uint32_t y = (k % frame) / width;
        uint32_t z = k / frame;
        if (x + 1 < width && mask[k + 1])
            boost::add_edge(vertex[k], vertex[k + 1], graph);
        if (y + 1 < height && mask[k + width])
            boost::add_edge(vertex[k], vertex[k + width], graph);
        if (z + 1 < depth && mask[k + frame])
            boost::add_edge(vertex[k], vertex[k + frame], graph);
    }
    std::vector<int> labels(n);
    int num_spots = boost::connected_components(graph, labels.data());

    struct Spot {
        int num_pixels = 0, intensity = 0;
        uint32_t x_min = width, x_max = 0, y_min = height, y_max = 0;
        int z_min = depth, z_max = -1;
    };
    std::vector<Spot> expected(num_spots);
    for (size_t k = 0; k < mask.size(); ++k) {
        if (!mask[k]) continue;
        Spot &spot = expected[labels[vertex[k]]];
        uint32_t x = k % width;
        uint32_t y = (k % frame) / width;
        int z = k / frame;
        ++spot.num_pixels;
        spot.intensity += image[k];
        spot.x_min = std::min(spot.x_min, x);
        spot.x_max = std::max(spot.x_max, x);
        spot.y_min = std::min(spot.y_min, y);
        spot.y_max = std::max(spot.y_max, y);
        spot.z_min = std::min(spot.z_min, z);
        spot.z_max = std::max(spot.z_max, z);
    }

    // Spots from the spotfinder: one 2D slice per image, then the 3D pass
    std::vector<std::unique_ptr<ConnectedComponents>> slices;
    for (uint32_t z = 0; z < depth; ++z) {
        slices.push_back(std::make_unique<ConnectedComponents>(
          mask.data() + z * frame, image.data() + z * frame, width, height, 0));
    }
    auto spots = ConnectedComponents::find_3d_components(slices, width, height, 0, 0);

    ASSERT_EQ(spots.size(), expected.size()) << "number of spots differs from boost";
    for (size_t i = 0; i < spots.size(); ++i) {
        const auto &spot = spots[i];
        const auto &want = expected[i];
        ASSERT_EQ(spot.get_num_pixels(), want.num_pixels)
          << "pixel count of spot " << i << " differs from boost";
        ASSERT_EQ(spot.total_intensity(), want.intensity)
          << "total intensity of spot " << i << " differs from boost";
        ASSERT_EQ(spot.get_x_min(), want.x_min) << "x_min of spot " << i << " differs";
        ASSERT_EQ(spot.get_x_max(), want.x_max) << "x_max of spot " << i << " differs";
        ASSERT_EQ(spot.get_y_min(), want.y_min) << "y_min of spot " << i << " differs";
        ASSERT_EQ(spot.get_y_max(), want.y_max) << "y_max of spot " << i << " differs";
        ASSERT_EQ(spot.get_z_min(), want.z_min) << "z_min of spot " << i << " differs";
        ASSERT_EQ(spot.get_z_max(), want.z_max) << "z_max of spot " << i << " differs";
    }
}

INSTANTIATE_TEST_SUITE_P(FillFractions,
                         ConnectedComponents3DBoostParity,
                         ::testing::Values(0.05, 0.3, 0.6));
