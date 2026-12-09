/**
 * @file test_connected_components.cc
 * @brief Unit tests for 2D and 3D spot labelling and Reflection3D peak
 * selection (connected_components).
 *
 * Tests that 2D labelling joins pixels only to neighbours on the
 * detector, not to neighbours in raster order, and that 2D and 3D
 * labelling give the spots of each drawing in drawn_spots.hpp, in the
 * order drawn.
 *
 * Tests tie-breaking in peak_centroid_distance(): when several pixels
 * share the maximum intensity, the peak is the pixel nearest the
 * centroid rather than the first in z, y, x order (see
 * https://github.com/dials/dials/issues/3014). The selected peak is
 * read back through the returned peak-centroid distance.
 */

#include <gtest/gtest.h>

#include <climits>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "connected_components.hpp"
#include "drawn_spots.hpp"

namespace {

/// Build a single-frame signal (z = 0) at integer pixel (x, y).
Signal make_signal(uint32_t x, uint32_t y, uint32_t intensity) {
    return Signal{x, y, 0, intensity, 0};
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
    std::vector<Signal> pixels = {
      make_signal(0, 0, 2),
      make_signal(3, 0, 8),  // unique maximum
    };
    Reflection3D reflection(pixels);

    auto [com_x, com_y, com_z] = reflection.center_of_mass();
    float expected = distance_to_com(3, 0, 0, com_x, com_y, com_z);

    EXPECT_FLOAT_EQ(reflection.peak_centroid_distance(), expected);
}

// Two pixels share the maximum value. The intensity mass (and so the
// centroid) sits in the high-x, high-y corner, so the tie breaks to the
// pixel nearest the centroid, not the (0, 0) pixel that wins the old z,
// y, x ordering. See https://github.com/dials/dials/issues/3014.
TEST(ReflectionPeakSelection, TieResolvedByCentroid) {
    std::vector<Signal> pixels;

    // Blob of intensity in the high-x, high-y corner so the centroid sits there.
    for (uint32_t y = 3; y <= 5; ++y) {
        for (uint32_t x = 3; x <= 5; ++x) {
            pixels.push_back(make_signal(x, y, 5));
        }
    }
    pixels.push_back(make_signal(0, 0, 10));  // far, z/y/x-first maximum
    pixels.push_back(make_signal(5, 5, 10));  // near the centroid
    Reflection3D reflection(pixels);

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
    std::vector<uint8_t> image(width * height, 1);

    ConnectedComponents components(mask, image.data(), width, height, 0);
    const auto &boxes = components.get_boxes();

    ASSERT_EQ(boxes.size(), 2u) << "row-end and row-start pixels were joined";
    EXPECT_EQ(boxes[0].l, 3u) << "first spot should be the row 0 pixel";
    EXPECT_EQ(boxes[0].t, 0u) << "first spot should be the row 0 pixel";
    EXPECT_EQ(boxes[1].l, 0u) << "second spot should be the row 1 pixel";
    EXPECT_EQ(boxes[1].t, 1u) << "second spot should be the row 1 pixel";
}

namespace {

/// What a spot should be: its size, total intensity and bounding box.
struct ExpectedSpot {
    int num_pixels = 0, intensity = 0;
    uint32_t x_min = UINT32_MAX, x_max = 0, y_min = UINT32_MAX, y_max = 0;
    int z_min = INT_MAX, z_max = INT_MIN;
};

/// Intensity of the pixel at z-major index k, varied so that spots of the
/// same size do not have the same total.
uint32_t intensity_at(size_t k) {
    return static_cast<uint32_t>(k % 7 + 1);
}

/// The spots a drawn stack must produce, in order.
std::vector<ExpectedSpot> expected_spots(const DrawnStack &stack) {
    const size_t frame = static_cast<size_t>(stack.width) * stack.height;
    std::vector<ExpectedSpot> expected(stack.num_spots);
    size_t strong = 0;
    for (size_t k = 0; k < stack.mask.size(); ++k) {
        if (!stack.mask[k]) continue;
        ExpectedSpot &spot = expected[stack.labels[strong++]];
        uint32_t x = k % stack.width;
        uint32_t y = (k % frame) / stack.width;
        int z = k / frame;
        ++spot.num_pixels;
        spot.intensity += intensity_at(k);
        spot.x_min = std::min(spot.x_min, x);
        spot.x_max = std::max(spot.x_max, x);
        spot.y_min = std::min(spot.y_min, y);
        spot.y_max = std::max(spot.y_max, y);
        spot.z_min = std::min(spot.z_min, z);
        spot.z_max = std::max(spot.z_max, z);
    }
    return expected;
}

/// Compares spots with the expected ones position by position.
void expect_same_spots(const std::vector<Reflection3D> &spots,
                       const std::vector<ExpectedSpot> &expected) {
    ASSERT_EQ(spots.size(), expected.size()) << "number of spots differs";
    for (size_t i = 0; i < spots.size(); ++i) {
        const auto &spot = spots[i];
        const auto &want = expected[i];
        ASSERT_EQ(spot.get_num_pixels(), want.num_pixels)
          << "pixel count of spot " << i << " differs";
        ASSERT_EQ(spot.total_intensity(), want.intensity)
          << "total intensity of spot " << i << " differs";
        ASSERT_EQ(spot.get_x_min(), want.x_min) << "x_min of spot " << i << " differs";
        ASSERT_EQ(spot.get_x_max(), want.x_max) << "x_max of spot " << i << " differs";
        ASSERT_EQ(spot.get_y_min(), want.y_min) << "y_min of spot " << i << " differs";
        ASSERT_EQ(spot.get_y_max(), want.y_max) << "y_max of spot " << i << " differs";
        ASSERT_EQ(spot.get_z_min(), want.z_min) << "z_min of spot " << i << " differs";
        ASSERT_EQ(spot.get_z_max(), want.z_max) << "z_max of spot " << i << " differs";
    }
}

/// Spots from the rotation path: one 2D slice per frame, then the 3D pass.
SpotList spots_3d(const DrawnStack &stack, const std::vector<uint32_t> &image) {
    const size_t frame = static_cast<size_t>(stack.width) * stack.height;
    std::vector<std::unique_ptr<ConnectedComponents>> slices;
    for (uint32_t z = 0; z < stack.depth; ++z) {
        slices.push_back(
          std::make_unique<ConnectedComponents>(stack.mask.data() + z * frame,
                                                image.data() + z * frame,
                                                stack.width,
                                                stack.height,
                                                0));
    }
    return ConnectedComponents::find_3d_components(std::move(slices), 0, 0);
}

std::vector<uint32_t> image_for(const DrawnStack &stack) {
    std::vector<uint32_t> image(stack.mask.size());
    for (size_t k = 0; k < image.size(); ++k) {
        image[k] = intensity_at(k);
    }
    return image;
}

std::string drawing_name(const ::testing::TestParamInfo<Drawing> &info) {
    return info.param.name;
}

}  // namespace

// Spots are compared one by one because spot order is the output order.
class DrawnSpots2D : public ::testing::TestWithParam<Drawing> {};
class DrawnSpots3D : public ::testing::TestWithParam<Drawing> {};

// A single drawn frame labelled on the stills path -> the drawn spots, in
// the drawn order.
TEST_P(DrawnSpots2D, StillsPathMatchesDrawing) {
    DrawnStack stack = read_drawing(GetParam());
    std::vector<uint32_t> image = image_for(stack);

    ConnectedComponents components(
      stack.mask.data(), image.data(), stack.width, stack.height, 0);
    SpotList result = components.find_2d_components(0, 0);

    expect_same_spots(result.spots, expected_spots(stack));
}

// A single drawn frame on the rotation path, as a one-frame stack -> the
// same spots. Checks the 3D pass leaves 2D connectivity untouched.
TEST_P(DrawnSpots2D, RotationPathMatchesDrawing) {
    DrawnStack stack = read_drawing(GetParam());
    SpotList result = spots_3d(stack, image_for(stack));

    expect_same_spots(result.spots, expected_spots(stack));
}

// A drawn stack of frames on the rotation path -> the drawn spots, in the
// drawn order, joined across frames only between neighbouring frames.
TEST_P(DrawnSpots3D, RotationPathMatchesDrawing) {
    DrawnStack stack = read_drawing(GetParam());
    SpotList result = spots_3d(stack, image_for(stack));

    expect_same_spots(result.spots, expected_spots(stack));
}

INSTANTIATE_TEST_SUITE_P(Drawings,
                         DrawnSpots2D,
                         ::testing::ValuesIn(drawings_2d),
                         drawing_name);
INSTANTIATE_TEST_SUITE_P(Drawings,
                         DrawnSpots3D,
                         ::testing::ValuesIn(drawings_3d),
                         drawing_name);
