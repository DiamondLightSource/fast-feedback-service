#include "image_metadata.hpp"

#include <fmt/format.h>

#include <dx2/beam.hpp>
#include <dx2/detector.hpp>
#include <dx2/image/frame.hpp>
#include <dx2/image/h5_image_source.hpp>
#include <dx2/image/pixel_type.hpp>
#include <dx2/nxmx.hpp>
#include <dx2/scan.hpp>
#include <limits>
#include <stdexcept>

#include "ffs_logger.hpp"

namespace {

constexpr double METRES_PER_MILLIMETRE = 1e-3;

/// The largest value a pixel of the given type can hold
int64_t pixel_type_max(dx2::PixelType type) {
    return dx2::visit_pixel_type(type, [](auto tag) -> int64_t {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_integral_v<T>) {
            return static_cast<int64_t>(std::numeric_limits<T>::max());
        } else {
            return std::numeric_limits<int64_t>::max();
        }
    });
}

/**
 * @brief Reduce an NXmx pixel mask to one byte per pixel.
 *
 * The stored mask is a bit field in which each set bit names a reason the
 * pixel is unusable, so a pixel is valid exactly when its value is zero.
 */
std::vector<uint8_t> valid_pixels(const dx2::Frame &stored, dx2::FrameShape image) {
    if (stored.shape() != image) {
        throw std::runtime_error(
          fmt::format("The pixel mask is {}x{} but the images are {}x{}",
                      stored.shape()[0],
                      stored.shape()[1],
                      image[0],
                      image[1]));
    }
    std::vector<uint8_t> valid(image[0] * image[1]);
    dx2::visit_pixel_type(stored.type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        auto flags = stored.view().template as<T>();
        for (size_t i = 0; i < flags.size(); ++i) {
            valid[i] = flags[i] == T{} ? 1 : 0;
        }
    });
    return valid;
}

}  // namespace

ImageMetadata read_nexus_metadata(const dx2::H5ImageSource &source) {
    ImageMetadata metadata;
    const hid_t master = source.master();
    metadata.trusted_max = pixel_type_max(source.pixel_type());

    // The panel is read whole: pixel size, beam centre, distance and the
    // trusted range arrive together or not at all.
    try {
        const Panel panel =
          dx2::nxmx::read_panel(master, source.shape(), source.pixel_type());
        // dx2 orders both as (fast, slow), which is (x, y) here
        const auto pixel_size_mm = panel.get_pixel_size();
        const auto origin_mm = panel.get_origin();
        metadata.pixel_size = {
          static_cast<float>(pixel_size_mm[1] * METRES_PER_MILLIMETRE),
          static_cast<float>(pixel_size_mm[0] * METRES_PER_MILLIMETRE)};
        // The panel has fast along +x and slow along -y, with its origin at
        // the corner of the first pixel, so the beam centre is the origin's
        // offset from the beam in each direction.
        metadata.beam_center = {static_cast<float>(origin_mm[1] / pixel_size_mm[1]),
                                static_cast<float>(-origin_mm[0] / pixel_size_mm[0])};
        metadata.detector_distance =
          static_cast<float>(panel.get_directed_distance() * METRES_PER_MILLIMETRE);
        metadata.trusted_max = static_cast<int64_t>(panel.get_trusted_range()[1]);
    } catch (const std::runtime_error &e) {
        logger.warn(
          "No detector geometry read from {}: {}", source.path().string(), e.what());
    }

    try {
        metadata.wavelength =
          static_cast<float>(dx2::nxmx::read_beam(master).get_wavelength());
    } catch (const std::runtime_error &e) {
        logger.warn("No wavelength read from {}: {}", source.path().string(), e.what());
    }

    // A file with no rotation axis holds stills, which is the default
    try {
        const auto oscillation = dx2::nxmx::read_scan(master).get_oscillation();
        metadata.oscillation = {static_cast<float>(oscillation[0]),
                                static_cast<float>(oscillation[1])};
    } catch (const std::runtime_error &e) {
        logger.debug("No rotation read from {}: {}", source.path().string(), e.what());
    }

    if (auto stored = dx2::nxmx::read_pixel_mask(master)) {
        metadata.mask = valid_pixels(*stored, source.shape());
    }

    return metadata;
}
