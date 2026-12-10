/**
 * @file image_metadata.hpp
 * @brief What a program needs to know about a set of images besides their pixels, in
 *        the units and orderings the programs already use.
 *
 * An image source hands out frames and nothing else. The geometry, the beam, the scan
 * and the mask come from wherever that source keeps them: a NeXus master for HDF5 data,
 * a header for CBF, the command line when the source has none. ImageMetadata is the
 * common form they are all reduced to, read once when the source is opened.
 *
 * Detector quantities are optional as a group. The reader for NeXus builds a single
 * flat panel, so a file with more than one detector module, or with any of the pixel
 * size, beam centre or distance missing, leaves all three unset and the trusted maximum
 * at the limit of the pixel type. A program then takes its geometry from the command
 * line or stops.
 */

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace dx2 {
class H5ImageSource;
}

struct ImageMetadata {
    /// Wavelength of the beam, in Å
    std::optional<float> wavelength;
    /// Pixel size as (y, x), in METRES
    std::optional<std::array<float, 2>> pixel_size;
    /// Beam centre as (y, x), in PIXELS
    std::optional<std::array<float, 2>> beam_center;
    /// Sample to detector distance, in METRES
    std::optional<float> detector_distance;
    /// Rotation as (start, width), in DEGREES; a width of zero is a still
    std::array<float, 2> oscillation{0.0f, 0.0f};
    /// Largest count a pixel may hold and still be trusted
    int64_t trusted_max = 0;
    /// One byte per pixel in row-major order, 1 for a valid pixel and 0 for a
    /// masked one; unset when the source has no mask
    std::optional<std::vector<uint8_t>> mask;
};

/**
 * @brief Read the metadata of a NeXus file through its open image source.
 *
 * A quantity the file does not hold is left unset, or at its default, with the reason
 * logged. dx2 works in millimetres and orders a panel as (fast, slow); the conversion
 * to the units and orderings above is done here and nowhere else.
 *
 * @param source The open source; its master file is read, not its frames.
 * @return The metadata, with the mask already reduced to valid and masked.
 * @throws std::runtime_error if the mask is not the shape of the image.
 */
ImageMetadata read_nexus_metadata(const dx2::H5ImageSource &source);
