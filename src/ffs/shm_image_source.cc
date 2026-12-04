#include "shm_image_source.hpp"

#include <fmt/format.h>
#include <fmt/std.h>

#include <dx2/image/compression.hpp>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <vector>

using json = nlohmann::json;

namespace {

/// The pipeline the stream compresses every frame with: bitshuffle with LZ4, at the
/// block size bitshuffle chooses for itself
dx2::FilterPipeline stream_pipeline(dx2::PixelType type) {
    const auto elem_size = static_cast<unsigned>(dx2::pixel_size(type));
    const auto lz4 = static_cast<unsigned>(dx2::BitshuffleCompressor::LZ4);
    return {{dx2::FilterStage{.id = dx2::bitshuffle_filter_id,
                              .flags = 0,
                              .cd_values = {0, 0, elem_size, 0, lz4},
                              .name = "bitshuffle"}}};
}

/// Read a whole file, replacing what the buffer held
void read_file(const std::filesystem::path &file, std::vector<std::byte> &into) {
    std::ifstream f(file, std::ios::in | std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error(fmt::format("Could not open {}", file));
    }
    into.resize(static_cast<size_t>(f.tellg()));
    f.seekg(0);
    f.read(reinterpret_cast<char *>(into.data()),
           static_cast<std::streamsize>(into.size()));
    if (!f) {
        throw std::runtime_error(fmt::format("Could not read {}", file));
    }
}

}  // namespace

ShmImageSource::ShmImageSource(const std::filesystem::path &directory)
    : directory_(directory) {
    // The header fixes the frame count, shape and pixel type
    const auto header_file = directory_ / "start_1";
    std::ifstream f(header_file);
    if (!f) {
        throw std::runtime_error(fmt::format("Could not open {}", header_file));
    }
    const json header = json::parse(f);

    num_frames_ = header["nimages"].template get<size_t>()
                  * header["ntrigger"].template get<size_t>();
    shape_ = {header["y_pixels_in_detector"].template get<size_t>(),
              header["x_pixels_in_detector"].template get<size_t>()};
    const auto bit_depth = header["bit_depth_image"].template get<unsigned>();
    if (bit_depth == 16) {
        pixel_type_ = dx2::PixelType::UInt16;
    } else if (bit_depth == 32) {
        pixel_type_ = dx2::PixelType::UInt32;
    } else {
        throw std::runtime_error(fmt::format(
          "Stream images are {}-bit; only 16 and 32 are handled", bit_depth));
    }
    decoder_.emplace(stream_pipeline(pixel_type_), pixel_type_, shape_[0] * shape_[1]);

    // The stream gives the distance in millimetres and everything else in the units
    // the metadata uses
    metadata_.trusted_max =
      header["countrate_correction_count_cutoff"].template get<int64_t>();
    if (header.contains("wavelength")) {
        metadata_.wavelength = header["wavelength"].template get<float>();
    }
    metadata_.detector_distance =
      header["detector_distance"].template get<float>() / 1000;
    metadata_.pixel_size = {header["y_pixel_size"].template get<float>(),
                            header["x_pixel_size"].template get<float>()};
    metadata_.beam_center = {header["beam_center_y"].template get<float>(),
                             header["beam_center_x"].template get<float>()};
    if (header.contains("omega_start") && header.contains("omega_increment")) {
        metadata_.oscillation = {header["omega_start"].template get<float>(),
                                 header["omega_increment"].template get<float>()};
    }

    // The mask is a bit field with one 32-bit value per pixel; zero is a good pixel
    const size_t num_pixels = shape_[0] * shape_[1];
    const auto mask_file = directory_ / "start_5";
    std::vector<std::byte> stored;
    read_file(mask_file, stored);
    if (stored.size() != num_pixels * sizeof(int32_t)) {
        throw std::runtime_error(
          fmt::format("{} holds {} bytes, not the {} of a {}x{} mask",
                      mask_file,
                      stored.size(),
                      num_pixels * sizeof(int32_t),
                      shape_[0],
                      shape_[1]));
    }
    const auto *flags = reinterpret_cast<const int32_t *>(stored.data());
    std::vector<uint8_t> valid(num_pixels);
    for (size_t i = 0; i < num_pixels; ++i) {
        valid[i] = flags[i] == 0 ? 1 : 0;
    }
    metadata_.mask = std::move(valid);
}

bool ShmImageSource::ready(const std::filesystem::path &directory) {
    return std::filesystem::exists(directory / "start_1")
           && std::filesystem::exists(directory / "start_5");
}

std::filesystem::path ShmImageSource::frame_file(size_t frame) const {
    return directory_ / fmt::format("image_{:06d}_2", frame);
}

bool ShmImageSource::frame_available(size_t frame) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(frame_file(frame), ec);
    return !ec && size > 0;
}

dx2::RawChunk ShmImageSource::read_raw_chunk(size_t, std::span<std::byte>) {
    throw std::runtime_error("A shared memory stream does not hand out raw chunks");
}

void ShmImageSource::read_frame_into(size_t frame, dx2::FrameView dst) {
    if (dst.type() != pixel_type_ || dst.shape() != shape_) {
        throw std::runtime_error(
          fmt::format("Frame {} asked for as {}x{} {}, but the stream holds {}x{} {}",
                      frame,
                      dst.shape()[0],
                      dst.shape()[1],
                      dx2::pixel_type_name(dst.type()),
                      shape_[0],
                      shape_[1],
                      dx2::pixel_type_name(pixel_type_)));
    }
    // One compressed frame per thread, kept between calls to avoid reallocating
    thread_local std::vector<std::byte> stored;
    read_file(frame_file(frame), stored);
    decoder_->decode(stored, 0, dst.bytes());
}
