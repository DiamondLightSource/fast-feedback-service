#include "cbf_image_source.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <limits>
#include <regex>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

/// Decompress CBF "byte_offset" packed data into an output array.
///
/// Values are accumulated as signed 32-bit and then converted to Tout,
/// so negative (masked) pixels wrap when Tout is unsigned. Callers rely
/// on the reader mask, not the pixel values, to exclude these.
///
/// @returns The number of values written.
template <typename Tout>
size_t cbf_decompress(const uint8_t *packed,
                      std::size_t packed_sz,
                      Tout *values,
                      std::size_t values_sz) {
    int32_t current = 0;
    size_t j = 0;
    size_t n = 0;

    // The format is little-endian, irrespective of host
    auto read_le16 = [&](size_t at) -> int16_t {
        return static_cast<int16_t>(packed[at] | (packed[at + 1] << 8));
    };
    auto read_le32 = [&](size_t at) -> int32_t {
        return static_cast<int32_t>(static_cast<uint32_t>(packed[at])
                                    | (static_cast<uint32_t>(packed[at + 1]) << 8)
                                    | (static_cast<uint32_t>(packed[at + 2]) << 16)
                                    | (static_cast<uint32_t>(packed[at + 3]) << 24));
    };

    while (j < packed_sz && n < values_sz) {
        int8_t delta8 = static_cast<int8_t>(packed[j]);
        j += 1;
        if (delta8 != -0x80) {
            current += delta8;
        } else {
            if (j + 2 > packed_sz) break;
            int16_t delta16 = read_le16(j);
            j += 2;
            if (delta16 != -0x8000) {
                current += delta16;
            } else {
                if (j + 4 > packed_sz) break;
                current += read_le32(j);
                j += 4;
            }
        }
        values[n++] = static_cast<Tout>(current);
    }
    return n;
}

/// Marks the start of the binary data section in a CBF file
constexpr std::array<uint8_t, 4> BINARY_MARKER = {0x0c, 0x1a, 0x04, 0xd5};

/// Read an entire file into a byte array
auto read_file(const std::string &filename) -> std::vector<uint8_t> {
    std::ifstream f(filename, std::ios::in | std::ios::binary);
    if (!f) {
        throw std::runtime_error(fmt::format("Could not open CBF file {}", filename));
    }
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

/// Find the binary data section, or throw.
///
/// Uses the X-Binary-Size MIME header, if present, to bound the length.
auto find_binary_data(std::vector<uint8_t> &data, const std::string &filename)
  -> std::span<uint8_t> {
    auto it =
      std::search(data.begin(), data.end(), BINARY_MARKER.begin(), BINARY_MARKER.end());
    if (it == data.end()) {
        throw std::runtime_error(
          fmt::format("Could not find binary section in CBF file {}", filename));
    }
    size_t start = std::distance(data.begin(), it) + BINARY_MARKER.size();
    size_t size = data.size() - start;

    static const std::regex re_size(R"(X-Binary-Size:\s*([0-9]+))");
    std::string header(data.begin(), it);
    std::smatch m;
    if (std::regex_search(header, m, re_size)) {
        size = std::min<size_t>(size, std::stoull(m[1]));
    }
    return {data.data() + start, size};
}

/// Expand a '#' template to a specific image number
auto expand_template(const std::string &template_path, size_t index) -> std::string {
    auto first = template_path.find('#');
    auto last = template_path.rfind('#');
    return fmt::format("{}{:0{}d}{}",
                       template_path.substr(0, first),
                       index,
                       last - first + 1,
                       template_path.substr(last + 1));
}

auto parse_float(const std::string &s) -> float {
    return std::stof(s);
}

/// Decode a whole image, or throw if the data runs out first
template <typename Tout>
void decompress_image(std::span<const uint8_t> packed,
                      std::span<Tout> values,
                      const std::string &filename) {
    const size_t written =
      cbf_decompress(packed.data(), packed.size(), values.data(), values.size());
    if (written != values.size()) {
        throw std::runtime_error(fmt::format("CBF {} decompressed to {} pixels, not {}",
                                             filename,
                                             written,
                                             values.size()));
    }
}

}  // namespace

std::string CbfImageSource::filename_for(const std::string &path, size_t index) {
    return is_template(path) ? expand_template(path, index) : path;
}

CbfImageSource::CbfImageSource(const std::string &path,
                               size_t num_images,
                               size_t first_index)
    : path_(path), num_frames_(is_template(path) ? num_images : 1) {
    const auto first_filename = filename_for(path_, first_index);
    auto file_data = read_file(first_filename);
    const auto binary_data = find_binary_data(file_data, first_filename);

    // Parse the text header. This is the (mini)CBF header, and the MIME
    // header immediately before the binary section.
    std::string header(file_data.data(), binary_data.data());
    std::optional<size_t> fast, slow;

    // Matches e.g. "# Beam_xy (1263.40, 1318.60) pixels"
    const std::regex re_beam_xy(
      R"(Beam_xy\s*\(\s*([-0-9.eE+]+)\s*,\s*([-0-9.eE+]+)\s*\))");
    const std::regex re_pixel_size(
      R"(Pixel_size\s+([-0-9.eE+]+)\s*m\s*x\s*([-0-9.eE+]+)\s*m)");
    const std::regex re_wavelength(R"(Wavelength\s+([-0-9.eE+]+)\s*A)");
    const std::regex re_distance(R"(Detector_distance\s+([-0-9.eE+]+)\s*m)");
    const std::regex re_cutoff(R"(Count_cutoff\s+([0-9]+))");
    const std::regex re_fast(R"(X-Binary-Size-Fastest-Dimension:\s*([0-9]+))");
    const std::regex re_slow(R"(X-Binary-Size-Second-Dimension:\s*([0-9]+))");

    std::smatch m;
    if (std::regex_search(header, m, re_fast)) fast = std::stoul(m[1]);
    if (std::regex_search(header, m, re_slow)) slow = std::stoul(m[1]);
    if (!fast || !slow) {
        throw std::runtime_error(
          fmt::format("Could not read image dimensions from CBF {}", first_filename));
    }
    shape_ = {*slow, *fast};

    if (std::regex_search(header, m, re_wavelength)) {
        metadata_.wavelength = parse_float(m[1]);
    }
    if (std::regex_search(header, m, re_distance)) {
        metadata_.detector_distance = parse_float(m[1]);
    }
    if (std::regex_search(header, m, re_pixel_size)) {
        // Header is (x, y); the metadata is (y, x)
        metadata_.pixel_size = {{parse_float(m[2]), parse_float(m[1])}};
    }
    if (std::regex_search(header, m, re_beam_xy)) {
        metadata_.beam_center = {{parse_float(m[2]), parse_float(m[1])}};
    }
    metadata_.trusted_max = std::numeric_limits<int32_t>::max();
    if (std::regex_search(header, m, re_cutoff)) {
        metadata_.trusted_max = std::stoll(m[1]);
    }

    // Generate the mask from the first image: negative pixels are invalid
    const size_t num_pixels = shape_[0] * shape_[1];
    std::vector<int32_t> image_data(num_pixels);
    decompress_image<int32_t>(binary_data, image_data, first_filename);
    std::vector<uint8_t> valid(num_pixels);
    for (size_t px = 0; px < num_pixels; ++px) {
        valid[px] = image_data[px] >= 0;
    }
    metadata_.mask = std::move(valid);
}

bool CbfImageSource::frame_available(size_t frame) {
    return std::filesystem::exists(filename_for(path_, frame));
}

dx2::RawChunk CbfImageSource::read_raw_chunk(size_t, std::span<std::byte>) {
    throw std::runtime_error("A CBF source does not hand out raw chunks");
}

void CbfImageSource::read_frame_into(size_t frame, dx2::FrameView dst) {
    if (dst.shape() != shape_) {
        throw std::runtime_error(
          fmt::format("Frame {} asked for as {}x{}, but the CBF images are {}x{}",
                      frame,
                      dst.shape()[0],
                      dst.shape()[1],
                      shape_[0],
                      shape_[1]));
    }
    const auto filename = filename_for(path_, frame);
    auto file_data = read_file(filename);
    const auto binary_data = find_binary_data(file_data, filename);
    // as() throws unless the view is of unsigned 32-bit pixels
    decompress_image<uint32_t>(binary_data, dst.as<uint32_t>(), filename);
}
