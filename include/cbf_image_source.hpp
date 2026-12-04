/**
 * @file cbf_image_source.hpp
 * @brief Reads PILATUS-style miniCBF images, compressed with the byte_offset scheme,
 *        one file per image.
 *
 * The path is either a single CBF file or a template in which a run of `#` stands for
 * the image number, such as `image_#####.cbf`. A frame index is the file number
 * itself, so the first frame of a template is the number it was opened with and not
 * zero; a single file answers to every index. The shape, the geometry and the mask
 * are read from the first image when the source is opened.
 *
 * The format stores signed 32-bit values and uses negative ones for module gaps and
 * bad pixels. The mask marks every pixel that is negative in the first image, as DIALS
 * does for these detectors. Frames are handed out as unsigned 32-bit, so a negative
 * value wraps to a very large count; the mask, not the value, is what excludes it. A
 * pixel that turns negative only in a later image is therefore not excluded.
 */

#pragma once

#include <dx2/image/image_source.hpp>
#include <string>

#include "image_metadata.hpp"

class CbfImageSource : public dx2::ImageSource {
  public:
    /**
     * @param path A CBF filename, or a `#` template.
     * @param num_images The number of images; ignored for a single file.
     * @param first_index The file number of the first image, for a template.
     * @throws std::runtime_error if the first image cannot be read.
     */
    CbfImageSource(const std::string &path, size_t num_images, size_t first_index);

    /// Whether a path names a `#` template rather than a single file
    static bool is_template(const std::string &path) {
        return path.find('#') != std::string::npos;
    }
    /// The file that holds an image number, for a single file or a template
    static std::string filename_for(const std::string &path, size_t index);

    /// The geometry, beam and mask read from the first image; treated as stills
    const ImageMetadata &metadata() const {
        return metadata_;
    }

    size_t num_frames() const override {
        return num_frames_;
    }
    dx2::FrameShape shape() const override {
        return shape_;
    }
    dx2::PixelType pixel_type() const override {
        return dx2::PixelType::UInt32;
    }
    bool supports_raw_chunks() const override {
        return false;
    }
    size_t max_raw_chunk_bytes() const override {
        return 0;
    }
    std::optional<dx2::ChunkInfo> chunk_info(size_t) override {
        return std::nullopt;
    }
    bool frame_available(size_t frame) override;
    dx2::RawChunk read_raw_chunk(size_t frame, std::span<std::byte> dst) override;
    void read_frame_into(size_t frame, dx2::FrameView dst) override;

  private:
    std::string path_;
    size_t num_frames_ = 0;
    dx2::FrameShape shape_{};
    ImageMetadata metadata_;
};
