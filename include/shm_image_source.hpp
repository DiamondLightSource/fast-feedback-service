/**
 * @file shm_image_source.hpp
 * @brief Reads a detector stream that has been dumped to a directory, usually in
 *        /dev/shm, one file per message part.
 *
 * `start_1` is the stream's JSON header, `start_5` the pixel mask as raw 32-bit
 * integers, and `image_NNNNNN_2` the compressed data of frame N: a bitshuffle-LZ4
 * chunk with its 12-byte header, byte for byte what an HDF5 file would store. The
 * header fixes the frame count, shape and pixel type when the source is opened, and
 * frames are then read as their files appear.
 *
 * Files are written in place rather than renamed into position, so a frame's file can
 * exist before its data does. A frame counts as available once its file is non-empty;
 * one caught part way through being written fails to decode. Only unsigned 16- and
 * 32-bit frames are handled, which is all the stream produces for images.
 */

#pragma once

#include <dx2/image/chunk_decoder.hpp>
#include <dx2/image/image_source.hpp>
#include <filesystem>

#include "image_metadata.hpp"

class ShmImageSource : public dx2::ImageSource {
  public:
    /**
     * @param directory The directory the stream was dumped to.
     * @throws std::runtime_error if the header or mask cannot be read, or the mask is
     *         not the shape of the image.
     */
    explicit ShmImageSource(const std::filesystem::path &directory);

    /// Whether the header and the mask have both been written
    static bool ready(const std::filesystem::path &directory);

    /// The geometry, beam, scan and mask the stream's header describes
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
        return pixel_type_;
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
    std::filesystem::path frame_file(size_t frame) const;

    std::filesystem::path directory_;
    size_t num_frames_ = 0;
    dx2::FrameShape shape_{};
    dx2::PixelType pixel_type_{};
    ImageMetadata metadata_;
    std::optional<dx2::ChunkDecoder> decoder_;
};
