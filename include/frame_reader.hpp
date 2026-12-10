/**
 * @file frame_reader.hpp
 * @brief One worker thread's reading of frames from a source it shares with others.
 *
 * A program is often started before the detector has written anything, so each frame
 * is waited for before it is read. The wait is bounded by how long it has been since
 * this thread last received a frame, not by how long this one frame has taken: a
 * collection that is still producing images keeps every thread going, and one that
 * has stalled stops them all after a single timeout. The clock starts when the reader
 * is constructed.
 *
 * The source is shared and safe to call from many threads. The reader is not: it holds
 * one thread's clock and one thread's total, so each worker has its own. What to do
 * about a timeout is left to the caller, since the programs differ in how they report
 * one.
 */

#pragma once

#include <chrono>
#include <cstdint>
#include <dx2/image/frame.hpp>
#include <dx2/image/image_source.hpp>
#include <dx2/image/pixel_type.hpp>
#include <span>
#include <stop_token>

class FrameReader {
  public:
    enum class Result : uint8_t {
        Read,      ///< The frame was decoded into the buffer
        TimedOut,  ///< No frame arrived within the time allowed
        Stopped,   ///< A stop was requested while waiting
    };

    /**
     * @param source The source every worker reads from; it must outlive the reader.
     * @param timeout The longest this thread may go without receiving a frame.
     * @param stop Ends a wait early when a stop is requested.
     */
    FrameReader(dx2::ImageSource &source,
                std::chrono::duration<double> timeout,
                std::stop_token stop);

    /**
     * @brief Wait for a frame, then read and decode it.
     *
     * @param frame The frame's index in the source.
     * @param into A view of the source's own pixel type and shape.
     * @return What happened; the buffer is written only for Result::Read.
     * @throws std::runtime_error if the view does not match the source or the frame
     *         cannot be read or decoded.
     */
    Result read(size_t frame, dx2::FrameView into);

    /// As above, into a buffer of one frame's pixels in row-major order
    template <typename pixel_t>
    Result read(size_t frame, std::span<pixel_t> into) {
        return read(frame,
                    dx2::FrameView{std::as_writable_bytes(into),
                                   dx2::pixel_type_of_v<pixel_t>,
                                   source_.shape()});
    }

    /// The time this thread has spent waiting for frames that then arrived
    std::chrono::duration<double> time_waiting() const {
        return time_waiting_;
    }

  private:
    dx2::ImageSource &source_;
    std::chrono::duration<double> timeout_;
    std::stop_token stop_;
    std::chrono::steady_clock::time_point last_frame_received_;
    std::chrono::duration<double> time_waiting_{0};
};
