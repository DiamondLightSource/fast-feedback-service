#include "frame_reader.hpp"

#include <algorithm>

FrameReader::FrameReader(dx2::ImageSource &source,
                         std::chrono::duration<double> timeout,
                         std::stop_token stop)
    : source_(source),
      timeout_(timeout),
      stop_(std::move(stop)),
      last_frame_received_(std::chrono::steady_clock::now()) {}

FrameReader::Result FrameReader::read(size_t frame, dx2::FrameView into) {
    // Wait with what is left of the time allowed since the last frame arrived
    const auto wait_start = std::chrono::steady_clock::now();
    const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
      timeout_ - (wait_start - last_frame_received_));
    if (!source_.wait_for_frame(
          frame, std::max(remaining, std::chrono::milliseconds{0}), stop_)) {
        return stop_.stop_requested() ? Result::Stopped : Result::TimedOut;
    }
    last_frame_received_ = std::chrono::steady_clock::now();
    time_waiting_ += last_frame_received_ - wait_start;

    // The source reads and decodes straight into the caller's buffer
    source_.read_frame_into(frame, into);
    return Result::Read;
}
