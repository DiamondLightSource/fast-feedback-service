#include "spotfinder.cuh"

#include <bitshuffle.h>
#include <lodepng.h>
#include <spdlog/spdlog.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/connected_components.hpp>
#include <cassert>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <dx2/detector.hpp>
#include <dx2/image/h5_image_source.hpp>
#include <dx2/reflection.hpp>
#include <dx2/scan.hpp>
#include <iostream>
#include <limits>
#include <memory>
#include <ranges>
#include <stop_token>
#include <thread>
#include <utility>

#include "banner.hpp"
#include "cbf_image_source.hpp"
#include "common.hpp"
#include "connected_components/connected_components.hpp"
#include "cuda_arg_parser.hpp"
#include "cuda_common.hpp"
#include "ffs_logger.hpp"
#include "h5read.h"
#include "image_metadata.hpp"
#include "kernels/masking.cuh"
#include "shm_image_source.hpp"
#include "spotfinder/launch_geometry.hpp"
#include "standalone.h"
#include "thread_count.hpp"
#include "version.hpp"

using namespace std::chrono_literals;
using json = nlohmann::json;

/**
 * @brief An image whose compressed data could not be decoded.
 *
 * Recoverable: the image is skipped and the run continues. Any other
 * exception reaching a worker's handler stops the whole run.
 */
struct image_decode_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Global stop token for picking up user cancellation
std::stop_source global_stop;

// Function for passing to std::signal to register the stop request
extern "C" void stop_processing(int sig) {
    if (global_stop.stop_requested()) {
        // We already requested before, but we want it faster. Abort.
        std::quick_exit(1);
    } else {
        fmt::print("Running interrupted by user request\n");
        global_stop.request_stop();
    }
}

bool are_close(float a, float b, float tolerance) {
    return std::fabs(a - b) < tolerance;
}

/**
 * @brief Where a run's images come from.
 *
 * Exactly one member is set. NeXus files, shared memory streams and CBF read through a
 * dx2 image source; the generated sample images still read through the old reader.
 */
struct PixelSource {
    dx2::ImageSource *images = nullptr;
    Reader *legacy = nullptr;

    /// The number of images the source holds now; a file being written grows
    size_t num_frames() const {
        return images ? images->num_frames() : legacy->get_number_of_images();
    }
    /// The image shape as {slow, fast}, in PIXELS
    std::array<size_t, 2> shape() const {
        return images ? images->shape() : legacy->image_shape();
    }
};

/**
 * @brief The metadata of a source that still reads through the old reader.
 *
 * Only the generated sample images are left on it.
 */
ImageMetadata metadata_from_reader(const Reader &reader) {
    ImageMetadata metadata;
    metadata.wavelength = reader.get_wavelength();
    metadata.pixel_size = reader.get_pixel_size();
    metadata.beam_center = reader.get_beam_center();
    metadata.detector_distance = reader.get_detector_distance();
    metadata.oscillation = reader.get_oscillation();
    metadata.trusted_max = reader.get_trusted_range()[1];
    if (auto mask = reader.get_mask()) {
        metadata.mask = std::vector<uint8_t>(mask->begin(), mask->end());
    }
    return metadata;
}

/// Copy a mask of valid pixels into a pitched GPU area, all valid when absent
auto upload_mask(const std::optional<std::vector<uint8_t>> &host_mask,
                 size_t width,
                 size_t height) -> PitchedMalloc<uint8_t> {
    auto [dev_mask, device_mask_pitch] =
      make_cuda_pitched_malloc<uint8_t>(width, height);

    size_t valid_pixels = 0;
    CudaEvent start, end;
    if (host_mask) {
        // Count how many valid Mpx in this mask
        for (size_t i = 0; i < width * height; ++i) {
            if ((*host_mask)[i]) {
                valid_pixels += 1;
            }
        }
        start.record();
        cuda_check(cudaMemcpy2D(dev_mask.get(),
                                device_mask_pitch,
                                host_mask->data(),
                                width,
                                width,
                                height,
                                cudaMemcpyHostToDevice));
    } else {
        valid_pixels = width * height;
        start.record();
        cuda_check(cudaMemset(dev_mask.get(), 1, device_mask_pitch * height));
    }
    end.record();
    end.synchronize();

    float memcpy_time = end.elapsed_time(start);
    fmt::print("Uploaded mask ({:.2f} Mpx) in {:.2f} ms ({:.1f} GBps)\n",
               static_cast<float>(valid_pixels) / 1e6,
               memcpy_time,
               GBps(memcpy_time, width * height));

    return PitchedMalloc{
      dev_mask,
      width,
      height,
      device_mask_pitch,
    };
}

void apply_resolution_filtering(PitchedMalloc<uint8_t> mask,
                                int width,
                                int height,
                                float wavelength,
                                detector_geometry detector,
                                float dmin,
                                float dmax,
                                cudaStream_t stream = 0) {
    // Define the block size and grid size for the kernel
    dim3 threadsPerBlock(RESOLUTION_MASK_BLOCK_X, RESOLUTION_MASK_BLOCK_Y);
    dim3 numBlocks((width + threadsPerBlock.x - 1) / threadsPerBlock.x,
                   (height + threadsPerBlock.y - 1) / threadsPerBlock.y);

    // Set the parameters for the resolution mask kernel
    ResolutionMaskParams params{.mask_pitch = mask.pitch,
                                .width = width,
                                .height = height,
                                .wavelength = wavelength,
                                .detector = detector,
                                .dmin = dmin,
                                .dmax = dmax};

    // Launch the kernel to apply resolution filtering
    call_apply_resolution_mask(
      numBlocks, threadsPerBlock, 0, stream, mask.get(), params);

    cuda_check(cudaStreamSynchronize(stream));
}

void wait_for_ready_for_read(const std::string &path,
                             std::function<bool(const std::string &)> checker,
                             float timeout = 120.0f) {
    if (!checker(path)) {
        auto start_time = std::chrono::high_resolution_clock::now();
        auto message_prefix =
          fmt::format("Waiting for \033[1;35m{}\033[0m to be ready for read", path);
        std::vector<std::string> ball = {
          "( ●    )",
          "(  ●   )",
          "(   ●  )",
          "(    ● )",
          "(     ●)",
          "(    ● )",
          "(   ●  )",
          "(  ●   )",
          "( ●    )",
          "(●     )",
        };
        int i = 0;
        while (!checker(path)) {
            auto wait_time = std::chrono::duration_cast<std::chrono::duration<double>>(
                               std::chrono::high_resolution_clock::now() - start_time)
                               .count();
            fmt::print("\r{}  {} [{:4.1f} s] ", message_prefix, ball[i], wait_time);
            i = (i + 1) % ball.size();
            std::cout << std::flush;

            if (wait_time > timeout) {
                fmt::print("\nError: Waited too long for read availability\n");
                std::exit(1);
            }
            std::this_thread::sleep_for(80ms);
        }
        fmt::print("\n");
    }
}

/**
 * @brief Struct to store the dispersion algorithm and its string representation.
 */
struct DispersionAlgorithm {
    std::string algorithm_str;
    enum class Algorithm { DISPERSION, DISPERSION_EXTENDED };
    Algorithm algorithm;

    /**
     * @brief Constructor to initialize the DispersionAlgorithm object.
     * @param input The string representation of the algorithm.
     */
    DispersionAlgorithm(std::string input) {
        // Convert the input to lowercase for case-insensitive comparison
        this->algorithm_str = input;
        std::transform(input.begin(), input.end(), input.begin(), ::tolower);
        if (input == "dispersion") {
            this->algorithm_str = "Dispersion";
            this->algorithm = Algorithm::DISPERSION;
        } else if (input == "dispersion_extended") {
            this->algorithm_str = "Dispersion Extended";  // ✨
            this->algorithm = Algorithm::DISPERSION_EXTENDED;
        } else {
            throw std::invalid_argument("Invalid algorithm specified");
        }
    }
};

/**
 * @brief Class for handling a pipe and sending data through it in a thread-safe manner.
 */
class PipeHandler {
  private:
    int pipe_fd;     // File descriptor for the pipe
    std::mutex mtx;  // Mutex for synchronization

  public:
    /**
     * @brief Constructor to initialize the PipeHandler object.
     * @param pipe_fd The file descriptor for the pipe.
     */
    PipeHandler(int pipe_fd) : pipe_fd(pipe_fd) {
        // Constructor to initialize the pipe handler
        fmt::print("PipeHandler initialized with pipe_fd: {}\n", pipe_fd);
    }

    /**
     * @brief Destructor to close the pipe.
     */
    ~PipeHandler() {
        close(pipe_fd);
    }

    /**
     * @brief Sends data through the pipe in a thread-safe manner.
     * @param json_data A json object containing the data to be sent.
     */
    void sendData(const json &json_data) {
        // Lock the mutex, to ensure that only one thread writes to the pipe at a time
        // This unlocks the mutex when the function returns
        std::lock_guard<std::mutex> lock(mtx);

        // Convert the JSON object to a string
        std::string stringified_json = json_data.dump() + "\n";

        // Write the data to the pipe
        // Returns the number of bytes written to the pipe
        // Returns -1 if an error occurs
        ssize_t bytes_written =
          write(pipe_fd, stringified_json.c_str(), stringified_json.length());

        // Check if an error occurred while writing to the pipe
        if (bytes_written == -1) {
            std::cerr << "Error writing to pipe: " << strerror(errno) << std::endl;
        } else {
            // fmt::print("Data sent through the pipe: {}\n", stringified_json);
        }
    }
};

#pragma region Argument Parser
class SpotfinderArgumentParser : public CUDAArgumentParser {
  public:
    SpotfinderArgumentParser() : CUDAArgumentParser() {
        add_h5read_arguments();
        add_spotfinder_arguments();
    }

    // Override the HDF5 reading arguments
    void add_h5read_arguments() override {
        // Check if implicit sample is enable via environment variable
        bool implicit_sample = std::getenv("H5READ_IMPLICIT_SAMPLE") != nullptr;
        // Create a mutually exclusive group for sample vs file input
        auto &group = add_mutually_exclusive_group(!implicit_sample);

        group.add_argument("--sample")
          .help("Use generated test data (H5READ_IMPLICIT_SAMPLE)")
          .implicit_value(true);

        group.add_argument("file")
          .metavar("FILE.nxs")
          .help("Path to Nexus file")
          .action([&](const std::string &val) { _filepath = val; });

        _activated_h5read = true;
    }

    auto const file() const -> const std::string & {
        if (!_activated_h5read) {
            throw std::runtime_error("HDF5 reading arguments not activated");
        }
        return _filepath;
    }

    void add_spotfinder_arguments() {
        // Default timeout can be overridden via environment variable
        float default_timeout = 30.0f;
        if (const char *env_timeout = std::getenv("SPOTFINDER_TIMEOUT")) {
            try {
                default_timeout = std::stof(env_timeout);
            } catch (const std::exception &) {
                spdlog::warn("Ignoring invalid SPOTFINDER_TIMEOUT value: {}",
                             env_timeout);
            }
        }

        add_argument("-n", "--threads")
          .help("Number of parallel reader threads (default: 0 = auto-select)")
          .default_value<uint32_t>(0)
          .metavar("NUM")
          .scan<'u', uint32_t>();

        add_argument("--validate")
          .help("Run DIALS standalone validation")
          .default_value(false)
          .implicit_value(true);

        add_argument("--images")
          .help("Maximum number of images to process")
          .metavar("NUM")
          .scan<'u', uint32_t>();

        add_argument("--writeout")
          .help("Write diagnostic output images")
          .default_value(false)
          .implicit_value(true);

        add_argument("--min-spot-size")
          .help("2D Reflections with a pixel count below this will be discarded.")
          .metavar("N")
          .default_value<uint32_t>(3)
          .scan<'u', uint32_t>();

        add_argument("--min-spot-size-3d")
          .help("3D Reflections with a pixel count below this will be discarded.")
          .metavar("N")
          .default_value<uint32_t>(3)
          .scan<'u', uint32_t>();

        add_argument("--max-peak-centroid-separation")
          .help(
            "Reflections with a peak-centroid difference greater than this will be "
            "filtered during output.")
          .metavar("N")
          .default_value<float>(2.0)
          .scan<'f', float>();

        add_argument("--start-index")
          .help(
            "Index of first image. For a CBF template, this is the number of the "
            "first file.")
          .metavar("N")
          .default_value<uint32_t>(0)
          .scan<'u', uint32_t>();

        add_argument("-t", "--timeout")
          .help(
            "Amount of time (in seconds) to wait for new images before failing. "
            "Defaults to the SPOTFINDER_TIMEOUT environment variable if set.")
          .metavar("S")
          .default_value<float>(std::move(default_timeout))
          .scan<'f', float>();

        add_argument("-fd", "--pipe_fd")
          .help("File descriptor for the pipe to output data through")
          .metavar("FD")
          .default_value<int>(-1)
          .scan<'i', int>();

        add_argument("-a", "--algorithm")
          .help("Dispersion algorithm to use")
          .metavar("ALGO")
          .default_value<std::string>("dispersion");

        add_argument("--dmin")
          .help("Minimum resolution (Å)")
          .metavar("MIN D")
          .default_value<float>(-1.f)
          .scan<'f', float>();

        add_argument("--dmax")
          .help("Maximum resolution (Å)")
          .metavar("MAX D")
          .default_value<float>(-1.f)
          .scan<'f', float>();

        add_argument("-w", "-λ", "--wavelength")
          .help("Wavelength of the X-ray beam (Å)")
          .metavar("λ")
          .scan<'f', float>();

        add_argument("--detector").help("Detector geometry JSON").metavar("JSON");

        add_argument("-h5", "--save-h5")
          .help("Save the output to an HDF5 file")
          .metavar("FILE")
          .default_value(false)
          .implicit_value(true);

        add_argument("--output-for-index")
          .help("Pipe spot centroids from 2D images to enable indexing")
          .default_value(false)
          .implicit_value(true);
    }

  private:
    std::string _filepath;  ///< Path to the input file
};
#pragma endregion

#pragma region Application Entry
/**
 * @brief What a run needs from the command line once the reader is open.
 *
 * The optional fields are those the reader can supply when the command line
 * does not.
 */
struct SpotfinderOptions {
    std::string file;       ///< The input path, as given
    bool do_validate;       ///< Check the reader's geometry and the results
    bool do_writeout;       ///< Write diagnostic images
    int pipe_fd;            ///< Descriptor to send per-image results through, or -1
    float wait_timeout;     ///< Longest wait for new images, in SECONDS
    bool save_to_h5;        ///< Save the reflections to an HDF5 file
    bool output_for_index;  ///< Send 2D spot centroids through the pipe
    float dmin;             ///< Minimum resolution in Å, zero or below for none
    float dmax;             ///< Maximum resolution in Å, zero or below for none
    DispersionAlgorithm dispersion_algorithm;
    uint32_t num_cpu_threads;                  ///< Worker threads, with auto resolved
    uint32_t min_spot_size;                    ///< Smallest 2D reflection, in PIXELS
    uint32_t min_spot_size_3d;                 ///< Smallest 3D reflection, in PIXELS
    float max_peak_centroid_separation;        ///< In PIXELS
    uint32_t start_index;                      ///< Index of the first image
    std::optional<uint32_t> num_images;        ///< Every image when unset
    std::optional<std::string> detector_json;  ///< The reader's geometry when unset
    std::optional<float> wavelength;           ///< In Å; the reader's when unset
};

template <typename pixel_t>
int run(const SpotfinderOptions &options,
        const ImageMetadata &metadata,
        PixelSource source);

int main(int argc, char **argv) {
    // Banner for interactive runs only
    if (isatty(fileno(stdout))) {
        print_banner("spotfinder");
    }
    logger.info("spotfinder {}", ffs_version());
#pragma region Argument Parsing
    // Parse arguments and get our H5Reader
    auto parser = SpotfinderArgumentParser();

    auto args = parser.parse_args(argc, argv);
    auto const file = parser.file();
    bool do_validate = parser.get<bool>("validate");
    bool do_writeout = parser.get<bool>("writeout");
    int pipe_fd = parser.get<int>("pipe_fd");
    float wait_timeout = parser.get<float>("timeout");
    bool save_to_h5 = parser.get<bool>("save-h5");
    bool output_for_index = parser.get<bool>("output-for-index");

    // The masking kernel keeps a pixel when dmin <= d <= dmax, d being its
    // d-spacing in Angstrom, and reads a limit of zero or below as no limit.
    // An explicit limit is therefore only meaningful when positive. A range
    // with dmin > dmax keeps no pixel, and dmin == dmax at most a single ring.
    float dmin = parser.get<float>("dmin");
    float dmax = parser.get<float>("dmax");
    if (parser.is_used("--dmin") && dmin <= 0) {
        logger.error("--dmin must be greater than zero, got {}", dmin);
        return 1;
    }
    if (parser.is_used("--dmax") && dmax <= 0) {
        logger.error("--dmax must be greater than zero, got {}", dmax);
        return 1;
    }
    if (dmin > 0 && dmax > 0 && dmin >= dmax) {
        logger.error(
          "--dmin ({}) must be less than --dmax ({}), or no pixel is kept", dmin, dmax);
        return 1;
    }

    DispersionAlgorithm dispersion_algorithm(parser.get<std::string>("algorithm"));
    fmt::print("Algorithm: {}\n",
               fmt::styled(dispersion_algorithm.algorithm_str, fmt_green));

    // Get threading parameters (0 = auto-select)
    uint32_t num_cpu_threads = parser.get<uint32_t>("threads");
    if (num_cpu_threads == 0) {
        num_cpu_threads = auto_select_thread_count();
        logger.info("Auto-selected {} CPU threads", num_cpu_threads);
    }
    uint32_t min_spot_size = parser.get<uint32_t>("min-spot-size");
    uint32_t min_spot_size_3d = parser.get<uint32_t>("min-spot-size-3d");
    float max_peak_centroid_separation =
      parser.get<float>("max-peak-centroid-separation");

    std::unique_ptr<Reader> reader_ptr;
    std::unique_ptr<dx2::H5ImageSource> nexus_ptr;
    std::unique_ptr<ShmImageSource> stream_ptr;
    std::unique_ptr<CbfImageSource> cbf_ptr;

    // Wait for read-readiness
    // Firstly: That the path exists at all
    if (file.ends_with(".cbf")) {
        // Either a single file, or a template for a sequence of files
        auto start_index = parser.get<uint32_t>("start-index");
        if (CbfImageSource::is_template(file)) {
            if (!parser.is_used("images")) {
                fmt::print("Error: CBF template reading must specify --images\n");
                std::exit(1);
            }
        } else if (parser.is_used("images") && parser.get<uint32_t>("images") != 1) {
            fmt::print("Error: A single CBF file can only be read as one image\n");
            std::exit(1);
        }
        auto num_images = parser.is_used("images") ? parser.get<uint32_t>("images") : 1;
        auto first_file = CbfImageSource::filename_for(file, start_index);
        if (!std::filesystem::exists(first_file)) {
            wait_for_ready_for_read(
              first_file,
              [](const std::string &s) { return std::filesystem::exists(s); },
              wait_timeout);
        }
        cbf_ptr = std::make_unique<CbfImageSource>(file, num_images, start_index);
    } else if (!std::filesystem::exists(file)) {
        wait_for_ready_for_read(
          file,
          [](const std::string &s) { return std::filesystem::exists(s); },
          wait_timeout);
    }
    if (cbf_ptr) {
        // Already created
    } else if (std::filesystem::is_directory(file)) {
        wait_for_ready_for_read(
          file,
          [](const std::string &path) { return ShmImageSource::ready(path); },
          wait_timeout);
        stream_ptr = std::make_unique<ShmImageSource>(file);
    } else if (file.empty()) {
        // No file: the old reader's generated sample images
        reader_ptr = std::make_unique<H5Read>();
    } else {
        // A virtual dataset opens from the master alone. Other layouts hold their shape
        // in the data files, so the open is retried until the first one is written. The
        // file is always opened for reading while it grows.
        wait_for_ready_for_read(
          file,
          [&](const std::string &path) {
              try {
                  nexus_ptr = std::make_unique<dx2::H5ImageSource>(
                    path, dx2::H5ImageSource::Options{.swmr = true});
                  return true;
              } catch (const dx2::FileNotFound &) {
                  return false;
              }
          },
          wait_timeout);
    }
    dx2::ImageSource *images = nexus_ptr.get();
    if (stream_ptr) {
        images = stream_ptr.get();
    } else if (cbf_ptr) {
        images = cbf_ptr.get();
    }
    const PixelSource source{.images = images, .legacy = reader_ptr.get()};

    const SpotfinderOptions options{
      .file = file,
      .do_validate = do_validate,
      .do_writeout = do_writeout,
      .pipe_fd = pipe_fd,
      .wait_timeout = wait_timeout,
      .save_to_h5 = save_to_h5,
      .output_for_index = output_for_index,
      .dmin = dmin,
      .dmax = dmax,
      .dispersion_algorithm = dispersion_algorithm,
      .num_cpu_threads = num_cpu_threads,
      .min_spot_size = min_spot_size,
      .min_spot_size_3d = min_spot_size_3d,
      .max_peak_centroid_separation = max_peak_centroid_separation,
      .start_index = parser.get<uint32_t>("start-index"),
      .num_images = parser.is_used("images")
                      ? std::optional{parser.get<uint32_t>("images")}
                      : std::nullopt,
      .detector_json = parser.is_used("detector")
                         ? std::optional{parser.get<std::string>("detector")}
                         : std::nullopt,
      .wavelength = parser.is_used("wavelength")
                      ? std::optional{parser.get<float>("wavelength")}
                      : std::nullopt,
    };

    const ImageMetadata metadata = nexus_ptr    ? read_nexus_metadata(*nexus_ptr)
                                   : stream_ptr ? stream_ptr->metadata()
                                   : cbf_ptr    ? cbf_ptr->metadata()
                                                : metadata_from_reader(*reader_ptr);

    // The pixel type is fixed for the run by what the source reports. The kernels are
    // instantiated for unsigned 16- and 32-bit counts only.
    if (images) {
        switch (images->pixel_type()) {
        case dx2::PixelType::UInt16:
            return run<uint16_t>(options, metadata, source);
        case dx2::PixelType::UInt32:
            return run<uint32_t>(options, metadata, source);
        default:
            logger.error(
              "Image data is {}; only uint16 and uint32 pixels are supported",
              dx2::pixel_type_name(images->pixel_type()));
            return 1;
        }
    }
    const size_t bytes_per_pixel = reader_ptr->get_element_size();
    switch (bytes_per_pixel) {
    case sizeof(uint16_t):
        return run<uint16_t>(options, metadata, source);
    case sizeof(uint32_t):
        return run<uint32_t>(options, metadata, source);
    default:
        logger.error("Image data is {}-bit; only 16- and 32-bit pixels are supported",
                     bytes_per_pixel * 8);
        return 1;
    }
}

/**
 * @brief Find spots in every image the reader provides.
 *
 * Everything from the open reader onwards: geometry, the mask, the worker
 * threads and the output. The pixel type fixes the host buffers, the device
 * images and the kernels the workers launch, and is the same for the whole
 * run.
 *
 * @tparam pixel_t The pixel type of the reader's images.
 * @param options The run's options, as read from the command line.
 * @param metadata The geometry, beam, scan and mask of the images.
 * @param source The open image source.
 * @return The process exit code.
 */
template <typename pixel_t>
int run(const SpotfinderOptions &options,
        const ImageMetadata &metadata,
        PixelSource source) {
    auto reader_mutex = std::mutex{};
    uint32_t num_images =
      options.num_images ? *options.num_images : source.num_frames();

    uint32_t height = source.shape()[0];
    uint32_t width = source.shape()[1];
    // The reader reports the range in a type wide enough for both 16- and
    // 32-bit data, while the kernels take the maximum as a pixel_t. A file
    // declaring more than pixel_t can hold caps at pixel_t's maximum rather
    // than wrapping.
    const pixel_t trusted_px_max = static_cast<pixel_t>(
      std::min<int64_t>(metadata.trusted_max, std::numeric_limits<pixel_t>::max()));

    detector_geometry detector;

    if (options.detector_json) {
        json detector_json_obj = json::parse(*options.detector_json);
        detector = detector_geometry(detector_json_obj);

        if (options.do_validate) {
            auto beam_center = metadata.beam_center;
            auto pixel_size = metadata.pixel_size;
            auto distance = metadata.detector_distance;
            if (beam_center
                && (!are_close(detector.beam_center_x, beam_center.value()[1], 0.1)
                    || !are_close(
                      detector.beam_center_y, beam_center.value()[0], 0.1))) {
                fmt::print(
                  "Warning: Beam center mismatched:\n    json:   {} px, {} px (used)\n "
                  "   "
                  "reader: "
                  "{} px, {} px\n",
                  detector.beam_center_x,
                  detector.beam_center_y,
                  beam_center.value()[1],
                  beam_center.value()[0]);
            }
            if (pixel_size
                && (!are_close(detector.pixel_size_x, pixel_size.value()[1], 1e-9)
                    || !are_close(
                      detector.pixel_size_y, pixel_size.value()[0], 1e-9))) {
                fmt::print(
                  "Warning: Pixel size mismatched:\n    json:   {} µm, {} µm (used)\n  "
                  "  "
                  "reader: "
                  "{} µm, {} µm\n",
                  detector.pixel_size_x,
                  detector.pixel_size_y,
                  pixel_size.value()[1] * 1e6,
                  pixel_size.value()[0] * 1e6);
            }
            if (distance && !are_close(distance.value(), detector.distance, 0.1e-6)) {
                fmt::print(
                  "Warning: Detector distance mismatched:\n    json:   {} m (used)\n   "
                  " "
                  "reader: "
                  "{} m\n",
                  detector.distance,
                  distance.value());
            }
        }
    } else {
        // Try to read detector geometry out of the reader
        auto beam_center = metadata.beam_center;
        auto pixel_size = metadata.pixel_size;
        auto distance = metadata.detector_distance;
        if (!beam_center) {
            fmt::print(
              "Error: No beam center available from file. Please pass detector "
              "metadata with --distance.\n");
            std::exit(1);
        }
        if (!pixel_size) {
            fmt::print(
              "Error: No pixel size available from file. Please pass detector metadata "
              "with --distance.\n");
            std::exit(1);
        }
        if (!distance) {
            fmt::print(
              "Error: No detector distance available from file. Please pass metadata "
              "with --distance.\n");
            std::exit(1);
        }
        detector =
          detector_geometry(distance.value(), beam_center.value(), pixel_size.value());
    }
    float wavelength;
    if (options.wavelength) {
        wavelength = *options.wavelength;
        if (options.do_validate && metadata.wavelength
            && metadata.wavelength.value() != wavelength) {
            fmt::print(
              "Warning: Wavelength mismatch:\n    Argument: {} Å\n    Reader:   {} Å\n",
              wavelength,
              metadata.wavelength.value());
        }
    } else {
        auto wavelength_opt = metadata.wavelength;
        if (!wavelength_opt) {
            fmt::print(
              "Error: No wavelength provided. Please pass wavelength using: "
              "--wavelength\n");
            std::exit(1);
        }
        wavelength = wavelength_opt.value();
        printf("Got wavelength from file: %f Å\n", wavelength);
    }
    fmt::print(
      "Detector geometry:\n"
      "    Distance:    {0:.1f} mm\n"
      "    Beam Center: {1:.1f} px {2:.1f} px\n"
      "Beam Wavelength: {3:.2f} Å\n",
      fmt::styled(detector.distance * 1000, fmt_cyan),
      fmt::styled(detector.beam_center_x, fmt_cyan),
      fmt::styled(detector.beam_center_y, fmt_cyan),
      fmt::styled(wavelength, fmt_cyan));

    auto [oscillation_start, oscillation_width] = metadata.oscillation;

    /*
     * If the oscillation width is greater than 0, then this is a
     * rotation dataset. Otherwise, it is a still dataset.
    */
    if (oscillation_width > 0) {
        fmt::print("Oscillation:  Start: {:.2f}°  Width: {:.2f}°\n",
                   fmt::styled(oscillation_start, fmt_cyan),
                   fmt::styled(oscillation_width, fmt_cyan));
    }
#pragma endregion Argument Parsing

    std::signal(SIGINT, stop_processing);

    // Work out how many blocks this is
    dim3 gpu_thread_block_size{THRESHOLD_BLOCK_X, THRESHOLD_BLOCK_Y};
    dim3 blocks_dims{
      static_cast<unsigned int>(ceilf((float)width / gpu_thread_block_size.x)),
      static_cast<unsigned int>(ceilf((float)height / gpu_thread_block_size.y))};
    check_launch_geometry<pixel_t>(gpu_thread_block_size);
    const int num_threads_per_block = gpu_thread_block_size.x * gpu_thread_block_size.y;
    const int num_blocks = blocks_dims.x * blocks_dims.y;
    fmt::print("Image:       {:4d} x {:4d} = {} px\n", width, height, width * height);
    fmt::print("GPU Threads: {:4d} x {:<4d} = {}\n",
               gpu_thread_block_size.x,
               gpu_thread_block_size.y,
               num_threads_per_block);
    fmt::print(
      "Blocks:      {:4d} x {:<4d} = {}\n", blocks_dims.x, blocks_dims.y, num_blocks);
    fmt::print("Running with {} CPU threads\n", options.num_cpu_threads);

    auto mask = upload_mask(metadata.mask, width, height);

    // Create a mask image for debugging
    if (options.do_writeout) {
        auto image_mask =
          std::vector<std::array<uint8_t, 3>>(width * height, {0, 0, 0});

        // Write out the raw image mask
        auto image_mask_source = metadata.mask->data();
        for (int y = 0, k = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x, ++k) {
                image_mask[k] = {255, 255, 255};
                if (!image_mask_source[k]) {
                    image_mask[k] = {255, 0, 0};
                }
            }
        }
        lodepng::encode("mask_source.png",
                        reinterpret_cast<uint8_t *>(image_mask.data()),
                        width,
                        height,
                        LCT_RGB);
    }

#pragma region Resolution Filtering
    // If set, apply resolution filtering
    if (options.dmin > 0 || options.dmax > 0) {
        apply_resolution_filtering(
          mask, width, height, wavelength, detector, options.dmin, options.dmax);
        if (options.do_writeout) {
            // Copy the mask back from the GPU
            auto calculated_mask = std::vector<uint8_t>(width * height, 0);
            cuda_check(cudaMemcpy2D(calculated_mask.data(),
                                    width,
                                    mask.get(),
                                    mask.pitch_bytes(),
                                    width,
                                    height,
                                    cudaMemcpyDeviceToHost));

            auto image_mask =
              std::vector<std::array<uint8_t, 3>>(width * height, {0, 0, 0});

            for (int y = 0, k = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x, ++k) {
                    image_mask[k] = {255, 255, 255};
                    if (!calculated_mask[k]) {
                        image_mask[k] = {255, 0, 0};
                    }
                }
            }
            lodepng::encode("mask_calculated.png",
                            reinterpret_cast<uint8_t *>(image_mask.data()),
                            width,
                            height,
                            LCT_RGB);
        }
    }
#pragma endregion Resolution Filtering

    std::array<int, 2> image_size = {static_cast<int>(width), static_cast<int>(height)};
    Panel panel(detector.distance * 1000,
                {detector.beam_center_x, detector.beam_center_y},
                {detector.pixel_size_x * 1000, detector.pixel_size_y * 1000},
                image_size);
    Vector3d s0 = {0.0, 0.0, -1.0 / wavelength};

    auto all_images_start_time = std::chrono::high_resolution_clock::now();

    auto next_image = std::atomic<int>(0);
    auto completed_images = std::atomic<int>(0);
    auto skipped_images = std::atomic<int>(0);
    auto validation_mismatches = std::atomic<int>(0);
    auto fatal_error = std::atomic<bool>(false);

    auto cpu_sync = std::barrier{options.num_cpu_threads};

    auto png_write_mutex = std::mutex{};

    // Summed over the worker threads, so concurrent waits each count
    std::atomic<double> time_waiting_for_images = 0.0;

    // Create a PipeHandler object if the pipe file descriptor is provided
    std::unique_ptr<PipeHandler> pipeHandler = nullptr;
    if (options.pipe_fd != -1) {
        pipeHandler = std::make_unique<PipeHandler>(options.pipe_fd);
    }

    // Create a unique pointer to store the image slices if this is a rotation dataset
    std::unique_ptr<std::map<int, std::unique_ptr<ConnectedComponents>>>
      rotation_slices = nullptr;
    std::mutex rotation_slices_mutex;  // Mutex to protect the rotation slices map
    // Create a unique pointer to store the reflection centres if we want to save 2D spot data.
    std::unique_ptr<std::map<int, std::vector<float>>> reflection_centers_2d = nullptr;
    std::mutex
      reflection_centers_2d_mutex;  // Mutex to protect the reflection centers 2d map
    std::unique_ptr<std::map<int, std::vector<int>>> reflection_bbox_2d = nullptr;
    std::mutex reflection_bbox_2d_mutex;  // Mutex to protect the reflection bbox 2d map
    std::unique_ptr<std::map<int, std::vector<double>>> reflection_intensities_mapptr =
      nullptr;
    std::mutex
      reflection_intensities_mutex;  // Mutex to protect the reflection intensities map
    std::unique_ptr<std::map<int, std::vector<double>>> reflection_covariances_2d =
      nullptr;
    std::mutex
      reflection_covariances_2d_mutex;  // Mutex to protect the reflection covariances map
    std::unique_ptr<std::map<int, std::vector<double>>> mobs_mapptr = nullptr;
    std::mutex mobs_mutex;  // Mutex to protect the reflection intensities map

    if (oscillation_width > 0) {
        // If oscillation information is available then this is a rotation dataset
        rotation_slices =
          std::make_unique<std::map<int, std::unique_ptr<ConnectedComponents>>>();
        fmt::print("Dataset type: {}\n", fmt::styled("Rotation set", fmt_magenta));
    } else {
        fmt::print("Dataset type: {}\n", fmt::styled("Still set", fmt_magenta));
        if (options.save_to_h5) {
            // A map we will use to save results as we go.
            reflection_centers_2d =
              std::make_unique<std::map<int, std::vector<float>>>();
            reflection_bbox_2d = std::make_unique<std::map<int, std::vector<int>>>();
            reflection_intensities_mapptr =
              std::make_unique<std::map<int, std::vector<double>>>();
            reflection_covariances_2d =
              std::make_unique<std::map<int, std::vector<double>>>();
            mobs_mapptr = std::make_unique<std::map<int, std::vector<double>>>();
        }
    }

    auto worker = [&](int thread_id) {
        auto stop_token = global_stop.get_token();
        // A barrier has no abandon operation, so a thread that fails before
        // reaching it must still arrive or its peers block forever.
        bool arrived_at_barrier = false;
        try {
            CudaStream stream;

            auto host_image = make_cuda_pinned_malloc<pixel_t>(width * height);
            auto host_results = make_cuda_pinned_malloc<uint8_t>(width * height);
            auto device_image = PitchedMalloc<pixel_t>(width, height);
            auto device_results =
              PitchedMalloc<uint8_t>(make_cuda_malloc<uint8_t[]>(mask.pitch * height),
                                     width,
                                     height,
                                     mask.pitch);

            // Buffer for reading compressed chunk data in
            auto raw_chunk_buffer =
              std::vector<uint8_t>(width * height * sizeof(pixel_t));

            // Let all threads do setup tasks before reading starts
            cpu_sync.arrive_and_wait();
            arrived_at_barrier = true;
            CudaEvent start, copy, post, postcopy, end;

            // Get the time the lastimage was received to avoid waiting for too long
            auto last_image_received = std::chrono::steady_clock::now();

            while (!stop_token.stop_requested()) {
                auto image_num = next_image.fetch_add(1);
                if (image_num >= num_images) {
                    break;
                }
                auto offset_image_num = image_num + options.start_index;
                try {
#pragma region Decompression
                    if (source.images) {
                        // Wait for the frame with what is left of the time allowed since
                        // this thread last saw one arrive
                        const auto wait_start = std::chrono::steady_clock::now();
                        const auto allowed =
                          std::chrono::duration<double>(options.wait_timeout);
                        const auto remaining =
                          std::chrono::duration_cast<std::chrono::milliseconds>(
                            allowed - (wait_start - last_image_received));
                        if (!source.images->wait_for_frame(
                              offset_image_num,
                              std::max(remaining, std::chrono::milliseconds{0}),
                              stop_token)) {
                            if (!stop_token.stop_requested()) {
                                logger.warn("Timeout waiting for image {}",
                                            offset_image_num);
                                global_stop.request_stop();
                            }
                            break;
                        }
                        last_image_received = std::chrono::steady_clock::now();
                        time_waiting_for_images += std::chrono::duration<double>(
                                                     last_image_received - wait_start)
                                                     .count();

                        // dx2 reads and decodes straight into the pinned buffer
                        source.images->read_frame_into(
                          offset_image_num,
                          dx2::FrameView{
                            std::as_writable_bytes(std::span{
                              host_image.get(), static_cast<size_t>(width) * height}),
                            dx2::pixel_type_of_v<pixel_t>,
                            {height, width}});
                    } else {
                        Reader &reader = *source.legacy;
                        {
                            // TODO:
                            //  - Counting time like this does not work efficiently
                            //    because it might not be the "next" image that
                            //    gets the lock.

                            // Lock so we don't duplicate wait count, and also
                            // because we don't know if the HDF5 function is threadsafe
                            std::scoped_lock lock(reader_mutex);
                            auto swmr_wait_start_time =
                              std::chrono::high_resolution_clock::now();

                            // Check that our image is available and wait if not
                            while (!reader.is_image_available(offset_image_num)
                                   && !stop_token.stop_requested()) {
                                auto current_time = std::chrono::steady_clock::now();
                                auto elapsed_wait_time =
                                  std::chrono::duration_cast<
                                    std::chrono::duration<double>>(
                                    current_time - last_image_received)
                                    .count();

                                if (elapsed_wait_time > options.wait_timeout) {
                                    logger.warn("Timeout waiting for image {}",
                                                offset_image_num);
                                    global_stop.request_stop();
                                    break;
                                }

                                // Sleep for a bit to avoid busy-waiting
                                std::this_thread::sleep_for(100ms);
                            }

                            if (stop_token.stop_requested()) {
                                break;
                            }

                            // If the image is available, update the last image received time
                            last_image_received = std::chrono::steady_clock::now();

                            time_waiting_for_images +=
                              std::chrono::duration_cast<std::chrono::duration<double>>(
                                std::chrono::high_resolution_clock::now()
                                - swmr_wait_start_time)
                                .count();
                        }
                        // Sized buffer for the actual data read from file
                        std::span<uint8_t> buffer;
                        // Fetch the image data from the reader.. loop in case we need to wait
                        while (true) {
                            {
                                std::scoped_lock lock(reader_mutex);
                                buffer = reader.get_raw_chunk(offset_image_num,
                                                              raw_chunk_buffer);
                            }
                            // /dev/shm we might not have an atomic write
                            if (buffer.size() == 0) {
                                logger.warn(
                                  "\033[1mRace Condition?!?? Got buffer size 0 for "
                                  "image "
                                  "{}. Sleeping.\033[0m",
                                  image_num);
                                std::this_thread::sleep_for(100ms);
                                continue;
                            }
                            break;
                        }

                        // Decompress this data, outside of the mutex.
                        // We do this here rather than in the reader, because we
                        // anticipate that we will want to eventually offload
                        // the decompression
                        switch (reader.get_raw_chunk_compression()) {
                        case Reader::ChunkCompression::BITSHUFFLE_LZ4: {
                            const int64_t consumed =
                              bshuf_decompress_lz4(buffer.data() + 12,
                                                   host_image.get(),
                                                   width * height,
                                                   sizeof(pixel_t),
                                                   0);
                            if (consumed < 0) {
                                throw image_decode_error(fmt::format(
                                  "bitshuffle/LZ4 decompression of image {} "
                                  "failed with code {}",
                                  offset_image_num,
                                  consumed));
                            }
                            break;
                        }
                        case Reader::ChunkCompression::BYTE_OFFSET_32:
                            // CBF reads through its own image source
                            throw std::logic_error(
                              "No reader on this path stores byte_offset data");
                        }
                    }

                    start.record(stream);
                    // Copy the image to GPU
                    cuda_check(cudaMemcpy2DAsync(device_image.get(),
                                                 device_image.pitch_bytes(),
                                                 host_image.get(),
                                                 width * sizeof(pixel_t),
                                                 width * sizeof(pixel_t),
                                                 height,
                                                 cudaMemcpyHostToDevice,
                                                 stream));
                    copy.record(stream);
#pragma endregion Decompression

#pragma region Spotfinding
                    // When done, launch the spotfind kernel
                    switch (options.dispersion_algorithm.algorithm) {
                    case DispersionAlgorithm::Algorithm::DISPERSION:
                        call_do_spotfinding_dispersion(blocks_dims,
                                                       gpu_thread_block_size,
                                                       stream,
                                                       device_image,
                                                       mask,
                                                       width,
                                                       height,
                                                       trusted_px_max,
                                                       &device_results);
                        break;
                    case DispersionAlgorithm::Algorithm::DISPERSION_EXTENDED:
                        call_do_spotfinding_extended(blocks_dims,
                                                     gpu_thread_block_size,
                                                     stream,
                                                     device_image,
                                                     mask,
                                                     width,
                                                     height,
                                                     trusted_px_max,
                                                     &device_results,
                                                     options.do_writeout);
                        break;
                    }
                    post.record(stream);

                    // Copy the results buffer back to the CPU
                    cuda_check(cudaMemcpy2DAsync(host_results.get(),
                                                 width * sizeof(uint8_t),
                                                 device_results.get(),
                                                 device_results.pitch_bytes(),
                                                 width * sizeof(uint8_t),
                                                 height,
                                                 cudaMemcpyDeviceToHost,
                                                 stream));
                    postcopy.record(stream);
                    // Now, wait for stream to finish
                    cuda_check(cudaStreamSynchronize(stream));
#pragma endregion Spotfinding

#pragma region Connected Components
                    std::unique_ptr<ConnectedComponents> connected_components_2d =
                      std::make_unique<ConnectedComponents>(host_results.get(),
                                                            host_image.get(),
                                                            width,
                                                            height,
                                                            options.min_spot_size);

                    auto boxes = connected_components_2d->get_boxes();
                    size_t num_strong_pixels =
                      connected_components_2d->get_num_strong_pixels();
                    size_t num_strong_pixels_filtered =
                      connected_components_2d->get_num_strong_pixels_filtered();

                    std::vector<float> centers_of_mass;
                    // If this is a rotation dataset, store the connected component slice
                    if (oscillation_width) {
                        // Lock the mutex to protect the map
                        std::lock_guard<std::mutex> lock(rotation_slices_mutex);
                        // Store the connected components slice in the map
                        (*rotation_slices)[offset_image_num] =
                          std::move(connected_components_2d);
                    } else if (options.save_to_h5 | options.output_for_index) {
                        std::vector<Reflection3D> reflections =
                          connected_components_2d->find_2d_components(
                            options.min_spot_size,
                            options.max_peak_centroid_separation);
                        for (const auto &r : reflections) {
                            auto [x, y, z] = r.center_of_mass();
                            centers_of_mass.push_back(x);
                            centers_of_mass.push_back(y);
                            centers_of_mass.push_back(z + offset_image_num);
                        }
                        if (options.save_to_h5) {
                            // if we want live integration, these will need moving up a section.
                            std::vector<double> spot_intensities;
                            std::vector<double> spot_covariances;
                            std::vector<double> mobs;
                            std::vector<int> bboxes_xyz;
                            bboxes_xyz.reserve(reflections.size() * 6);
                            mobs.reserve(reflections.size() * 2);
                            spot_covariances.reserve(reflections.size() * 3);
                            spot_intensities.reserve(reflections.size());
                            for (const auto &r : reflections) {
                                spot_intensities.push_back(r.total_intensity());
                                // Note; spot covariances are needed for ssx integration
                                // and will need to pass through live indexing if want
                                // live integration.
                                auto [x, y, z] = r.center_of_mass();
                                auto [xmm, ymm] = panel.px_to_mm(x, y);
                                Vector3d s1 = panel.get_lab_coord(xmm, ymm);
                                auto [xbar_0, xbar_1, varx, vary, varxy] =
                                  r.mobs_and_covariance_2D(s1, s0, panel);
                                spot_covariances.push_back(varx);
                                spot_covariances.push_back(vary);
                                spot_covariances.push_back(varxy);
                                mobs.push_back(xbar_0);
                                mobs.push_back(xbar_1);
                                bboxes_xyz.push_back(r.get_x_min());
                                bboxes_xyz.push_back(r.get_x_max() + 1);
                                bboxes_xyz.push_back(r.get_y_min());
                                bboxes_xyz.push_back(r.get_y_max() + 1);
                                bboxes_xyz.push_back(r.get_z_min());
                                bboxes_xyz.push_back(r.get_z_max() + 1);
                            }
                            std::lock_guard<std::mutex> lock(
                              reflection_centers_2d_mutex);
                            (*reflection_centers_2d)[offset_image_num] =
                              centers_of_mass;
                            std::lock_guard<std::mutex> lock2(reflection_bbox_2d_mutex);
                            (*reflection_bbox_2d)[offset_image_num] = bboxes_xyz;
                            std::lock_guard<std::mutex> lock3(
                              reflection_intensities_mutex);
                            (*reflection_intensities_mapptr)[offset_image_num] =
                              spot_intensities;
                            std::lock_guard<std::mutex> lock4(
                              reflection_covariances_2d_mutex);
                            (*reflection_covariances_2d)[offset_image_num] =
                              spot_covariances;
                            std::lock_guard<std::mutex> lock5(mobs_mutex);
                            (*mobs_mapptr)[offset_image_num] = mobs;
                        }
                    }

                    end.record(stream);
                    // Now, wait for stream to finish
                    cuda_check(cudaStreamSynchronize(stream));

                    if (options.do_writeout) {
                        // Build an image buffer
                        auto buffer = std::vector<std::array<uint8_t, 3>>(
                          width * height, {0, 0, 0});
                        constexpr std::array<uint8_t, 3> color_pixel{255, 0, 0};

                        for (int y = 0, k = 0; y < height; ++y) {
                            for (int x = 0; x < width; ++x, ++k) {
                                uint8_t graysc_value = std::max(
                                  0.0f,
                                  255.99f - static_cast<float>(host_image[k]) * 10);
                                buffer[k] = {graysc_value, graysc_value, graysc_value};
                            }
                        }
                        // Go over each shoebox and write a square
                        constexpr std::array<uint8_t, 3> color_shoebox{0, 0, 255};

                        // The outline sits outside the box, so for a spot near an
                        // edge it runs off the image. Coordinates are signed so they
                        // can go below zero, and pixels off the image are skipped.
                        auto paint_shoebox = [&](int64_t x, int64_t y) {
                            if (x >= 0 && x < width && y >= 0 && y < height) {
                                buffer[y * width + x] = color_shoebox;
                            }
                        };
                        for (const auto &box : boxes) {
                            const int64_t l = box.l, r = box.r, t = box.t, b = box.b;

                            // edgeMin/edgeMax define how thick the border is
                            constexpr int edgeMin = 5, edgeMax = 7;
                            for (int edge = edgeMin; edge <= edgeMax; ++edge) {
                                for (int64_t x = l - edge; x <= r + edge; ++x) {
                                    paint_shoebox(x, t - edge);
                                    paint_shoebox(x, b + edge);
                                }
                                for (int64_t y = t - edge; y <= b + edge; ++y) {
                                    paint_shoebox(l - edge, y);
                                    paint_shoebox(r + edge, y);
                                }
                            }
                        }
                        // Go over everything again, so that strong spots are visible over the boxes
                        for (int y = 0, k = 0; y < height; ++y) {
                            for (int x = 0; x < width; ++x, ++k) {
                                if (host_results[k]) {
                                    buffer[k] = color_pixel;
                                }
                            }
                        }
                        lodepng::encode(fmt::format("image_{:05d}.png", image_num),
                                        reinterpret_cast<uint8_t *>(buffer.data()),
                                        width,
                                        height,
                                        LCT_RGB);
                        // Also write a list of pixels out here
                        auto out =
                          fmt::output_file(fmt::format("pixels_{:05d}.txt", image_num));
                        for (int y = 0, k = 0; y < height; ++y) {
                            for (int x = 0; x < width; ++x, ++k) {
                                if (host_results[k]) {
                                    out.print("{:4d}, {:4d}\n", x, y);
                                }
                            }
                        }
                    }

                    // Check if pipeHandler was initialized
                    if (pipeHandler != nullptr) {
                        // Create a JSON object to store the data
                        json json_data = {{"num_strong_pixels", num_strong_pixels},
                                          {"file", options.file},
                                          {"file-number", image_num},
                                          {"n_spots_total", boxes.size()}};
                        if (options.output_for_index) {
                            json_data["spot_centers"] = centers_of_mass;
                        }
                        // Send the JSON data through the pipe
                        pipeHandler->sendData(json_data);
                    }
#pragma endregion Connected Components

#pragma region Validation
                    if (options.do_validate) {
                        // Count the number of pixels
                        size_t num_strong_pixels = 0;
                        for (int y = 0; y < height; ++y) {
                            for (int x = 0; x < width; ++x) {
                                if (host_results[x + width * y]) {
                                    ++num_strong_pixels;
                                }
                            }
                        }
                        auto spotfinder = StandaloneSpotfinder(width, height);
                        // Read the image into a vector
                        auto converted_image = std::vector<double>{
                          host_image.get(), host_image.get() + width * height};
                        auto dials_strong = spotfinder.standard_dispersion(
                          converted_image,
                          metadata.mask ? std::span<const uint8_t>{*metadata.mask}
                                        : std::span<const uint8_t>{});
                        size_t mismatch_x = 0, mismatch_y = 0;
                        bool validation_matches = compare_results(dials_strong.data(),
                                                                  width,
                                                                  host_results.get(),
                                                                  width,
                                                                  width,
                                                                  height,
                                                                  &mismatch_x,
                                                                  &mismatch_y);
                        if (validation_matches) {
                            logger.info(
                              "Thread {:2d}, Image {:4d}: Compared: \033[32mMatch {} "
                              "px\033[0m",
                              thread_id,
                              image_num,
                              num_strong_pixels);
                        } else {
                            logger.error(
                              "Thread {:2d}, Image {:4d}: Compared: "
                              "\033[1;31mMismatch ({} px from kernel)\033[0m",
                              thread_id,
                              image_num,
                              num_strong_pixels);
                            validation_mismatches += 1;
                        }

                    } else {
                        if (options.num_cpu_threads == 1) {
                            logger.info(
                              "Thread {:2d} finished image {:4d}\n"
                              "       Copy: {:5.1f} ms\n"
                              "     Kernel: {:5.1f} ms\n"
                              "  Post Copy: {:5.1f} ms\n"
                              "       Post: {:5.1f} ms\n"
                              "             ════════\n"
                              "     Total:  {:5.1f} ms ({:.1f} GBps)\n"
                              "    {} strong pixels\n"
                              "    {} filtered reflections ({} pixels)",
                              thread_id,
                              image_num,
                              copy.elapsed_time(start),
                              post.elapsed_time(start),
                              postcopy.elapsed_time(post),
                              end.elapsed_time(postcopy),
                              end.elapsed_time(start),
                              GBps<pixel_t>(end.elapsed_time(start), width * height),
                              bold(num_strong_pixels),
                              bold(boxes.size()),
                              bold(num_strong_pixels_filtered));
                        } else {
                            logger.info(
                              "Thread {:2d} finished image {:4d} with {:5d} strong "
                              "pixels, "
                              "{:4d} filtered reflections ({} pixels)",
                              thread_id,
                              image_num,
                              num_strong_pixels,
                              boxes.size(),
                              num_strong_pixels_filtered);
                        }
                    }
#pragma endregion Validation
                    // auto image_num = next_image.fetch_add(1);
                    completed_images += 1;
                } catch (const image_decode_error &e) {
                    logger.warn("Skipping image {}: {}", offset_image_num, e.what());
                    skipped_images += 1;
                    continue;
                } catch (const std::exception &e) {
                    logger.error(
                      "Stopping after image {}: {}", offset_image_num, e.what());
                    fatal_error = true;
                    global_stop.request_stop();
                    break;
                }
            }
        } catch (const std::exception &e) {
            logger.error(
              "Thread {} stopped on an unrecoverable error: {}", thread_id, e.what());
            fatal_error = true;
            global_stop.request_stop();
            if (!arrived_at_barrier) {
                cpu_sync.arrive_and_drop();
            }
        }
    };

    // Spawn the reader threads
    std::vector<std::jthread> threads;
    for (int thread_id = 0; thread_id < options.num_cpu_threads; ++thread_id) {
        threads.emplace_back(worker, thread_id);
    }
    // For now, just wait on all threads to finish
    for (auto &thread : threads) {
        thread.join();
    }

#pragma region 3D Connected Components
    // After all threads have finished processing slices
    if (oscillation_width) {
        logger.info("Processing 3D spots");

        // Step 1: Convert rotation_slices map to a vector
        std::vector<std::unique_ptr<ConnectedComponents>> slices;
        for (auto &[image_num, connected_components] : *rotation_slices) {
            slices.push_back(std::move(connected_components));
        }

        // Step 2: Call find_3d_components
        auto reflections_3d =
          ConnectedComponents::find_3d_components(slices,
                                                  width,
                                                  height,
                                                  options.min_spot_size_3d,
                                                  options.max_peak_centroid_separation);

        // Step 3: Output the 3D reflections
        logger.info(
          fmt::format("Found {} spots", fmt::styled(reflections_3d.size(), fmt_cyan)));

        if (options.do_writeout) {
            std::ofstream out("3d_reflections.txt");
            for (const auto &reflection : reflections_3d) {
                auto [x, y, z] = reflection.center_of_mass();

                std::string reflection_info =
                  fmt::format("X: [{}, {}] Y: [{}, {}] Z: [{}, {}] COM: ({}, {}, {})",
                              reflection.get_x_min(),
                              reflection.get_x_max(),
                              reflection.get_y_min(),
                              reflection.get_y_max(),
                              reflection.get_z_min(),
                              reflection.get_z_max(),
                              x,
                              y,
                              z);
                logger.trace(reflection_info);

                // Print all members of the reflection
                // Print x bounds
                out << "X: [" << reflection.get_x_min() << ", "
                    << reflection.get_x_max() << "] ";
                // Print y bounds
                out << "Y: [" << reflection.get_y_min() << ", "
                    << reflection.get_y_max() << "] ";
                // Print z bounds
                out << "Z: [" << reflection.get_z_min() << ", "
                    << reflection.get_z_max() << "] ";
                // Print Centre of Mass
                out << "COM: (" << x << ", " << y << ", " << z << ")\n";
            }
            logger.flush();  // Flush to ensure all messages printed before continuing
        }

#pragma Calculate spot variances
        // Calculate sigma_b and sigma_m for each spot, so that we have this value for
        // integration without needing to reload data.
        // Key new metadata needed
        //  - rotation axis (default +x?)

        Scan scan({1, static_cast<int>(num_images)},
                  {oscillation_start, oscillation_width});
        int image_range_0 = scan.get_image_range()[0];
        Vector3d m2 = {1.0, 0.0, 0.0};  // The rotation axis, assumed to be +x.
        constexpr double deg_to_rad = M_PI / 180.0;
        constexpr double rad_to_deg = 180.0 / M_PI;

        // Data vectors for output.
        std::vector<double> sigma_b_variances;
        std::vector<double> sigma_m_variances;
        std::vector<double> spot_covariances;
        std::vector<int> bbox_depths;
        sigma_b_variances.reserve(reflections_3d.size());
        sigma_m_variances.reserve(reflections_3d.size());
        bbox_depths.reserve(reflections_3d.size());

        // Variables for outputting estimated global values.
        double sum_sigma_b_variance = 0.0;
        double sum_sigma_m_variance = 0.0;
        constexpr int min_bbox_depth = 5;
        int n_sigma_m = 0;

        for (const auto &refl : reflections_3d) {
            auto [x, y, z] = refl.center_of_mass();
            auto [xmm, ymm] = panel.px_to_mm(x, y);
            Vector3d s1 = panel.get_lab_coord(xmm, ymm);
            double phi = (oscillation_start + (z - image_range_0) * oscillation_width)
                         * deg_to_rad;
            auto [sigma_b_variance, sigma_m_variance, bbox_depth] =
              refl.variances_in_kabsch_space(s1, s0, m2, panel, scan, phi);
            sigma_b_variances.push_back(sigma_b_variance);
            sigma_m_variances.push_back(sigma_m_variance);
            bbox_depths.push_back(bbox_depth);
            sum_sigma_b_variance += sigma_b_variance;
            if (bbox_depth >= min_bbox_depth) {
                sum_sigma_m_variance += sigma_m_variance;
                n_sigma_m++;
            }
        }
        // Print out the estimated average values. This is only an estimate at this stage,
        // as it will include spots that don't get indexed and which will therefore be
        // excluded when this calculation is repeated in integration.
        if (reflections_3d.size()) {
            double est_sigma_b =
              std::sqrt(sum_sigma_b_variance / reflections_3d.size()) * rad_to_deg;
            logger.info("Estimated sigma_b (degrees): {:.6f}", est_sigma_b);
        }
        if (n_sigma_m) {
            double est_sigma_m =
              std::sqrt(sum_sigma_m_variance / n_sigma_m) * rad_to_deg;
            logger.info("Estimated sigma_m (degrees): {:.6f}, calculated on {} spots",
                        est_sigma_m,
                        n_sigma_m);
        }
#pragma endregion Calculate spot variances

        if (options.save_to_h5) {
            // Step 4: Write the 3D reflections to a `.h5` file using ReflectionTable
            logger.debug("Writing 3D reflections to HDF5 file");

            try {
                std::vector<double> flat_coms;
                flat_coms.reserve(reflections_3d.size() * 3);

                for (const auto &refl : reflections_3d) {
                    auto [x, y, z] = refl.center_of_mass();
                    flat_coms.push_back(x);
                    flat_coms.push_back(y);
                    flat_coms.push_back(z);
                }

                ReflectionTable table;
                // Add the 3D reflections to the table
                table.add_column(
                  "xyzobs.px.value", reflections_3d.size(), 3, flat_coms);
                // Map each reflection to the generated experiment ID
                std::vector<int> id(reflections_3d.size(),
                                    table.get_experiment_ids()[0]);
                table.add_column("id", reflections_3d.size(), 1, id);
                table.add_column(
                  "sigma_b_variance", sigma_b_variances.size(), 1, sigma_b_variances);
                table.add_column(
                  "sigma_m_variance", sigma_m_variances.size(), 1, sigma_m_variances);
                table.add_column("spot_extent_z", bbox_depths.size(), 1, bbox_depths);

                // Write the table to an HDF5 file
                table.write("results_ffs.h5", "dials/processing/group_0");
                logger.info("Successfully wrote 3D reflections to HDF5 file");
            } catch (const std::exception &e) {
                logger.error("Error writing data to HDF5 file: {}", e.what());
            } catch (...) {
                logger.error("Unknown error writing data to HDF5 file");
            }
        }

        logger.info("3D spot analysis complete");
    } else if (options
                 .save_to_h5) {  // i.e. not rotation, but want to save results to disk.
        logger.info("Processing 2D spots");
        logger.debug("Writing 2D reflections to HDF5 file");

        try {
            std::vector<double> flat_coms;
            std::vector<int> ids;
            std::vector<int> bboxes;
            std::vector<double> spot_intensities;
            std::vector<double> flat_covariances;
            std::vector<double> flat_mobs;
            std::vector<int> centers_map_keys;
            for (const auto &pair : *reflection_centers_2d) {
                centers_map_keys.push_back(pair.first);
            }
            std::sort(centers_map_keys.begin(), centers_map_keys.end());
            int id = 0;
            for (int imageno : centers_map_keys) {
                std::vector<float> flat_coms_this = (*reflection_centers_2d)[imageno];
                int n_refls = flat_coms_this.size() / 3;
                for (auto com : flat_coms_this) {
                    flat_coms.push_back(static_cast<double>(com));
                }
                for (int i = 0; i < n_refls; ++i) {
                    ids.push_back(id);
                }
                std::vector<double> mobs_this = (*mobs_mapptr)[imageno];
                for (auto m : mobs_this) {
                    flat_mobs.push_back(m);
                }
                std::vector<double> spot_intensities_this =
                  (*reflection_intensities_mapptr)[imageno];
                for (auto intensity : spot_intensities_this) {
                    spot_intensities.push_back(intensity);
                }
                std::vector<int> bboxes_this = (*reflection_bbox_2d)[imageno];
                for (auto bbox : bboxes_this) {
                    bboxes.push_back(bbox);
                }
                std::vector<double> flat_covariances_this =
                  (*reflection_covariances_2d)[imageno];
                for (auto cov : flat_covariances_this) {
                    flat_covariances.push_back(cov);
                }
                id += 1;
            }

            // Make the reflection table with correctly assigned IDS.
            ReflectionTable table;
            for (int i = 0; i < id - 1; ++i) {
                // Currently no other way to trigger generating UUIDs from here.
                table.generate_new_attributes();
            }
            // Add the reflection centroids to the table
            table.add_column("xyzobs.px.value", flat_coms.size() / 3, 3, flat_coms);
            // Map each reflection to the generated experiment ID
            table.add_column("id", ids.size(), 1, ids);
            std::vector<std::size_t> panel_ids(
              ids.size(), 0);  // We are assuming single panel detector
            table.add_column("panel", panel_ids.size(), 1, panel_ids);
            table.add_column("bbox", panel_ids.size(), 6, bboxes);
            table.add_column(
              "intensity.sum.value", spot_intensities.size(), 1, spot_intensities);
            table.add_column("spot_covariance_2d_packed",
                             flat_covariances.size() / 3,
                             3,
                             flat_covariances);
            table.add_column("spot_mobs_2d", flat_mobs.size() / 2, 2, flat_mobs);

            // Write the table to an HDF5 file
            table.write("results_ffs.h5", "dials/processing/group_0");
            logger.info("Successfully wrote {} 2D reflections to HDF5 file",
                        ids.size());
        } catch (const std::exception &e) {
            logger.error("Error writing data to HDF5 file: {}", e.what());
        } catch (...) {
            logger.error("Unknown error writing data to HDF5 file");
        }
        logger.info("2D spot analysis complete");
    }
#pragma endregion 3D Connected Components

    float total_time =
      std::chrono::duration_cast<std::chrono::duration<double>>(
        std::chrono::high_resolution_clock::now() - all_images_start_time)
        .count();
    fmt::print(
      "\n{} images in {:.2f} s (\033[1;34m{:.2f} GBps\033[0m) (\033[1;34m{:.1f} "
      "fps\033[0m)\n",
      int(completed_images),
      total_time,
      GBps<pixel_t>(
        total_time * 1000,
        static_cast<size_t>(width) * static_cast<size_t>(height) * completed_images),
      completed_images / total_time,
      width,
      height);
    if (time_waiting_for_images < 10) {
        fmt::print("Total time waiting for images to appear: {:.0f} ms\n",
                   time_waiting_for_images.load() * 1000);
    } else {
        fmt::print("Total time waiting for images to appear: {:.2f} s\n",
                   time_waiting_for_images.load());
    }

    // Exit codes 16 and 32 are reserved for the pixel width handshake with
    // the service, which relaunches the 32-bit build on seeing 32.
    if (fatal_error) {
        logger.error(
          "Stopped early, after {} of {} images", int(completed_images), num_images);
    }
    if (skipped_images > 0) {
        logger.warn("Skipped {} of {} images", int(skipped_images), num_images);
    }
    if (validation_mismatches > 0) {
        logger.error("Validation mismatched on {} of {} images",
                     int(validation_mismatches),
                     int(completed_images));
    }
    logger.flush();
    return (fatal_error || skipped_images > 0 || validation_mismatches > 0) ? 1 : 0;
}
#pragma endregion Application Entry
