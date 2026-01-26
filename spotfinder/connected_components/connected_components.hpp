#ifndef CONNECTED_COMPONENTS_HPP
#define CONNECTED_COMPONENTS_HPP

#include <builtin_types.h>

#include <cstdint>
#include <dx2/detector.hpp>
#include <dx2/scan.hpp>
#include <memory>
#include <span>
#include <tuple>
#include <type_traits>
#include <vector>

#include "cuda_common.hpp"
#include "disjoint_sets.hpp"
#include "ffs_logger.hpp"

struct Signal {
    uint32_t x, y;        // Coordinates of the pixel
    int z;                // Image index within the pass; 0 in 2D
    uint32_t intensity;   // Pixel intensity, held at the widest pixel type
    size_t linear_index;  // Linear index of the pixel
};

// SpotList allocates its pixels without writing them, so their pages only
// become resident as pixels are copied in. That needs a Signal that can be
// created without being written.
static_assert(std::is_trivially_default_constructible_v<Signal>);

struct Reflection {
    uint32_t l, t, r, b;  // Bounding box: left, top, right, bottom
    int num_pixels = 0;
};

/**
 * @brief One spot: a view over its strong pixels, which it does not own.
 *
 * The pixels live in the SpotList that made the spot, so a Reflection3D is
 * valid only while that SpotList is.
 */
class Reflection3D {
  public:
    /**
     * @brief Spot over the given pixels.
     * @param signals The spot's strong pixels
     */
    explicit Reflection3D(std::span<const Signal> signals)
        : signals_(signals),
          x_min_(std::numeric_limits<uint32_t>::max()),
          x_max_(std::numeric_limits<uint32_t>::min()),
          y_min_(std::numeric_limits<uint32_t>::max()),
          y_max_(std::numeric_limits<uint32_t>::min()),
          z_min_(std::numeric_limits<int>::max()),
          z_max_(std::numeric_limits<int>::min()),
          com_cached_(false),
          total_intensity_cache_(0) {
        // Bounding box over all the pixels
        for (const Signal &signal : signals_) {
            z_min_ = std::min(z_min_, signal.z);
            z_max_ = std::max(z_max_, signal.z);
            x_min_ = std::min(x_min_, signal.x);
            x_max_ = std::max(x_max_, signal.x);
            y_min_ = std::min(y_min_, signal.y);
            y_max_ = std::max(y_max_, signal.y);
        }
    }

    Vector3d get_xyzobs_px_variance() const {
        return xyzobs_px_variance;
    }
    /**
     * @brief Calculate or retrieve cached center of mass of the 3D reflection.
     * 
     * @return A tuple containing the x, y, and z coordinates of the center of mass.
     */
    std::tuple<float, float, float> center_of_mass() const {
        if (com_cached_) {
            return com_cache_;
        }

        if (signals_.empty()) {
            logger.error("No pixels in 3D reflection");
            throw std::runtime_error("No pixels in 3D reflection");
        }

        double weighted_sum_x = 0, weighted_sum_y = 0, weighted_sum_z = 0;
        double total_intensity = 0;

        for (const auto &signal : signals_) {
            weighted_sum_x += (static_cast<double>(signal.x) + 0.5) * signal.intensity;
            weighted_sum_y += (static_cast<double>(signal.y) + 0.5) * signal.intensity;
            weighted_sum_z += (signal.z + 0.5) * signal.intensity;
            total_intensity += signal.intensity;
        }

        if (total_intensity == 0) {
            logger.error("Total intensity is zero");
            throw std::runtime_error("Total intensity is zero");
        }

        // Compute and cache the result
        com_cache_ = {weighted_sum_x / total_intensity,
                      weighted_sum_y / total_intensity,
                      weighted_sum_z / total_intensity};
        total_intensity_cache_ = total_intensity;
        com_cached_ = true;  // Mark cache as valid
        
        // also calculate the variance
        Vector3d sum_pixels_delta_sq_ = {0.0,0.0,0.0};
        double sum_pixels_sq = 0.0;
        for (const auto &signal : signals_) {
            Vector3d dsq{std::pow((static_cast<double>(signal.x) + 0.5) - std::get<0>(com_cache_),2), 
                    std::pow((static_cast<double>(signal.y) + 0.5) - std::get<1>(com_cache_),2),
                    std::pow(signal.z.value() + 0.5 - std::get<2>(com_cache_),2)};
            sum_pixels_delta_sq_ += dsq * signal.intensity;
            sum_pixels_sq += std::pow(signal.intensity, 2);
        }
        // mse = unbiased_variance() / sum_pixels_  + 1.0 / 12.0;
        // unbiased_variance = sum_pixels_delta_sq_ * sum_pixels_ / (pow2(sum_pixels_) - sum_pixels_sq_);
        Vector3d unbiased_variance = sum_pixels_delta_sq_ * total_intensity / (std::pow(total_intensity,2) - sum_pixels_sq);
        xyzobs_px_variance = (unbiased_variance / total_intensity) + Vector3d({1.0/12.0, 1.0/12.0, 1.0/12.0});
        return com_cache_;
    }

    /**
     * @brief The sum of the reflection's pixel counts, in PHOTONS.
     *
     * Summed in double, as intensity.sum.value is in DIALS; the sum of
     * 32-bit counts does not fit a 32-bit integer.
     */
    double total_intensity() const {
        if (com_cached_) {
            return total_intensity_cache_;
        }
        double total_intensity = 0;
        for (const auto &signal : signals_) {
            total_intensity += signal.intensity;
        }
        total_intensity_cache_ = total_intensity;
        return total_intensity_cache_;
    }

    /**
     * @brief Calculate the distance between the pixel with the highest intensity
     *        and the center of mass.
     * 
     * @return The Euclidean distance between the peak pixel and the center of mass.
     */
    float peak_centroid_distance() const {
        if (signals_.empty()) {
            logger.error("No pixels in 3D reflection");
            throw std::runtime_error("No pixels in 3D reflection");
        }

        // logger.debug("Finding peak signal for reflection with {} pixels",
        //              signals_.size());

        // Get the center of mass up front; used for nearest-centroid
        // tie-breaking and for the final peak-centroid distance below.
        auto [com_x, com_y, com_z] = center_of_mass();
        // logger.debug("Center of mass: ({:.3f}, {:.3f}, {:.3f})", com_x, com_y, com_z);

        // Find the signal with the highest intensity
        const Signal *peak_signal = nullptr;
        double max_intensity = std::numeric_limits<double>::min();
        int candidates_with_max_intensity = 0;

        for (const auto &signal : signals_) {
            // Guard: Skip if intensity is lower than current max
            if (signal.intensity < max_intensity) {
                continue;
            }

            // Handle new maximum intensity
            if (signal.intensity > max_intensity) {
                max_intensity = signal.intensity;
                peak_signal = &signal;
                candidates_with_max_intensity = 1;
                // logger.trace(
                //   "New max intensity found: {} at ({}, {}, {}) linear_index: {}",
                //   signal.intensity,
                //   signal.x,
                //   signal.y,
                //   signal.z,
                //   signal.linear_index);
                continue;
            }

            // At this point, signal.intensity == max_intensity
            candidates_with_max_intensity++;

            // Guard: Skip tie-breaking if no current peak (shouldn't happen, but safety)
            if (peak_signal == nullptr) {
                continue;
            }

            // Deterministic tie-breaking: prefer the pixel nearest the centroid
            bool should_update_tie =
              is_signal_preferred(signal, *peak_signal, com_x, com_y, com_z);

            // logger.trace(
            //   "Tie at intensity {}: current ({}, {}, {}) vs peak ({}, {}, {}), "
            //   "should_update: {}",
            //   signal.intensity,
            //   signal.x,
            //   signal.y,
            //   signal.z,
            //   peak_signal->x,
            //   peak_signal->y,
            //   peak_signal->z,
            //   should_update_tie);

            if (should_update_tie) {
                peak_signal = &signal;
            }
        }

        if (!peak_signal) {
            logger.error("Failed to find peak intensity signal");
            throw std::runtime_error("Failed to find peak intensity signal");
        }

        // logger.debug(
        //   "Selected peak signal: intensity={}, position=({}, {}, {}), linear_index={}, "
        //   "candidates_with_max_intensity={}",
        //   peak_signal->intensity,
        //   peak_signal->x,
        //   peak_signal->y,
        //   peak_signal->z,
        //   peak_signal->linear_index,
        //   candidates_with_max_intensity);

        // Calculate the Euclidean distance
        float dx = (static_cast<float>(peak_signal->x) + 0.5f) - com_x;
        float dy = (static_cast<float>(peak_signal->y) + 0.5f) - com_y;
        float dz = (peak_signal->z + 0.5f) - com_z;

        float distance = std::sqrt(dx * dx + dy * dy + dz * dz);
        // logger.debug("Peak-centroid distance: {:.3f} (dx={:.3f}, dy={:.3f}, dz={:.3f})",
        //              distance,
        //              dx,
        //              dy,
        //              dz);

        return distance;
    }

    /**
     * @brief Calculate the spot variances.
     *
     * This function calculates the two variances that describe the spot in the
     * kabsch coordinate frame; the e1-e2 plane variance and the variance along e3.
     * Also returned is the number of frames over which the e3 variance was calculated.
     * These quantities are needed to determine the extent of spots during integration
     *
     * @return Tuple containing two variances and the number of frames used.
     */
    std::tuple<double, double, int> variances_in_kabsch_space(const Vector3d &s1,
                                                              const Vector3d &s0,
                                                              const Vector3d &m2,
                                                              const Panel &panel,
                                                              const Scan &scan,
                                                              const double phi) const;

    std::tuple<double, double, double, double, double> mobs_and_covariance_2D(
      const Vector3d &s1,
      const Vector3d &s0,
      const Panel &panel) const;

    // Getters for bounding box
    inline uint32_t get_x_min() const {
        return x_min_;
    }
    inline uint32_t get_x_max() const {
        return x_max_;
    }
    inline uint32_t get_y_min() const {
        return y_min_;
    }
    inline uint32_t get_y_max() const {
        return y_max_;
    }
    inline int get_z_min() const {
        return z_min_;
    }
    inline int get_z_max() const {
        return z_max_;
    }
    inline int get_num_pixels() const {
        return static_cast<int>(signals_.size());
    }

  private:
    std::span<const Signal> signals_;
    uint32_t x_min_, x_max_;
    uint32_t y_min_, y_max_;
    int z_min_, z_max_;

    // com cache for lazy evaluation
    mutable bool com_cached_;
    mutable std::tuple<float, float, float> com_cache_;
    mutable double total_intensity_cache_;
    Vector3d xyzobs_px_variance;

    /**
     * @brief Determines if the first signal
     *        should be preferred over the second in case of intensity
     *        ties.
     *
     * The tie is broken in favour of the pixel nearest the centroid
     * (see https://github.com/dials/dials/issues/3014); pixels
     * equidistant from the centroid fall back to a deterministic z, y,
     * x ordering.
     *
     * @param candidate The signal to compare
     * @param current The current preferred signal
     * @param com_x The x-coordinate of the center of mass
     * @param com_y The y-coordinate of the center of mass
     * @param com_z The z-coordinate of the center of mass
     * @return true if candidate should be preferred over current
     */
    bool is_signal_preferred(const Signal &candidate,
                             const Signal &current,
                             double com_x,
                             double com_y,
                             double com_z) const;
};

/**
 * @brief The spots found in one pass and the pixels they cover.
 *
 * pixels holds every strong pixel once, grouped by spot, and each spot is a
 * view over its run. Moving a SpotList keeps the pixel buffer, so the spots
 * stay valid; it cannot be copied, since a copy's spots would still point
 * into the original.
 */
struct SpotList {
    std::unique_ptr<Signal[]> pixels;
    std::vector<Reflection3D> spots;
};

/**
* @brief Filters reflections based on a minimum spot size and peak-centroid separation.
*
* The `min_spot_size` is the minimum number of pixels needed for a spot to pass the filter.
* The `max_peak_centroid_separation` is the maximum allow difference (in pixels) between
* the spot's centre of mass and the location of the peak intensity pixel.
*/
std::tuple<int, int> filter_reflections(std::vector<Reflection3D> &reflections,
                                        const uint min_spot_size,
                                        const float max_peak_centroid_separation);

/**
 * @brief Class to find connected components in a 2D image
 * 
 * The `ConnectedComponents` class identifies connected components (clusters) in a
 * binary 2D image. It stores the signal pixels in raster order and a disjoint-set
 * forest over them, where element i of the forest is signal i.
 * 
 * @param result_image the result image
 * @param original_image the original image
 * @param width the width of the image
 * @param height the height of the image
 * @param z_index the z-index of the image
 * @param min_spot_size the minimum spot size
 * 
 * @note `result_image` and `original_image` are only used to construct the
 * signals and are not stored in the object, nor are they used again once
 * initialization is complete.
 */
class ConnectedComponents {
  public:
    /**
     * @tparam pixel_t The image's pixel type. Each strong pixel's count is
     *                 copied into a Signal, so the type must convert to
     *                 uint32_t without narrowing.
     */
    template <typename pixel_t>
    ConnectedComponents(const uint8_t *result_image,
                        const pixel_t *original_image,
                        const uint32_t width,
                        const uint32_t height,
                        const uint min_spot_size)
        : num_strong_pixels(0), num_strong_pixels_filtered(0) {
        const size_t num_pixels = static_cast<size_t>(width) * height;

        // Count the strong pixels first, so the signals and the forest are
        // allocated once at their final size. Each image's slice is kept for
        // the whole sweep in rotation data, so growth slack would last too.
        num_strong_pixels = std::count_if(
          result_image, result_image + num_pixels, [](uint8_t m) { return m != 0; });
        signals.reserve(num_strong_pixels);
        sets = DisjointSets(num_strong_pixels);

        // One raster scan collects the signals and joins each to its left and
        // upper strong neighbours. above[x] is the element index of the strong
        // pixel last seen in column x, read only when the pixel above is strong.
        std::vector<uint32_t> above(width);
        uint32_t element = 0;

        // Construct signals
        size_t k = 0;  // Linear index for the image
        for (uint32_t y = 0; y < height; ++y) {
            for (uint32_t x = 0; x < width; ++x, ++k) {
                if (!result_image[k]) continue;
                signals.push_back({x, y, 0, original_image[k], k});
                if (x > 0 && result_image[k - 1]) {
                    sets.join(element, element - 1);
                }
                if (y > 0 && result_image[k - width]) {
                    sets.join(element, above[x]);
                }
                above[x] = element++;
            }
        }

        // Generate bounding boxes
        generate_boxes(width, height, min_spot_size);
    }

    uint get_num_strong_pixels() const {
        return num_strong_pixels;
    }

    uint get_num_strong_pixels_filtered() const {
        return num_strong_pixels_filtered;
    }

    // References avoid copying the per-image data. Signals are writable so
    // the 3D pass can set their z.

    const std::vector<Reflection> &get_boxes() const {
        return boxes;
    }

    std::vector<Signal> &get_signals() {
        return signals;
    }

    const DisjointSets &get_sets() const {
        return sets;
    }

    /**
   * @brief Finds 3D connected components using a list of ConnectedComponents objects.
   *
   * Stacks the 2D forests of the slices, in order, into one 3D forest and
   * joins each strong pixel to the same pixel in the next slice. Takes
   * ownership of the slices and frees each once its pixels are moved into
   * the returned SpotList.
   *
   * @param slices A list of ConnectedComponents objects, each corresponding to a slice.
   * @param min_spot_size The minimum number of pixels in a connected component.
   * @param max_peak_centroid_separation The maximum distance between peak and centroid.
   * @return The 3D spots and their pixels.
   */
    static SpotList find_3d_components(
      std::vector<std::unique_ptr<ConnectedComponents>> slices,
      const uint min_spot_size,
      const float max_peak_centroid_separation);

    /**
     * @brief Finds the spots of this image. Consumes the signals: they are moved
     * into the returned SpotList.
     *
     * @param min_spot_size The minimum number of pixels in a connected component.
     * @param max_peak_centroid_separation The maximum distance between peak and centroid.
     * @return The spots and their pixels.
     */
    SpotList find_2d_components(const uint min_spot_size,
                                const float max_peak_centroid_separation);

  private:
    uint num_strong_pixels;           // Number of strong pixels
    uint num_strong_pixels_filtered;  // Number of strong pixels after filtering
    std::vector<Reflection> boxes;    // Bounding boxes
    std::vector<Signal> signals;      // Strong pixels in raster order
    DisjointSets sets;                // 2D connectivity; element i is signals[i]

    /**
     * @brief Generates bounding boxes for connected components using the labels
     * of the 2D forest.
     */
    void generate_boxes(const uint32_t width,
                        const uint32_t height,
                        const uint32_t min_spot_size);
};

#endif  // CONNECTED_COMPONENTS_HPP