/**
 * @file kabsch.cu
 * @brief CUDA implementation of Kabsch coordinate transformations for
 * integration
 * 
 * This file implements GPU-accelerated coordinate transformations used
 * in the Kabsch algorithm for data processing. The
 * Kabsch transformation converts pixel coordinates from reciprocal
 * space into a geometry-invariant local coordinate system, enabling
 * efficient reflection profile integration and summation.
 * 
 * The coordinate system is defined by three basis vectors:
 * - e₁: Perpendicular to the scattering plane (s₁ᶜ × s₀)
 * - e₂: Within the scattering plane, orthogonal to e₁ (s₁ᶜ × e₁)  
 * - e₃: Bisects the incident and diffracted beam directions (s₁ᶜ + s₀)
 * 
 * The resulting Kabsch coordinates (ε₁, ε₂, ε₃) represent:
 * - ε₁: Displacement perpendicular to the scattering plane
 * - ε₂: Displacement within the scattering plane (with rotation correction)
 * - ε₃: Displacement along the rotation axis (scaled by geometry factor ζ)
 * 
 * This implementation uses modern C++ RAII principles with DeviceBuffer
 * for automatic GPU memory management and the custom Vector3D class for
 * mathematical operations. All vector operations are optimized for both
 * host and device execution contexts.
 *
 * @author Dimitrios Vlachos
 * @date 2025
 * @see Vector3D for mathematical vector operations
 * @see DeviceBuffer for GPU memory management
 * 
 * References:
 * - Kabsch, W. (2010). Acta Cryst. D66, 133–144
 *
 * GOAL: Determine foreground/background pixels and atomically aggregate
 * intensities per reflection within the kernel, avoiding the need to return
 * all epsilon values (too much data).
 * 
 * TODO:
 * 2. Fix unit test
 *     - Remove deprecated kernel
 *     - Refactor unit test to utilise the new kernel and host wrapper
 * 
 * 3. Dials-data?
 */

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <mutex>
#include <type_traits>

#include "cuda_common.hpp"
#include "device_common.cuh"
#include "ffs_logger.hpp"
#include "h5read.h"
#include "integrator.cuh"
#include "integrator/background.cuh"
#include "integrator/extent.hpp"
#include "kabsch.cuh"
#include "math/math_utils.cuh"

using namespace fastvec;

/**
 * @brief Check if a pixel is in the foreground region of a reflection
 *
 * Uses the ellipsoid condition in Kabsch space to classify pixels:
 *   ε₁²/δ_B² + ε₂²/δ_B² + ε₃²/δ_M² ≤ 1.0
 *
 * @param eps Kabsch coordinates (ε₁, ε₂, ε₃)
 * @param delta_b Foreground extent in e₁/e₂ directions (n_sigma × σ_D)
 * @param delta_m Foreground extent in e₃ direction (n_sigma × σ_M)
 * @return true if pixel is foreground, false if background
 */
__device__ __forceinline__ bool is_foreground(const Vector3D &eps,
                                              scalar_t delta_b,
                                              scalar_t delta_m) {
    // Precompute inverse squares to avoid repeated division.
    // δ_B² appears in two terms (ε₁² and ε₂²); compute 1/δ_B² once and
    // multiply both. Division is much more expensive than
    // multiplication on the GPU. Rather than dividing three times, we
    // compute the inverse squares once and multiply, which should be
    // more efficient.
    // -> Verify in profiler how compiler optimises this PTX
    scalar_t inv_delta_b_sq = scalar_t(1.0) / (delta_b * delta_b);
    scalar_t inv_delta_m_sq = scalar_t(1.0) / (delta_m * delta_m);

    // Ellipsoid condition: ε₁²/δ_B² + ε₂²/δ_B² + ε₃²/δ_M² ≤ 1.0
    scalar_t ellipsoid_val = (eps.x * eps.x + eps.y * eps.y) * inv_delta_b_sq
                             + (eps.z * eps.z) * inv_delta_m_sq;

    return ellipsoid_val <= scalar_t(1.0);
}

/**
 * @brief Transform a pixel from reciprocal space into the local Kabsch
   coordinate frame
 * 
 * Given a predicted reflection centre and a pixel's position in
 * reciprocal space, this function calculates the local Kabsch
 * coordinates (ε₁, ε₂, ε₃), which represent displacements along a
 * non-orthonormal basis defined by the scattering geometry.
 *
 * This is used to determine whether a pixel falls within the profile of
 * a reflection in Kabsch space, which allows summation or profile
 * integration to proceed in a geometry-invariant coordinate frame.
 *
 * @param s0 Incident beam vector (s₀), units of 1/Å
 * @param s1_c Predicted diffracted vector at the reflection centre (s₁ᶜ), units of 1/Å
 * @param phi_c Rotation angle at the reflection centre (φᶜ), in radians
 * @param s_pixel Diffracted vector at the current pixel (S′), units of 1/Å
 * @param phi_pixel Rotation angle at the pixel (φ′), in radians
 * @param rot_axis Unit goniometer rotation axis vector (m₂)
 * @return Transformed coordinates in Kabsch space (ε₁, ε₂, ε₃)
 */
__device__ Vector3D pixel_to_kabsch(const Vector3D &s0,
                                    const Vector3D &s1_c,
                                    scalar_t phi_c,
                                    const Vector3D &s_pixel,
                                    scalar_t phi_pixel,
                                    const Vector3D &rot_axis) {
    // Define the local Kabsch basis vectors:

    // e1 is perpendicular to the scattering plane
    Vector3D e1 = normalized(cross(s1_c, s0));

    // e2 lies within the scattering plane, orthogonal to e1
    Vector3D e2 = normalized(cross(s1_c, e1));

    // e3 bisects the angle between s0 and s1
    // Vector3D e3 = normalized(s1_c + s0); // Temporarily disable improved calculation

    // Compute the length of the predicted diffracted vector (|s₁|)
    scalar_t s1_len = norm(s1_c);

    // Rotation offset between the pixel and reflection centre
    scalar_t dphi = phi_pixel - phi_c;

    // Compute the predicted diffracted vector at φ′
    // Vector3D s1_phi_prime = s1_c + e3 * dphi; // Temporarily disable improved calculation

    // Difference vector between pixel's s′ and the φ′-adjusted centroid
    // Vector3D deltaS = s_pixel - s1_phi_prime; // Temporarily disable improved calculation
    Vector3D deltaS = s_pixel - s1_c;  // Temporarily disable improved calculation

    // ε₁: displacement along e1, normalised by |s₁|
    scalar_t eps1 = dot(e1, deltaS) / s1_len;

    // ε₂: displacement along e2, normalised by |s₁|
    scalar_t eps2 = dot(e2, deltaS) / s1_len;

    // ε₃: displacement along rotation axis, scaled by ζ = m₂ · e₁
    scalar_t zeta = dot(rot_axis, e1);
    scalar_t eps3 = zeta * dphi;

    return make_vector3d(eps1, eps2, eps3);
}

/**
 * @brief Classify a single detector corner as inside the reflection profile.
 *
 * Evaluates one voxel corner (cx, cy): maps it to its scattered
 * wavevector, then tests whether that corner falls inside the profile
 * in any evaluated z-slice. The result depends only on (cx, cy) and the
 * block's reflection/image constants, so it is the reusable unit shared
 * between the (up to four) pixels that touch this corner.
 *
 * Ellipsoid evaluates three z-slices (phi_low, phi_high, and phi_c when
 * the centre falls in this slice); DIALS evaluates a single 2D ellipse
 * at phi_low, ignoring ε₃.
 *
 * @tparam Algo Foreground model: Ellipsoid (3D) or DIALS (2D ellipse).
 * @param cx Corner fast-axis index, in pixels.
 * @param cy Corner slow-axis index, in pixels.
 * @param s0 Incident beam vector (s₀), units of 1/Å.
 * @param s1_c Predicted diffracted vector at the reflection centre (s₁ᶜ), units of 1/Å.
 * @param phi_c Rotation angle at the reflection centre (φᶜ), in radians.
 * @param phi_low Rotation angle at the lower z-face (φ), in radians.
 * @param phi_high Rotation angle at the upper z-face (φ), in radians.
 * @param centre_in_z_slice Whether φᶜ falls in this image's z-slice (Ellipsoid centre slice).
 * @param rot_axis Unit goniometer rotation axis vector (m₂).
 * @param d_matrix Detector coordinate transformation matrix (3x3).
 * @param wavelength X-ray wavelength in Å.
 * @param det_params Detector geometry parameters (pixel size, parallax, etc.).
 * @param delta_b Foreground extent in e₁/e₂ directions (n_sigma × σ_D).
 * @param delta_m Foreground extent in e₃ direction (n_sigma × σ_M).
 * @return true if the corner is inside the reflection profile, false otherwise.
 */
template <FGAlgorithm Algo>
__device__ __forceinline__ bool corner_is_foreground(
  int cx,
  int cy,
  const Vector3D &s0,
  const Vector3D &s1_c,
  scalar_t phi_c,
  scalar_t phi_low,
  scalar_t phi_high,
  bool centre_in_z_slice,
  const Vector3D &rot_axis,
  const scalar_t *d_matrix,
  scalar_t wavelength,
  const DetectorParameters &det_params,
  scalar_t delta_b,
  scalar_t delta_m) {
    const Vector3D s_pixel = corner_s_pixel(cx, cy, d_matrix, wavelength, det_params);

    // `if constexpr` resolves at compile time; only the chosen branch is
    // emitted into each kernel specialization, so the unused algorithm's
    // code (and its register footprint) is gone.
    if constexpr (Algo == FGAlgorithm::Ellipsoid) {
        // Lower z-face (phi_low)
        Vector3D eps_lo = pixel_to_kabsch(s0, s1_c, phi_c, s_pixel, phi_low, rot_axis);
        if (is_foreground(eps_lo, delta_b, delta_m)) return true;

        // Upper z-face (phi_high)
        Vector3D eps_hi = pixel_to_kabsch(s0, s1_c, phi_c, s_pixel, phi_high, rot_axis);
        if (is_foreground(eps_hi, delta_b, delta_m)) return true;

        // Centre z-slice: evaluate at phi_c where ε₃ = 0
        if (centre_in_z_slice) {
            Vector3D eps_c = pixel_to_kabsch(s0, s1_c, phi_c, s_pixel, phi_c, rot_axis);
            if (is_foreground(eps_c, delta_b, delta_m)) return true;
        }
        return false;
    } else {
        // DIALS: single 2D ellipse, evaluated at phi_low; ε₃ ignored
        Vector3D eps = pixel_to_kabsch(s0, s1_c, phi_c, s_pixel, phi_low, rot_axis);
        scalar_t inv_delta_b_sq = scalar_t(1.0) / (delta_b * delta_b);
        scalar_t ellipsoid_val = (eps.x * eps.x + eps.y * eps.y) * inv_delta_b_sq;
        return ellipsoid_val <= scalar_t(1.0);
    }
}

/**
 * @brief Classify a single pixel as foreground for one reflection.
 *
 * A pixel is foreground if ANY of its four voxel corners {px,px+1}×{py,py+1}
 * is inside the reflection profile (see corner_is_foreground). Each thread
 * computes its own pixel's corners directly, with no shared-memory corner cache
 * and no inter-thread barrier. The corner classification is deterministic in
 * (corner, φ), so neighbouring threads that share a corner compute the same
 * value independently. This recomputes each interior corner up to four times, a
 * deliberate trade: caching the corners would need a barrier. It returns on the
 * first corner that lands inside the profile, so foreground pixels bail early
 * and only fully-background ones pay for all four corners.
 *
 * @tparam Algo Foreground model: Ellipsoid (3D) or DIALS (2D ellipse).
 * @param px Pixel fast-axis index (lower corner), in pixels.
 * @param py Pixel slow-axis index (lower corner), in pixels.
 * @param s0 Incident beam vector (s₀), units of 1/Å.
 * @param s1_c Predicted diffracted vector at the reflection centre (s₁ᶜ), units of 1/Å.
 * @param phi_c Rotation angle at the reflection centre (φᶜ), in radians.
 * @param phi_low Rotation angle at the lower z-face (φ), in radians.
 * @param phi_high Rotation angle at the upper z-face (φ), in radians.
 * @param centre_in_z_slice Whether φᶜ falls in this image's z-slice (Ellipsoid centre slice).
 * @param rot_axis Unit goniometer rotation axis vector (m₂).
 * @param d_matrix Detector coordinate transformation matrix (3x3).
 * @param wavelength X-ray wavelength in Å.
 * @param det_params Detector geometry parameters (pixel size, parallax, etc.).
 * @param delta_b Foreground extent in e₁/e₂ directions (n_sigma × σ_D).
 * @param delta_m Foreground extent in e₃ direction (n_sigma × σ_M).
 * @return true if the pixel is foreground for this reflection, false otherwise.
 */
template <FGAlgorithm Algo>
__device__ __forceinline__ bool pixel_is_foreground(
  int px,
  int py,
  const Vector3D &s0,
  const Vector3D &s1_c,
  scalar_t phi_c,
  scalar_t phi_low,
  scalar_t phi_high,
  bool centre_in_z_slice,
  const Vector3D &rot_axis,
  const scalar_t *d_matrix,
  scalar_t wavelength,
  const DetectorParameters &det_params,
  scalar_t delta_b,
  scalar_t delta_m) {
#pragma unroll
    for (int dy = 0; dy <= 1; ++dy) {
#pragma unroll
        for (int dx = 0; dx <= 1; ++dx) {
            if (corner_is_foreground<Algo>(px + dx,
                                           py + dy,
                                           s0,
                                           s1_c,
                                           phi_c,
                                           phi_low,
                                           phi_high,
                                           centre_in_z_slice,
                                           rot_axis,
                                           d_matrix,
                                           wavelength,
                                           det_params,
                                           delta_b,
                                           delta_m)) {
                return true;
            }
        }
    }
    return false;
}

/**
 * @brief Shoebox-parallel Kabsch foreground/background classification kernel.
 *
 * One CUDA block per reflection shoebox on the current image
 * (gridDim.x == num_reflections_this_image; blockIdx.x indexes
 * d_reflection_indices). Threads in the block stride over the shoebox's w×h
 * pixels; each thread classifies its own pixel via its four voxel corners
 * (see pixel_is_foreground) and atomically accumulates into the per-reflection
 * foreground/background buffers.
 *
 * The block first fills a corner-flag tile in dynamic shared memory
 * (one corner_is_foreground evaluation per corner of the shoebox's
 * (w+1)×(h+1) corner grid), then classifies each pixel as the OR of its
 * four corner flags. The single __syncthreads() between fill and read
 * separates two uniform, densely-strided phases, so no lane idles at
 * the barrier. A shoebox whose corner grid exceeds tile_capacity falls
 * back to per-pixel corner recompute (identical result, no reuse).
 *
 * @param d_image Pointer to image data
 * @param image_pitch Pitch of the image data in bytes
 * @param width Image width in pixels
 * @param height Image height in pixels
 * @param image_num Current image number in the sequence
 * @param d_matrix Detector coordinate transformation matrix (3x3)
 * @param wavelength X-ray wavelength in Angstroms
 * @param det_params Detector geometry used for the pixel to mm conversion
 * @param osc_start Starting oscillation angle in degrees
 * @param osc_width Oscillation width per image in degrees
 * @param image_range_start First image number in the range
 * @param s0 Incident beam vector
 * @param rot_axis Rotation axis vector
 * @param d_s1_vectors Array of s1 vectors for each reflection
 * @param d_phi_values Array of phi values for each reflection
 * @param d_bboxes Array of bounding box structs for each reflection
 * @param d_reflection_indices Indices of reflections touching this image
 * @param num_reflections_this_image Number of reflections (== gridDim.x)
 * @param d_mask Detector mask, flat width*height
 * @param tile_capacity Corner slots in the dynamic shared-memory tile (the
 *        launch allocates this many bytes); block-uniform
 * @param delta_b Foreground extent in e₁/e₂ directions (n_sigma × σ_D)
 * @param delta_m Foreground extent in e₃ direction (n_sigma × σ_M)
 * @param d_foreground_sum Output: accumulated foreground intensities per reflection
 * @param d_foreground_count Output: foreground pixel counts per reflection
 * @param background_pool Output: shared background pool, keyed on (reflection, value)
 * @param d_background_spill Output: per-reflection count of pixels dropped by a full background pool
 * @param d_intensity_times_x Output: intensity·(2gx+1) per reflection (centre-of-mass)
 * @param d_intensity_times_y Output: intensity·(2gy+1) per reflection (centre-of-mass)
 * @param d_intensity_times_z Output: intensity·(2z+1) per reflection (centre-of-mass)
 * @param d_success Output: per-reflection success flag, cleared on a masked or out-of-image foreground pixel
 */
template <FGAlgorithm Algo, typename pixel_t>
__global__ void kabsch_transform(pixel_t *d_image,
                                 size_t image_pitch,
                                 uint32_t width,
                                 uint32_t height,
                                 int image_num,
                                 const scalar_t *d_matrix,
                                 scalar_t wavelength,
                                 DetectorParameters det_params,
                                 scalar_t osc_start,
                                 scalar_t osc_width,
                                 int image_range_start,
                                 Vector3D s0,
                                 Vector3D rot_axis,
                                 const Vector3D *d_s1_vectors,
                                 const scalar_t *d_phi_values,
                                 const BoundingBoxExtents *d_bboxes,
                                 const size_t *d_reflection_indices,
                                 size_t num_reflections_this_image,
                                 const uint8_t *d_mask,
                                 uint32_t tile_capacity,
                                 // Summation integration parameters
                                 scalar_t delta_b,
                                 scalar_t delta_m,
                                 // Output accumulators (atomically updated)
                                 accumulator_for<pixel_t> *d_foreground_sum,
                                 uint32_t *d_foreground_count,
                                 BackgroundPool background_pool,
                                 uint32_t *d_background_spill,
                                 unsigned long long *d_intensity_times_x,
                                 unsigned long long *d_intensity_times_y,
                                 unsigned long long *d_intensity_times_z,
                                 uint8_t *d_success) {
    // One block per reflection shoebox on this image; blockIdx.x indexes the
    // image-level reflection list directly.
    const size_t block_refl = blockIdx.x;
    if (block_refl >= num_reflections_this_image) return;

    const size_t refl_idx = d_reflection_indices[block_refl];
    const Vector3D s1_c = d_s1_vectors[refl_idx];
    const scalar_t phi_c = d_phi_values[refl_idx];
    const BoundingBoxExtents bbox = d_bboxes[refl_idx];

    // The shoebox's z-range is half-open: [z_min, z_max). The current
    // image_num must be within that range.
    assert(image_num >= bbox.z_min && image_num < bbox.z_max);

    // The voxel's two z-faces, one image apart. slice converts the 0-based
    // image_num to the (z + 1 - image_range_start) frame used everywhere else.
    const int slice = image_num - image_range_start + 1;
    const scalar_t phi_low =
      degrees_to_radians(osc_start + (static_cast<scalar_t>(slice) * osc_width));
    const scalar_t phi_high =
      degrees_to_radians(osc_start + (static_cast<scalar_t>(slice + 1) * osc_width));
    // Whether the reflection centre falls in this image's z-slice (block-uniform).
    const bool centre_in_z_slice = (phi_c >= phi_low && phi_c <= phi_high);

    // Pitched image accessor
    size_t elem_pitch = image_pitch / sizeof(pixel_t);
    PitchedArray2D<pixel_t> image(d_image, &elem_pitch);

    // Shoebox pixel extent. The bbox is half-open in x and y
    // (x_min <= px < x_max), so w×h is exactly the pixel count.
    const int w = bbox.x_max - bbox.x_min;
    const int h = bbox.y_max - bbox.y_min;
    const int npix = w * h;

    // Shared-memory corner-flag tile. corner_is_foreground depends only
    // on the corner and the block's reflection/image constants, so each
    // of the (w+1)×(h+1) corners is evaluated once here and reused by
    // the (up to four) pixels that touch it, removing the full 4x
    // corner redundancy. Threads stride densely over the corner grid to
    // fill it, one uniform __syncthreads() separates fill from read,
    // and that barrier syncs a uniform workload.
    //
    // The tile lives in dynamic shared memory: the host sizes the
    // launch to the largest corner grid on this image (clamped to the
    // per-block limit), so the allocation tracks the data instead of a
    // compile-time cap. A shoebox whose corner grid still exceeds
    // tile_capacity falls back to per-pixel recompute. The kernel's
    // register pressure limits occupancy well before this tile does:
    // the tile costs one byte per corner, so at realistic shoebox sizes
    // it is far from the shared-memory limit that would bind first. The
    // host warns once if a request is large enough to change that.
    extern __shared__ uint8_t s_corner[];

    auto corner_fg = [&](int cx, int cy) -> bool {
        return corner_is_foreground<Algo>(cx,
                                          cy,
                                          s0,
                                          s1_c,
                                          phi_c,
                                          phi_low,
                                          phi_high,
                                          centre_in_z_slice,
                                          rot_axis,
                                          d_matrix,
                                          wavelength,
                                          det_params,
                                          delta_b,
                                          delta_m);
    };

    // Classify + accumulate one shoebox pixel. Shared by the tile and fallback
    // paths; the accumulation itself is unchanged from the per-pixel kernel.
    auto accumulate = [&](int px, int py, bool any_fg) {
        // Out-of-image pixels still classify (geometry is valid beyond the
        // edge); a foreground pixel outside the image fails the reflection.
        const bool pixel_in_image = (px >= 0) && (px < static_cast<int>(width))
                                    && (py >= 0) && (py < static_cast<int>(height));

        // Both paths below need the mask flag and the pixel value, so the two
        // loads are issued together rather than letting the mask test gate the
        // image load and serialise two L1TEX round trips per pixel. Hoisting
        // them past the corner-fill barrier goes further still, but costs
        // registers, and registers bind occupancy on this kernel.
        uint8_t mask_flag = 0;
        pixel_t raw_value = 0;
        if (pixel_in_image) {
            mask_flag = d_mask[static_cast<size_t>(py) * width + px];
            raw_value = image(px, py);
        }

        if (any_fg) {
            // Foreground outside the image or on a masked pixel makes the
            // reflection unusable. d_success is only ever cleared, never set,
            // so the concurrent writes need no atomic.
            if (!pixel_in_image || mask_flag == 0) {
                d_success[refl_idx] = 0;
            } else {
                const accumulator_for<pixel_t> pixel_value =
                  static_cast<accumulator_for<pixel_t>>(raw_value);
                atomicAdd(&d_foreground_sum[refl_idx], pixel_value);
                atomicAdd(&d_foreground_count[refl_idx], 1u);
                // Accumulate intensity·coord for centre-of-mass (xyzobs.px).
                // Baseline uses (x+0.5, y+0.5, z+0.5); we approximate the
                // half-pixel offset by multiplying by 2x+1 etc. and dividing
                // by 2 in finalisation to stay in integer atomics.
                const unsigned long long pv64 =
                  static_cast<unsigned long long>(pixel_value);
                atomicAdd(&d_intensity_times_x[refl_idx],
                          pv64 * static_cast<unsigned long long>(2 * px + 1));
                atomicAdd(&d_intensity_times_y[refl_idx],
                          pv64 * static_cast<unsigned long long>(2 * py + 1));
                atomicAdd(&d_intensity_times_z[refl_idx],
                          pv64 * static_cast<unsigned long long>(2 * image_num + 1));
            }
        } else {
            // Background is counted only for unmasked pixels inside the image;
            // masked or out-of-image background is dropped. Each value is
            // recorded in whichever storage this kernel was compiled for. A
            // negative value is a sentinel/garbage pixel that slipped past the
            // mask (reachable only when pixel_t is 32-bit and the value exceeds
            // INT_MAX); it is not a real background measurement, so it is
            // dropped rather than counted.
            if (pixel_in_image && mask_flag != 0) {
                const int value = static_cast<int>(raw_value);
                if (value >= 0) {
                    background_accumulate(background_pool,
                                          static_cast<uint32_t>(refl_idx),
                                          &d_background_spill[refl_idx],
                                          static_cast<uint32_t>(value));
                }
            }
        }
    };

    // Corner grid dimensions (one more than the pixel grid on each axis
    // as we are calculating corners). The bbox and tile_capacity are
    // block-uniform, so the tile-vs-fallback choice below is taken by
    // every thread identically and the __syncthreads() is never
    // divergent.
    const int cw = w + 1;
    const int ch = h + 1;

    if (static_cast<uint32_t>(cw) * static_cast<uint32_t>(ch) <= tile_capacity) {
        // Fill the corner tile: one corner_is_foreground per corner, threads
        // striding densely over the (w+1)×(h+1) grid.
        const int num_corners = cw * ch;
        for (int c = static_cast<int>(threadIdx.x); c < num_corners;
             c += static_cast<int>(blockDim.x)) {
            const int lcx = c % cw;
            const int lcy = c / cw;
            s_corner[c] = corner_fg(bbox.x_min + lcx, bbox.y_min + lcy) ? 1u : 0u;
        }
        __syncthreads();

        // Read the tile: each pixel ORs its four corner bits.
        for (int p = static_cast<int>(threadIdx.x); p < npix;
             p += static_cast<int>(blockDim.x)) {
            const int lx = p % w;
            const int ly = p / w;
            const bool any_fg = s_corner[ly * cw + lx] | s_corner[ly * cw + lx + 1]
                                | s_corner[(ly + 1) * cw + lx]
                                | s_corner[(ly + 1) * cw + lx + 1];
            accumulate(bbox.x_min + lx, bbox.y_min + ly, any_fg);
        }
    } else {
        // Oversized shoebox: per-pixel recompute (no reuse), identical result.
        for (int p = static_cast<int>(threadIdx.x); p < npix;
             p += static_cast<int>(blockDim.x)) {
            const int px = bbox.x_min + (p % w);
            const int py = bbox.y_min + (p / w);
            accumulate(px,
                       py,
                       pixel_is_foreground<Algo>(px,
                                                 py,
                                                 s0,
                                                 s1_c,
                                                 phi_c,
                                                 phi_low,
                                                 phi_high,
                                                 centre_in_z_slice,
                                                 rot_axis,
                                                 d_matrix,
                                                 wavelength,
                                                 det_params,
                                                 delta_b,
                                                 delta_m));
        }
    }
}

/**
 * @brief Host wrapper function for image-based Kabsch computation
 *
 * Launches the shoebox-parallel Kabsch kernel: one block of KABSCH_THREADS
 * threads per reflection on this image, striding over that shoebox's pixels.
 */
template <typename pixel_t>
void compute_kabsch_transform(pixel_t *d_image,
                              size_t image_pitch,
                              uint32_t width,
                              uint32_t height,
                              int image_num,
                              const scalar_t *d_matrix,
                              scalar_t wavelength,
                              DetectorParameters det_params,
                              scalar_t osc_start,
                              scalar_t osc_width,
                              int image_range_start,
                              Vector3D s0,
                              Vector3D rot_axis,
                              const Vector3D *d_s1_vectors,
                              const scalar_t *d_phi_values,
                              const BoundingBoxExtents *d_bboxes,
                              const size_t *d_reflection_indices,
                              size_t num_reflections_this_image,
                              const uint8_t *d_mask,
                              uint32_t max_corner_tile_corners,
                              scalar_t delta_b,
                              scalar_t delta_m,
                              FGAlgorithm algorithm,
                              accumulator_for<pixel_t> *d_foreground_sum,
                              uint32_t *d_foreground_count,
                              BackgroundPool background_pool,
                              uint32_t *d_background_spill,
                              unsigned long long *d_intensity_times_x,
                              unsigned long long *d_intensity_times_y,
                              unsigned long long *d_intensity_times_z,
                              uint8_t *d_success,
                              cudaStream_t stream) {
    // One block per reflection shoebox on this image; nothing to launch
    // if the image has no reflections.
    if (num_reflections_this_image == 0) return;

    // Configure kernel launch parameters.
    dim3 blockDim(KABSCH_THREADS);
    dim3 gridDim(static_cast<uint32_t>(num_reflections_this_image));

    // Dynamic shared memory for the corner tile: one byte per corner slot,
    // sized by the caller to the largest (w+1)*(h+1) corner grid on this
    // image and clamped to the device's per-block dynamic limit (48 KB
    // without opt-in). Opting in above that limit is exactly the regime
    // that costs occupancy, so a shoebox beyond the clamp takes the
    // kernel's per-pixel fallback instead of a bigger allocation.
    // Profile opt in on A100?
    static const uint32_t max_smem_per_block = [] {
        int device = 0;
        cuda_check(cudaGetDevice(&device));
        int bytes = 0;
        cuda_check(
          cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlock, device));
        return static_cast<uint32_t>(bytes);
    }();
    const uint32_t tile_capacity =
      std::min(max_corner_tile_corners, max_smem_per_block);
    const size_t smem_bytes = tile_capacity * sizeof(uint8_t);

    // The kernel is templated on FGAlgorithm rather than taking it as a
    // runtime parameter, for two reasons:
    //   - The classification maths differs (Ellipsoid evaluates three z-slices,
    //     DIALS a single 2D ellipse) and `if constexpr` selects the branch at
    //     compile time.
    //   - A runtime `if` would keep both paths live in every launch, dragging
    //     registers up and occupancy down.
    //
    // The catch is that the algorithm choice comes in at runtime from the
    // CLI, but template parameters have to be compile-time. The lambda
    // fixes this by passing an integral_constant tag that forces a
    // fresh instantiation per call site with `algo` bound to a literal, which
    // then names the right specialisation. The argument list also only has
    // to be written once.
    auto launch = [&](auto algo_tag) {
        constexpr FGAlgorithm algo = decltype(algo_tag)::value;
        // Warn if a tile allocation is large enough to cost occupancy:
        // compare achievable blocks/SM with and without the dynamic
        // allocation. Registers bind first on this kernel, so this only
        // fires for genuinely large shoeboxes.
        //
        // The occupancy query is a CUDA runtime call, and running it on
        // every launch serialises the worker threads on the runtime lock.
        // A smaller request can never occupy worse than a larger one, so
        // the query only has to run when a launch asks for more shared
        // memory than any before it. So we track the high-water mark in
        // an atomic and only query when it is exceeded.
        static std::atomic<uint32_t> smem_high_water{0};
        uint32_t prev_high = smem_high_water.load(std::memory_order_relaxed);
        if (smem_bytes > prev_high
            && smem_high_water.compare_exchange_strong(
              prev_high, static_cast<uint32_t>(smem_bytes))) {
            int blocks_no_smem = 0;
            int blocks_with_smem = 0;
            cuda_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
              &blocks_no_smem,
              kabsch_transform<algo, pixel_t>,
              static_cast<int>(KABSCH_THREADS),
              0));
            cuda_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
              &blocks_with_smem,
              kabsch_transform<algo, pixel_t>,
              static_cast<int>(KABSCH_THREADS),
              smem_bytes));
            if (blocks_with_smem < blocks_no_smem) {
                static std::once_flag occupancy_warning_flag;
                std::call_once(occupancy_warning_flag, [&] {
                    logger.warn(
                      "Kabsch corner tile of {} B (largest shoebox on image {}) "
                      "reduces occupancy from {} to {} blocks/SM; further "
                      "occurrences are not reported",
                      smem_bytes,
                      image_num,
                      blocks_no_smem,
                      blocks_with_smem);
                });
            }
        }
        kabsch_transform<algo, pixel_t>
          <<<gridDim, blockDim, smem_bytes, stream>>>(d_image,
                                                      image_pitch,
                                                      width,
                                                      height,
                                                      image_num,
                                                      d_matrix,
                                                      wavelength,
                                                      det_params,
                                                      osc_start,
                                                      osc_width,
                                                      image_range_start,
                                                      s0,
                                                      rot_axis,
                                                      d_s1_vectors,
                                                      d_phi_values,
                                                      d_bboxes,
                                                      d_reflection_indices,
                                                      num_reflections_this_image,
                                                      d_mask,
                                                      tile_capacity,
                                                      delta_b,
                                                      delta_m,
                                                      d_foreground_sum,
                                                      d_foreground_count,
                                                      background_pool,
                                                      d_background_spill,
                                                      d_intensity_times_x,
                                                      d_intensity_times_y,
                                                      d_intensity_times_z,
                                                      d_success);
    };
    // Both choices arrive at runtime from the CLI, so each is bound to a
    // literal by its own tag; the four instantiations are the product.
    if (algorithm == FGAlgorithm::Ellipsoid) {
        launch(std::integral_constant<FGAlgorithm, FGAlgorithm::Ellipsoid>{});
    } else {
        launch(std::integral_constant<FGAlgorithm, FGAlgorithm::Dials>{});
    }

    cuda_check_launch("kabsch_transform");
}

#pragma region Pixel type instantiations
// The pixel types a program can choose between at run time
template void compute_kabsch_transform<uint16_t>(uint16_t *,
                                                 size_t,
                                                 uint32_t,
                                                 uint32_t,
                                                 int,
                                                 const scalar_t *,
                                                 scalar_t,
                                                 DetectorParameters,
                                                 scalar_t,
                                                 scalar_t,
                                                 int,
                                                 Vector3D,
                                                 Vector3D,
                                                 const Vector3D *,
                                                 const scalar_t *,
                                                 const BoundingBoxExtents *,
                                                 const size_t *,
                                                 size_t,
                                                 const uint8_t *,
                                                 uint32_t,
                                                 scalar_t,
                                                 scalar_t,
                                                 FGAlgorithm,
                                                 accumulator_for<uint16_t> *,
                                                 uint32_t *,
                                                 BackgroundPool,
                                                 uint32_t *,
                                                 unsigned long long *,
                                                 unsigned long long *,
                                                 unsigned long long *,
                                                 uint8_t *,
                                                 cudaStream_t);
template void compute_kabsch_transform<uint32_t>(uint32_t *,
                                                 size_t,
                                                 uint32_t,
                                                 uint32_t,
                                                 int,
                                                 const scalar_t *,
                                                 scalar_t,
                                                 DetectorParameters,
                                                 scalar_t,
                                                 scalar_t,
                                                 int,
                                                 Vector3D,
                                                 Vector3D,
                                                 const Vector3D *,
                                                 const scalar_t *,
                                                 const BoundingBoxExtents *,
                                                 const size_t *,
                                                 size_t,
                                                 const uint8_t *,
                                                 uint32_t,
                                                 scalar_t,
                                                 scalar_t,
                                                 FGAlgorithm,
                                                 accumulator_for<uint32_t> *,
                                                 uint32_t *,
                                                 BackgroundPool,
                                                 uint32_t *,
                                                 unsigned long long *,
                                                 unsigned long long *,
                                                 unsigned long long *,
                                                 uint8_t *,
                                                 cudaStream_t);
#pragma endregion Pixel type instantiations
