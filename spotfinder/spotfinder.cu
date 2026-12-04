/**
 * @file spotfinder.cu
 * @brief Implements CUDA kernels and utility functions for performing
 *        spotfinding on image data using dispersion-based algorithms.
 * 
 * This file contains the CUDA kernels for performing spotfinding on image data
 * using dispersion-based algorithms. The kernels are designed to be used to 
 * identify potential signal spots in diffraction images.
 */

// #include <bitshuffle.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <fmt/core.h>

#include <stdexcept>

#include "device_common.cuh"
#include "kernels/erosion.cuh"
#include "kernels/thresholding.cuh"
#include "spotfinder.cuh"
#include "spotfinder/launch_geometry.hpp"

namespace cg = cooperative_groups;

__constant__ KernelConstants kernel_constants;

/**
 * @brief Set the kernel constants in the device constant memory.
 * 
 * @warning This function is asynchronous and does not guarantee that
 * the kernel constants are set before the next kernel call. It is the
 * responsibility of the caller to ensure that the kernel constants are
 * set and synchronized before the next kernel call.
 */
void set_kernel_constants(cudaStream_t stream,
                          size_t image_pitch,
                          size_t mask_pitch,
                          size_t result_pitch,
                          uint32_t width,
                          uint32_t height,
                          float max_valid_pixel_value,
                          uint8_t min_count,
                          float n_sig_b,
                          float n_sig_s) {
    KernelConstants host_constants{
      image_pitch,
      mask_pitch,
      result_pitch,
      width,
      height,
      max_valid_pixel_value,
      min_count,
      n_sig_b,
      n_sig_s,
    };

    cuda_check(cudaMemcpyToSymbolAsync(kernel_constants,
                                       &host_constants,
                                       sizeof(KernelConstants),
                                       0,
                                       cudaMemcpyHostToDevice,
                                       stream));
}

/**
 * @brief The dynamic shared memory a launch requests, in bytes.
 *
 * A thin wrapper over shared_tile_buffer_bytes for callers holding a runtime dim3.
 *
 * @tparam Types One type per partition the kernel carves out of the buffer.
 * @param threads The dimensions of the thread block.
 * @param radius Halo depth on each side, in pixels.
 * @return The size of the shared memory request, in bytes.
 */
template <typename... Types>
size_t calculate_shared_memory(dim3 threads, uint8_t radius) {
    return shared_tile_buffer_bytes<Types...>(threads.x, threads.y, radius);
}

/**
 * @brief Reject a thread block the thresholding kernels cannot run.
 *
 * load_halo fills the halo with the block's own threads. Each of the r
 * threads with the lowest x index copies one column of the left halo, each of
 * the r with the highest x copies one column of the right, and the same holds
 * in y for the top and bottom rows; a thread in both sets also copies one
 * corner pixel. A block with fewer than r threads in either dimension leaves
 * part of the halo unwritten, so both extents must be at least the largest
 * radius, r = 5.
 *
 * The largest shared memory request is the extended second pass, which
 * stages two 8-bit mask tiles and the image over r = 5. At 32x16 with
 * 16-bit pixels that is 42 x 26 x (1 + 1 + 2) = 4368 bytes, against the
 * 48 KiB per-block limit current devices report.
 *
 * @tparam pixel_t The pixel type the kernels will be launched with.
 * @param threads The thread block the kernels will be launched with.
 * @throws std::invalid_argument If the block is smaller than the halo radius,
 *         or its shared memory exceeds the device's per-block limit.
 */
template <typename pixel_t>
void check_launch_geometry(dim3 threads) {
    if (threads.x < KERNEL_RADIUS_EXTENDED || threads.y < KERNEL_RADIUS_EXTENDED) {
        throw std::invalid_argument(
          fmt::format("Thread block {}x{} is smaller than the halo radius of {} in at "
                      "least one dimension",
                      threads.x,
                      threads.y,
                      KERNEL_RADIUS_EXTENDED));
    }

    size_t largest_request = calculate_shared_memory<pixel_t, uint8_t, uint8_t>(
      threads, KERNEL_RADIUS_EXTENDED);

    int device = 0;
    cuda_check(cudaGetDevice(&device));
    int shared_memory_limit = 0;
    cuda_check(cudaDeviceGetAttribute(
      &shared_memory_limit, cudaDevAttrMaxSharedMemoryPerBlock, device));

    if (largest_request > static_cast<size_t>(shared_memory_limit)) {
        throw std::invalid_argument(
          fmt::format("Thread block {}x{} needs {} bytes of shared memory, above the "
                      "device limit of {} bytes per block",
                      threads.x,
                      threads.y,
                      largest_request,
                      shared_memory_limit));
    }
}

/**
 * @brief Device function for writing out debug information in PNG and TXT formats.
 *
 * This function writes the specified device data to both PNG and TXT files,
 * applying a pixel conversion function for PNG output and a condition function
 * for TXT output.
 *
 * @tparam PixelTransformFunc A callable object that takes a pixel value and returns a transformed value.
 * @tparam PixelConditionFunc A callable object that checks a condition on a pixel.
 * @param device_data Pointer to the device data.
 * @param pitch_bytes The pitch of the data in bytes.
 * @param width The width of the image.
 * @param height The height of the image.
 * @param stream The CUDA stream.
 * @param filename The base filename for the output.
 * @param pixel_transform The function to transform pixel values for PNG output.
 * @param condition The function to check pixel conditions for TXT output.
 */
template <typename PixelTransformFunc, typename PixelConditionFunc>
void debug_writeout(uint8_t *device_data,
                    size_t pitch_bytes,
                    int width,
                    int height,
                    cudaStream_t stream,
                    const char *filename,
                    PixelTransformFunc pixel_transform,
                    PixelConditionFunc condition) {
    // Write to PNG using the pixel transformation function
    save_device_data_to_png(
      device_data, pitch_bytes, width, height, stream, filename, pixel_transform);

    // Write to TXT using the condition function
    save_device_data_to_txt(
      device_data, pitch_bytes, width, height, stream, filename, condition);
}

#pragma region Launch Wrappers
/**
 * @brief Wrapper function to call the dispersion-based spotfinding algorithm.
 * This function launches the `dispersion` kernel to perform
 * the spotfinding based on the basic dispersion threshold.
 *
 * @param blocks The dimensions of the grid of blocks.
 * @param threads The dimensions of the grid of threads within each block.
 * @param stream The CUDA stream to execute the kernel.
 * @param image PitchedMalloc object for the image data.
 * @param mask PitchedMalloc object for the mask data indicating valid pixels.
 * @param width The width of the image.
 * @param height The height of the image.
 * @param max_valid_pixel_value The maximum valid trusted pixel value.
 * @param result_strong (Output) Device pointer for the strong pixel mask data to be written to.
 * @param min_count The minimum number of valid pixels required in the local neighborhood. Default is 3.
 * @param n_sig_b The background noise significance level. Default is 6.0.
 * @param n_sig_s The signal significance level. Default is 3.0.
 */
template <typename pixel_t>
void call_do_spotfinding_dispersion(dim3 blocks,
                                    dim3 threads,
                                    cudaStream_t stream,
                                    PitchedMalloc<pixel_t> &image,
                                    PitchedMalloc<uint8_t> &mask,
                                    int width,
                                    int height,
                                    pixel_t max_valid_pixel_value,
                                    PitchedMalloc<uint8_t> *result_strong,
                                    uint8_t min_count,
                                    float n_sig_b,
                                    float n_sig_s) {
    // Set the kernel constants in the device constant memory
    set_kernel_constants(stream,
                         image.pitch,
                         mask.pitch,
                         result_strong->pitch,
                         width,
                         height,
                         max_valid_pixel_value,
                         min_count,
                         n_sig_b,
                         n_sig_s);

    // Calculate required shared memory
    // This is before the stream synchronization to overlap other asynchronous operations
    size_t shared_memory = calculate_shared_memory<pixel_t, uint8_t>(
      threads, KERNEL_RADIUS);  // Required shared memory

    // Synchronize the CUDA stream to ensure the kernel constants are set
    cuda_check(cudaStreamSynchronize(stream));

    // Launch the dispersion threshold kernel
    dispersion<pixel_t><<<blocks, threads, shared_memory, stream>>>(
      image.get(),          // Image data pointer
      mask.get(),           // Mask data pointer
      result_strong->get()  // Output mask pointer
    );
    cuda_check_launch("dispersion");

    // Synchronize the CUDA stream to ensure the kernel is complete
    cuda_check(cudaStreamSynchronize(stream));
}

/**
 * @brief Wrapper function to call the extended dispersion-based spotfinding algorithm.
 * This function launches the `dispersion_extended_second_pass` for final thresholding
 * after applying the dispersion mask and the `dispersion_extended_first_pass`
 * for initial thresholding.
 *
 * @param blocks The dimensions of the grid of blocks.
 * @param threads The dimensions of the grid of threads within each block.
 * @param stream The CUDA stream to execute the kernel.
 * @param image PitchedMalloc object for the image data.
 * @param mask PitchedMalloc object for the mask data indicating valid pixels.
 * @param width The width of the image.
 * @param height The height of the image.
 * @param max_valid_pixel_value The maximum valid trusted pixel value.
 * @param result_strong (Output) Device pointer for the strong pixel mask data to be written to.
 * @param do_writeout Flag to indicate if the output should be written to file. Default is false.
 * @param min_count The minimum number of valid pixels required in the local neighborhood. Default is 3.
 * @param n_sig_b The background noise significance level. Default is 6.0.
 * @param n_sig_s The signal significance level. Default is 3.0.
 */
template <typename pixel_t>
void call_do_spotfinding_extended(dim3 blocks,
                                  dim3 threads,
                                  cudaStream_t stream,
                                  PitchedMalloc<pixel_t> &image,
                                  PitchedMalloc<uint8_t> &mask,
                                  int width,
                                  int height,
                                  pixel_t max_valid_pixel_value,
                                  PitchedMalloc<uint8_t> *result_strong,
                                  bool do_writeout,
                                  uint8_t min_count,
                                  float n_sig_b,
                                  float n_sig_s) {
    // Set the kernel constants in the device constant memory
    set_kernel_constants(stream,
                         image.pitch,
                         mask.pitch,
                         result_strong->pitch,
                         width,
                         height,
                         max_valid_pixel_value,
                         min_count,
                         n_sig_b,
                         n_sig_s);

    // Calculate the shared memory required for the first pass
    // This is before the stream synchronization to overlap other asynchronous operations
    size_t shared_memory = calculate_shared_memory<pixel_t, uint8_t>(
      threads, KERNEL_RADIUS);  // Required shared memory

    // Allocate intermediate buffer for the dispersion mask on the device
    PitchedMalloc<uint8_t> d_dispersion_mask(width, height);
    PitchedMalloc<uint8_t> d_erosion_mask(width, height);

    // Synchronize the CUDA stream to ensure the kernel constants are set
    cuda_check(cudaStreamSynchronize(stream));

    /*
     * First pass 🔎
     * Perform the initial dispersion thresholding only on the background
     * threshold. The surviving pixels are then used as a mask later to
     * exclude them from the background calculation in the second pass.
    */
    dispersion_extended_first_pass<pixel_t><<<blocks, threads, shared_memory, stream>>>(
      image.get(),             // Image data pointer
      mask.get(),              // Mask data pointer
      d_dispersion_mask.get()  // Output dispersion mask pointer
    );
    cuda_check_launch("dispersion_extended_first_pass");

    // Synchronize the CUDA stream to ensure the first pass is complete
    cuda_check(cudaStreamSynchronize(stream));

    if (do_writeout) {
        printf("First pass complete\n");
        debug_writeout(
          d_dispersion_mask.get(),
          d_dispersion_mask.pitch_bytes(),
          width,
          height,
          stream,
          "first_pass_dispersion_result",
          [](uint8_t pixel) { return pixel == MASKED_PIXEL ? 0 : 255; },
          [](uint8_t pixel) { return pixel != 0; });
    }

    /*
     * Erosion pass ✂
     * Erode the first pass results.
     * The surviving pixels are then used as a mask to exclude them
     * from the background calculation in the second pass.
    */

    // Perform erosion
    erosion<<<blocks, threads, 0, stream>>>(d_dispersion_mask.get(),
                                            d_erosion_mask.get(),
                                            mask.get(),
                                            d_dispersion_mask.pitch,
                                            d_erosion_mask.pitch,
                                            mask.pitch,
                                            KERNEL_RADIUS);
    cuda_check_launch("erosion");

    // Calculate the shared memory required for the second pass
    // This is before the stream synchronization to overlap the kernel execution
    shared_memory = calculate_shared_memory<pixel_t, uint8_t, uint8_t>(
      threads, KERNEL_RADIUS_EXTENDED);  // Required shared memory

    // Synchronize the CUDA stream to ensure the erosion pass is complete
    cuda_check(cudaStreamSynchronize(stream));

    if (do_writeout) {
        printf("Erosion pass complete\n");
        debug_writeout(
          d_erosion_mask.get(),
          d_erosion_mask.pitch_bytes(),
          width,
          height,
          stream,
          "eroded_dispersion_result",
          [](uint8_t pixel) { return pixel == MASKED_PIXEL ? 0 : 255; },
          [](uint8_t pixel) { return pixel == MASKED_PIXEL; });
    }

    /*
     * Second pass 🎯
     * Perform the final thresholding using the dispersion mask.
    */
    dispersion_extended_second_pass<pixel_t>
      <<<blocks, threads, shared_memory, stream>>>(
        image.get(),           // Image data pointer
        mask.get(),            // Mask data pointer
        d_erosion_mask.get(),  // Dispersion mask pointer
        result_strong->get(),  // Output result mask pointer
        d_erosion_mask.pitch   // Dispersion mask pitch
      );
    cuda_check_launch("dispersion_extended_second_pass");

    // Synchronize the CUDA stream to ensure the second pass is complete
    cuda_check(cudaStreamSynchronize(stream));

    if (do_writeout) {
        printf("Second pass complete\n");
        debug_writeout(
          result_strong->get(),
          mask.pitch_bytes(),
          width,
          height,
          stream,
          "final_extended_threshold_result",
          [](uint8_t pixel) { return pixel == VALID_PIXEL ? 255 : 0; },
          [](uint8_t pixel) { return pixel != 0; });
    }
}

#pragma endregion Launch Wrappers

#pragma region Pixel type instantiations
// The pixel types a program can choose between at run time
template void check_launch_geometry<uint16_t>(dim3);
template void check_launch_geometry<uint32_t>(dim3);
template void call_do_spotfinding_dispersion<uint16_t>(dim3,
                                                       dim3,
                                                       cudaStream_t,
                                                       PitchedMalloc<uint16_t> &,
                                                       PitchedMalloc<uint8_t> &,
                                                       int,
                                                       int,
                                                       uint16_t,
                                                       PitchedMalloc<uint8_t> *,
                                                       uint8_t,
                                                       float,
                                                       float);
template void call_do_spotfinding_dispersion<uint32_t>(dim3,
                                                       dim3,
                                                       cudaStream_t,
                                                       PitchedMalloc<uint32_t> &,
                                                       PitchedMalloc<uint8_t> &,
                                                       int,
                                                       int,
                                                       uint32_t,
                                                       PitchedMalloc<uint8_t> *,
                                                       uint8_t,
                                                       float,
                                                       float);
template void call_do_spotfinding_extended<uint16_t>(dim3,
                                                     dim3,
                                                     cudaStream_t,
                                                     PitchedMalloc<uint16_t> &,
                                                     PitchedMalloc<uint8_t> &,
                                                     int,
                                                     int,
                                                     uint16_t,
                                                     PitchedMalloc<uint8_t> *,
                                                     bool,
                                                     uint8_t,
                                                     float,
                                                     float);
template void call_do_spotfinding_extended<uint32_t>(dim3,
                                                     dim3,
                                                     cudaStream_t,
                                                     PitchedMalloc<uint32_t> &,
                                                     PitchedMalloc<uint8_t> &,
                                                     int,
                                                     int,
                                                     uint32_t,
                                                     PitchedMalloc<uint8_t> *,
                                                     bool,
                                                     uint8_t,
                                                     float,
                                                     float);
#pragma endregion Pixel type instantiations
