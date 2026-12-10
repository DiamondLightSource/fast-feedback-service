#ifndef SPOTFINDER_H
#define SPOTFINDER_H

#include <builtin_types.h>

#include "cuda_common.hpp"

/*
 * The launch wrappers are templates on the pixel type, defined in
 * spotfinder.cu and instantiated there for uint16_t and uint32_t.
 */

template <typename pixel_t>
void check_launch_geometry(dim3 threads);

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
                                    uint8_t min_count = 3,
                                    float nsig_b = 6.0f,
                                    float nsig_s = 3.0f);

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
                                  bool do_writeout = false,
                                  uint8_t min_count = 3,
                                  float nsig_b = 6.0f,
                                  float nsig_s = 3.0f);

#endif