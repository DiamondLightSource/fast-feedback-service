#pragma once

#include <cstddef>
#include <cstdint>

/*
 * The thresholding kernels are templates on the pixel type, defined in
 * thresholding.cu and instantiated there for uint16_t and uint32_t. Launching
 * one from another file relies on relocatable device code, which gives the
 * instantiations external linkage. __restrict__ follows the star: nvcc cannot
 * match an instantiation against a declaration that qualifies the pointee.
 */

template <typename pixel_t>
__global__ void dispersion(pixel_t *__restrict__ image_ptr,
                           uint8_t *__restrict__ mask_ptr,
                           uint8_t *__restrict__ result_mask_ptr);

template <typename pixel_t>
__global__ void dispersion_extended_first_pass(pixel_t *__restrict__ image_ptr,
                                               uint8_t *__restrict__ mask_ptr,
                                               uint8_t *__restrict__ result_mask_ptr);

template <typename pixel_t>
__global__ void dispersion_extended_second_pass(
  pixel_t *__restrict__ image_ptr,
  uint8_t *__restrict__ mask_ptr,
  uint8_t *__restrict__ dispersion_mask_ptr,
  uint8_t *__restrict__ result_mask_ptr,
  size_t dispersion_mask_pitch);
