#pragma once
#include <Eigen/Dense>
#include <dx2/detector.hpp>
#include <mdspan/mdspan.hpp>
#include <optional>
#include <vector>
#include <tuple>

#include "mosaicity_parameterisation.hpp"
#include "predictor/predict.hpp"

using Vector3d = Eigen::Vector3d;
using Vector2d = Eigen::Vector2d;

template <typename T>
using mdspan_type = Kokkos::mdspan<T, Kokkos::dextents<size_t, 2>>;

std::optional<std::tuple<Simple6MosaicityParameterisation, Matrix3d>> refine_mosaicity(
  mdspan_type<const double> &xyzcal_px,
  mdspan_type<const double> &xyzobs_px,
  mdspan_type<const double> &covariances,
  mdspan_type<const double> &intensities,
  mdspan_type<const int> &miller_indices,
  mdspan_type<const double> &mobs,
  const Eigen::Vector3d &s0,
  const Panel &panel,
  Crystal& crystal,
  uint32_t min_reflections=10, // needs to be at least greater than n_params - which is 9 for cell refinement in triclinic
  std::size_t n_cycles=3);

std::vector<Prediction> predict_ssx(const Simple6MosaicityParameterisation &model,
                                    const Vector3d &s0,
                                    const Panel &panel,
                                    const Crystal& crystal,
                                    const int nobs);

/*void ssx_integrate(mdspan_type<const double> &xyzcal_px,
                   mdspan_type<const double> &xyzobs_px,
                   mdspan_type<const double> &covariances,
                   mdspan_type<const double> &intensities,
                   mdspan_type<const int> &miller_indices,
                   mdspan_type<const double> &mobs,
                   const Vector3d &s0,
                   const Panel &panel,
                   const Matrix3d &A);*/
