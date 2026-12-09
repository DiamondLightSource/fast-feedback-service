#pragma once
#include <dx2/goniometer.hpp>
#include <dx2/reflection.hpp>

#include "refiner/beam_parameterisation.hpp"
#include "refiner/cell_parameterisation.hpp"
#include "refiner/detector_parameterisation.hpp"
#include "refiner/orientation_parameterisation.hpp"


using Eigen::Matrix3d;
using Eigen::Vector3d;
using Eigen::Vector3i;

class GradientsCalculator {
  public:
    GradientsCalculator(OrientationParameterisation &uparam,
                        CellParameterisation &bparam,
                        const Goniometer &goniometer,
                        BeamParameterisation &beamparam,
                        DetectorParameterisation &Dparam);
    std::vector<std::vector<double>> get_gradients(const ReflectionTable &obs) const;

  private:
    OrientationParameterisation& uparam;
    CellParameterisation& bparam;
    const Goniometer& goniometer;
    BeamParameterisation& beamparam;
    DetectorParameterisation& Dparam;
};