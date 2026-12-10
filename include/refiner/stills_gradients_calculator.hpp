#pragma once
#include <dx2/detector.hpp>
#include <dx2/reflection.hpp>

#include "cell_parameterisation.hpp"
#include "orientation_parameterisation.hpp"

using Eigen::Vector3d;

class StillsGradientsCalculator {
  public:
    StillsGradientsCalculator(OrientationParameterisation &uparam,
                              CellParameterisation &bparam);
    std::vector<std::vector<double>> get_gradients(const ReflectionTable &obs,
                                                   const Vector3d &s0,
                                                   const Panel &panel) const;

  private:
    OrientationParameterisation &uparam;
    CellParameterisation &bparam;
};