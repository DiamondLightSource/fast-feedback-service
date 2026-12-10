#pragma once

#include <dx2/beam.hpp>
#include <dx2/crystal.hpp>
#include <dx2/detector.hpp>
#include <dx2/reflection.hpp>

#include "cell_parameterisation.hpp"
#include "orientation_parameterisation.hpp"
#include "stills_gradients_calculator.hpp"

using Eigen::Matrix3d;
using Eigen::Vector3d;
using Eigen::Vector3i;

class StillsTarget {
  public:
    StillsTarget(Crystal &crystal,
                 const MonochromaticBeam &beam,
                 const Panel &panel,
                 ReflectionTable &obs);
    std::vector<std::vector<double>> gradients() const;
    std::vector<double> residuals();
    int nref() const;
    int nparams() const;
    void set_parameters(const std::vector<double> &x);
    CellParameterisation& cell_parameterisation();
    OrientationParameterisation& orientation_parameterisation();
    std::vector<double> rmsds() const;

  private:
    const MonochromaticBeam &beam;
    const Panel &panel_;
    ReflectionTable &obs;
    CellParameterisation cellparam;
    OrientationParameterisation orientationparam;
    StillsGradientsCalculator calculator;
    int n_ref;
    int n_params;
    std::vector<double> rmsds_ = {0.0, 0.0, 0.0};
};