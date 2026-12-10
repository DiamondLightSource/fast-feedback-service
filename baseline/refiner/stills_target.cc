#pragma once

#include <cmath>
#include <dx2/beam.hpp>
#include <dx2/crystal.hpp>
#include <dx2/detector.hpp>
#include <dx2/experiment.hpp>
#include <dx2/reflection.hpp>
#include <exception>
#include <iostream>

#include "beam_parameterisation.cc"
#include "cell_parameterisation.cc"
#include "detector_parameterisation.cc"
#include "orientation_parameterisation.cc"
#include "predictor/stills_predictor.hpp"
#include "stills_gradients_calculator.cc"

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
    void set_parameters(const std::vector<double>& x);
    CellParameterisation cell_parameterisation() const;
    OrientationParameterisation orientation_parameterisation() const;
    std::vector<double> rmsds() const;

  private:
    Crystal crystal;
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

StillsTarget::StillsTarget(Crystal &crystal,
                           const MonochromaticBeam &beam,
                           const Panel &panel,
                           ReflectionTable &obs)
    : crystal(crystal),
      beam(beam),
      panel_(panel),
      obs(obs),
      cellparam(crystal),
      orientationparam(crystal),
      calculator(orientationparam, cellparam) {
    n_ref = obs.size();
    n_params = orientationparam.get_params().size() + cellparam.get_params().size();
};

int StillsTarget::nref() const {
    return n_ref;
}

int StillsTarget::nparams() const {
    return n_params;
}

std::vector<double> StillsTarget::rmsds() const {
    return rmsds_;
}

CellParameterisation StillsTarget::cell_parameterisation() const {
    return cellparam;
}

OrientationParameterisation StillsTarget::orientation_parameterisation() const {
    return orientationparam;
}

void StillsTarget::set_parameters(const std::vector<double>& x){
    std::vector<double> U_params = {x[0], x[1], x[2]};
    std::vector<double> B_params = {x[3], x[4], x[5], x[6], x[7], x[8]};
    orientationparam.set_params(U_params);
    cellparam.set_params(B_params);
    Matrix3d B = cellparam.get_state();
    Matrix3d A = orientationparam.get_state() * B;
    simple_still_reflection_predictor(beam.get_s0(), A, panel_, obs);
}

std::vector<double> StillsTarget::residuals() {
    auto xyzobs_ = obs.column<double>("xyzobs.mm.value");
    const auto &xyzobs_mm = xyzobs_.value();
    auto xyzcal_ = obs.column<double>("xyzcal.mm");
    const auto &xyzcal_mm = xyzcal_.value();
    auto delpsi_ = obs.column<double>("delpsical.rad");
    const auto &delpsi = delpsi_.value();

    std::vector<double> residuals(
      xyzobs_mm.size());  // residuals vector is all dx then dy then dz
    int n = xyzobs_mm.extent(0);
    double xsum = 0;
    double ysum = 0;
    double zsum = 0;
    for (int i = 0; i < n; ++i) {
        residuals[i] = xyzcal_mm(i, 0) - xyzobs_mm(i, 0);
        xsum += std::pow(residuals[i], 2);
    }
    for (int i = n, k = 0; i < (2 * n); ++i, ++k) {
        residuals[i] = xyzcal_mm(k, 1) - xyzobs_mm(k, 1);
        ysum += std::pow(residuals[i], 2);
    }
    for (int i = (2 * n), k = 0; i < (3 * n); ++i, ++k) {
        residuals[i] = delpsi(k, 0);
        zsum += std::pow(residuals[i], 2);
    }
    rmsds_[0] = std::sqrt(xsum / n);
    rmsds_[1] = std::sqrt(ysum / n);
    rmsds_[2] = std::sqrt(zsum / n);
    return residuals;
}

std::vector<std::vector<double>> StillsTarget::gradients() const {
    return calculator.get_gradients(obs, beam.get_s0(), panel_);
}