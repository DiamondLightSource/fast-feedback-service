#include "refiner/target.hpp"

#include <Eigen/Dense>
#include <cmath>

#include "predictor/scan_static_predictor.hpp"

using Eigen::Matrix3d;
using Eigen::Vector3d;

Target::Target(Crystal &crystal,
               const Goniometer &goniometer,
               MonochromaticBeam &beam,
               Panel &panel,
               ReflectionTable &obs)
    : goniometer(goniometer),
      beam(beam),
      panel_(panel),
      obs(obs),
      cellparam(crystal),
      orientationparam(crystal),
      detectorparam(panel_),
      beamparam(beam, goniometer),
      calculator(orientationparam, cellparam, goniometer, beamparam, detectorparam) {
    n_ref = obs.size();
    n_params = beamparam.get_params().size() + orientationparam.get_params().size()
               + cellparam.get_params().size() + detectorparam.get_params().size();
};

int Target::nref() const {
    return n_ref;
}

int Target::nparams() const {
    return n_params;
}

std::vector<double> Target::rmsds() const {
    return rmsds_;
}

CellParameterisation &Target::cell_parameterisation() {
    return cellparam;
}

OrientationParameterisation &Target::orientation_parameterisation() {
    return orientationparam;
}

DetectorParameterisation Target::detector_parameterisation() const {
    return detectorparam;
}

BeamParameterisation Target::beam_parameterisation() const {
    return beamparam;
}

void Target::set_parameters(const std::vector<double> &x) {
    std::vector<double> beam_params = {x[0], x[1], x[2]};
    std::vector<double> U_params = {x[3], x[4], x[5]};
    std::vector<double> B_params = {x[6], x[7], x[8], x[9], x[10], x[11]};
    std::vector<double> detector_params = {x[12], x[13], x[14], x[15], x[16], x[17]};
    beamparam.set_params(beam_params);
    orientationparam.set_params(U_params);
    cellparam.set_params(B_params);
    detectorparam.set_params(detector_params);
    Matrix3d d = detectorparam.get_state();
    panel_.update(d);
    Vector3d s0 = beamparam.get_state();
    beam.set_s0(s0);
    Matrix3d B = cellparam.get_state();
    Matrix3d A = orientationparam.get_state() * B;
    simple_reflection_predictor(beam, goniometer, A, panel_, obs);
}

std::vector<double> Target::residuals() {
    auto xyzobs_ = obs.column<double>("xyzobs.mm.value");
    const auto &xyzobs_mm = xyzobs_.value();
    auto xyzcal_ = obs.column<double>("xyzcal.mm");
    const auto &xyzcal_mm = xyzcal_.value();
    std::vector<double> residuals_vector(
      xyzobs_mm.size());  // residuals vector is all dx then dy then dz
    int n = xyzobs_mm.extent(0);
    double xsum = 0;
    double ysum = 0;
    double zsum = 0;
    for (int i = 0; i < n; ++i) {
        residuals_vector[i] = xyzcal_mm(i, 0) - xyzobs_mm(i, 0);
        xsum += std::pow(residuals_vector[i], 2);
    }
    for (int i = n, k = 0; i < (2 * n); ++i, ++k) {
        residuals_vector[i] = xyzcal_mm(k, 1) - xyzobs_mm(k, 1);
        ysum += std::pow(residuals_vector[i], 2);
    }
    for (int i = (2 * n), k = 0; i < (3 * n); ++i, ++k) {
        residuals_vector[i] = xyzcal_mm(k, 2) - xyzobs_mm(k, 2);
        zsum += std::pow(residuals_vector[i], 2);
    }
    rmsds_[0] = std::sqrt(xsum / n);
    rmsds_[1] = std::sqrt(ysum / n);
    rmsds_[2] = std::sqrt(zsum / n);
    return residuals_vector;
}

std::vector<std::vector<double>> Target::gradients() const {
    return calculator.get_gradients(obs);
}