#pragma once
#include <Eigen/Dense>
#include <dx2/crystal.hpp>
#include <dx2/goniometer.hpp>

#include "refinement_utils.hpp"

using Eigen::Matrix3d;
using Eigen::Vector3d;

class OrientationParameterisation {
  public:
    OrientationParameterisation(const Crystal &crystal);
    std::vector<double> get_params() const;
    void set_params(std::vector<double> p);
    Matrix3d get_state() const;
    std::vector<Matrix3d> get_dS_dp() const;
    std::size_t n_params() const {
        return n_params_;
    }

  private:
    std::vector<double> params = {0.0, 0.0, 0.0};
    std::size_t n_params_ = 3;
    std::vector<Vector3d> axes{3, Vector3d(1.0, 0.0, 0.0)};
    void compose();
    Matrix3d istate{};
    Matrix3d U_{};
    std::vector<Matrix3d> dS_dp{3, Matrix3d{{1.0, 0, 0}, {0, 1.0, 0}, {0, 0, 1.0}}};
};