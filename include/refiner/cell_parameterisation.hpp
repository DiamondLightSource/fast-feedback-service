#pragma once
#include <math.h>

#include <Eigen/Dense>
#include <dx2/crystal.hpp>
#include <gemmi/math.hpp>  // for symmetric 3x3 matrix SMat33
using Eigen::Matrix3d;
using Eigen::Vector3d;

class SymmetrizeReduceEnlarge;

class CellParameterisation {
  public:
    CellParameterisation(const Crystal &crystal);
    ~CellParameterisation();
    std::vector<double> get_params() const;
    void set_params(std::vector<double>);
    Matrix3d get_state() const;
    std::vector<Matrix3d> get_dS_dp() const;
    std::size_t n_params() const {return n_params_;}

  private:
    std::vector<double> params_ = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    void compose();
    Matrix3d B_{};
    std::vector<Matrix3d> dS_dp{};
    std::unique_ptr<SymmetrizeReduceEnlarge> SRE;
    std::size_t n_params_ = 0;
};
