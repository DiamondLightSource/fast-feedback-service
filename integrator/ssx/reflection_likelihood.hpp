#pragma once

#include <Eigen/Core>
#include <array>

#include "mosaicity_parameterisation.hpp"
#include "model.hpp"
#include "predictor/predict.hpp"  // For compute_change_of_basis_op

using Vector2d = Eigen::Vector2d;
using Vector3d = Eigen::Vector3d;
using Matrix2d = Eigen::Matrix2d;
using Matrix3d = Eigen::Matrix3d;

using ParameterVector = Eigen::VectorXd;
using FisherMatrix = Eigen::MatrixXd;
using DerivativeMatrices = std::vector<Eigen::Matrix3d>;
using DerivativeVectors = std::vector<Vector3d>;
using SigmaDerivativeMatrices = std::vector<Matrix2d>;
using MuDerivativeVectors = std::vector<Vector2d>;

Matrix2d compute_dSbar(const Matrix3d &S, const Matrix3d &dS);

Vector2d compute_dmbar(const Matrix3d &S, const Matrix3d &dS, double epsilon);

MDerivativeMatrices rotate_Matrix3d_double(const Matrix3d &R,
                                          const MDerivativeMatrices &A);

class ConditionalDistribution {
  public:
    ConditionalDistribution(double norm_s0,
                            const Vector3d &mu,
                            const std::vector<Vector3d> &dmu,
                            const Matrix3d &S,
                            const MDerivativeMatrices &dS);

    const Vector2d &mean() const;
    const Matrix2d &sigma() const;
    double epsilon() const;

    const SigmaDerivativeMatrices &first_derivatives_of_sigma() const;

    const MuDerivativeVectors &first_derivatives_of_mean() const;

  private:
    Vector3d mu_;
    std::vector<Vector3d> dmu_;
    Matrix3d S_;
    MDerivativeMatrices dS_;

    double epsilon_;

    Vector2d mubar_;
    Matrix2d Sbar_;

    SigmaDerivativeMatrices dSbar_;
    MuDerivativeVectors dmbar_;
};

class ReflectionLikelihood {
  public:
    ReflectionLikelihood(SSXCrystalModel &model,
                         Matrix3d &A,
                         const Vector3d &s0,
                         const Vector3d &sp,
                         const Eigen::Vector3i &h,
                         double ctot,
                         const Vector2d &mobs,
                         const Matrix2d &sobs,
                         bool is_m_fixed=false,
                         bool is_c_fixed=true);

    void update();

    double log_likelihood() const;

    ParameterVector first_derivatives() const;

    FisherMatrix fisher_information() const;

    const ConditionalDistribution &conditional() const;

    const Vector2d &mobs() const;

  private:
    // 3 models are shared across reflections for an image
    SSXCrystalModel &model_;

    Matrix3d A_;
    Vector3d h_;
    Vector3d s0_;
    Vector3d sp_;
    Vector3d r_;

    double norm_s0_;
    double ctot_;

    Matrix2d sobs_;

    Matrix3d R_;
    Vector2d mobs_;

    Vector3d mu_;
    Matrix3d S_;

    MDerivativeMatrices dS_;
    std::vector<Vector3d> dmu_;

    ConditionalDistribution conditional_;

    bool is_m_fixed;
    bool is_c_fixed;
};
