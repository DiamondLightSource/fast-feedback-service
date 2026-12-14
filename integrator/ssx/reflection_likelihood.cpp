#include "reflection_likelihood.hpp"
#include "model.hpp"

#include <Eigen/Dense>
#include <cmath>

/*
This is the per-reflection calculation code.
Using the observed covariance, observed centroid and the 6-parameter mosaicity model,
this calculates the Likelihood, derivatives and fisher information for the refinement.
*/

Matrix2d compute_dSbar(const Matrix3d &S, const Matrix3d &dS) {
    // how to efficiently assert that abs(S(2,2)) > eps during refinement cycles?
    Eigen::Vector2d S12 = S.block<2, 1>(0, 2);
    Eigen::RowVector2d S21 = S.block<1, 2>(2, 0);
    double S22_inv = 1.0 / S(2, 2);

    Matrix2d B = (S12 * (S22_inv * dS(2, 2) * S22_inv)) * S21;
    Matrix2d C = (S12 * S22_inv) * dS.block<1, 2>(2, 0);
    Matrix2d D = (dS.block<2, 1>(0, 2) * S22_inv) * S21;

    return dS.block<2, 2>(0, 0) + B - (C + D);
}

Vector2d compute_dmbar(const Matrix3d &S, const Matrix3d &dS, const Vector3d &dmu, double epsilon) {// 
    // how to efficiently assert that abs(S(2,2)) > eps during refinement cycles?
    double S22_inv = 1.0 / S(2, 2);
    Vector2d A = dmu.block<2, 1>(0, 0);
    Vector2d B = dS.block<2, 1>(0, 2) * (S22_inv * epsilon);
    Vector2d C = -S.block<2, 1>(0, 2) * (S22_inv * dS(2, 2) * S22_inv * epsilon);
    Vector2d D = -S.block<2, 1>(0, 2) * S22_inv * dmu(2,0);

    return A + B + C + D;
}

MDerivativeMatrices rotate_mat3_double(const Eigen::Matrix3d &R,
                                      const MDerivativeMatrices &A) {
    MDerivativeMatrices result;
    for (std::size_t i = 0; i < A.size(); ++i) {
        result[i] = R * A[i] * R.transpose();
    }
    return result;
}

std::vector<Vector3d> rotate_vec3_double(const Eigen::Matrix3d &R,
                                      const std::vector<Vector3d> &v) {
    std::vector<Vector3d> result;
    for (std::size_t i = 0; i < v.size(); ++i) {
        result[i] = R * v[i];
    }
    return result;
}

namespace {

Eigen::Matrix3d compute_S(const Simple6MosaicityParameterisation &model,
                          const Eigen::Matrix3d &R) {
    return R * model.sigma() * R.transpose();
}

MDerivativeMatrices compute_dS(const Simple6MosaicityParameterisation &model,
                              const Eigen::Matrix3d &R) {
    return rotate_mat3_double(R, model.first_derivatives());
}

std::vector<Vector3d> compute_dmu(const OrientationParameterisation &Uparam,
                               const CellParameterisation& Bparam,
                               const Eigen::Matrix3d &R,
                               const Vector3d& h) {
    // calc derivs?
    Matrix3d B = Bparam.get_state();
    Matrix3d U = Uparam.get_state();
    std::vector<Matrix3d> dB_dp = Bparam.get_dS_dp();
    std::vector<Matrix3d> dU_dp = Uparam.get_dS_dp();
    std::vector<Eigen::Vector3d> dr_dp(9); // 3 U params, 6 B params (P1 case)
    dr_dp[0] = dU_dp[0] * B * h;
    dr_dp[1] = dU_dp[1] * B * h;
    dr_dp[2] = dU_dp[2] * B * h;
    dr_dp[3] = U * dB_dp[0] * h;
    dr_dp[4] = U * dB_dp[1] * h;
    dr_dp[5] = U * dB_dp[2] * h;
    dr_dp[6] = U * dB_dp[3] * h;
    dr_dp[7] = U * dB_dp[4] * h;
    dr_dp[8] = U * dB_dp[5] * h;
    return rotate_vec3_double(R, dr_dp);
}

}  // namespace

class ReflectionModelState {

    public:
    ReflectionModelState(SSXCrystalModel& model, const Vector3d& s0, Vector3d& h){
        if (!model.is_crystal_fixed()){
            n_params += 3; // orientation
            n_params += model.Bparam().get_params().size();
        }
        if (!model.is_mosaicity_fixed()){
            n_params += 6;
        }
        dr_dp.resize(n_params);
        ds_dp.resize(n_params);
        update();
    }

    void update(){
        if (!model.is_crystal_fixed()){
            Matrix3d A = model_.Uparam().get_state() * model_.Bparam().get_state();
            r = A * h;
        }
        // now iterate through parameterisation objects and update dr, and ds
    }

    private:
    std::vector<Vector3d> dr_dp;
    std::vector<Matrix3d> ds_dp;
    std::size_t n_params = 0;
    Vector3d r;
}

ConditionalDistribution::ConditionalDistribution(double norm_s0,
                                                 const Vector3d &mu,
                                                 const std::vector<Vector3d> &dmu,
                                                 const Matrix3d &S,
                                                 const MDerivativeMatrices &dS)
    : mu_(mu), dmu_(dmu), S_(S), dS_(dS) {
    dSbar_.resize(dS_.size());
    dmbar_.resize(dmu_.size());
    Matrix2d S11 = S.block<2, 2>(0, 0);
    Eigen::Vector2d S12 = S.block<2, 1>(0, 2);
    Eigen::RowVector2d S21 = S.block<1, 2>(2, 0);

    double S22 = S(2, 2);
    Vector2d mu1 = mu.head<2>();
    double mu2 = mu(2);

    epsilon_ = norm_s0 - mu2;
    mubar_ = mu1 + S12 * (epsilon_ / S22);
    Sbar_ = S11 - (S12 / S22) * S21;

    for (std::size_t i = 0; i < dSbar_.size(); ++i) {
        dSbar_[i] = compute_dSbar(S_, dS_[i]);
    }
    for (std::size_t i = 0; i < dmbar_.size(); ++i) {
        dmbar_[i] = compute_dmbar(S_, dS_[i], dmu_[i], epsilon_);
        //dmbar_[i] = compute_dmbar(S_, dS_[i], epsilon_);
    }
}

const Vector2d &ConditionalDistribution::mean() const {
    return mubar_;
}

const Matrix2d &ConditionalDistribution::sigma() const {
    return Sbar_;
}

double ConditionalDistribution::epsilon() const {
    return epsilon_;
}

const SigmaDerivativeMatrices &ConditionalDistribution::first_derivatives_of_sigma()
  const {
    return dSbar_;
}

const MuDerivativeVectors &ConditionalDistribution::first_derivatives_of_mean() const {
    return dmbar_;
}

ReflectionLikelihood::ReflectionLikelihood(
  SSXCrystalModel &model,
  Eigen::Matrix3d& A,
  const Eigen::Vector3d &s0,
  const Eigen::Vector3d &sp,
  const Eigen::Vector3i &h,
  double ctot,
  const Eigen::Vector2d &mobs,
  const Eigen::Matrix2d &sobs,
  bool is_m_fixed,
  bool is_c_fixed)
    : model_(model),
      A_(A),
      h_(h.cast<double>()),
      s0_(s0),
      sp_(sp),
      r_(A_ * h_),
      norm_s0_(s0.norm()),
      ctot_(ctot),
      sobs_(sobs),
      R_(compute_change_of_basis_operation(s0, sp)),
      mobs_(mobs),
      mu_(R_ * (s0_ + r_)),
      S_(compute_S(model_.Mparam(), R_)),
      dS_(compute_dS(model_.get_dS_dp(), R_)),
      dmu_(compute_dmu(model_.get_dr_dp(), R_, h_)),
      conditional_(norm_s0_, mu_, dmu_, S_, dS_),
      is_m_fixed(is_m_fixed),
      is_c_fixed(is_c_fixed) {}

const ConditionalDistribution &ReflectionLikelihood::conditional() const {
    return conditional_;
}
const Vector2d &ReflectionLikelihood::mobs() const {
    return mobs_;
}

void ReflectionLikelihood::update() {
    // s2 unchanged as r unchanged
    // mu unchanged, so no dmu term.
    if (!is_c_fixed){
        A_ = model_.Uparam().get_state() * model_.Bparam().get_state();
        r_ = A_ * h_;
        dmu_ = compute_dmu(model_.Uparam(), model_.Bparam(), R_, h_);
    }
    if (!is_m_fixed){
        S_ = compute_S(model_.Mparam(), R_);
        dS_ = compute_dS(model_.Mparam(), R_);
    }
    
    // make a new conditional distribution with updated values.
    conditional_ = ConditionalDistribution(norm_s0_, mu_, dmu_, S_, dS_);
}

double ReflectionLikelihood::log_likelihood() const {
    // Calculates the log likelihood.

    // Marginal
    double S22 = S_(2, 2);
    const double S22_inv = 1.0 / S22;
    double mu2 = mu_(2);

    // Conditional
    const Matrix2d &Sbar = conditional_.sigma();
    Vector2d mubar = conditional_.mean();
    Matrix2d Sbar_inv = Sbar.inverse();
    double Sbar_det = Sbar.determinant();

    // Use ctot as weights for marginal and conditional components

    // Compute the marginal likelihood
    double m_d = norm_s0_ - mu2;
    double m_lnL = ctot_ * (std::log(S22) + S22_inv * std::pow(m_d, 2));

    //Compute the conditional likelihood
    Vector2d c_d = mobs_ - mubar;
    Eigen::Matrix2d V = sobs_ + c_d * c_d.transpose();
    double c_lnL = ctot_ * (std::log(Sbar_det) + (Sbar_inv * V).trace());

    //Return the joint likelihood
    double jLL = -0.5 * (m_lnL + c_lnL);
    return jLL;
}

ParameterVector ReflectionLikelihood::first_derivatives() const {
    // Marginal
    const double S22 = S_(2, 2);
    const double S22_inv = 1.0 / S22;
    const double mu2 = mu_(2);

    // Conditional
    const Matrix2d &Sbar = conditional_.sigma();
    const Vector2d &mubar = conditional_.mean();
    const SigmaDerivativeMatrices &dSbar = conditional_.first_derivatives_of_sigma();
    const MuDerivativeVectors &dmbar = conditional_.first_derivatives_of_mean();
    const Matrix2d Sbar_inv = Sbar.inverse();

    const double epsilon = norm_s0_ - mu2;
    const Vector2d c_d = mobs_ - mubar;

    // Use ctot as weights for marginal and conditional components
    // Precalculate a few things.
    const Matrix2d I = Matrix2d::Identity();
    const Matrix2d V1 = sobs_ + c_d * c_d.transpose();
    const Matrix2d V2 = I - Sbar_inv * V1;
    const Vector2d Sbar_inv_cd = Sbar_inv * c_d;

    ParameterVector U_vec = ParameterVector::Zero(model_.n_params());
    ParameterVector V_vec = ParameterVector::Zero(model_.n_params());
    ParameterVector W_vec = ParameterVector::Zero(model_.n_params());

    for (std::size_t i = 0; i < dmbar.size(); ++i) {
        U_vec(i) = ctot_ * S22_inv * dS_[i](2, 2) * (1.0 - S22_inv * epsilon * epsilon);
        V_vec(i) = ctot_ * (Sbar_inv * dSbar[i] * V2).trace();
        //W_vec(i) = -2.0 * ctot_ * (Sbar_inv * (c_d * dmbar[i].transpose())).trace();
        W_vec(i) = -2.0 * ctot_ * dmbar[i].dot(Sbar_inv_cd);  // Using tr(AuvT) = vTau
    }
    return -0.5 * (U_vec + V_vec + W_vec);
}

FisherMatrix ReflectionLikelihood::fisher_information() const {
    const double S22 = S_(2, 2);
    const double S22_inv = 1.0 / S22;
    const Matrix2d &Sbar = conditional_.sigma();
    const SigmaDerivativeMatrices &dSbar = conditional_.first_derivatives_of_sigma();
    const MuDerivativeVectors &dmbar = conditional_.first_derivatives_of_mean();
    const Matrix2d Sbar_inv = Sbar.inverse();
    FisherMatrix I = FisherMatrix::Zero(model_.n_params(), model_.n_params());

    for (std::size_t j = 0; j < dmbar.size(); ++j) {
        const double dS22_j = dS_[j](2, 2);
        for (std::size_t i = 0; i < dmbar.size(); ++i) {
            const double dS22_i = dS_[i](2, 2);
            // Marginal contribution
            const double U = S22_inv * dS22_j * S22_inv * dS22_i;
            // Conditional covariance contribution
            const double V = (Sbar_inv * dSbar[j] * Sbar_inv * dSbar[i]).trace();
            // Conditional mean contribution
            const double W = 2.0 * (Sbar_inv * dmbar[i] * dmbar[j].transpose()).trace();
            I(j, i) = 0.5 * ctot_ * (V + W + U);
        }
    }
    return I;
}