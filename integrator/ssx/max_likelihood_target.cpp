#include "max_likelihood_target.hpp"

#include <algorithm>
#include <ranges>

#include "mosaicity_parameterisation.hpp"
#include "reflection_likelihood.hpp"

std::vector<double> damp_outlier_intensity_weights(
  const std::vector<double> &values) {
    if (values.empty()) {
        return {};
    }

    auto damped = values;
    auto sorted = values;

    std::ranges::sort(sorted);

    const std::size_t n = sorted.size();
    const double q1 = sorted[n / 4];
    const double q3 = sorted[(3 * n) / 4];
    const double iqr = q3 - q1;
    const double threshold = q3 + 1.5 * iqr;

    for (auto &value : damped) {
        if (value > threshold) {
            value = threshold;
        }
    }

    return damped;
}

static Eigen::Matrix2d covariance_matrix_from_data(const Eigen::Vector3d &c) {
    Eigen::Matrix2d result;
    result << c[0], c[2], c[2], c[1];
    return result;
}

MaximumLikelihoodTarget::MaximumLikelihoodTarget(
  SSXCrystalModel &model,
  const Eigen::Vector3d &s0,
  const std::vector<Eigen::Vector3d> &sp_list,
  const std::vector<Eigen::Vector3d> &covariances,
  const std::vector<double> &intensities,
  const std::vector<Eigen::Vector3i> &miller_indices,
  const std::vector<Eigen::Vector2d> &mobs)
    : model_(model) {
    const std::size_t n = miller_indices.size();

    if (n == 0) {
        throw std::runtime_error(
          "No reflection data provided to maximum likelihood target");
    }

    if (sp_list.size() != n || covariances.size() != n || intensities.size() != n
        || mobs.size() != n) {
        throw std::invalid_argument("Input arrays must have identical lengths");
    }

    data_.reserve(n);

    Matrix3d A = model_.Uparam().get_state() * model_.Bparam().get_state();

    std::vector<double> damped_intensities =
      damp_outlier_intensity_weights(intensities);

    for (std::size_t i = 0; i < n; ++i) {
        Eigen::Matrix2d sobs = covariance_matrix_from_data(covariances[i]);
        data_.emplace_back(model_,
                           A,
                           s0,
                           sp_list[i],
                           miller_indices[i],
                           damped_intensities[i],
                           mobs[i],
                           sobs);
    }
}

MaximumLikelihoodTarget::MaximumLikelihoodTarget(
  SSXCrystalModel &model,
  const Eigen::Vector3d &s0,
  const std::vector<Eigen::Vector3d> &xyzobs_px,
  const std::vector<Eigen::Vector3d> &covariances,
  const std::vector<double> &intensities,
  const std::vector<Eigen::Vector3i> &miller_indices,
  const std::vector<Eigen::Vector2d> &mobs,
  const Panel &panel)
    : model_(model) {
    const std::size_t n = miller_indices.size();

    if (n == 0) {
        throw std::runtime_error(
          "No reflection data provided to maximum likelihood target");
    }

    if (xyzobs_px.size() != n || covariances.size() != n || intensities.size() != n
        || mobs.size() != n) {
        throw std::invalid_argument("Input arrays must have identical lengths");
    }

    const double s0_length = s0.norm();

    data_.reserve(n);

    std::vector<double> damped_intensities =
      damp_outlier_intensity_weights(intensities);

    Matrix3d A = model_.Uparam().get_state() * model_.Bparam().get_state();

    for (std::size_t i = 0; i < n; ++i) {
        auto [xomm, yomm] = panel.px_to_mm(xyzobs_px[i][0], xyzobs_px[i][1]);
        Vector3d sp = panel.get_lab_coord(xomm, yomm);
        sp.normalize();
        sp *= s0_length;

        Eigen::Matrix2d sobs = covariance_matrix_from_data(covariances[i]);
        data_.emplace_back(
          model_, A, s0, sp, miller_indices[i], damped_intensities[i], mobs[i], sobs);
    }
}

void MaximumLikelihoodTarget::update() {
    for (auto &r : data_) {
        r.update();
    }
}

double MaximumLikelihoodTarget::log_likelihood() const {
    double lnL = 0.0;

    for (const auto &r : data_) {
        lnL += r.log_likelihood();
    }
    return lnL;
}

double MaximumLikelihoodTarget::mse() const {
    double mse = 0.0;

    for (const auto &r : data_) {
        Eigen::Vector2d diff = r.mobs() - r.conditional().mean();

        mse += diff.squaredNorm();
    }

    return mse / static_cast<double>(data_.size());
}

ParameterVector MaximumLikelihoodTarget::first_derivatives() const {
    ParameterVector dL = ParameterVector::Zero(model_.n_params());

    for (const auto &r : data_) {
        dL += r.first_derivatives();
    }

    return dL;
}

FisherMatrix MaximumLikelihoodTarget::fisher_information() const {
    FisherMatrix I = FisherMatrix::Zero(model_.n_params(), model_.n_params());

    for (const auto &r : data_) {
        I += r.fisher_information();
    }

    return I;
}


MaximumLikelihoodTargetRefineCrystal::MaximumLikelihoodTargetRefineCrystal(
  SSXCrystalModelRefineCrystal &model,
  const Eigen::Vector3d &s0,
  const std::vector<Eigen::Vector3d> &sp_list,
  const std::vector<Eigen::Vector3d> &covariances,
  const std::vector<double> &intensities,
  const std::vector<Eigen::Vector3i> &miller_indices,
  const std::vector<Eigen::Vector2d> &mobs)
    : model_(model) {
    const std::size_t n = miller_indices.size();

    if (n == 0) {
        throw std::runtime_error(
          "No reflection data provided to maximum likelihood target");
    }

    if (sp_list.size() != n || covariances.size() != n || intensities.size() != n
        || mobs.size() != n) {
        throw std::invalid_argument("Input arrays must have identical lengths");
    }

    data_.reserve(n);

    Matrix3d A = model_.Uparam().get_state() * model_.Bparam().get_state();

    std::vector<double> damped_intensities =
      damp_outlier_intensity_weights(intensities);

    for (std::size_t i = 0; i < n; ++i) {
        Eigen::Matrix2d sobs = covariance_matrix_from_data(covariances[i]);
        data_.emplace_back(model_,
                           A,
                           s0,
                           sp_list[i],
                           miller_indices[i],
                           damped_intensities[i],
                           mobs[i],
                           sobs);
    }
}

MaximumLikelihoodTargetRefineCrystal::MaximumLikelihoodTargetRefineCrystal(
  SSXCrystalModelRefineCrystal &model,
  const Eigen::Vector3d &s0,
  const std::vector<Eigen::Vector3d> &xyzobs_px,
  const std::vector<Eigen::Vector3d> &covariances,
  const std::vector<double> &intensities,
  const std::vector<Eigen::Vector3i> &miller_indices,
  const std::vector<Eigen::Vector2d> &mobs,
  const Panel &panel)
    : model_(model) {
    const std::size_t n = miller_indices.size();

    if (n == 0) {
        throw std::runtime_error(
          "No reflection data provided to maximum likelihood target");
    }

    if (xyzobs_px.size() != n || covariances.size() != n || intensities.size() != n
        || mobs.size() != n) {
        throw std::invalid_argument("Input arrays must have identical lengths");
    }

    const double s0_length = s0.norm();

    data_.reserve(n);

    std::vector<double> damped_intensities =
      damp_outlier_intensity_weights(intensities);

    Matrix3d A = model_.Uparam().get_state() * model_.Bparam().get_state();

    for (std::size_t i = 0; i < n; ++i) {
        auto [xomm, yomm] = panel.px_to_mm(xyzobs_px[i][0], xyzobs_px[i][1]);
        Vector3d sp = panel.get_lab_coord(xomm, yomm);
        sp.normalize();
        sp *= s0_length;

        Eigen::Matrix2d sobs = covariance_matrix_from_data(covariances[i]);
        data_.emplace_back(
          model_, A, s0, sp, miller_indices[i], damped_intensities[i], mobs[i], sobs);
    }
}

void MaximumLikelihoodTargetRefineCrystal::update() {
    for (auto &r : data_) {
        r.update();
    }
}

double MaximumLikelihoodTargetRefineCrystal::log_likelihood() const {
    double lnL = 0.0;

    for (const auto &r : data_) {
        lnL += r.log_likelihood();
    }
    return lnL;
}

double MaximumLikelihoodTargetRefineCrystal::mse() const {
    double mse = 0.0;

    for (const auto &r : data_) {
        Eigen::Vector2d diff = r.mobs() - r.conditional().mean();

        mse += diff.squaredNorm();
    }

    return mse / static_cast<double>(data_.size());
}

ParameterVector MaximumLikelihoodTargetRefineCrystal::first_derivatives() const {
    ParameterVector dL = ParameterVector::Zero(model_.n_params());

    for (const auto &r : data_) {
        dL += r.first_derivatives();
    }

    return dL;
}

FisherMatrix MaximumLikelihoodTargetRefineCrystal::fisher_information() const {
    FisherMatrix I = FisherMatrix::Zero(model_.n_params(), model_.n_params());

    for (const auto &r : data_) {
        I += r.fisher_information();
    }

    return I;
}