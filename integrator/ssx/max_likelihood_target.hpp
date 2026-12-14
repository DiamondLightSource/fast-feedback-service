#pragma once

#include <dx2/detector.hpp>

#include "reflection_likelihood.hpp"
#include "model.hpp"

class MaximumLikelihoodTarget {
  public:
    using ReflectionList = std::vector<ReflectionLikelihood>;

    MaximumLikelihoodTarget(SSXCrystalModel &model,
                            const Eigen::Vector3d &s0,
                            const std::vector<Eigen::Vector3d> &xyzobs_px,
                            const std::vector<Eigen::Vector3d> &covariances,
                            const std::vector<double> &intensities,
                            const std::vector<Eigen::Vector3i> &miller_indices,
                            const std::vector<Eigen::Vector2d> &mobs,
                            const Panel &panel,
                            bool fix_mosaicity=false,
                            bool fix_crystal=true);

    MaximumLikelihoodTarget(SSXCrystalModel &model,
                            const Eigen::Vector3d &s0,
                            const std::vector<Eigen::Vector3d> &sp_list,
                            const std::vector<Eigen::Vector3d> &covariances,
                            const std::vector<double> &intensities,
                            const std::vector<Eigen::Vector3i> &miller_indices,
                            const std::vector<Eigen::Vector2d> &mobs,
                            bool fix_mosaicity=false,
                            bool fix_crystal=true);

    void update();

    double mse() const;

    double log_likelihood() const;

    ParameterVector first_derivatives() const;

    FisherMatrix fisher_information() const;

    const ReflectionList &reflections() const {
        return data_;
    }

    //void set_mosaicity_fixed(bool value){ fix_mosaicity = value;}
    //void set_crystal_fixed(bool value){ fix_crystal = value;}
    bool is_mosaicity_fixed(){return fix_mosaicity;}
    bool is_crystal_fixed(){return fix_crystal;}

  private:
    SSXCrystalModel &model_;

    ReflectionList data_;

    static std::vector<double> damp_outlier_intensity_weights(
      const std::vector<double> &values);

    bool fix_mosaicity = false;
    bool fix_crystal = true;
};
