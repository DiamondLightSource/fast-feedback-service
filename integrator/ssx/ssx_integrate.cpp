#include "ssx_integrate.hpp"

#include <cmath>
#include <math/math_utils.cuh>
#include <mdspan/mdspan.hpp>
#include <vector>
#include <tuple>

#include "ffs_logger.hpp"
#include "fisher_scoring_max_likelihood.hpp"
#include "integrator/extent.hpp"
#include "integrator/sigma_estimation.hpp"
#include "max_likelihood_target.hpp"
#include "model.hpp"
#include "predictor/index_generators.hpp"
#include "reflection_likelihood.hpp"

using Matrix3d = Eigen::Matrix3d;
using Vector2d = Eigen::Vector2d;
template <typename T>
using mdspan_type = Kokkos::mdspan<T, Kokkos::dextents<size_t, 2>>;
/*
The input vectors are typically short (<100 values),
as they are the data for successfully indexed spots.
*/
std::optional<std::tuple<Simple6MosaicityParameterisation, Matrix3d>> refine_mosaicity(
  mdspan_type<const double> &xyzcal_px,
  mdspan_type<const double> &xyzobs_px,
  mdspan_type<const double> &covariances,
  mdspan_type<const double> &intensities,
  mdspan_type<const int> &miller_indices,
  mdspan_type<const double> &mobs,
  const Eigen::Vector3d &s0,
  const Panel &panel,
  const Eigen::Matrix3d &A) {
    double max_separation = 2.0;
    // perform max separation filter
    std::vector<std::size_t> keep;
    for (std::size_t i = 0; i < xyzcal_px.extent(0); i++) {
        if (std::pow(std::pow(xyzcal_px(i, 0) - xyzobs_px(i, 0), 2)
                       + std::pow(xyzcal_px(i, 1) - xyzobs_px(i, 1), 2),
                     0.5)
            < max_separation) {
            keep.push_back(i);
        }
    }

    if (keep.size() < 8) {
        // Return a null model
        logger.info("Unable to refine as only {} reflections remain after filtering",
                    keep.size());
        return {};
    }

    // Now make filtered arrays - redo this to be smart and do nothing if no data filtered out?
    std::vector<double> intensities_f;
    std::vector<Vector3d> covariances_f;
    std::vector<Vector3d> xyzobs_f;
    std::vector<Vector3d> xyzcal_f;
    std::vector<Eigen::Vector3i> miller_indices_f;
    std::vector<Vector2d> mobs_f;

    intensities_f.reserve(keep.size());
    covariances_f.reserve(keep.size());
    xyzobs_f.reserve(keep.size());
    xyzcal_f.reserve(keep.size());
    miller_indices_f.reserve(keep.size());
    mobs_f.reserve(keep.size());

    for (auto i : keep) {
        intensities_f.push_back(static_cast<double>(intensities(i, 0)));
        covariances_f.push_back(
          {covariances(i, 0), covariances(i, 1), covariances(i, 2)});
        xyzobs_f.push_back({xyzobs_px(i, 0), xyzobs_px(i, 1), xyzobs_px(i, 2)});
        xyzcal_f.push_back({xyzcal_px(i, 0), xyzcal_px(i, 1), xyzcal_px(i, 2)});
        miller_indices_f.push_back(
          {miller_indices(i, 0), miller_indices(i, 1), miller_indices(i, 2)});
        mobs_f.push_back({mobs(i, 0), mobs(i, 1)});
    }
    // End of filtering section.

    double tot_sigma_b = 0.0;
    int n = xyzcal_f.size();
    for (int i = 0; i < n; i++) {
        tot_sigma_b += (covariances_f[i][0] + covariances_f[i][1]) / 2.0;
    }
    double sigma_b_spot = std::pow(tot_sigma_b / n, 0.5);
    double sigma_b_rmsd = estimate_sigmab_2d(xyzcal_f, xyzobs_f, s0, panel);
    double overall_sigma_b =
      std::pow(std::pow(sigma_b_rmsd, 2) + std::pow(sigma_b_spot, 2), 0.5);
    // for the sigma6 mosaicity model, sigma_b is used as the starting point for the diagonal terms
    // in the matrix

    // Note model must outlive max likelihood target due to reference.
    gemmi::SpaceGroup space_group = *gemmi::find_spacegroup_by_name("P422");
    Crystal crystal(A, space_group);
    SSXCrystalModel model(crystal, overall_sigma_b);
    /*Simple6MosaicityParameterisation model =
      Simple6MosaicityParameterisation::from_sigma_d(overall_sigma_b);*/
    double s0_length = s0.norm();
    const std::size_t n1 = miller_indices_f.size();
    std::vector<Vector3d> sp_list;
    for (std::size_t i = 0; i < n1; ++i) {
        auto [xmm, ymm] = panel.px_to_mm(xyzobs_f[i][0], xyzobs_f[i][1]);
        Vector3d sp_i = panel.get_lab_coord(xmm, ymm);
        sp_i.normalize();
        sp_i = sp_i * s0_length;
        sp_list.push_back(sp_i);
    }

    MaximumLikelihoodTarget target(
      model, s0, sp_list, covariances_f, intensities_f, miller_indices_f, mobs_f);
    FisherScoringMaximumLikelihoodDefault scorer(model, target);
    try {
        scorer.solve();
    } catch (const std::exception &e) {
        logger.info("Mosaicity refinement failed: {}", e.what());
        return {};
    }
    logger.info("Mosaicity refinement succeeded");
    model.Mparam().print_mosaicity();

    Matrix3d A1 = model.Uparam().get_state() * model.Bparam().get_state();
    logger.info("A matrix after mosaicity refinement {} {} {} {} {} {} {} {} {}",
      A1(0,0), A1(0,1), A1(0,2), A1(1,0), A1(1,1), A1(1,2), A1(2,0), A1(2,1), A1(2,2));
    crystal.apply_lattice_constraints();

    // Now do cell refinement
    SSXCrystalModelRefineCrystal model2(crystal, model.Mparam());
    MaximumLikelihoodTargetRefineCrystal target2(
      model2, s0, sp_list, covariances_f, intensities_f, miller_indices_f, mobs_f);
    FisherScoringMaximumLikelihoodRefineCrystal scorer2(model2, target2);
    try {
        scorer2.solve();
    } catch (const std::exception &e) {
        logger.info("Crystal refinement failed: {}", e.what());
        return {};
    }

    Matrix3d refined_A = model2.Uparam().get_state() * model2.Bparam().get_state();
    logger.info("A matrix after CELL refinement {} {} {} {} {} {} {} {} {}",
      refined_A(0,0), refined_A(0,1), refined_A(0,2),
      refined_A(1,0), refined_A(1,1), refined_A(1,2),
      refined_A(2,0), refined_A(2,1), refined_A(2,2));

    crystal.set_A_matrix(refined_A);

    /*SSXCrystalModel model3(crystal, model.Mparam());
    MaximumLikelihoodTarget target3(
      model3, s0, sp_list, covariances_f, intensities_f, miller_indices_f, mobs_f);
    FisherScoringMaximumLikelihoodDefault scorer3(model3, target3);
    try {
        scorer3.solve();
    } catch (const std::exception &e) {
        logger.info("Mosaicity refinement failed: {}", e.what());
        return {};
    }
    logger.info("Mosaicity refinement succeeded");
    model3.Mparam().print_mosaicity();*/

    return std::make_tuple(model2.Mparam(), refined_A);
}

std::vector<Prediction> predict_ssx(const Simple6MosaicityParameterisation &model,
                                    const Vector3d &s0,
                                    const Panel &panel,
                                    const Matrix3d &A,
                                    const int nobs) {
    gemmi::SpaceGroup space_group = *gemmi::find_spacegroup_by_name("P422");
    gemmi::GroupOps crystal_symmetry_operations = space_group.operations();

    // Make detector from panel
    std::vector<Panel> panels;
    panels.push_back(panel);
    const Detector detector(panels);

    auto mosaicity = model.mosaicity();
    Crystal crystal(A, space_group);
    const gemmi::UnitCell cell = crystal.get_unit_cell();

    // FIXME, ideally do idxgen once on a best cell estimate and provide as input,
    // to avoid repeated calcs.
    double dmin = panel.get_max_resolution_at_corners(s0);
    IndexGenerator idxgen(cell, crystal_symmetry_operations, dmin);

    std::vector<Eigen::Vector3i> pred_miller_indices = idxgen.to_array();
    SSXPredictor predictor(model.sigma());
    std::vector<Prediction> predictions =
      predictor.predict(pred_miller_indices, s0, A, detector, mosaicity.min, nobs);
    return predictions;
}

/*void ssx_integrate(const std::vector<Vector3d> &xyzcal_px,
                   const std::vector<Vector3d> &xyzobs_px,
                   const std::vector<Vector3d> &covariances,
                   const std::vector<double> &intensities,
                   const std::vector<Eigen::Vector3i> &miller_indices,
                   const std::vector<Vector2d> &mobs,
                   const Vector3d &s0,
                   const Panel &panel,
                   const Matrix3d &A) {
    Simple6MosaicityParameterisation model = refine_mosaicity(xyzcal_px,
                                                              xyzobs_px,
                                                              covariances,
                                                              intensities,
                                                              miller_indices,
                                                              mobs,
                                                              s0,
                                                              panel,
                                                              A);
    std::vector<Prediction> predictions = predict_ssx(model, s0, panel, A);
}*/