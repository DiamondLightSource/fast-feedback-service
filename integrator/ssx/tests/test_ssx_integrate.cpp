#include <gtest/gtest.h>
#include <math.h>

#include <Eigen/Dense>
#include <dx2/beam.hpp>
#include <dx2/beam_ops.hpp>
#include <dx2/detector.hpp>
#include <dx2/experiment.hpp>
#include <dx2/goniometer.hpp>
#include <dx2/reflection.hpp>
#include <dx2/scan.hpp>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <tuple>

#include "../fisher_scoring_max_likelihood.hpp"
#include "../max_likelihood_target.hpp"
#include "../mosaicity_parameterisation.hpp"
#include "../reflection_likelihood.hpp"
#include "../ssx_integrate.hpp"
#include "../model.hpp"
#include "integrator/sigma_estimation.hpp"

using Matrix3d = Eigen::Matrix3d;
using Vector2d = Eigen::Vector2d;
using Eigen::Matrix3d;
using Eigen::Vector3d;
using json = nlohmann::json;

TEST(SSXIntegrator, target_calculations) {
    Vector3d a(-49.87873210808719, -15.20510152622829, -56.55306758976276);
    Vector3d b(53.86563471994483, 22.38534427742018, -53.177943634990626);
    Vector3d c(26.968649257725442, -73.12672631215553, -2.196321822105007);
    gemmi::SpaceGroup sg(1);
    Crystal crystal(a, b, c, sg);
    MonochromaticBeam beam(0.622);
    Vector3d s0 = beam.get_s0();
    Matrix3d A = crystal.get_A_matrix();

    std::vector<double> intensities = {
      114.6045137, 122.10428274, 146.56838453, 48.9823156};
    std::vector<Vector3d> covariances;
    covariances.push_back({5e-6, 4e-6, 3e-6});
    covariances.push_back({8e-6, 5e-6, 2e-6});
    covariances.push_back({2e-6, 4e-6, 1e-6});
    covariances.push_back({5e-6, 3e-6, 2e-6});
    std::vector<Eigen::Vector3i> miller_indices(
      {{-11, 11, -10}, {1, -1, -10}, {6, -7, -7}, {11, -14, -9}});
    std::vector<Vector2d> mobs({{1.49227749e-08, -3.46996157e-08},
                                {-2.76029632e-09, -1.90182410e-08},
                                {2.75093813e-09, -1.22847130e-08},
                                {-1.30698039e-08, -2.98577332e-08}});
    std::vector<Vector3d> sp({{0.14287043, 0.18905317, -1.59566385},
                              {-0.06114921, 0.11447277, -1.60793438},
                              {-0.14121952, 0.04381781, -1.6063727},
                              {-0.25182638, 0.02916701, -1.59311925}});

    // Compare LL values to equivalent calculations from dials.
    ParameterVector params(6);
    params[0] = 1e-3;
    params[1] = 2e-3;
    params[2] = 3e-3;
    params[3] = 4e-3;
    params[4] = 5e-3;
    params[5] = 6e-3;
    Simple6MosaicityParameterisation Mmodel(params);
    SSXCrystalModel model(crystal, Mmodel);
    MaximumLikelihoodTarget target(
      model, s0, sp, covariances, intensities, miller_indices, mobs);
    double ll = target.log_likelihood();
    std::cout << ll << std::endl;
    EXPECT_NEAR(ll, 5891.998590653, 1e-3);
    ParameterVector params2(6);
    params2[0] = 2e-3;
    params2[1] = 3e-3;
    params2[2] = 4e-3;
    params2[3] = 5e-3;
    params2[4] = 6e-3;
    params2[5] = 7e-3;
    model.set_parameters(params2);
    target.update();
    double ll2 = target.log_likelihood();
    std::cout << ll2 << std::endl;
    EXPECT_NEAR(ll2, 6680.304116342, 1e-3);
}

TEST(SSXIntegrator, ssx_refine_mosaicity) {
    // Define some test data to compare to an equivalent dials.ssx_integrate job
    Panel panel(
      260, {1625.53, 1801.84}, {0.075, 0.075}, {3108, 3262}, "x", "-y", 0.75, 13.2916);
    Vector3d a(-49.87873210808719, -15.20510152622829, -56.55306758976276);
    Vector3d b(53.86563471994483, 22.38534427742018, -53.177943634990626);
    Vector3d c(26.968649257725442, -73.12672631215553, -2.196321822105007);
    gemmi::SpaceGroup sg(1);
    Crystal crystal(a, b, c, sg);
    MonochromaticBeam beam(0.6199);
    Vector3d s0 = beam.get_s0();
    Matrix3d A = crystal.get_A_matrix();
    std::vector<double> intensities = {114.6045137,
                                       122.10428274,
                                       146.56838453,
                                       48.9823156,
                                       175.11760199,
                                       76.13049269,
                                       88.65174985,
                                       54.4499284,
                                       227.31248736,
                                       95.62607658,
                                       136.60329056,
                                       84.34206027,
                                       48.30885184};
    std::vector<double> covariances = {
      5.81263717e-07,  3.81283094e-07,  -1.33469375e-07, 6.38954992e-07,
      3.86146736e-07,  5.65150622e-08,  2.04794904e-07,  2.11139316e-07,
      -4.58593807e-08, 2.19156327e-07,  3.06954308e-07,  1.28320714e-07,
      2.71845157e-07,  1.92102586e-07,  -1.38488602e-08, 2.25978610e-07,
      1.96023710e-07,  3.73494821e-08,  2.32089855e-07,  2.24870490e-07,
      7.14999740e-08,  5.12798034e-07,  3.05900961e-07,  4.82797184e-08,
      4.27091673e-07,  4.17222243e-07,  -1.78421858e-07, 4.16385667e-07,
      4.11044778e-07,  -1.02552142e-07, 5.56585164e-07,  2.92247770e-07,
      -1.34152563e-07, 4.25272227e-07,  5.03141030e-07,  5.68782899e-08,
      3.91651658e-07,  3.20181545e-07,  -8.99965288e-08};
    std::vector<int> miller_indices = {-11, 11,  -10, 1,   -1, -10, 6,  -7,  -7, 11,
                                       -14, -9,  -14, 13,  5,  6,   -7, -5,  1,  -1,
                                       -2,  -17, 15,  8,   4,  -5,  3,  7,   -9, 4,
                                       5,   -7,  8,   -13, 10, 17,  11, -15, 6};
    std::vector<double> mobs = {
      1.49227749e-08,  -3.46996157e-08, -2.76029632e-09, -1.90182410e-08,
      2.75093813e-09,  -1.22847130e-08, -1.30698039e-08, -2.98577332e-08,
      2.72738847e-09,  -1.99643211e-08, -1.91160537e-09, -1.01114422e-08,
      -7.62243979e-10, -3.30312634e-09, -6.05398069e-09, -3.63750247e-08,
      2.49282323e-09,  -1.46407273e-08, 4.70858468e-09,  -2.43654061e-08,
      8.42393782e-09,  -1.66437623e-08, -5.65468890e-09, -6.23024737e-08,
      1.03670631e-08,  -3.11644861e-08};
    std::vector<double> xyzobs_px = {
      1.93600877e+03, 1.39099619e+03, 5.00000160e-01, 1.49365196e+03, 1.55497042e+03,
      5.00000017e-01, 1.32067658e+03, 1.70725285e+03, 4.99999982e-01, 1.07738919e+03,
      1.73835579e+03, 5.00000044e-01, 2.17117045e+03, 1.74997513e+03, 5.00000138e-01,
      1.34066807e+03, 1.75954985e+03, 4.99999997e-01, 1.57146285e+03, 1.76258548e+03,
      4.99999964e-01, 2.29797608e+03, 1.79579656e+03, 4.99999966e-01, 1.48849074e+03,
      1.93963805e+03, 5.00000216e-01, 1.36908614e+03, 2.01432152e+03, 5.00000084e-01,
      1.48036033e+03, 2.09094919e+03, 4.99999958e-01, 2.21477826e+03, 2.09481383e+03,
      5.00000205e-01, 1.20139680e+03, 2.13775685e+03, 4.99999907e-01};
    std::vector<double> xyzcal_mm = {
      0.14287043,  0.18905317,  -1.59566385, -0.06114921, 0.11447277,  -1.60793438,
      -0.14121952, 0.04381781,  -1.6063727,  -0.25182638, 0.02916701,  -1.59311925,
      0.25072254,  0.02383275,  -1.59338207, -0.13206178, 0.0196069,   -1.60762914,
      -0.02514564, 0.01825881,  -1.61286407, 0.30710449,  0.00276095,  -1.58365887,
      -0.06364917, -0.06400244, -1.61063611, -0.11874993, -0.09839308, -1.60577503,
      -0.0672394,  -0.13391162, -1.60618889, 0.26931544,  -0.13390164, -1.5848772,
      -0.19494748, -0.1544004,  -1.5938796};
    std::vector<double> xyzcal_px = {1936.3379592565143, 1391.177463261588,  0.5,
                                     1494.3733780979603, 1555.6390475327548, 0.5,
                                     1320.5793980164626, 1708.1058952870123, 0.5,
                                     1076.3505396072612, 1737.7885912573736, 0.5,
                                     2171.8993999341724, 1750.440847936579,  0.5,
                                     1339.722083318415,  1760.1181944225868, 0.5,
                                     1570.1603855922815, 1763.4743205941782, 0.5,
                                     2296.622986578063,  1795.82810702768,   0.5,
                                     1488.8894079662819, 1940.7273121566786, 0.5,
                                     1369.1771822059454, 2014.9918962828751, 0.5,
                                     1480.4407649430545, 2091.992030939748,  0.5,
                                     2214.822603879991,  2095.0326031574145, 0.5,
                                     1200.8093508947643, 2138.240046372163,  0.5};

    mdspan_type<const double> xyzcal_px_span =
      mdspan_type<const double>(xyzcal_px.data(), xyzcal_px.size() / 3, 3);
    mdspan_type<const double> xyzobs_px_span =
      mdspan_type<const double>(xyzobs_px.data(), xyzobs_px.size() / 3, 3);
    mdspan_type<const double> covariances_span =
      mdspan_type<const double>(covariances.data(), covariances.size() / 3, 3);
    mdspan_type<const double> intensities_span =
      mdspan_type<const double>(intensities.data(), intensities.size(), 1);
    mdspan_type<const int> miller_indices_span =
      mdspan_type<const int>(miller_indices.data(), miller_indices.size() / 3, 3);
    mdspan_type<const double> mobs_span =
      mdspan_type<const double>(mobs.data(), mobs.size() / 2, 2);

    std::optional<std::tuple<Simple6MosaicityParameterisation, Matrix3d>> model =
      refine_mosaicity(xyzcal_px_span,
                       xyzobs_px_span,
                       covariances_span,
                       intensities_span,
                       miller_indices_span,
                       mobs_span,
                       s0,
                       panel,
                       crystal,
                       10,
                       0);
    const auto &M = std::get<0>(*model);
    auto mosaicity = M.mosaicity();
    EXPECT_NEAR(mosaicity.min * 1e6, 80.1153, 1e-3);  // Verified calculations
    EXPECT_NEAR(mosaicity.mid * 1e6, 629.709, 1e-3);  // Verified calculations
    EXPECT_NEAR(mosaicity.max * 1e6, 724.904, 1e-3);  // Verified calculations

    /* expected result (dials)
    Eigen Values:
    | 5.25e-07        0        0|
    |        0 3.97e-07        0|
    |        0        0 6.42e-09|

     Invariant crystal mosaicity:
        M1 : 0.00072 Å⁻¹
        M2 : 0.00063 Å⁻¹
        M3 : 0.00008 Å⁻¹

    80.10,630.27,724.84 x 10 -6

    Eigen Vectors:
    |    0.991   -0.135  0.00754|
    |    0.135    0.991  -0.0218|
    | -0.00452   0.0227        1|

        +-------------+--------------+--------------------+
    |   Iteration |   likelihood | RMSD (pixel) X,Y   |
    |-------------+--------------+--------------------|
    |           0 |      29408.7 | 0.737, 0.671       |
    |           1 |      30229.7 | 0.715, 0.672       |
    |           2 |      31078.7 | 0.644, 0.666       |
    |           3 |      31662.8 | 0.535, 0.684       |
    |           4 |      31861.5 | 0.558, 0.674       |
    |           5 |      31937.4 | 0.557, 0.673       |
    |           6 |      31956   | 0.559, 0.677       |
    |           7 |      31962.5 | 0.558, 0.672       |
    |           8 |      31967   | 0.556, 0.676       |
    |           9 |      31967.2 | 0.557, 0.675       |
    |          10 |      31967.2 | 0.557, 0.676       |
    |          11 |      31967.2 | 0.557, 0.676       |
    |          12 |      31967.2 | 0.557, 0.676       |
    +-------------+--------------+--------------------+*/

    /**
    Invariant crystal mosaicity:
    M1 : 80.1153 muA^-1
    M2 : 629.709 muA^-1
    M3 : 724.904 muA^-1
    */
}

TEST(SSXIntegrator, ssx_predict) {
    Panel panel(
      260, {1625.53, 1801.84}, {0.075, 0.075}, {3108, 3262}, "x", "-y", 0.75, 13.2916);
    Vector3d a(-49.87873210808719, -15.20510152622829, -56.55306758976276);
    Vector3d b(53.86563471994483, 22.38534427742018, -53.177943634990626);
    Vector3d c(26.968649257725442, -73.12672631215553, -2.196321822105007);
    gemmi::SpaceGroup sg = *gemmi::find_spacegroup_by_name("P1");
    Crystal crystal(a, b, c, sg);
    MonochromaticBeam beam(0.6199);
    Vector3d s0 = beam.get_s0();
    Matrix3d A = crystal.get_A_matrix();

    Eigen::Matrix<double, 6, 1> params{1e-4, 2e-4, 3e-4, 1e-5, 2e-5, 3e-5};
    Simple6MosaicityParameterisation model(params);
    std::vector<Prediction> predictions = predict_ssx(model, s0, panel, crystal, 10);
    EXPECT_EQ(predictions.size(), 239);  // Verified calculations.
    std::vector<double> expected_s1_x = {0.5735814237076354,
                                         0.5405138987177266,
                                         0.5107643048009851,
                                         0.5418410179643699,
                                         0.5946808307140123};
    std::vector<double> expected_s1_y = {0.6549081604409703,
                                         0.6168017182540431,
                                         0.6195296548460687,
                                         0.5361595633555538,
                                         0.3919093395783672};
    std::vector<double> expected_s1_z = {-1.3580853619236188,
                                         -1.389135185702847,
                                         -1.3991422480267468,
                                         -1.4217023008983198,
                                         -1.4474315105173028};
    std::vector<double> expected_s2_x = {0.573633160991718,
                                         0.5404540364314417,
                                         0.5107654649160652,
                                         0.5417924967859332,
                                         0.5947338283952723};
    std::vector<double> expected_s2_y = {0.6551620049459753,
                                         0.6165092840826513,
                                         0.6195353880829441,
                                         0.5359315829276203,
                                         0.3921295649069444};
    std::vector<double> expected_s2_z = {-1.3580737950108848,
                                         -1.3891481268620438,
                                         -1.399141995229468,
                                         -1.4217116757044412,
                                         -1.4474242015687317};
    std::vector<double> expected_xzycal_x = {3090.0181790176534,
                                             2974.749565629461,
                                             2891.372645477735,
                                             2947.0873705585022,
                                             3050.188342404517};
    std::vector<double> expected_xzycal_y = {129.70554852433497,
                                             262.19236400678204,
                                             266.4408934633297,
                                             494.13977197009785,
                                             862.9550027718394};
    for (int i = 0; i < 5; i++) {
        EXPECT_NEAR(predictions[i].s1[0], expected_s1_x[i], 1e-9);
        EXPECT_NEAR(predictions[i].s1[1], expected_s1_y[i], 1e-9);
        EXPECT_NEAR(predictions[i].s1[2], expected_s1_z[i], 1e-9);
        EXPECT_NEAR(predictions[i].s2[0], expected_s2_x[i], 1e-9);
        EXPECT_NEAR(predictions[i].s2[1], expected_s2_y[i], 1e-9);
        EXPECT_NEAR(predictions[i].s2[2], expected_s2_z[i], 1e-9);
        EXPECT_NEAR(predictions[i].xyzcal_px[0], expected_xzycal_x[i], 1e-9);
        EXPECT_NEAR(predictions[i].xyzcal_px[1], expected_xzycal_y[i], 1e-9);
    }
    // Test expected bboxes
    std::vector<int> bbox_x0 = {3084, 2969, 2886, 2941, 3044};
    std::vector<int> bbox_x1 = {3096, 2980, 2897, 2953, 3056};
    std::vector<int> bbox_y0 = {124, 257, 261, 488, 857};
    std::vector<int> bbox_y1 = {135, 268, 272, 500, 869};
    for (int i = 0; i < 5; i++) {
        EXPECT_EQ(predictions[i].bbox_extent.x_min, bbox_x0[i]);
        EXPECT_EQ(predictions[i].bbox_extent.x_max, bbox_x1[i]);
        EXPECT_EQ(predictions[i].bbox_extent.y_min, bbox_y0[i]);
        EXPECT_EQ(predictions[i].bbox_extent.y_max, bbox_y1[i]);
    }
}