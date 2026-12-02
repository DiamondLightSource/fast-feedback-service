#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <dx2/detector.hpp>
#include <dx2/reflection.hpp>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <vector>

#include "beam_parameterisation.cc"
#include "cell_parameterisation.cc"
#include "detector_parameterisation.cc"
#include "gemmi/symmetry.hpp"
#include "gemmi/unitcell.hpp"
#include "ssx_gradients_calculator.cc"
#include "orientation_parameterisation.cc"

using Eigen::Vector3d;
using json = nlohmann::json;

// Example models from c2sum test dataset
json panel_data = {{"name", "Panel"},
                   {"type", "SENSOR_PAD"},
                   {"fast_axis", {1.0, 0.0, 0.0}},
                   {"slow_axis", {0.0, -1.0, 0.0}},
                   {"origin", {-218.66704000000001, 209.22080000000003, -170.0}},
                   {"raw_image_offset", {0, 0}},
                   {"image_size", {2463, 2527}},
                   {"pixel_size", {0.17200000000000001, 0.17200000000000001}},
                   {"trusted_range", {0.0, 1224245.0}},
                   {"thickness", 0.32},
                   {"material", "Si"},
                   {"mu", 7.896517868233737},
                   {"identifier", ""},
                   {"gain", 1.0},
                   {"pedestal", 0.0},
                   {"px_mm_strategy", {{"type", "ParallaxCorrectedPxMmStrategy"}}}};

TEST(BaselineIndexer, stills_gradients_calculator_test) {
    MonochromaticBeam beam(1.23985);
    Panel panel(panel_data);
    BeamParameterisation beam_param(beam, goniometer);
    DetectorParameterisation detector_param(panel);

    Vector3d a = {-0.19, 2.78, 6.05};
    Vector3d b = {0.09, -15.44, 8.78};
    Vector3d c = {26.77, 0.45, 12.39};
    gemmi::SpaceGroup space_group = *gemmi::find_spacegroup_by_name("P1");
    Crystal crystal(a, b, c, space_group);
    OrientationParameterisation orientation_parameterisation(crystal);
    CellParameterisation cell_parameterisation(crystal);

    // Set non-zero parameters for orientation
    std::vector<double> new_orient_params = {1.0, 2.0, 20};
    orientation_parameterisation.set_params(new_orient_params);
    // For cell, params are already non-zero.
    
    StillsGradientsCalculator calculator(orientation_parameterisation,
                                   cell_parameterisation,
                                   beam_param,
                                   detector_param);

    // The calculator is validated against the equivalent calculator results in dials,
    // on data from a couple of randomly chosen reflections with non-zero hkl.
    ReflectionTable table;
    std::vector<int> miller_index = {1, 7, 19, 1, 8, 19};
    std::vector<double> s1 = {
        0.03726740702973326,
        0.0006998923067201503,
        -0.8056874264948866,
        -0.22640782984280103,
        -0.10709634434217867,
        -0.7666755808699849};
    std::vector<double> xyzcal = {
        226.53382070971227,
        209.07312276410212,
        0.0,
        168.46750840718263,
        232.96797415351966,
        0.0};

    table.add_column("miller_index", 2, 3, miller_index);
    table.add_column("s1", 2, 3, s1);
    table.add_column("xyzcal.mm", 2, 3, xyzcal);
    // Order of gradients here - orientation, cell, 
    std::vector<std::vector<double>> gradients = calculator.get_gradients(table);

    std::vector<std::vector<double>> expected_orientation_gradients;
    expected_orientation_gradients.push_back({-0.04959579644558594,
                                              0.025070920084672176,
                                              -0.12220349700104796,
                                              -0.06820402967379478,
                                              -0.0007634711810092794,
                                              -0.0015109861808262255});
    expected_orientation_gradients.push_back({-0.5062005276059334,
                                              0.00469820527228704,
                                              0.20986412961046694,
                                              -0.041038216518272025,
                                              -1.76482882093943E-5,
                                              -0.0016294842009530364});
    expected_orientation_gradients.push_back({0.06494068374443888,
                                              0.10459812784210254,
                                              -0.08929501703416928,
                                              -0.16857128301109173,
                                              -0.0003305266605921589,
                                              -0.0007779020610478103});
    int offset = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < gradients[i + offset].size(); ++j) {
            EXPECT_NEAR(
              gradients[i + offset][j], expected_orientation_gradients[i][j], 1E-12);
        }
    }
    std::vector<std::vector<double>> expected_cell_gradients;
    expected_cell_gradients.push_back({0.044929397934425894,
                                       0.0032113606061801863,
                                       0.12239571338813976,
                                       0.006501737891694474,
                                       -0.00010782518902494864,
                                       -9.496308786352764E-5});
    expected_cell_gradients.push_back({-0.0009982417164380055,
                                       -0.016059493329712186,
                                       0.021925146205354643,
                                       0.17738128609561624,
                                       -0.0006094409461294244,
                                       0.0016907180188751464});
    expected_cell_gradients.push_back({0.5920492522192147,
                                       0.40227621146774833,
                                       0.007649280448604453,
                                       0.11045187349562537,
                                       -0.0003585427716161955,
                                       0.0024151582447524337});
    expected_cell_gradients.push_back({0.01456038676210086,
                                       0.013151546827410026,
                                       0.08278997918317386,
                                       -0.12471862951189557,
                                       -0.0011055814255902538,
                                       -0.0012655746686363915});
    expected_cell_gradients.push_back({-1.0027102548270417,
                                       -0.11441398647948181,
                                       0.057507694508682414,
                                       -0.03465028767685144,
                                       0.0004956756740565934,
                                       -0.0008011897845487581});
    expected_cell_gradients.push_back({-0.9350508965438956,
                                       0.3508435894916053,
                                       0.01951313914075557,
                                       0.08385438357345058,
                                       0.0002414885505191235,
                                       0.0019732238690136836});
    offset = 3;
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < gradients[i + offset].size(); ++j) {
            EXPECT_NEAR(gradients[i + offset][j], expected_cell_gradients[i][j], 1E-12);
        }
    }

    /*
    delpsical.rad: 0.0016520703384543633, 0.004519591551406876
    entering: False, False
    flags: 1, 1
    id: 0, 0
    intensity.prf.value: 0.0, 0.0
    intensity.prf.variance: 0.0, 0.0
    intensity.sum.value: 0.0, 0.0
    intensity.sum.variance: 0.0, 0.0
    lp: 0.0, 0.0
    miller_index: (1, 7, 19), (1, 8, 19)
    panel: 0, 0
    phi: 0.003811113060045371, 0.008973816423237316
    profile.correlation: 0.0, 0.0
    rlp: (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    s1: (0.5717002037629181, -0.2744178280213018, -0.4983726631441808), (0.562585385090784, -0.32648449520640777, -0.47689321400077117)
    xyzcal.mm: (413.6831722225788, 302.82752086086117, 0.0), (419.21742532479027, 325.6040123327289, 0.0)
    xyzcal.px: (2405.6121191341776, 1760.8542732456322, 0.0), (2437.7864444155502, 1893.3227223741687, 0.0)
    xyzobs.mm.value: (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    xyzobs.mm.variance: (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    xyzobs.px.value: (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    xyzobs.px.variance: (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

    gradients
    [-0.03879747213587703, -0.04907813440039554] [0.0869349456212235, 0.09037477286308339] [-0.00043923822655963444, -0.0005085207679797436]
    [0.017534905339673494, 0.027205185499932623] [-0.042013789522906936, -0.05285461794948031] [-0.0008973431362300236, -0.000859929529049468]
    [0.08739309415113904, 0.1097021138828722] [-0.19824410216454272, -0.2047168519090209] [1.571699051213086e-05, 1.616918162928048e-05]
    [0.005646144535074119, 0.0060155631884764825] [-0.0019159090846379181, -0.0013181357470549429] [3.8181529561707324e-05, 3.725104541865601e-05]
    [0.12130498112852056, 0.16165256174692186] [0.2537803310175336, 0.3263646201842727] [-7.000620091407717e-05, -0.00015774947714943305]
    [1.5986943461352294, 1.708040185991617] [0.26348448211997205, 0.34940825023617866] [-0.00319507580493742, -0.0031142185969025155]
    [0.036067170410781946, 0.04196973779055211] [0.06935645493112676, 0.078728595901985] [-2.4037383358110216e-06, -2.1722123621239584e-05]
    [0.16615938350508835, 0.17626311403778142] [0.03295665102219073, 0.043749144914592246] [-0.00017458261881909647, -0.00017064865642514433]
    [1.0942168060391972, 1.3230904672256258] [0.38488023837468516, 0.5100114163244898] [-0.0020828485977891415, -0.002355478915744269]
    */
}