#pragma once

#include <dx2/beam.hpp>
#include <dx2/crystal.hpp>
#include <dx2/detector.hpp>
#include <dx2/experiment.hpp>
#include <dx2/goniometer.hpp>
#include <dx2/reflection.hpp>
#include <unsupported/Eigen/NonLinearOptimization>
#include <unsupported/Eigen/NumericalDiff>

#include "refiner/cell_parameterisation.hpp"
#include "refiner/detector_parameterisation.hpp"
#include "refiner/orientation_parameterisation.hpp"
#include "refiner/stills_target.hpp"
#include "refiner/target.hpp"

struct RefineFunctor {
    Target &target;

    explicit RefineFunctor(Target &t) : target(t) {}

    int operator()(const Eigen::VectorXd &x, Eigen::VectorXd &fvec) {
        // x has dimensions of the number of parameters (i.e. nx1)
        // fvec has dimensions of the number of observations i.e. mx1)
        // i.e. fvec is what DIALS would call the residuals vector.
        std::vector<double> x_vector(target.nparams());
        for (int i = 0; i < target.nparams(); ++i) {
            x_vector[i] = x(i);
        }
        target.set_parameters(x_vector);  // This call does some recalculation.
        std::vector<double> resids = target.residuals();
        fvec = Eigen::Map<const Eigen::VectorXd>(resids.data(), resids.size());
        return 0;
    }

    int df(const Eigen::VectorXd &x, Eigen::MatrixXd &fjac) const {
        // x has dimensions of the number of parameters (i.e. nx1)
        // fjac has dimensions m x n i.e. the gradients vector with respect to
        // parameter i will be set in the column fjac(i,:).

        // Note, the way the Eigen LevMar optimiser works (currently), always
        // calls J(x) after f(x) in sequence. So the gradients sees the correct
        // state. If the implementation or optimiser changes, may need to set
        // and update again, i.e. uncomment the code below.
        /*
        std::vector<double> x_vector(target.nparams());
        for (int i = 0; i < target.nparams(); ++i) {
            x_vector[i] = x(i);
        }
        target.set_parameters(x_vector); // This call does some recalculation.
        */
        std::vector<std::vector<double>> gradients = target.gradients();
        for (int i = 0; i < gradients.size(); ++i) {
            fjac.col(i) = Eigen::Map<const Eigen::VectorXd>(gradients[i].data(),
                                                            gradients[i].size());
        }
        return 0;
    }

    int inputs() const {
        return target.nparams();
    }  // inputs is the dimension of x.
    int values() const {
        return 3 * target.nref();
    }  // values is the number of residuals, (x,y,z for each refl here).
};

struct SSXRefineFunctor {
    StillsTarget &target;
    explicit SSXRefineFunctor(StillsTarget &t) : target(t) {}

    int operator()(const Eigen::VectorXd &x, Eigen::VectorXd &fvec) {
        // x has dimensions of the number of parameters (i.e. nx1)
        // fvec has dimensions of the number of observations i.e. mx1)
        // i.e. fvec is what DIALS would call the residuals vector.
        std::vector<double> x_vector(target.nparams());
        for (int i = 0; i < target.nparams(); ++i) {
            x_vector[i] = x(i);
        }
        target.set_parameters(x_vector);  // This call does some recalculation.
        std::vector<double> resids = target.residuals();
        fvec = Eigen::Map<const Eigen::VectorXd>(resids.data(), resids.size());
        return 0;
    }

    int df(const Eigen::VectorXd &x, Eigen::MatrixXd &fjac) const {
        // x has dimensions of the number of parameters (i.e. nx1)
        // fjac has dimensions m x n i.e. the gradients vector with respect to
        // parameter i will be set in the column fjac(i,:).

        // Note, the way the Eigen LevMar optimiser works (currently), always
        // calls J(x) after f(x) in sequence. So the gradients sees the correct
        // state. If the implementation or optimiser changes, may need to set
        // and update again, i.e. uncomment the code below.
        /*
        std::vector<double> x_vector(target.nparams());
        for (int i = 0; i < target.nparams(); ++i) {
            x_vector[i] = x(i);
        }
        target.set_parameters(x_vector); // This call does some recalculation.
        */
        std::vector<std::vector<double>> gradients = target.gradients();
        for (int i = 0; i < gradients.size(); ++i) {
            fjac.col(i) = Eigen::Map<const Eigen::VectorXd>(gradients[i].data(),
                                                            gradients[i].size());
        }
        return 0;
    }

    int inputs() const {
        return target.nparams();
    }  // inputs is the dimension of x.
    int values() const {
        return 3 * target.nref();
    }  // values is the number of residuals, (x,y,z for each refl here).
};

double refine_indexing_candidate(Crystal &crystal,
                                 const Goniometer &gonio,
                                 MonochromaticBeam &beam,
                                 Panel &panel,
                                 ReflectionTable &sel_obs) {
    Target target(crystal, gonio, beam, panel, sel_obs);
    Eigen::VectorXd x(target.nparams());
    BeamParameterisation beam_param = target.beam_parameterisation();
    std::vector<double> beamparams = beam_param.get_params();
    OrientationParameterisation &u_param = target.orientation_parameterisation();
    std::vector<double> uparams = u_param.get_params();
    CellParameterisation &cell_param = target.cell_parameterisation();
    std::vector<double> cellparams = cell_param.get_params();
    DetectorParameterisation d_param = target.detector_parameterisation();
    std::vector<double> dparams = d_param.get_params();

    // Note fixed size assuming P1 refinement
    std::copy(beamparams.begin(), beamparams.end(), x.data());
    std::copy(uparams.begin(), uparams.end(), x.data() + 3);
    std::copy(cellparams.begin(), cellparams.end(), x.data() + 6);
    std::copy(dparams.begin(), dparams.end(), x.data() + 12);

    RefineFunctor minimiser(target);
    Eigen::LevenbergMarquardt<RefineFunctor, double> levenbergMarquardt(minimiser);

    levenbergMarquardt.parameters.ftol = 1e-6;
    levenbergMarquardt.parameters.xtol = 1e-6;
    levenbergMarquardt.parameters.maxfev = 10;  // Max iterations

    Eigen::VectorXd xmin = x;  // initialize
    levenbergMarquardt.minimize(xmin);

    std::vector<double> rmsds = target.rmsds();
    double xyrmsd = std::sqrt(std::pow(rmsds[0], 2) + std::pow(rmsds[1], 2));
    // Update the crystal model. The beam and detector models have already been
    // updated during the refinement
    crystal.set_A_matrix(target.orientation_parameterisation().get_state()
                         * target.cell_parameterisation().get_state());
    panel.update(target.detector_parameterisation().get_state());
    beam.set_s0(target.beam_parameterisation().get_state());
    return xyrmsd;
}

Vector3d refine_ssx_indexing_candidate(Crystal &crystal,
                                       MonochromaticBeam &beam,
                                       Panel &panel,
                                       ReflectionTable &sel_obs) {
    StillsTarget target(crystal, beam, panel, sel_obs);
    Eigen::VectorXd x(target.nparams());
    OrientationParameterisation &u_param = target.orientation_parameterisation();
    std::vector<double> uparams = u_param.get_params();
    CellParameterisation &cell_param = target.cell_parameterisation();
    std::vector<double> cellparams = cell_param.get_params();

    std::copy(uparams.begin(), uparams.end(), x.data());
    std::copy(cellparams.begin(), cellparams.end(), x.data() + 3);

    SSXRefineFunctor minimiser(target);
    Eigen::LevenbergMarquardt<SSXRefineFunctor, double> levenbergMarquardt(minimiser);

    levenbergMarquardt.parameters.ftol = 1e-6;
    levenbergMarquardt.parameters.xtol = 1e-6;
    levenbergMarquardt.parameters.maxfev = 10;  // Max iterations

    Eigen::VectorXd xmin = x;  // initialize
    levenbergMarquardt.minimize(xmin);

    std::vector<double> rmsds = target.rmsds();
    Vector3d rmsd_values = {rmsds[0], rmsds[1], rmsds[2]};
    // Update the crystal model. The beam and detector models have already been
    // updated during the refinement
    crystal.set_A_matrix(target.orientation_parameterisation().get_state()
                         * target.cell_parameterisation().get_state());
    return rmsd_values;
}
