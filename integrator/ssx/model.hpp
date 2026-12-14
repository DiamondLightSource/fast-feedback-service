#pragma once

#include "refiner/cell_parameterisation.hpp"
#include "refiner/orientation_parameterisation.hpp"
#include "mosaicity_parameterisation.hpp"

using ParameterVector = Eigen::VectorXd;

std::vector<Eigen::Vector3d> rotate_vec3_double(const Eigen::Matrix3d &R,
                                      const std::vector<Eigen::Vector3d> &v) {
    std::vector<Eigen::Vector3d> result;
    for (std::size_t i = 0; i < v.size(); ++i) {
        result[i] = R * v[i];
    }
    return result;
}

class SSXCrystalModel {

    // A model that combines a mosaicity parameterisation and cell U and B parameterisations.

    // One model per crystal, shared by reference across "Reflection" objects.

    // Owns the mosaicity parameterisation and U, B Parameterisations.
    public:
        SSXCrystalModel(Crystal& crystal, double sigma_b): U_model(crystal), B_model(crystal) {
            M_model = Simple6MosaicityParameterisation::from_sigma_d(sigma_b);
        }
        SSXCrystalModel(Crystal& crystal, Simple6MosaicityParameterisation M): U_model(crystal), B_model(crystal), M_model(M) {}

        std::size_t n_params(){
            return 6;
        }

        OrientationParameterisation& Uparam(){
            return U_model;
        }

        CellParameterisation& Bparam(){
            return B_model;
        }

        Simple6MosaicityParameterisation& Mparam(){
            return M_model;
        }

        ParameterVector parameters(){
            return M_model.parameters();
        }

        void set_parameters(ParameterVector p){
            return M_model.set_parameters(p);
        }

    private:
        OrientationParameterisation U_model;
        CellParameterisation B_model;
        Simple6MosaicityParameterisation M_model;
};

class SSXCrystalModelRefineCrystal {

    // A model that combines a mosaicity parameterisation and cell U and B parameterisations.

    // One model per crystal, shared by reference across "Reflection" objects.

    // Owns the mosaicity parameterisation and U, B Parameterisations.
    public:
        SSXCrystalModelRefineCrystal(Crystal& crystal, double sigma_b): U_model(crystal), B_model(crystal) {
            M_model = Simple6MosaicityParameterisation::from_sigma_d(sigma_b);
            n_params_ = U_model.n_params() + B_model.n_params();
        }
        SSXCrystalModelRefineCrystal(Crystal& crystal, Simple6MosaicityParameterisation M): U_model(crystal), B_model(crystal), M_model(M) {
           n_params_ = U_model.n_params() + B_model.n_params(); 
        }

        std::size_t n_params(){
            return n_params_;
        }

        OrientationParameterisation& Uparam(){
            return U_model;
        }

        CellParameterisation& Bparam(){
            return B_model;
        }

        Simple6MosaicityParameterisation& Mparam(){
            return M_model;
        }

        ParameterVector parameters(){
            ParameterVector parameters_ = ParameterVector::Zero(n_params_);
            std::vector<double> Uparams = U_model.get_params();
            std::vector<double> Bparams = B_model.get_params();
            for (std::size_t i=0;i<3;++i){
                parameters_[i] = Uparams[i];
            }
            for (std::size_t i=0;i<n_params_-3;++i){
                parameters_[i+3] = Bparams[i];
            }
            return parameters_;
        }

        void set_parameters(ParameterVector p){
            std::vector<double> Uparams(3);
            for (std::size_t i=0;i<3;++i){
                Uparams[i] = p[i];
            }
            U_model.set_params(Uparams);
            std::vector<double> Bparams(n_params_-3);
            for (std::size_t i=0;i<n_params_-3;++i){
                Bparams[i] = p[i+3];
            }
            B_model.set_params(Bparams);
        }

        std::vector<Vector3d> calc_dr_dp(const Vector3d& h) const {
            std::vector<Matrix3d> dU = U_model.get_dS_dp();
            std::vector<Matrix3d> dB = B_model.get_dS_dp();
            Matrix3d U = U_model.get_state();
            Matrix3d B = B_model.get_state();
            std::vector<Vector3d> dr_dp(n_params_);
            for (std::size_t i=0;i<3;++i){
                dr_dp[i] = dU[i] * (B * h);
            }
            for (std::size_t i=0;i<n_params_-3;++i){
                dr_dp[i+3] = U * (dB[i] * h);
            }
            return dr_dp;
        }


    private:
        OrientationParameterisation U_model;
        CellParameterisation B_model;
        Simple6MosaicityParameterisation M_model;
        std::size_t n_params_;
};