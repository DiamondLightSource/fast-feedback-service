#include <dx2/crystal.hpp>
#include <dx2/reflection.hpp>
#include <iostream>
#include <exception>

#include "beam_parameterisation.cc"
#include "cell_parameterisation.cc"
#include "detector_parameterisation.cc"
#include "orientation_parameterisation.cc"
#include "scan_static_predictor.cc"

using Eigen::Matrix3d;
using Eigen::Vector3d;
using Eigen::Vector3i;

struct ReflectionGeometry {
    Vector3d q;
    Vector3d q0;
    Vector3d r;

    Vector3d e1;
    Vector3d c0;
    Vector3d s0u;

    double q_scalar;
    double qq;

    double q0_cross_s0u_norm;
    double wavelength;
};

inline Vector3d de1_dp(const Vector3d& e1,
                       const Vector3d& dv,
                       double q0_cross_s0u_norm) {

    return (dv - e1 * (e1.dot(dv)))
         / q0_cross_s0u_norm;
}

inline Eigen::Matrix3d skew_symm(const Eigen::Vector3d& v) {
    Eigen::Matrix3d m;

    m <<   0.0,   -v.z(),  v.y(),
         v.z(),    0.0,   -v.x(),
        -v.y(),   v.x(),   0.0;

    return m;
}


inline Eigen::Matrix3d dRq_de(
    double theta,
    const Eigen::Vector3d& e1,
    const Eigen::Vector3d& q)
{
    if (std::abs(theta) < 1e-20) {
        return Eigen::Matrix3d::Zero();
    }

    Eigen::Vector3d e1_u = e1.normalized();

    Eigen::Matrix3d R =
        Eigen::AngleAxisd(theta, e1_u).toRotationMatrix();

    Eigen::Vector3d v =
        theta * e1_u;

    Eigen::Matrix3d q_x =
        skew_symm(q);

    Eigen::Matrix3d v_x =
        skew_symm(v);

    Eigen::Matrix3d vvt =
        v * v.transpose();

    Eigen::Matrix3d Rt =
        R.transpose();

    return (-1.0 / theta)
        * R
        * q_x
        * (vvt + (Rt - Eigen::Matrix3d::Identity()) * v_x);
}

class StillsGradientsCalculator {
  public:
    StillsGradientsCalculator(OrientationParameterisation &uparam,
                        CellParameterisation &bparam);
    std::vector<std::vector<double>> get_gradients(const ReflectionTable &obs, const Vector3d& s0, const Panel& panel) const;

  private:
    OrientationParameterisation uparam;
    CellParameterisation bparam;
};

StillsGradientsCalculator::StillsGradientsCalculator(OrientationParameterisation &uparam,
                                         CellParameterisation &bparam)
    : uparam(uparam),
      bparam(bparam) {};

std::vector<std::vector<double>> StillsGradientsCalculator::get_gradients(
  const ReflectionTable &obs, const Vector3d& s0, const Panel& panel) const {

    std::size_t n_ref = obs.size();
    std::vector<ReflectionGeometry> geom(n_ref);

    Matrix3d B = bparam.get_state();
    Matrix3d U = uparam.get_state();
    Matrix3d UB = U * B;

    auto hkl_ = obs.column<int>("miller_index");
    const auto &hkl = hkl_.value();
    auto s1_ = obs.column<double>("s1");
    const auto &s1 = s1_.value();
    Vector3d s0u = s0.normalized();
    double s0_norm = s0.norm();
    double wavelength = 1.0/s0_norm;

    for (int i = 0; i < n_ref; ++i) {

        Vector3d hkl_i{
            static_cast<double>(hkl(i,0)),
            static_cast<double>(hkl(i,1)),
            static_cast<double>(hkl(i,2))
        };

        Vector3d q = UB * hkl_i;
        double q_scalar = q.norm();
        Vector3d q0 = q / q_scalar;
        Vector3d cross = q0.cross(s0u);
        double cross_norm = cross.norm();
        Vector3d e1 = cross / cross_norm;
        Vector3d c0 = s0u.cross(e1).normalized();
        Eigen::Map<const Vector3d> s1_i(&s1(i,0));

        Vector3d r = s1_i - s0;
        geom[i] = {
            q,
            q0,
            r,
            e1,
            c0,
            s0u,
            q_scalar,
            q_scalar*q_scalar,
            cross_norm,
            wavelength
        };
    }

    auto delpsi_ = obs.column<double>("delpsical.rad");
    const auto &delpsi = delpsi_.value();
    //int n_ref = delpsi.extent(0);
    // assume one panel detector for now
    // Some templating to handle multi-panel/single panel detectors? will need a function to pass in a panel array
    // and return D array.
    Matrix3d D = panel.get_d_matrix().inverse();

    std::vector<double> w_inv(n_ref);
    std::vector<double> uw_inv(n_ref);
    std::vector<double> vw_inv(n_ref);
    for (int i = 0; i < n_ref; i++) {
        Eigen::Map<const Vector3d> s1_i(&s1(i, 0));
        Vector3d pv_this = D * s1_i;
        //pv[i] = pv_this;
        double pvinv = 1.0 / pv_this[2];
        w_inv[i] = pvinv;
        uw_inv[i] = pvinv * pv_this[0];
        vw_inv[i] = pvinv * pv_this[1];
    }

    std::vector<std::vector<double>> gradients;
    std::vector<Matrix3d> ds_dp = uparam.get_dS_dp();
    std::vector<Matrix3d> db_dp = bparam.get_dS_dp();

    // orientation derivatives
    for (int j = 0; j < ds_dp.size(); j++) {
        // each gradient is dx/dp, dy/dp, dz/dp
        std::vector<double> gradient(n_ref * 3);
        Matrix3d ds_dp_j = ds_dp[j];
        for (int k = 0; k < n_ref; k++) {
            Vector3d hkl_k = {static_cast<double>(hkl(k, 0)),
                              static_cast<double>(hkl(k, 1)),
                              static_cast<double>(hkl(k, 2))};
            Vector3d dq = ds_dp_j * (B * hkl_k);
            Vector3d dr =  unit_rotate_around_origin(dq, geom[k].e1, delpsi(k,0));
            Eigen::Map<const Vector3d> s1_k(&s1(k, 0));
            double dDeltaPsi = -(dr.dot(s1_k)) / ((geom[k].e1.cross(geom[k].r)).dot(s0));
            double q_dot_dq = geom[k].q.dot(dq);
            Vector3d dq0 = (geom[k].q_scalar * dq - q_dot_dq * geom[k].q0) / geom[k].qq;
            
            Vector3d de1_this = de1_dp(geom[k].e1, dq0.cross(geom[k].s0u), geom[k].q0_cross_s0u_norm);
            Matrix3d dr_de1 =
                dRq_de(delpsi(k,0),
                    geom[k].e1,
                    geom[k].q);

            Vector3d drde_dedp = dr_de1 * de1_this;
            Vector3d dpv =
                D *
                (
                    dr
                    + geom[k].e1.cross(geom[k].r) * dDeltaPsi
                    + drde_dedp
                );

            double w_inv_this = w_inv[k];
            gradient[k] = w_inv_this * (dpv[0] - dpv[2] * uw_inv[k]);
            gradient[k + n_ref] = w_inv_this * (dpv[1] - dpv[2] * vw_inv[k]);
            gradient[k + (2 * n_ref)] = dDeltaPsi;
        }
        gradients.push_back(gradient);
    }

    for (int j = 0; j < db_dp.size(); j++) {
        // each gradient is dx/dp, dy/dp, dz/dp
        std::vector<double> gradient(n_ref * 3);
        Matrix3d db_dp_j = db_dp[j];
        for (int k = 0; k < n_ref; k++) {
            Vector3d hkl_k = {static_cast<double>(hkl(k, 0)),
                              static_cast<double>(hkl(k, 1)),
                              static_cast<double>(hkl(k, 2))};
            Vector3d dq = U * (db_dp_j * hkl_k);
            Vector3d dr =  unit_rotate_around_origin(dq, geom[k].e1, delpsi(k,0));
            Eigen::Map<const Vector3d> s1_k(&s1(k, 0));
            double dDeltaPsi = -(dr.dot(s1_k)) / ((geom[k].e1.cross(geom[k].r)).dot(s0));
            double q_dot_dq = geom[k].q.dot(dq);
            Vector3d dq0 = (geom[k].q_scalar * dq - q_dot_dq * geom[k].q0) / geom[k].qq;
            
            Vector3d de1_this = de1_dp(geom[k].e1, dq0.cross(geom[k].s0u), geom[k].q0_cross_s0u_norm);
            Matrix3d dr_de1 =
                dRq_de(delpsi(k,0),
                    geom[k].e1,
                    geom[k].q);

            Vector3d drde_dedp =
                dr_de1 * de1_this;
            Vector3d dpv =
                D *
                (
                    dr
                    + geom[k].e1.cross(geom[k].r) * dDeltaPsi
                    + drde_dedp
                );

            double w_inv_this = w_inv[k];
            gradient[k] = w_inv_this * (dpv[0] - dpv[2] * uw_inv[k]);
            gradient[k + n_ref] = w_inv_this * (dpv[1] - dpv[2] * vw_inv[k]);
            gradient[k + (2 * n_ref)] = dDeltaPsi;
        }
        gradients.push_back(gradient);
    }


    return gradients;
}
