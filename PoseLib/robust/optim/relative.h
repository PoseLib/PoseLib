// Copyright (c) 2021, Viktor Larsson
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//     * Redistributions of source code must retain the above copyright
//       notice, this list of conditions and the following disclaimer.
//
//     * Redistributions in binary form must reproduce the above copyright
//       notice, this list of conditions and the following disclaimer in the
//       documentation and/or other materials provided with the distribution.
//
//     * Neither the name of the copyright holder nor the
//       names of its contributors may be used to endorse or promote products
//       derived from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL COPYRIGHT HOLDERS OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
// ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#ifndef POSELIB_RELATIVE_H_
#define POSELIB_RELATIVE_H_

#include "../../misc/essential.h"
#include "../../types.h"
#include "optim_utils.h"
#include "refiner_base.h"

#include <type_traits>

namespace poselib {

inline void essential_from_R_t(const Eigen::Matrix3d &R, const Eigen::Vector3d &t, Eigen::Matrix3d *E) {
    E->col(0) = t.cross(R.col(0));
    E->col(1) = t.cross(R.col(1));
    E->col(2) = t.cross(R.col(2));
}

inline void deriv_essential_wrt_pose(const Eigen::Matrix3d &E, const Eigen::Matrix3d &R,
                                     const Eigen::Matrix<double, 3, 2> &tangent_basis, Eigen::Matrix<double, 9, 3> &dR,
                                     Eigen::Matrix<double, 9, 2> &dt) {
    // Each column is vec(E*skew(e_k)) where e_k is k:th basis vector
    dR.block<3, 1>(0, 0).setZero();
    dR.block<3, 1>(0, 1) = -E.col(2);
    dR.block<3, 1>(0, 2) = E.col(1);
    dR.block<3, 1>(3, 0) = E.col(2);
    dR.block<3, 1>(3, 1).setZero();
    dR.block<3, 1>(3, 2) = -E.col(0);
    dR.block<3, 1>(6, 0) = -E.col(1);
    dR.block<3, 1>(6, 1) = E.col(0);
    dR.block<3, 1>(6, 2).setZero();

    // Each column is vec(skew(tangent_basis[k])*R)
    dt.block<3, 1>(0, 0) = tangent_basis.col(0).cross(R.col(0));
    dt.block<3, 1>(0, 1) = tangent_basis.col(1).cross(R.col(0));
    dt.block<3, 1>(3, 0) = tangent_basis.col(0).cross(R.col(1));
    dt.block<3, 1>(3, 1) = tangent_basis.col(1).cross(R.col(1));
    dt.block<3, 1>(6, 0) = tangent_basis.col(0).cross(R.col(2));
    dt.block<3, 1>(6, 1) = tangent_basis.col(1).cross(R.col(2));
}

inline void setup_tangent_basis(const Eigen::Vector3d &t, Eigen::Matrix<double, 3, 2> &tangent_basis) {
    // We start by setting up a basis for the updates in the translation (orthogonal to t)
    // We find the minimum element of t and cross product with the corresponding basis vector.
    // (this ensures that the first cross product is not close to the zero vector)
    if (std::abs(t.x()) < std::abs(t.y())) {
        // x < y
        if (std::abs(t.x()) < std::abs(t.z())) {
            tangent_basis.col(0) = t.cross(Eigen::Vector3d::UnitX()).normalized();
        } else {
            tangent_basis.col(0) = t.cross(Eigen::Vector3d::UnitZ()).normalized();
        }
    } else {
        // x > y
        if (std::abs(t.y()) < std::abs(t.z())) {
            tangent_basis.col(0) = t.cross(Eigen::Vector3d::UnitY()).normalized();
        } else {
            tangent_basis.col(0) = t.cross(Eigen::Vector3d::UnitZ()).normalized();
        }
    }
    tangent_basis.col(1) = tangent_basis.col(0).cross(t).normalized();
}

// Minimize Sampson error with pinhole camera model. Assumes image points are in the normalized image plane.
template <typename ResidualWeightVector = UniformWeightVector, typename Accumulator = NormalAccumulator>
class PinholeRelativePoseRefiner : public RefinerBase<CameraPose, Accumulator> {
  public:
    PinholeRelativePoseRefiner(const std::vector<Point2D> &points2D_1, const std::vector<Point2D> &points2D_2,
                               const ResidualWeightVector &w = ResidualWeightVector())
        : x1(points2D_1), x2(points2D_2), weights(w) {
        this->num_params = 5;
    }

    template <typename LossEval>
    double compute_residual_loop(const LossEval &loss_eval, const Eigen::Matrix3d &E) const {
        const double e00 = E(0, 0), e01 = E(0, 1), e02 = E(0, 2);
        const double e10 = E(1, 0), e11 = E(1, 1), e12 = E(1, 2);
        const double e20 = E(2, 0), e21 = E(2, 1), e22 = E(2, 2);
        const Point2D *x1_ptr = x1.data();
        const Point2D *x2_ptr = x2.data();
        const size_t n = x1.size();
        double res_sum = 0.0;
        for (size_t k = 0; k < n; ++k) {
            const double x1_0 = x1_ptr[k](0), x1_1 = x1_ptr[k](1);
            const double x2_0 = x2_ptr[k](0), x2_1 = x2_ptr[k](1);
            const double Ex1_0 = e00 * x1_0 + e01 * x1_1 + e02;
            const double Ex1_1 = e10 * x1_0 + e11 * x1_1 + e12;
            const double Ex1_2 = e20 * x1_0 + e21 * x1_1 + e22;
            const double C = x2_0 * Ex1_0 + x2_1 * Ex1_1 + Ex1_2;
            const double Etx2_0 = e00 * x2_0 + e10 * x2_1 + e20;
            const double Etx2_1 = e01 * x2_0 + e11 * x2_1 + e21;
            const double nJc_sq = Ex1_0 * Ex1_0 + Ex1_1 * Ex1_1 + Etx2_0 * Etx2_0 + Etx2_1 * Etx2_1;
            res_sum += weights[k] * loss_eval.loss_ratio(C * C, nJc_sq);
        }
        return res_sum;
    }

    template <typename LossEval>
    void compute_jacobian_loop(const LossEval &loss_eval, const Eigen::Matrix3d &E, const Eigen::Matrix3d &R,
                               const Eigen::Matrix<double, 3, 2> &tb, LocalNormalBlock<5> &local) const {
        const double e00 = E(0, 0), e01 = E(0, 1), e02 = E(0, 2);
        const double e10 = E(1, 0), e11 = E(1, 1), e12 = E(1, 2);
        const double e20 = E(2, 0), e21 = E(2, 1), e22 = E(2, 2);
        const double r00 = R(0, 0), r01 = R(0, 1), r02 = R(0, 2);
        const double r10 = R(1, 0), r11 = R(1, 1), r12 = R(1, 2);
        const double r20 = R(2, 0), r21 = R(2, 1), r22 = R(2, 2);
        const double v00 = tb(0, 0), v01 = tb(1, 0), v02 = tb(2, 0);
        const double v10 = tb(0, 1), v11 = tb(1, 1), v12 = tb(2, 1);
        const Point2D *x1_ptr = x1.data();
        const Point2D *x2_ptr = x2.data();
        const size_t n = x1.size();

        for (size_t k = 0; k < n; ++k) {
            const double x1_0 = x1_ptr[k](0), x1_1 = x1_ptr[k](1);
            const double x2_0 = x2_ptr[k](0), x2_1 = x2_ptr[k](1);
            const double Ex1_0 = e00 * x1_0 + e01 * x1_1 + e02;
            const double Ex1_1 = e10 * x1_0 + e11 * x1_1 + e12;
            const double Ex1_2 = e20 * x1_0 + e21 * x1_1 + e22;
            const double C = x2_0 * Ex1_0 + x2_1 * Ex1_1 + Ex1_2;
            const double Etx2_0 = e00 * x2_0 + e10 * x2_1 + e20;
            const double Etx2_1 = e01 * x2_0 + e11 * x2_1 + e21;
            const double nJc_sq = Ex1_0 * Ex1_0 + Ex1_1 * Ex1_1 + Etx2_0 * Etx2_0 + Etx2_1 * Etx2_1;

            if (loss_eval.is_outlier_ratio(C * C, nJc_sq)) {
                continue;
            }
            const double inv_nJc_sq = 1.0 / nJc_sq;
            const double s = C * inv_nJc_sq;
            const double r2 = C * s;
            const double weight = weights[k] * loss_eval.weight(r2);
            if (weight == 0.0) {
                continue;
            }

            const double Etx2_2 = e02 * x2_0 + e12 * x2_1 + e22;
            const double u2_0 = x2_0 - s * Ex1_0;
            const double u2_1 = x2_1 - s * Ex1_1;
            const double u1_0 = -s * Etx2_0;
            const double u1_1 = -s * Etx2_1;

            const double Etu2_0 = Etx2_0 - s * (Ex1_0 * e00 + Ex1_1 * e10);
            const double Etu2_1 = Etx2_1 - s * (Ex1_0 * e01 + Ex1_1 * e11);
            const double Etu2_2 = Etx2_2 - s * (Ex1_0 * e02 + Ex1_1 * e12);

            const double Rx1_0 = r00 * x1_0 + r01 * x1_1 + r02;
            const double Rx1_1 = r10 * x1_0 + r11 * x1_1 + r12;
            const double Rx1_2 = r20 * x1_0 + r21 * x1_1 + r22;
            const double Ru1_0 = r00 * u1_0 + r01 * u1_1;
            const double Ru1_1 = r10 * u1_0 + r11 * u1_1;
            const double Ru1_2 = r20 * u1_0 + r21 * u1_1;

            const double w0 = Rx1_1 - Rx1_2 * u2_1 + Ru1_1 - Ru1_2 * x2_1;
            const double w1 = Rx1_2 * u2_0 - Rx1_0 + Ru1_2 * x2_0 - Ru1_0;
            const double w2 = Rx1_0 * u2_1 - Rx1_1 * u2_0 + Ru1_0 * x2_1 - Ru1_1 * x2_0;

            const double J_raw[5] = {x1_1 * Etu2_2 - Etu2_1 + u1_1 * Etx2_2, Etu2_0 - x1_0 * Etu2_2 - u1_0 * Etx2_2,
                                     x1_0 * Etu2_1 - x1_1 * Etu2_0, v00 * w0 + v01 * w1 + v02 * w2,
                                     v10 * w0 + v11 * w1 + v12 * w2};
            local.add_1d_scaled(J_raw, weight * inv_nJc_sq, weight * s);
        }
    }

    double compute_residual(Accumulator &acc, const CameraPose &pose) {
        Eigen::Matrix3d E;
        essential_from_R_t(pose.R(), pose.t, &E);
        const size_t n = x1.size();

        if constexpr (std::is_same_v<Accumulator, NormalAccumulator>) {
            const double res_sum = detail::dispatch_robust_loss(
                acc.loss_fcn.get(), [&](const auto &loss_eval) { return compute_residual_loop(loss_eval, E); });
            acc.add_residual_sum(res_sum, n);
        } else {
            const double e00 = E(0, 0), e01 = E(0, 1), e02 = E(0, 2);
            const double e10 = E(1, 0), e11 = E(1, 1), e12 = E(1, 2);
            const double e20 = E(2, 0), e21 = E(2, 1), e22 = E(2, 2);
            for (size_t k = 0; k < n; ++k) {
                const double x1_0 = x1[k](0), x1_1 = x1[k](1);
                const double x2_0 = x2[k](0), x2_1 = x2[k](1);
                const double Ex1_0 = e00 * x1_0 + e01 * x1_1 + e02;
                const double Ex1_1 = e10 * x1_0 + e11 * x1_1 + e12;
                const double Ex1_2 = e20 * x1_0 + e21 * x1_1 + e22;
                const double C = x2_0 * Ex1_0 + x2_1 * Ex1_1 + Ex1_2;
                const double Etx2_0 = e00 * x2_0 + e10 * x2_1 + e20;
                const double Etx2_1 = e01 * x2_0 + e11 * x2_1 + e21;
                const double nJc_sq = Ex1_0 * Ex1_0 + Ex1_1 * Ex1_1 + Etx2_0 * Etx2_0 + Etx2_1 * Etx2_1;
                acc.add_residual(C / std::sqrt(nJc_sq), weights[k]);
            }
        }
        return acc.get_residual();
    }

    void compute_jacobian(Accumulator &acc, const CameraPose &pose) {
        const Eigen::Matrix3d R = pose.R();
        Eigen::Matrix3d E;
        essential_from_R_t(R, pose.t, &E);
        setup_tangent_basis(pose.t, tangent_basis);

        if constexpr (std::is_same_v<Accumulator, NormalAccumulator>) {
            LocalNormalBlock<5> local;
            detail::dispatch_robust_loss(acc.loss_fcn.get(), [&](const auto &loss_eval) {
                compute_jacobian_loop(loss_eval, E, R, tangent_basis, local);
            });
            local.flush_to(acc);
        } else {
            const double e00 = E(0, 0), e01 = E(0, 1), e02 = E(0, 2);
            const double e10 = E(1, 0), e11 = E(1, 1), e12 = E(1, 2);
            const double e20 = E(2, 0), e21 = E(2, 1), e22 = E(2, 2);
            const double r00 = R(0, 0), r01 = R(0, 1), r02 = R(0, 2);
            const double r10 = R(1, 0), r11 = R(1, 1), r12 = R(1, 2);
            const double r20 = R(2, 0), r21 = R(2, 1), r22 = R(2, 2);
            const double v00 = tangent_basis(0, 0), v01 = tangent_basis(1, 0), v02 = tangent_basis(2, 0);
            const double v10 = tangent_basis(0, 1), v11 = tangent_basis(1, 1), v12 = tangent_basis(2, 1);
            const size_t n = x1.size();
            for (size_t k = 0; k < n; ++k) {
                const double x1_0 = x1[k](0), x1_1 = x1[k](1);
                const double x2_0 = x2[k](0), x2_1 = x2[k](1);
                const double Ex1_0 = e00 * x1_0 + e01 * x1_1 + e02;
                const double Ex1_1 = e10 * x1_0 + e11 * x1_1 + e12;
                const double Ex1_2 = e20 * x1_0 + e21 * x1_1 + e22;
                const double C = x2_0 * Ex1_0 + x2_1 * Ex1_1 + Ex1_2;
                const double Etx2_0 = e00 * x2_0 + e10 * x2_1 + e20;
                const double Etx2_1 = e01 * x2_0 + e11 * x2_1 + e21;
                const double nJc_sq = Ex1_0 * Ex1_0 + Ex1_1 * Ex1_1 + Etx2_0 * Etx2_0 + Etx2_1 * Etx2_1;
                const double inv_nJ_C = 1.0 / std::sqrt(nJc_sq);
                const double r = C * inv_nJ_C;
                const double s = r * inv_nJ_C;

                const double Etx2_2 = e02 * x2_0 + e12 * x2_1 + e22;
                const double u2_0 = x2_0 - s * Ex1_0;
                const double u2_1 = x2_1 - s * Ex1_1;
                const double u1_0 = -s * Etx2_0;
                const double u1_1 = -s * Etx2_1;
                const double Etu2_0 = Etx2_0 - s * (Ex1_0 * e00 + Ex1_1 * e10);
                const double Etu2_1 = Etx2_1 - s * (Ex1_0 * e01 + Ex1_1 * e11);
                const double Etu2_2 = Etx2_2 - s * (Ex1_0 * e02 + Ex1_1 * e12);
                const double Rx1_0 = r00 * x1_0 + r01 * x1_1 + r02;
                const double Rx1_1 = r10 * x1_0 + r11 * x1_1 + r12;
                const double Rx1_2 = r20 * x1_0 + r21 * x1_1 + r22;
                const double Ru1_0 = r00 * u1_0 + r01 * u1_1;
                const double Ru1_1 = r10 * u1_0 + r11 * u1_1;
                const double Ru1_2 = r20 * u1_0 + r21 * u1_1;
                const double w0 = Rx1_1 - Rx1_2 * u2_1 + Ru1_1 - Ru1_2 * x2_1;
                const double w1 = Rx1_2 * u2_0 - Rx1_0 + Ru1_2 * x2_0 - Ru1_0;
                const double w2 = Rx1_0 * u2_1 - Rx1_1 * u2_0 + Ru1_0 * x2_1 - Ru1_1 * x2_0;

                Eigen::Matrix<double, 1, 5> J;
                J(0) = (x1_1 * Etu2_2 - Etu2_1 + u1_1 * Etx2_2) * inv_nJ_C;
                J(1) = (Etu2_0 - x1_0 * Etu2_2 - u1_0 * Etx2_2) * inv_nJ_C;
                J(2) = (x1_0 * Etu2_1 - x1_1 * Etu2_0) * inv_nJ_C;
                J(3) = (v00 * w0 + v01 * w1 + v02 * w2) * inv_nJ_C;
                J(4) = (v10 * w0 + v11 * w1 + v12 * w2) * inv_nJ_C;
                acc.add_jacobian(r, J, weights[k]);
            }
        }
    }

    CameraPose step(const Eigen::VectorXd &dp, const CameraPose &pose) const {
        CameraPose pose_new;
        pose_new.q = quat_step_post(pose.q, dp.block<3, 1>(0, 0));
        pose_new.t = pose.t + tangent_basis * dp.block<2, 1>(3, 0);
        return pose_new;
    }

    typedef CameraPose param_t;
    const std::vector<Point2D> &x1;
    const std::vector<Point2D> &x2;
    const ResidualWeightVector &weights;
    Eigen::Matrix<double, 3, 2> tangent_basis;
};

// Minimize Tangent Sampson error with any camera model. Assumes fixed camera intrinsics.
template <typename ResidualWeightVector = UniformWeightVector, typename Accumulator = NormalAccumulator>
class FixCameraRelativePoseRefiner : public RefinerBase<CameraPose, Accumulator> {
  public:
    FixCameraRelativePoseRefiner(const std::vector<Point3D> &unproj_points2D_1,
                                 const std::vector<Point3D> &unproj_points2D_2,
                                 const std::vector<Eigen::Matrix<double, 3, 2>> &J1inv,
                                 const std::vector<Eigen::Matrix<double, 3, 2>> &J2inv,
                                 const ResidualWeightVector &w = ResidualWeightVector())
        : d1(unproj_points2D_1), d2(unproj_points2D_2), M1(J1inv), M2(J2inv), weights(w) {
        this->num_params = 5;
    }

    double compute_residual(Accumulator &acc, const CameraPose &pose) {
        Eigen::Matrix3d E;
        essential_from_R_t(pose.R(), pose.t, &E);
        const Eigen::Matrix3d Et = E.transpose();
        const size_t n = d1.size();

        if constexpr (std::is_same_v<Accumulator, NormalAccumulator>) {
            double res_sum = 0.0;
            detail::dispatch_robust_loss(acc.loss_fcn.get(), [&](const auto &loss_eval) {
                for (size_t k = 0; k < n; ++k) {
                    const Eigen::Vector3d Ed1 = E * d1[k];
                    const Eigen::Vector3d Etd2 = Et * d2[k];
                    const double C = d2[k].dot(Ed1);
                    const double jc0 = M1[k].col(0).dot(Etd2);
                    const double jc1 = M1[k].col(1).dot(Etd2);
                    const double jc2 = M2[k].col(0).dot(Ed1);
                    const double jc3 = M2[k].col(1).dot(Ed1);
                    const double nJc_sq = jc0 * jc0 + jc1 * jc1 + jc2 * jc2 + jc3 * jc3;
                    res_sum += weights[k] * loss_eval.loss_ratio(C * C, nJc_sq);
                }
            });
            acc.add_residual_sum(res_sum, n);
        } else {
            for (size_t k = 0; k < n; ++k) {
                const Eigen::Vector3d Ed1 = E * d1[k];
                const Eigen::Vector3d Etd2 = Et * d2[k];
                const double C = d2[k].dot(Ed1);
                const double jc0 = M1[k].col(0).dot(Etd2);
                const double jc1 = M1[k].col(1).dot(Etd2);
                const double jc2 = M2[k].col(0).dot(Ed1);
                const double jc3 = M2[k].col(1).dot(Ed1);
                const double nJc_sq = jc0 * jc0 + jc1 * jc1 + jc2 * jc2 + jc3 * jc3;
                acc.add_residual(C / std::sqrt(nJc_sq), weights[k]);
            }
        }
        return acc.get_residual();
    }

    void compute_jacobian(Accumulator &acc, const CameraPose &pose) {
        setup_tangent_basis(pose.t, tangent_basis);

        const Eigen::Matrix3d R = pose.R();
        Eigen::Matrix3d E;
        essential_from_R_t(R, pose.t, &E);
        const Eigen::Matrix3d Et = E.transpose();
        const Eigen::Vector3d v0 = tangent_basis.col(0);
        const Eigen::Vector3d v1 = tangent_basis.col(1);
        const size_t n = d1.size();

        auto compute_raw_jac = [&](const size_t k, const Eigen::Vector3d &Etd2, const double jc0, const double jc1,
                                   const double jc2, const double jc3, const double s, double (&J_raw)[5]) {
            const Eigen::Vector3d &p1 = d1[k];
            const Eigen::Vector3d &p2 = d2[k];
            const Eigen::Vector3d a = M1[k].col(0) * jc0 + M1[k].col(1) * jc1;
            const Eigen::Vector3d b = M2[k].col(0) * jc2 + M2[k].col(1) * jc3;
            const Eigen::Vector3d u2 = p2 - s * b;
            const Eigen::Vector3d u1 = -s * a;
            const Eigen::Vector3d Etu2 = Etd2 - s * (Et * b);

            const Eigen::Vector3d j_rot = p1.cross(Etu2) + u1.cross(Etd2);
            J_raw[0] = j_rot(0);
            J_raw[1] = j_rot(1);
            J_raw[2] = j_rot(2);

            const Eigen::Vector3d w_vec = (R * p1).cross(u2) + (R * u1).cross(p2);
            J_raw[3] = v0.dot(w_vec);
            J_raw[4] = v1.dot(w_vec);
        };

        if constexpr (std::is_same_v<Accumulator, NormalAccumulator>) {
            LocalNormalBlock<5> local;
            detail::dispatch_robust_loss(acc.loss_fcn.get(), [&](const auto &loss_eval) {
                for (size_t k = 0; k < n; ++k) {
                    const Eigen::Vector3d Ed1 = E * d1[k];
                    const Eigen::Vector3d Etd2 = Et * d2[k];
                    const double C = d2[k].dot(Ed1);
                    const double jc0 = M1[k].col(0).dot(Etd2);
                    const double jc1 = M1[k].col(1).dot(Etd2);
                    const double jc2 = M2[k].col(0).dot(Ed1);
                    const double jc3 = M2[k].col(1).dot(Ed1);
                    const double nJc_sq = jc0 * jc0 + jc1 * jc1 + jc2 * jc2 + jc3 * jc3;

                    if (loss_eval.is_outlier_ratio(C * C, nJc_sq)) {
                        continue;
                    }
                    const double inv_nJc_sq = 1.0 / nJc_sq;
                    const double s = C * inv_nJc_sq;
                    const double r2 = C * s;
                    const double weight = weights[k] * loss_eval.weight(r2);
                    if (weight == 0.0) {
                        continue;
                    }

                    double J_raw[5];
                    compute_raw_jac(k, Etd2, jc0, jc1, jc2, jc3, s, J_raw);
                    local.add_1d_scaled(J_raw, weight * inv_nJc_sq, weight * s);
                }
            });
            local.flush_to(acc);
        } else {
            for (size_t k = 0; k < n; ++k) {
                const Eigen::Vector3d Ed1 = E * d1[k];
                const Eigen::Vector3d Etd2 = Et * d2[k];
                const double C = d2[k].dot(Ed1);
                const double jc0 = M1[k].col(0).dot(Etd2);
                const double jc1 = M1[k].col(1).dot(Etd2);
                const double jc2 = M2[k].col(0).dot(Ed1);
                const double jc3 = M2[k].col(1).dot(Ed1);
                const double nJc_sq = jc0 * jc0 + jc1 * jc1 + jc2 * jc2 + jc3 * jc3;
                const double inv_nJ_C = 1.0 / std::sqrt(nJc_sq);
                const double r = C * inv_nJ_C;
                const double s = r * inv_nJ_C;

                double J_raw[5];
                compute_raw_jac(k, Etd2, jc0, jc1, jc2, jc3, s, J_raw);
                Eigen::Matrix<double, 1, 5> J;
                for (int j = 0; j < 5; ++j) {
                    J(j) = J_raw[j] * inv_nJ_C;
                }
                acc.add_jacobian(r, J, weights[k]);
            }
        }
    }

    CameraPose step(const Eigen::VectorXd &dp, const CameraPose &pose) const {
        CameraPose pose_new;
        pose_new.q = quat_step_post(pose.q, dp.block<3, 1>(0, 0));
        pose_new.t = pose.t + tangent_basis * dp.block<2, 1>(3, 0);
        return pose_new;
    }

    typedef CameraPose param_t;
    const std::vector<Point3D> &d1;
    const std::vector<Point3D> &d2;
    const std::vector<Eigen::Matrix<double, 3, 2>> &M1;
    const std::vector<Eigen::Matrix<double, 3, 2>> &M2;

    const ResidualWeightVector &weights;
    Eigen::Matrix<double, 3, 2> tangent_basis;
};

// Minimize Tangent Sampson error with any camera model. Allows for optimization of camera intrinsics.
template <typename ResidualWeightVector = UniformWeightVector, typename Accumulator = NormalAccumulator>
class CameraRelativePoseRefiner : public RefinerBase<ImagePair, Accumulator> {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  public:
    CameraRelativePoseRefiner(const std::vector<Point2D> &points2D_1, const std::vector<Point2D> &points2D_2,
                              const std::vector<size_t> &cam1_ref_idx, const std::vector<size_t> &cam2_ref_idx,
                              const bool shared_camera = false, // Shared intrinsics only use camera1
                              const ResidualWeightVector &w = ResidualWeightVector())
        : x1(points2D_1), x2(points2D_2), camera1_refine_idx(cam1_ref_idx), camera2_refine_idx(cam2_ref_idx),
          shared_intrinsics(shared_camera), weights(w) {
        this->num_params = 5 + (shared_intrinsics ? cam1_ref_idx.size() : cam1_ref_idx.size() + cam2_ref_idx.size());
        d1.reserve(x1.size());
        d2.reserve(x2.size());
        M1.reserve(x1.size());
        M2.reserve(x2.size());
        d1_p.reserve(x1.size());
        d2_p.reserve(x2.size());
    }

    double compute_residual(Accumulator &acc, const ImagePair &pair) {
        Eigen::Matrix3d E;
        essential_from_motion(pair.pose, &E);

        const Camera &camera1 = pair.camera1;
        const Camera &camera2 = shared_intrinsics ? pair.camera1 : pair.camera2;

        camera1.unproject_with_jac(x1, &d1, &M1);
        camera2.unproject_with_jac(x2, &d2, &M2);

        for (size_t k = 0; k < d1.size(); ++k) {
            double C = d2[k].dot(E * d1[k]);
            double nJc_sq = (M2[k].transpose() * E * d1[k]).squaredNorm() +
                            (M1[k].transpose() * E.transpose() * d2[k]).squaredNorm();

            acc.add_residual(C / std::sqrt(nJc_sq), weights[k]);
        }
        return acc.get_residual();
    }

    void compute_jacobian(Accumulator &acc, const ImagePair &pair) {
        const CameraPose &pose = pair.pose;
        setup_tangent_basis(pose.t, tangent_basis);

        Eigen::Matrix3d E, R;
        R = pose.R();
        essential_from_motion(pose, &E);

        // Matrices contain the jacobians of E w.r.t. the rotation and translation parameters
        Eigen::Matrix<double, 9, 3> dR;
        Eigen::Matrix<double, 9, 2> dt;
        deriv_essential_wrt_pose(E, R, tangent_basis, dR, dt);

        const Camera &camera1 = pair.camera1;
        const Camera &camera2 = shared_intrinsics ? pair.camera1 : pair.camera2;

        if (camera1_refine_idx.size() + camera2_refine_idx.size() > 0) {
            camera1.unproject_with_jac(x1, &d1, &M1, &d1_p);
            camera2.unproject_with_jac(x2, &d2, &M2, &d2_p);
        } else {
            camera1.unproject_with_jac(x1, &d1, &M1);
            camera2.unproject_with_jac(x2, &d2, &M2);
        }

        for (size_t k = 0; k < x1.size(); ++k) {
            double C = d2[k].dot(E * d1[k]);

            // J_C is the Jacobian of the epipolar constraint w.r.t. the image points
            Eigen::Vector4d J_C;
            J_C << M1[k].transpose() * E.transpose() * d2[k], M2[k].transpose() * E * d1[k];
            const double nJ_C = J_C.norm();
            const double inv_nJ_C = 1.0 / nJ_C;
            const double r = C * inv_nJ_C;

            // Compute Jacobian of Sampson error w.r.t the fundamental/essential matrix (3x3)
            Eigen::Matrix<double, 1, 9> dF;
            dF << d1[k](0) * d2[k](0), d1[k](0) * d2[k](1), d1[k](0) * d2[k](2), d1[k](1) * d2[k](0),
                d1[k](1) * d2[k](1), d1[k](1) * d2[k](2), d1[k](2) * d2[k](0), d1[k](2) * d2[k](1), d1[k](2) * d2[k](2);
            const double s = C * inv_nJ_C * inv_nJ_C;
            dF(0) -= s * (J_C(0) * M1[k](0, 0) * d2[k](0) + J_C(1) * M1[k](0, 1) * d2[k](0) +
                          J_C(2) * M2[k](0, 0) * d1[k](0) + J_C(3) * M2[k](0, 1) * d1[k](0));
            dF(1) -= s * (J_C(0) * M1[k](0, 0) * d2[k](1) + J_C(1) * M1[k](0, 1) * d2[k](1) +
                          J_C(2) * M2[k](1, 0) * d1[k](0) + J_C(3) * M2[k](1, 1) * d1[k](0));
            dF(2) -= s * (J_C(0) * M1[k](0, 0) * d2[k](2) + J_C(1) * M1[k](0, 1) * d2[k](2) +
                          J_C(2) * M2[k](2, 0) * d1[k](0) + J_C(3) * M2[k](2, 1) * d1[k](0));
            dF(3) -= s * (J_C(0) * M1[k](1, 0) * d2[k](0) + J_C(1) * M1[k](1, 1) * d2[k](0) +
                          J_C(2) * M2[k](0, 0) * d1[k](1) + J_C(3) * M2[k](0, 1) * d1[k](1));
            dF(4) -= s * (J_C(0) * M1[k](1, 0) * d2[k](1) + J_C(1) * M1[k](1, 1) * d2[k](1) +
                          J_C(2) * M2[k](1, 0) * d1[k](1) + J_C(3) * M2[k](1, 1) * d1[k](1));
            dF(5) -= s * (J_C(0) * M1[k](1, 0) * d2[k](2) + J_C(1) * M1[k](1, 1) * d2[k](2) +
                          J_C(2) * M2[k](2, 0) * d1[k](1) + J_C(3) * M2[k](2, 1) * d1[k](1));
            dF(6) -= s * (J_C(0) * M1[k](2, 0) * d2[k](0) + J_C(1) * M1[k](2, 1) * d2[k](0) +
                          J_C(2) * M2[k](0, 0) * d1[k](2) + J_C(3) * M2[k](0, 1) * d1[k](2));
            dF(7) -= s * (J_C(0) * M1[k](2, 0) * d2[k](1) + J_C(1) * M1[k](2, 1) * d2[k](1) +
                          J_C(2) * M2[k](1, 0) * d1[k](2) + J_C(3) * M2[k](1, 1) * d1[k](2));
            dF(8) -= s * (J_C(0) * M1[k](2, 0) * d2[k](2) + J_C(1) * M1[k](2, 1) * d2[k](2) +
                          J_C(2) * M2[k](2, 0) * d1[k](2) + J_C(3) * M2[k](2, 1) * d1[k](2));
            dF *= inv_nJ_C;

            // and then w.r.t. the pose parameters (rotation + tangent basis for translation)
            Eigen::Matrix<double, 1, Eigen::Dynamic> J(1, this->num_params);
            J.block<1, 3>(0, 0) = dF * dR;
            J.block<1, 2>(0, 3) = dF * dt;

            if (camera1_refine_idx.size() + camera2_refine_idx.size() > 0) {
                // Jacobian w.r.t. unprojected points
                Eigen::Matrix<double, 1, 3> J_d1, J_d2;
                J_d1 = (d2[k].transpose() * E -
                        C * inv_nJ_C * inv_nJ_C * (d1[k].transpose() * E.transpose() * M2[k] * M2[k].transpose() * E)) *
                       inv_nJ_C;
                J_d2 = (d1[k].transpose() * E.transpose() -
                        C * inv_nJ_C * inv_nJ_C * (d2[k].transpose() * E * M1[k] * M1[k].transpose() * E.transpose())) *
                       inv_nJ_C;

                // Jacobian w.r.t. inverse jacobians of unprojections
                Eigen::Matrix<double, 1, 3> J_M11, J_M12, J_M21, J_M22;
                J_M11 = -s * inv_nJ_C * M1[k].col(0).transpose() * E.transpose() * d2[k] * d2[k].transpose() * E;
                J_M12 = -s * inv_nJ_C * M1[k].col(1).transpose() * E.transpose() * d2[k] * d2[k].transpose() * E;
                J_M21 = -s * inv_nJ_C * M2[k].col(0).transpose() * E * d1[k] * d1[k].transpose() * E.transpose();
                J_M22 = -s * inv_nJ_C * M2[k].col(1).transpose() * E * d1[k] * d1[k].transpose() * E.transpose();

                // Since we don't have analytic second order mixed partial derivatives, we do a finite difference
                // approximation of the analytic jacobian w.r.t. the camera intrinsics
                const double eps = 1e-6;
                Eigen::Matrix<double, 3, Eigen::Dynamic> dxp, dp_e1, dp_e2;
                Eigen::Matrix<double, 3, 2> dummy0;
                Eigen::Vector3d dummy;
                Eigen::Vector2d x_e1, x_e2;

                // For first camera
                x_e1 << x1[k](0) + eps, x1[k](1);
                x_e2 << x1[k](0), x1[k](1) + eps;
                camera1.unproject_with_jac(x_e1, &dummy, &dummy0, &dp_e1);
                camera1.unproject_with_jac(x_e2, &dummy, &dummy0, &dp_e2);
                dp_e1 -= d1_p[k];
                dp_e1 /= eps;
                dp_e2 -= d1_p[k];
                dp_e2 /= eps;

                for (size_t i = 0; i < camera1_refine_idx.size(); ++i) {
                    J(0, 5 + i) = J_d1.dot(d1_p[k].col(camera1_refine_idx[i])) +
                                  J_M11.dot(dp_e1.col(camera1_refine_idx[i])) +
                                  J_M12.dot(dp_e2.col(camera1_refine_idx[i]));
                }

                // For second camera
                x_e1 << x2[k](0) + eps, x2[k](1);
                x_e2 << x2[k](0), x2[k](1) + eps;
                camera2.unproject_with_jac(x_e1, &dummy, nullptr, &dp_e1);
                camera2.unproject_with_jac(x_e2, &dummy, nullptr, &dp_e2);
                dp_e1 -= d2_p[k];
                dp_e1 /= eps;
                dp_e2 -= d2_p[k];
                dp_e2 /= eps;

                if (shared_intrinsics) {
                    for (size_t i = 0; i < camera1_refine_idx.size(); ++i) {
                        J(0, 5 + i) += J_d2.dot(d2_p[k].col(camera1_refine_idx[i])) +
                                       J_M21.dot(dp_e1.col(camera1_refine_idx[i])) +
                                       J_M22.dot(dp_e2.col(camera1_refine_idx[i]));
                    }
                } else {
                    for (size_t i = 0; i < camera2_refine_idx.size(); ++i) {
                        J(0, 5 + camera1_refine_idx.size() + i) = J_d2.dot(d2_p[k].col(camera2_refine_idx[i])) +
                                                                  J_M21.dot(dp_e1.col(camera2_refine_idx[i])) +
                                                                  J_M22.dot(dp_e2.col(camera2_refine_idx[i]));
                    }
                }
            }

            acc.add_jacobian(r, J, weights[k]);
        }
    }

    ImagePair step(const Eigen::VectorXd &dp, const ImagePair &pair) const {
        ImagePair image_pair_new;
        image_pair_new.camera1 = pair.camera1;
        image_pair_new.camera2 = pair.camera2;

        image_pair_new.pose.q = quat_step_post(pair.pose.q, dp.block<3, 1>(0, 0));
        image_pair_new.pose.t = pair.pose.t + tangent_basis * dp.block<2, 1>(3, 0);

        if (shared_intrinsics) {
            // We have shared intrinsics for both cameras
            for (size_t i = 0; i < camera1_refine_idx.size(); ++i) {
                image_pair_new.camera1.params[camera1_refine_idx[i]] += dp(5 + i);
            }
            image_pair_new.camera2 = image_pair_new.camera1;
        } else {
            // Update intrinsics for first camera
            for (size_t i = 0; i < camera1_refine_idx.size(); ++i) {
                image_pair_new.camera1.params[camera1_refine_idx[i]] += dp(5 + i);
            }
            // and second camera
            for (size_t i = 0; i < camera2_refine_idx.size(); ++i) {
                image_pair_new.camera2.params[camera2_refine_idx[i]] += dp(5 + camera1_refine_idx.size() + i);
            }
        }
        return image_pair_new;
    }

    typedef ImagePair param_t;
    const std::vector<Point2D> &x1;
    const std::vector<Point2D> &x2;
    const std::vector<size_t> camera1_refine_idx;
    const std::vector<size_t> camera2_refine_idx;
    const bool shared_intrinsics;
    const ResidualWeightVector &weights;
    Eigen::Matrix<double, 3, 2> tangent_basis;

    // Pre-allocated vectors for undistortion
    std::vector<Point3D> d1, d2;
    std::vector<Eigen::Matrix<double, 3, 2>> M1, M2;
    std::vector<Eigen::Matrix<double, 3, Eigen::Dynamic>> d1_p, d2_p;
};

// Minimize Sampson error with pinhole camera model for relative pose and one unknown focal length shared by both
// cameras.
template <typename ResidualWeightVector = UniformWeightVector, typename Accumulator = NormalAccumulator>
class SharedFocalRelativePoseRefiner : public RefinerBase<ImagePair, Accumulator> {
  public:
    SharedFocalRelativePoseRefiner(const std::vector<Point2D> &points2D_1, const std::vector<Point2D> &points2D_2,
                                   const ResidualWeightVector &w = ResidualWeightVector())
        : x1(points2D_1), x2(points2D_2), weights(w) {
        this->num_params = 6;
    }

    template <typename LossEval>
    double compute_residual_loop(const LossEval &loss_eval, const Eigen::Matrix3d &F) const {
        const double f00 = F(0, 0), f01 = F(0, 1), f02 = F(0, 2);
        const double f10 = F(1, 0), f11 = F(1, 1), f12 = F(1, 2);
        const double f20 = F(2, 0), f21 = F(2, 1), f22 = F(2, 2);
        const Point2D *x1_ptr = x1.data();
        const Point2D *x2_ptr = x2.data();
        const size_t n = x1.size();
        double res_sum = 0.0;
        for (size_t k = 0; k < n; ++k) {
            const double x1_0 = x1_ptr[k](0), x1_1 = x1_ptr[k](1);
            const double x2_0 = x2_ptr[k](0), x2_1 = x2_ptr[k](1);
            const double Fx1_0 = f00 * x1_0 + f01 * x1_1 + f02;
            const double Fx1_1 = f10 * x1_0 + f11 * x1_1 + f12;
            const double Fx1_2 = f20 * x1_0 + f21 * x1_1 + f22;
            const double C = x2_0 * Fx1_0 + x2_1 * Fx1_1 + Fx1_2;
            const double Ftx2_0 = f00 * x2_0 + f10 * x2_1 + f20;
            const double Ftx2_1 = f01 * x2_0 + f11 * x2_1 + f21;
            const double nJc_sq = Fx1_0 * Fx1_0 + Fx1_1 * Fx1_1 + Ftx2_0 * Ftx2_0 + Ftx2_1 * Ftx2_1;
            res_sum += weights[k] * loss_eval.loss_ratio(C * C, nJc_sq);
        }
        return res_sum;
    }

    template <typename LossEval>
    void compute_jacobian_loop(const LossEval &loss_eval, const Eigen::Matrix3d &E, const Eigen::Matrix3d &F,
                               const Eigen::Matrix3d &R, const Eigen::Matrix<double, 3, 2> &tb, const double focal,
                               LocalNormalBlock<6> &local) const {
        const double e00 = E(0, 0), e01 = E(0, 1), e02 = E(0, 2);
        const double e10 = E(1, 0), e11 = E(1, 1), e12 = E(1, 2);
        const double e20 = E(2, 0), e21 = E(2, 1), e22 = E(2, 2);
        const double f00 = F(0, 0), f01 = F(0, 1), f02 = F(0, 2);
        const double f10 = F(1, 0), f11 = F(1, 1), f12 = F(1, 2);
        const double f20 = F(2, 0), f21 = F(2, 1), f22 = F(2, 2);
        const double r00 = R(0, 0), r01 = R(0, 1), r02 = R(0, 2);
        const double r10 = R(1, 0), r11 = R(1, 1), r12 = R(1, 2);
        const double r20 = R(2, 0), r21 = R(2, 1), r22 = R(2, 2);
        const double v00 = tb(0, 0), v01 = tb(1, 0), v02 = tb(2, 0);
        const double v10 = tb(0, 1), v11 = tb(1, 1), v12 = tb(2, 1);
        const Point2D *x1_ptr = x1.data();
        const Point2D *x2_ptr = x2.data();
        const size_t n = x1.size();

        for (size_t k = 0; k < n; ++k) {
            const double x1_0 = x1_ptr[k](0), x1_1 = x1_ptr[k](1);
            const double x2_0 = x2_ptr[k](0), x2_1 = x2_ptr[k](1);
            const double Fx1_0 = f00 * x1_0 + f01 * x1_1 + f02;
            const double Fx1_1 = f10 * x1_0 + f11 * x1_1 + f12;
            const double Fx1_2 = f20 * x1_0 + f21 * x1_1 + f22;
            const double C = x2_0 * Fx1_0 + x2_1 * Fx1_1 + Fx1_2;
            const double Ftx2_0 = f00 * x2_0 + f10 * x2_1 + f20;
            const double Ftx2_1 = f01 * x2_0 + f11 * x2_1 + f21;
            const double nJc_sq = Fx1_0 * Fx1_0 + Fx1_1 * Fx1_1 + Ftx2_0 * Ftx2_0 + Ftx2_1 * Ftx2_1;

            if (loss_eval.is_outlier_ratio(C * C, nJc_sq)) {
                continue;
            }
            const double inv_nJc_sq = 1.0 / nJc_sq;
            const double s = C * inv_nJc_sq;
            const double r2 = C * s;
            const double weight = weights[k] * loss_eval.weight(r2);
            if (weight == 0.0) {
                continue;
            }

            const double u2_0 = x2_0 - s * Fx1_0;
            const double u2_1 = x2_1 - s * Fx1_1;
            const double u1_0 = -s * Ftx2_0;
            const double u1_1 = -s * Ftx2_1;

            const double Etx2s_2 = e02 * x2_0 + e12 * x2_1 + e22 * focal;
            const double Etu2s_0 = Ftx2_0 - s * (Fx1_0 * e00 + Fx1_1 * e10);
            const double Etu2s_1 = Ftx2_1 - s * (Fx1_0 * e01 + Fx1_1 * e11);
            const double Etu2s_2 = Etx2s_2 - s * (Fx1_0 * e02 + Fx1_1 * e12);

            const double Rx1s_0 = r00 * x1_0 + r01 * x1_1 + r02 * focal;
            const double Rx1s_1 = r10 * x1_0 + r11 * x1_1 + r12 * focal;
            const double Rx1s_2 = r20 * x1_0 + r21 * x1_1 + r22 * focal;
            const double Ru1_0 = r00 * u1_0 + r01 * u1_1;
            const double Ru1_1 = r10 * u1_0 + r11 * u1_1;
            const double Ru1_2 = r20 * u1_0 + r21 * u1_1;

            const double w0 = Rx1s_1 * focal - Rx1s_2 * u2_1 + Ru1_1 * focal - Ru1_2 * x2_1;
            const double w1 = Rx1s_2 * u2_0 - Rx1s_0 * focal + Ru1_2 * x2_0 - Ru1_0 * focal;
            const double w2 = Rx1s_0 * u2_1 - Rx1s_1 * u2_0 + Ru1_0 * x2_1 - Ru1_1 * x2_0;

            const double J_raw[6] = {x1_1 * Etu2s_2 - focal * Etu2s_1 + u1_1 * Etx2s_2,
                                     focal * Etu2s_0 - x1_0 * Etu2s_2 - u1_0 * Etx2s_2,
                                     x1_0 * Etu2s_1 - x1_1 * Etu2s_0,
                                     v00 * w0 + v01 * w1 + v02 * w2,
                                     v10 * w0 + v11 * w1 + v12 * w2,
                                     (x1_0 + u1_0) * e20 + (x1_1 + u1_1) * e21 + u2_0 * e02 + u2_1 * e12 +
                                         2.0 * focal * e22};
            local.add_1d_scaled(J_raw, weight * inv_nJc_sq, weight * s);
        }
    }

    double compute_residual(Accumulator &acc, const ImagePair &image_pair) {
        Eigen::Matrix3d E, F;
        essential_from_R_t(image_pair.pose.R(), image_pair.pose.t, &E);
        const double focal = image_pair.camera1.focal();
        Eigen::DiagonalMatrix<double, 3> K_inv(1.0, 1.0, focal);
        F = K_inv * E * K_inv;
        const size_t n = x1.size();

        if constexpr (std::is_same_v<Accumulator, NormalAccumulator>) {
            const double res_sum = detail::dispatch_robust_loss(
                acc.loss_fcn.get(), [&](const auto &loss_eval) { return compute_residual_loop(loss_eval, F); });
            acc.add_residual_sum(res_sum, n);
        } else {
            const double f00 = F(0, 0), f01 = F(0, 1), f02 = F(0, 2);
            const double f10 = F(1, 0), f11 = F(1, 1), f12 = F(1, 2);
            const double f20 = F(2, 0), f21 = F(2, 1), f22 = F(2, 2);
            for (size_t k = 0; k < n; ++k) {
                const double x1_0 = x1[k](0), x1_1 = x1[k](1);
                const double x2_0 = x2[k](0), x2_1 = x2[k](1);
                const double Fx1_0 = f00 * x1_0 + f01 * x1_1 + f02;
                const double Fx1_1 = f10 * x1_0 + f11 * x1_1 + f12;
                const double Fx1_2 = f20 * x1_0 + f21 * x1_1 + f22;
                const double C = x2_0 * Fx1_0 + x2_1 * Fx1_1 + Fx1_2;
                const double Ftx2_0 = f00 * x2_0 + f10 * x2_1 + f20;
                const double Ftx2_1 = f01 * x2_0 + f11 * x2_1 + f21;
                const double nJc_sq = Fx1_0 * Fx1_0 + Fx1_1 * Fx1_1 + Ftx2_0 * Ftx2_0 + Ftx2_1 * Ftx2_1;
                acc.add_residual(C / std::sqrt(nJc_sq), weights[k]);
            }
        }
        return acc.get_residual();
    }

    void compute_jacobian(Accumulator &acc, const ImagePair &image_pair) {
        setup_tangent_basis(image_pair.pose.t, tangent_basis);

        const Eigen::Matrix3d R = image_pair.pose.R();
        Eigen::Matrix3d E, F;
        essential_from_R_t(R, image_pair.pose.t, &E);
        const double focal = image_pair.camera1.focal();
        Eigen::DiagonalMatrix<double, 3> K_inv(1.0, 1.0, focal);
        F = K_inv * E * K_inv;

        if constexpr (std::is_same_v<Accumulator, NormalAccumulator>) {
            LocalNormalBlock<6> local;
            detail::dispatch_robust_loss(acc.loss_fcn.get(), [&](const auto &loss_eval) {
                compute_jacobian_loop(loss_eval, E, F, R, tangent_basis, focal, local);
            });
            local.flush_to(acc);
        } else {
            const double e00 = E(0, 0), e01 = E(0, 1), e02 = E(0, 2);
            const double e10 = E(1, 0), e11 = E(1, 1), e12 = E(1, 2);
            const double e20 = E(2, 0), e21 = E(2, 1), e22 = E(2, 2);
            const double f00 = F(0, 0), f01 = F(0, 1), f02 = F(0, 2);
            const double f10 = F(1, 0), f11 = F(1, 1), f12 = F(1, 2);
            const double f20 = F(2, 0), f21 = F(2, 1), f22 = F(2, 2);
            const double r00 = R(0, 0), r01 = R(0, 1), r02 = R(0, 2);
            const double r10 = R(1, 0), r11 = R(1, 1), r12 = R(1, 2);
            const double r20 = R(2, 0), r21 = R(2, 1), r22 = R(2, 2);
            const double v00 = tangent_basis(0, 0), v01 = tangent_basis(1, 0), v02 = tangent_basis(2, 0);
            const double v10 = tangent_basis(0, 1), v11 = tangent_basis(1, 1), v12 = tangent_basis(2, 1);
            const size_t n = x1.size();
            for (size_t k = 0; k < n; ++k) {
                const double x1_0 = x1[k](0), x1_1 = x1[k](1);
                const double x2_0 = x2[k](0), x2_1 = x2[k](1);
                const double Fx1_0 = f00 * x1_0 + f01 * x1_1 + f02;
                const double Fx1_1 = f10 * x1_0 + f11 * x1_1 + f12;
                const double Fx1_2 = f20 * x1_0 + f21 * x1_1 + f22;
                const double C = x2_0 * Fx1_0 + x2_1 * Fx1_1 + Fx1_2;
                const double Ftx2_0 = f00 * x2_0 + f10 * x2_1 + f20;
                const double Ftx2_1 = f01 * x2_0 + f11 * x2_1 + f21;
                const double nJc_sq = Fx1_0 * Fx1_0 + Fx1_1 * Fx1_1 + Ftx2_0 * Ftx2_0 + Ftx2_1 * Ftx2_1;
                const double inv_nJ_C = 1.0 / std::sqrt(nJc_sq);
                const double r = C * inv_nJ_C;
                const double s = r * inv_nJ_C;

                const double u2_0 = x2_0 - s * Fx1_0;
                const double u2_1 = x2_1 - s * Fx1_1;
                const double u1_0 = -s * Ftx2_0;
                const double u1_1 = -s * Ftx2_1;
                const double Etx2s_2 = e02 * x2_0 + e12 * x2_1 + e22 * focal;
                const double Etu2s_0 = Ftx2_0 - s * (Fx1_0 * e00 + Fx1_1 * e10);
                const double Etu2s_1 = Ftx2_1 - s * (Fx1_0 * e01 + Fx1_1 * e11);
                const double Etu2s_2 = Etx2s_2 - s * (Fx1_0 * e02 + Fx1_1 * e12);
                const double Rx1s_0 = r00 * x1_0 + r01 * x1_1 + r02 * focal;
                const double Rx1s_1 = r10 * x1_0 + r11 * x1_1 + r12 * focal;
                const double Rx1s_2 = r20 * x1_0 + r21 * x1_1 + r22 * focal;
                const double Ru1_0 = r00 * u1_0 + r01 * u1_1;
                const double Ru1_1 = r10 * u1_0 + r11 * u1_1;
                const double Ru1_2 = r20 * u1_0 + r21 * u1_1;
                const double w0 = Rx1s_1 * focal - Rx1s_2 * u2_1 + Ru1_1 * focal - Ru1_2 * x2_1;
                const double w1 = Rx1s_2 * u2_0 - Rx1s_0 * focal + Ru1_2 * x2_0 - Ru1_0 * focal;
                const double w2 = Rx1s_0 * u2_1 - Rx1s_1 * u2_0 + Ru1_0 * x2_1 - Ru1_1 * x2_0;

                Eigen::Matrix<double, 1, 6> J;
                J(0) = (x1_1 * Etu2s_2 - focal * Etu2s_1 + u1_1 * Etx2s_2) * inv_nJ_C;
                J(1) = (focal * Etu2s_0 - x1_0 * Etu2s_2 - u1_0 * Etx2s_2) * inv_nJ_C;
                J(2) = (x1_0 * Etu2s_1 - x1_1 * Etu2s_0) * inv_nJ_C;
                J(3) = (v00 * w0 + v01 * w1 + v02 * w2) * inv_nJ_C;
                J(4) = (v10 * w0 + v11 * w1 + v12 * w2) * inv_nJ_C;
                J(5) = ((x1_0 + u1_0) * e20 + (x1_1 + u1_1) * e21 + u2_0 * e02 + u2_1 * e12 + 2.0 * focal * e22) *
                       inv_nJ_C;
                acc.add_jacobian(r, J, weights[k]);
            }
        }
    }

    ImagePair step(const Eigen::VectorXd &dp, const ImagePair &image_pair) const {
        CameraPose new_pose;
        new_pose.q = quat_step_post(image_pair.pose.q, dp.block<3, 1>(0, 0));
        new_pose.t = image_pair.pose.t + tangent_basis * dp.block<2, 1>(3, 0);

        Camera new_camera = Camera("SIMPLE_PINHOLE", {image_pair.camera1.focal() + dp(5), 0, 0}, -1, -1);

        return ImagePair(new_pose, new_camera, new_camera);
    }

    typedef ImagePair param_t;
    const std::vector<Point2D> &x1;
    const std::vector<Point2D> &x2;
    const ResidualWeightVector &weights;
    Eigen::Matrix<double, 3, 2> tangent_basis;
};

// Minimize Sampson error with pinhole camera model for relative pose and two unknown focal lenghts different for each
// camera.
template <typename ResidualWeightVector = UniformWeightVector, typename Accumulator = NormalAccumulator>
class VaryingFocalRelativePoseRefiner : public RefinerBase<ImagePair, Accumulator> {
  public:
    VaryingFocalRelativePoseRefiner(const std::vector<Point2D> &points2D_1, const std::vector<Point2D> &points2D_2,
                                    const ResidualWeightVector &w = ResidualWeightVector())
        : x1(points2D_1), x2(points2D_2), weights(w) {
        this->num_params = 7;
    }

    template <typename LossEval>
    double compute_residual_loop(const LossEval &loss_eval, const Eigen::Matrix3d &F) const {
        const double f00 = F(0, 0), f01 = F(0, 1), f02 = F(0, 2);
        const double f10 = F(1, 0), f11 = F(1, 1), f12 = F(1, 2);
        const double f20 = F(2, 0), f21 = F(2, 1), f22 = F(2, 2);
        const Point2D *x1_ptr = x1.data();
        const Point2D *x2_ptr = x2.data();
        const size_t n = x1.size();
        double res_sum = 0.0;
        for (size_t k = 0; k < n; ++k) {
            const double x1_0 = x1_ptr[k](0), x1_1 = x1_ptr[k](1);
            const double x2_0 = x2_ptr[k](0), x2_1 = x2_ptr[k](1);
            const double Fx1_0 = f00 * x1_0 + f01 * x1_1 + f02;
            const double Fx1_1 = f10 * x1_0 + f11 * x1_1 + f12;
            const double Fx1_2 = f20 * x1_0 + f21 * x1_1 + f22;
            const double C = x2_0 * Fx1_0 + x2_1 * Fx1_1 + Fx1_2;
            const double Ftx2_0 = f00 * x2_0 + f10 * x2_1 + f20;
            const double Ftx2_1 = f01 * x2_0 + f11 * x2_1 + f21;
            const double nJc_sq = Fx1_0 * Fx1_0 + Fx1_1 * Fx1_1 + Ftx2_0 * Ftx2_0 + Ftx2_1 * Ftx2_1;
            res_sum += weights[k] * loss_eval.loss_ratio(C * C, nJc_sq);
        }
        return res_sum;
    }

    template <typename LossEval>
    void compute_jacobian_loop(const LossEval &loss_eval, const Eigen::Matrix3d &E, const Eigen::Matrix3d &F,
                               const Eigen::Matrix3d &R, const Eigen::Matrix<double, 3, 2> &tb, const double f1,
                               const double f2, LocalNormalBlock<7> &local) const {
        const double e00 = E(0, 0), e01 = E(0, 1), e02 = E(0, 2);
        const double e10 = E(1, 0), e11 = E(1, 1), e12 = E(1, 2);
        const double e20 = E(2, 0), e21 = E(2, 1), e22 = E(2, 2);
        const double f00 = F(0, 0), f01 = F(0, 1), f02 = F(0, 2);
        const double f10 = F(1, 0), f11 = F(1, 1), f12 = F(1, 2);
        const double f20 = F(2, 0), f21 = F(2, 1), f22 = F(2, 2);
        const double r00 = R(0, 0), r01 = R(0, 1), r02 = R(0, 2);
        const double r10 = R(1, 0), r11 = R(1, 1), r12 = R(1, 2);
        const double r20 = R(2, 0), r21 = R(2, 1), r22 = R(2, 2);
        const double v00 = tb(0, 0), v01 = tb(1, 0), v02 = tb(2, 0);
        const double v10 = tb(0, 1), v11 = tb(1, 1), v12 = tb(2, 1);
        const Point2D *x1_ptr = x1.data();
        const Point2D *x2_ptr = x2.data();
        const size_t n = x1.size();

        for (size_t k = 0; k < n; ++k) {
            const double x1_0 = x1_ptr[k](0), x1_1 = x1_ptr[k](1);
            const double x2_0 = x2_ptr[k](0), x2_1 = x2_ptr[k](1);
            const double Fx1_0 = f00 * x1_0 + f01 * x1_1 + f02;
            const double Fx1_1 = f10 * x1_0 + f11 * x1_1 + f12;
            const double Fx1_2 = f20 * x1_0 + f21 * x1_1 + f22;
            const double C = x2_0 * Fx1_0 + x2_1 * Fx1_1 + Fx1_2;
            const double Ftx2_0 = f00 * x2_0 + f10 * x2_1 + f20;
            const double Ftx2_1 = f01 * x2_0 + f11 * x2_1 + f21;
            const double nJc_sq = Fx1_0 * Fx1_0 + Fx1_1 * Fx1_1 + Ftx2_0 * Ftx2_0 + Ftx2_1 * Ftx2_1;

            if (loss_eval.is_outlier_ratio(C * C, nJc_sq)) {
                continue;
            }
            const double inv_nJc_sq = 1.0 / nJc_sq;
            const double s = C * inv_nJc_sq;
            const double r2 = C * s;
            const double weight = weights[k] * loss_eval.weight(r2);
            if (weight == 0.0) {
                continue;
            }

            const double u2_0 = x2_0 - s * Fx1_0;
            const double u2_1 = x2_1 - s * Fx1_1;
            const double u1_0 = -s * Ftx2_0;
            const double u1_1 = -s * Ftx2_1;

            const double Etx2s_2 = e02 * x2_0 + e12 * x2_1 + e22 * f2;
            const double Etu2s_0 = Ftx2_0 - s * (Fx1_0 * e00 + Fx1_1 * e10);
            const double Etu2s_1 = Ftx2_1 - s * (Fx1_0 * e01 + Fx1_1 * e11);
            const double Etu2s_2 = Etx2s_2 - s * (Fx1_0 * e02 + Fx1_1 * e12);

            const double Rx1s_0 = r00 * x1_0 + r01 * x1_1 + r02 * f1;
            const double Rx1s_1 = r10 * x1_0 + r11 * x1_1 + r12 * f1;
            const double Rx1s_2 = r20 * x1_0 + r21 * x1_1 + r22 * f1;
            const double Ru1_0 = r00 * u1_0 + r01 * u1_1;
            const double Ru1_1 = r10 * u1_0 + r11 * u1_1;
            const double Ru1_2 = r20 * u1_0 + r21 * u1_1;

            const double w0 = Rx1s_1 * f2 - Rx1s_2 * u2_1 + Ru1_1 * f2 - Ru1_2 * x2_1;
            const double w1 = Rx1s_2 * u2_0 - Rx1s_0 * f2 + Ru1_2 * x2_0 - Ru1_0 * f2;
            const double w2 = Rx1s_0 * u2_1 - Rx1s_1 * u2_0 + Ru1_0 * x2_1 - Ru1_1 * x2_0;

            const double J_raw[7] = {x1_1 * Etu2s_2 - f1 * Etu2s_1 + u1_1 * Etx2s_2,
                                     f1 * Etu2s_0 - x1_0 * Etu2s_2 - u1_0 * Etx2s_2,
                                     x1_0 * Etu2s_1 - x1_1 * Etu2s_0,
                                     v00 * w0 + v01 * w1 + v02 * w2,
                                     v10 * w0 + v11 * w1 + v12 * w2,
                                     u2_0 * e02 + u2_1 * e12 + e22 * f2,
                                     (x1_0 + u1_0) * e20 + (x1_1 + u1_1) * e21 + e22 * f1};
            local.add_1d_scaled(J_raw, weight * inv_nJc_sq, weight * s);
        }
    }

    double compute_residual(Accumulator &acc, const ImagePair &image_pair) {
        Eigen::Matrix3d E, F;
        essential_from_R_t(image_pair.pose.R(), image_pair.pose.t, &E);
        Eigen::DiagonalMatrix<double, 3> K1_inv(1.0, 1.0, image_pair.camera1.focal());
        Eigen::DiagonalMatrix<double, 3> K2_inv(1.0, 1.0, image_pair.camera2.focal());
        F = K2_inv * E * K1_inv;
        const size_t n = x1.size();

        if constexpr (std::is_same_v<Accumulator, NormalAccumulator>) {
            const double res_sum = detail::dispatch_robust_loss(
                acc.loss_fcn.get(), [&](const auto &loss_eval) { return compute_residual_loop(loss_eval, F); });
            acc.add_residual_sum(res_sum, n);
        } else {
            const double f00 = F(0, 0), f01 = F(0, 1), f02 = F(0, 2);
            const double f10 = F(1, 0), f11 = F(1, 1), f12 = F(1, 2);
            const double f20 = F(2, 0), f21 = F(2, 1), f22 = F(2, 2);
            for (size_t k = 0; k < n; ++k) {
                const double x1_0 = x1[k](0), x1_1 = x1[k](1);
                const double x2_0 = x2[k](0), x2_1 = x2[k](1);
                const double Fx1_0 = f00 * x1_0 + f01 * x1_1 + f02;
                const double Fx1_1 = f10 * x1_0 + f11 * x1_1 + f12;
                const double Fx1_2 = f20 * x1_0 + f21 * x1_1 + f22;
                const double C = x2_0 * Fx1_0 + x2_1 * Fx1_1 + Fx1_2;
                const double Ftx2_0 = f00 * x2_0 + f10 * x2_1 + f20;
                const double Ftx2_1 = f01 * x2_0 + f11 * x2_1 + f21;
                const double nJc_sq = Fx1_0 * Fx1_0 + Fx1_1 * Fx1_1 + Ftx2_0 * Ftx2_0 + Ftx2_1 * Ftx2_1;
                acc.add_residual(C / std::sqrt(nJc_sq), weights[k]);
            }
        }
        return acc.get_residual();
    }

    void compute_jacobian(Accumulator &acc, const ImagePair &image_pair) {
        setup_tangent_basis(image_pair.pose.t, tangent_basis);

        const Eigen::Matrix3d R = image_pair.pose.R();
        Eigen::Matrix3d E, F;
        essential_from_R_t(R, image_pair.pose.t, &E);
        const double f1 = image_pair.camera1.focal();
        const double f2 = image_pair.camera2.focal();
        Eigen::DiagonalMatrix<double, 3> K1_inv(1.0, 1.0, f1);
        Eigen::DiagonalMatrix<double, 3> K2_inv(1.0, 1.0, f2);
        F = K2_inv * E * K1_inv;

        if constexpr (std::is_same_v<Accumulator, NormalAccumulator>) {
            LocalNormalBlock<7> local;
            detail::dispatch_robust_loss(acc.loss_fcn.get(), [&](const auto &loss_eval) {
                compute_jacobian_loop(loss_eval, E, F, R, tangent_basis, f1, f2, local);
            });
            local.flush_to(acc);
        } else {
            const double e00 = E(0, 0), e01 = E(0, 1), e02 = E(0, 2);
            const double e10 = E(1, 0), e11 = E(1, 1), e12 = E(1, 2);
            const double e20 = E(2, 0), e21 = E(2, 1), e22 = E(2, 2);
            const double f00 = F(0, 0), f01 = F(0, 1), f02 = F(0, 2);
            const double f10 = F(1, 0), f11 = F(1, 1), f12 = F(1, 2);
            const double f20 = F(2, 0), f21 = F(2, 1), f22 = F(2, 2);
            const double r00 = R(0, 0), r01 = R(0, 1), r02 = R(0, 2);
            const double r10 = R(1, 0), r11 = R(1, 1), r12 = R(1, 2);
            const double r20 = R(2, 0), r21 = R(2, 1), r22 = R(2, 2);
            const double v00 = tangent_basis(0, 0), v01 = tangent_basis(1, 0), v02 = tangent_basis(2, 0);
            const double v10 = tangent_basis(0, 1), v11 = tangent_basis(1, 1), v12 = tangent_basis(2, 1);
            const size_t n = x1.size();
            for (size_t k = 0; k < n; ++k) {
                const double x1_0 = x1[k](0), x1_1 = x1[k](1);
                const double x2_0 = x2[k](0), x2_1 = x2[k](1);
                const double Fx1_0 = f00 * x1_0 + f01 * x1_1 + f02;
                const double Fx1_1 = f10 * x1_0 + f11 * x1_1 + f12;
                const double Fx1_2 = f20 * x1_0 + f21 * x1_1 + f22;
                const double C = x2_0 * Fx1_0 + x2_1 * Fx1_1 + Fx1_2;
                const double Ftx2_0 = f00 * x2_0 + f10 * x2_1 + f20;
                const double Ftx2_1 = f01 * x2_0 + f11 * x2_1 + f21;
                const double nJc_sq = Fx1_0 * Fx1_0 + Fx1_1 * Fx1_1 + Ftx2_0 * Ftx2_0 + Ftx2_1 * Ftx2_1;
                const double inv_nJ_C = 1.0 / std::sqrt(nJc_sq);
                const double r = C * inv_nJ_C;
                const double s = r * inv_nJ_C;

                const double u2_0 = x2_0 - s * Fx1_0;
                const double u2_1 = x2_1 - s * Fx1_1;
                const double u1_0 = -s * Ftx2_0;
                const double u1_1 = -s * Ftx2_1;
                const double Etx2s_2 = e02 * x2_0 + e12 * x2_1 + e22 * f2;
                const double Etu2s_0 = Ftx2_0 - s * (Fx1_0 * e00 + Fx1_1 * e10);
                const double Etu2s_1 = Ftx2_1 - s * (Fx1_0 * e01 + Fx1_1 * e11);
                const double Etu2s_2 = Etx2s_2 - s * (Fx1_0 * e02 + Fx1_1 * e12);
                const double Rx1s_0 = r00 * x1_0 + r01 * x1_1 + r02 * f1;
                const double Rx1s_1 = r10 * x1_0 + r11 * x1_1 + r12 * f1;
                const double Rx1s_2 = r20 * x1_0 + r21 * x1_1 + r22 * f1;
                const double Ru1_0 = r00 * u1_0 + r01 * u1_1;
                const double Ru1_1 = r10 * u1_0 + r11 * u1_1;
                const double Ru1_2 = r20 * u1_0 + r21 * u1_1;
                const double w0 = Rx1s_1 * f2 - Rx1s_2 * u2_1 + Ru1_1 * f2 - Ru1_2 * x2_1;
                const double w1 = Rx1s_2 * u2_0 - Rx1s_0 * f2 + Ru1_2 * x2_0 - Ru1_0 * f2;
                const double w2 = Rx1s_0 * u2_1 - Rx1s_1 * u2_0 + Ru1_0 * x2_1 - Ru1_1 * x2_0;

                Eigen::Matrix<double, 1, 7> J;
                J(0) = (x1_1 * Etu2s_2 - f1 * Etu2s_1 + u1_1 * Etx2s_2) * inv_nJ_C;
                J(1) = (f1 * Etu2s_0 - x1_0 * Etu2s_2 - u1_0 * Etx2s_2) * inv_nJ_C;
                J(2) = (x1_0 * Etu2s_1 - x1_1 * Etu2s_0) * inv_nJ_C;
                J(3) = (v00 * w0 + v01 * w1 + v02 * w2) * inv_nJ_C;
                J(4) = (v10 * w0 + v11 * w1 + v12 * w2) * inv_nJ_C;
                J(5) = (u2_0 * e02 + u2_1 * e12 + e22 * f2) * inv_nJ_C;
                J(6) = ((x1_0 + u1_0) * e20 + (x1_1 + u1_1) * e21 + e22 * f1) * inv_nJ_C;
                acc.add_jacobian(r, J, weights[k]);
            }
        }
    }

    ImagePair step(const Eigen::VectorXd &dp, const ImagePair &image_pair) const {
        CameraPose new_pose;
        new_pose.q = quat_step_post(image_pair.pose.q, dp.block<3, 1>(0, 0));
        new_pose.t = image_pair.pose.t + tangent_basis * dp.block<2, 1>(3, 0);

        Camera new_camera1 = Camera("SIMPLE_PINHOLE", {image_pair.camera1.focal() + dp(5), 0, 0}, -1, -1);
        Camera new_camera2 = Camera("SIMPLE_PINHOLE", {image_pair.camera2.focal() + dp(6), 0, 0}, -1, -1);

        return ImagePair(new_pose, new_camera1, new_camera2);
    }

    typedef ImagePair param_t;
    const std::vector<Point2D> &x1;
    const std::vector<Point2D> &x2;
    const ResidualWeightVector &weights;
    Eigen::Matrix<double, 3, 2> tangent_basis;
};

} // namespace poselib

#endif