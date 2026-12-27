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

#ifndef POSELIB_ABSOLUTE_H_
#define POSELIB_ABSOLUTE_H_

#include "../../camera_pose.h"
#include "../../types.h"
#include "optim_utils.h"
#include "refiner_base.h"

#include <type_traits>

namespace poselib {

namespace detail {

// Inline camera projection helpers for the most common models in AbsolutePoseRefiner.
// Falls back to CameraModel::project / project_with_jac for all other models.
template <typename CameraModel> struct InlineCameraProjector {
    static constexpr bool is_inline = false;
};

template <> struct InlineCameraProjector<NullCameraModel> {
    static constexpr bool is_inline = true;
    explicit InlineCameraProjector(const std::vector<double> &) {}
    inline void project(double z0, double z1, double inv_z, double &xp0, double &xp1) const {
        xp0 = z0 * inv_z;
        xp1 = z1 * inv_z;
    }
    inline void project_and_dZ(double z0, double z1, double inv_z, const double (&R)[9], double &xp0, double &xp1,
                               double (&dZ0)[3], double (&dZ1)[3]) const {
        xp0 = z0 * inv_z;
        xp1 = z1 * inv_z;
        dZ0[0] = (R[0] - xp0 * R[2]) * inv_z;
        dZ0[1] = (R[3] - xp0 * R[5]) * inv_z;
        dZ0[2] = (R[6] - xp0 * R[8]) * inv_z;
        dZ1[0] = (R[1] - xp1 * R[2]) * inv_z;
        dZ1[1] = (R[4] - xp1 * R[5]) * inv_z;
        dZ1[2] = (R[7] - xp1 * R[8]) * inv_z;
    }
    inline void dZ_from_proj(double xp0, double xp1, double inv_z, const double (&R)[9], double (&dZ0)[3],
                             double (&dZ1)[3]) const {
        dZ0[0] = (R[0] - xp0 * R[2]) * inv_z;
        dZ0[1] = (R[3] - xp0 * R[5]) * inv_z;
        dZ0[2] = (R[6] - xp0 * R[8]) * inv_z;
        dZ1[0] = (R[1] - xp1 * R[2]) * inv_z;
        dZ1[1] = (R[4] - xp1 * R[5]) * inv_z;
        dZ1[2] = (R[7] - xp1 * R[8]) * inv_z;
    }
};

template <> struct InlineCameraProjector<SimplePinholeCameraModel> {
    static constexpr bool is_inline = true;
    double f, cx, cy;
    explicit InlineCameraProjector(const std::vector<double> &p) : f(p[0]), cx(p[1]), cy(p[2]) {}
    inline void project(double z0, double z1, double inv_z, double &xp0, double &xp1) const {
        xp0 = f * z0 * inv_z + cx;
        xp1 = f * z1 * inv_z + cy;
    }
    inline void dZ_from_proj(double xp0, double xp1, double inv_z, const double (&R)[9], double (&dZ0)[3],
                             double (&dZ1)[3]) const {
        const double px = xp0 - cx;
        const double py = xp1 - cy;
        dZ0[0] = (f * R[0] - px * R[2]) * inv_z;
        dZ0[1] = (f * R[3] - px * R[5]) * inv_z;
        dZ0[2] = (f * R[6] - px * R[8]) * inv_z;
        dZ1[0] = (f * R[1] - py * R[2]) * inv_z;
        dZ1[1] = (f * R[4] - py * R[5]) * inv_z;
        dZ1[2] = (f * R[7] - py * R[8]) * inv_z;
    }
};

template <> struct InlineCameraProjector<PinholeCameraModel> {
    static constexpr bool is_inline = true;
    double fx, fy, cx, cy;
    explicit InlineCameraProjector(const std::vector<double> &p) : fx(p[0]), fy(p[1]), cx(p[2]), cy(p[3]) {}
    inline void project(double z0, double z1, double inv_z, double &xp0, double &xp1) const {
        xp0 = fx * z0 * inv_z + cx;
        xp1 = fy * z1 * inv_z + cy;
    }
    inline void dZ_from_proj(double xp0, double xp1, double inv_z, const double (&R)[9], double (&dZ0)[3],
                             double (&dZ1)[3]) const {
        const double px = xp0 - cx;
        const double py = xp1 - cy;
        dZ0[0] = (fx * R[0] - px * R[2]) * inv_z;
        dZ0[1] = (fx * R[3] - px * R[5]) * inv_z;
        dZ0[2] = (fx * R[6] - px * R[8]) * inv_z;
        dZ1[0] = (fy * R[1] - py * R[2]) * inv_z;
        dZ1[1] = (fy * R[4] - py * R[5]) * inv_z;
        dZ1[2] = (fy * R[7] - py * R[8]) * inv_z;
    }
};

template <> struct InlineCameraProjector<SimpleRadialCameraModel> {
    static constexpr bool is_inline = true;
    double f, cx, cy, k1;
    explicit InlineCameraProjector(const std::vector<double> &p) : f(p[0]), cx(p[1]), cy(p[2]), k1(p[3]) {}
    inline void project(double z0, double z1, double inv_z, double &xp0, double &xp1) const {
        const double px = z0 * inv_z;
        const double py = z1 * inv_z;
        const double alpha = 1.0 + k1 * (px * px + py * py);
        xp0 = f * alpha * px + cx;
        xp1 = f * alpha * py + cy;
    }
    inline void dZ_from_z(double z0, double z1, double inv_z, const double (&R)[9], double (&dZ0)[3],
                          double (&dZ1)[3]) const {
        const double px = z0 * inv_z;
        const double py = z1 * inv_z;
        const double r2 = px * px + py * py;
        const double alpha = 1.0 + k1 * r2;
        const double f_inv_z = f * inv_z;
        const double jp00 = (2.0 * k1 * px * px + alpha) * f_inv_z;
        const double jp01 = (2.0 * k1 * px * py) * f_inv_z;
        const double jp11 = (2.0 * k1 * py * py + alpha) * f_inv_z;
        const double jp02 = -(jp00 * px + jp01 * py);
        const double jp12 = -(jp01 * px + jp11 * py);
        dZ0[0] = jp00 * R[0] + jp01 * R[1] + jp02 * R[2];
        dZ0[1] = jp00 * R[3] + jp01 * R[4] + jp02 * R[5];
        dZ0[2] = jp00 * R[6] + jp01 * R[7] + jp02 * R[8];
        dZ1[0] = jp01 * R[0] + jp11 * R[1] + jp12 * R[2];
        dZ1[1] = jp01 * R[3] + jp11 * R[4] + jp12 * R[5];
        dZ1[2] = jp01 * R[6] + jp11 * R[7] + jp12 * R[8];
    }
};

template <> struct InlineCameraProjector<RadialCameraModel> {
    static constexpr bool is_inline = true;
    double f, cx, cy, k1, k2;
    explicit InlineCameraProjector(const std::vector<double> &p) : f(p[0]), cx(p[1]), cy(p[2]), k1(p[3]), k2(p[4]) {}
    inline void project(double z0, double z1, double inv_z, double &xp0, double &xp1) const {
        const double px = z0 * inv_z;
        const double py = z1 * inv_z;
        const double r2 = px * px + py * py;
        const double alpha = 1.0 + k1 * r2 + k2 * r2 * r2;
        xp0 = f * alpha * px + cx;
        xp1 = f * alpha * py + cy;
    }
    inline void dZ_from_z(double z0, double z1, double inv_z, const double (&R)[9], double (&dZ0)[3],
                          double (&dZ1)[3]) const {
        const double px = z0 * inv_z;
        const double py = z1 * inv_z;
        const double r2 = px * px + py * py;
        const double alpha = 1.0 + k1 * r2 + k2 * r2 * r2;
        const double alphap = 2.0 * k1 + 4.0 * k2 * r2;
        const double f_inv_z = f * inv_z;
        const double jp00 = (alphap * px * px + alpha) * f_inv_z;
        const double jp01 = (alphap * px * py) * f_inv_z;
        const double jp11 = (alphap * py * py + alpha) * f_inv_z;
        const double jp02 = -(jp00 * px + jp01 * py);
        const double jp12 = -(jp01 * px + jp11 * py);
        dZ0[0] = jp00 * R[0] + jp01 * R[1] + jp02 * R[2];
        dZ0[1] = jp00 * R[3] + jp01 * R[4] + jp02 * R[5];
        dZ0[2] = jp00 * R[6] + jp01 * R[7] + jp02 * R[8];
        dZ1[0] = jp01 * R[0] + jp11 * R[1] + jp12 * R[2];
        dZ1[1] = jp01 * R[3] + jp11 * R[4] + jp12 * R[5];
        dZ1[2] = jp01 * R[6] + jp11 * R[7] + jp12 * R[8];
    }
};

} // namespace detail

template <typename ResidualWeightVector = UniformWeightVector, typename Accumulator = NormalAccumulator>
class AbsolutePoseRefiner : public RefinerBase<Image, Accumulator> {
  public:
    AbsolutePoseRefiner(const std::vector<Point2D> &points2D, const std::vector<Point3D> &points3D,
                        const std::vector<size_t> &cam_ref_idx = {},
                        const ResidualWeightVector &w = ResidualWeightVector())
        : x(points2D), X(points3D), camera_refine_idx(cam_ref_idx), weights(w) {
        this->num_params = 6 + cam_ref_idx.size();
    }

    template <typename CameraModel, typename LossEval>
    void compute_residual_inline_loop(const LossEval &loss_eval, const Eigen::Matrix3d &R, const Eigen::Vector3d &t,
                                      const detail::InlineCameraProjector<CameraModel> &proj, double &res_sum,
                                      size_t &count) const {
        const double r00 = R(0, 0), r10 = R(1, 0), r20 = R(2, 0);
        const double r01 = R(0, 1), r11 = R(1, 1), r21 = R(2, 1);
        const double r02 = R(0, 2), r12 = R(1, 2), r22 = R(2, 2);
        const double t0 = t(0), t1 = t(1), t2 = t(2);
        const Point2D *x_ptr = x.data();
        const Point3D *X_ptr = X.data();
        const size_t n = x.size();
        double sum = 0.0;
        size_t cnt = 0;
        for (size_t i = 0; i < n; ++i) {
            const double X0 = X_ptr[i](0), X1 = X_ptr[i](1), X2 = X_ptr[i](2);
            const double z2 = r20 * X0 + r21 * X1 + r22 * X2 + t2;
            if (z2 < 0.0) {
                continue;
            }
            const double z0 = r00 * X0 + r01 * X1 + r02 * X2 + t0;
            const double z1 = r10 * X0 + r11 * X1 + r12 * X2 + t1;
            const double inv_z = 1.0 / z2;
            double xp0, xp1;
            proj.project(z0, z1, inv_z, xp0, xp1);
            const double r0 = xp0 - x_ptr[i](0);
            const double r1 = xp1 - x_ptr[i](1);
            sum += weights[i] * loss_eval.loss(r0 * r0 + r1 * r1);
            ++cnt;
        }
        res_sum = sum;
        count = cnt;
    }

    template <typename CameraModel> double compute_residual_impl(Accumulator &acc, const Image &image) {
        const CameraPose &pose = image.pose;
        const Camera &camera = image.camera;
        const Eigen::Matrix3d R = pose.R();
        const Eigen::Vector3d &t = pose.t;
        const size_t n = x.size();
        if constexpr (std::is_same_v<Accumulator, NormalAccumulator> &&
                      detail::InlineCameraProjector<CameraModel>::is_inline) {
            const detail::InlineCameraProjector<CameraModel> proj(camera.params);
            double res_sum = 0.0;
            size_t count = 0;
            detail::dispatch_robust_loss(acc.loss_fcn.get(), [&](const auto &loss_eval) {
                compute_residual_inline_loop<CameraModel>(loss_eval, R, t, proj, res_sum, count);
            });
            acc.add_residual_sum(res_sum, count);
        } else {
            for (size_t i = 0; i < n; ++i) {
                const Eigen::Vector3d Z = R * X[i] + t;
                // Note this assumes points that are behind the camera will stay behind the camera
                // during the optimization
                if (Z(2) < 0)
                    continue;
                Eigen::Vector2d xp;
                CameraModel::project(camera.params, Z, &xp);
                const Eigen::Vector2d res = xp - x[i];
                acc.add_residual(res, weights[i]);
            }
        }
        return acc.get_residual();
    }

    double compute_residual(Accumulator &acc, const Image &image) {
        switch (image.camera.model_id) {
#define SWITCH_CAMERA_MODEL_CASE(Model)                                                                                \
    case Model::model_id: {                                                                                            \
        return compute_residual_impl<Model>(acc, image);                                                               \
    }
            SWITCH_CAMERA_MODELS
#undef SWITCH_CAMERA_MODEL_CASE
        }
        return std::numeric_limits<double>::max();
    }

    template <typename CameraModel, typename LossEval>
    void compute_jacobian_inline_6_loop(const LossEval &loss_eval, const Eigen::Matrix3d &R, const Eigen::Vector3d &t,
                                        const detail::InlineCameraProjector<CameraModel> &proj,
                                        LocalNormalBlock<6> &local) const {
        const double Rm[9] = {R(0, 0), R(1, 0), R(2, 0), R(0, 1), R(1, 1), R(2, 1), R(0, 2), R(1, 2), R(2, 2)};
        const double t0 = t(0), t1 = t(1), t2 = t(2);
        const Point2D *x_ptr = x.data();
        const Point3D *X_ptr = X.data();
        const size_t n = x.size();

        for (size_t i = 0; i < n; ++i) {
            const double X0 = X_ptr[i](0), X1 = X_ptr[i](1), X2 = X_ptr[i](2);
            const double z2 = Rm[2] * X0 + Rm[5] * X1 + Rm[8] * X2 + t2;
            if (z2 < 0.0) {
                continue;
            }
            const double z0 = Rm[0] * X0 + Rm[3] * X1 + Rm[6] * X2 + t0;
            const double z1 = Rm[1] * X0 + Rm[4] * X1 + Rm[7] * X2 + t1;
            const double inv_z = 1.0 / z2;
            double xp0, xp1;
            proj.project(z0, z1, inv_z, xp0, xp1);
            const double r0 = xp0 - x_ptr[i](0);
            const double r1 = xp1 - x_ptr[i](1);
            const double weight = weights[i] * loss_eval.weight(r0 * r0 + r1 * r1);
            if (weight == 0.0) {
                continue;
            }

            double dZ0[3], dZ1[3];
            if constexpr (std::is_same_v<CameraModel, SimpleRadialCameraModel> ||
                          std::is_same_v<CameraModel, RadialCameraModel>) {
                proj.dZ_from_z(z0, z1, inv_z, Rm, dZ0, dZ1);
            } else {
                proj.dZ_from_proj(xp0, xp1, inv_z, Rm, dZ0, dZ1);
            }

            const double J0[6] = {-X2 * dZ0[1] + X1 * dZ0[2],
                                  X2 * dZ0[0] - X0 * dZ0[2],
                                  -X1 * dZ0[0] + X0 * dZ0[1],
                                  dZ0[0],
                                  dZ0[1],
                                  dZ0[2]};
            const double J1[6] = {-X2 * dZ1[1] + X1 * dZ1[2],
                                  X2 * dZ1[0] - X0 * dZ1[2],
                                  -X1 * dZ1[0] + X0 * dZ1[1],
                                  dZ1[0],
                                  dZ1[1],
                                  dZ1[2]};
            local.add_2d(r0, r1, J0, J1, weight);
        }
    }

    template <typename CameraModel, int JacDim> void compute_jacobian_impl(Accumulator &acc, const Image &image) {
        const CameraPose &pose = image.pose;
        const Camera &camera = image.camera;
        const Eigen::Matrix3d R = pose.R();
        const Eigen::Vector3d &t = pose.t;
        const size_t n = x.size();

        if constexpr (std::is_same_v<Accumulator, NormalAccumulator> && JacDim == 6 &&
                      detail::InlineCameraProjector<CameraModel>::is_inline) {
            const detail::InlineCameraProjector<CameraModel> proj(camera.params);
            LocalNormalBlock<6> local;
            detail::dispatch_robust_loss(acc.loss_fcn.get(), [&](const auto &loss_eval) {
                compute_jacobian_inline_6_loop<CameraModel>(loss_eval, R, t, proj, local);
            });
            local.flush_to(acc);
        } else if constexpr (std::is_same_v<Accumulator, NormalAccumulator> && JacDim != Eigen::Dynamic) {
            const RobustLoss *loss_fcn = acc.loss_fcn.get();
            LocalNormalBlock<JacDim> local;
            Eigen::Matrix<double, 2, 3> Jproj;
            Eigen::Matrix<double, 2, Eigen::Dynamic> J_params;
            double J0[JacDim];
            double J1[JacDim];

            for (size_t i = 0; i < n; ++i) {
                const Eigen::Vector3d Xi = X[i];
                const Eigen::Vector3d Z = R * Xi + t;
                if (Z(2) < 0)
                    continue;

                Eigen::Vector2d zp;
                if constexpr (JacDim > 6) {
                    CameraModel::project_with_jac(camera.params, Z, &zp, &Jproj, &J_params);
                } else {
                    CameraModel::project_with_jac(camera.params, Z, &zp, &Jproj);
                }

                const double r0 = zp(0) - x[i](0);
                const double r1 = zp(1) - x[i](1);
                const double weight = weights[i] * loss_fcn->weight(r0 * r0 + r1 * r1);
                if (weight == 0.0) {
                    continue;
                }

                const Eigen::Matrix<double, 2, 3> dZ = Jproj * R;
                J0[0] = -Xi(2) * dZ(0, 1) + Xi(1) * dZ(0, 2);
                J1[0] = -Xi(2) * dZ(1, 1) + Xi(1) * dZ(1, 2);
                J0[1] = Xi(2) * dZ(0, 0) - Xi(0) * dZ(0, 2);
                J1[1] = Xi(2) * dZ(1, 0) - Xi(0) * dZ(1, 2);
                J0[2] = -Xi(1) * dZ(0, 0) + Xi(0) * dZ(0, 1);
                J1[2] = -Xi(1) * dZ(1, 0) + Xi(0) * dZ(1, 1);
                J0[3] = dZ(0, 0);
                J1[3] = dZ(1, 0);
                J0[4] = dZ(0, 1);
                J1[4] = dZ(1, 1);
                J0[5] = dZ(0, 2);
                J1[5] = dZ(1, 2);
                if constexpr (JacDim > 6) {
                    for (size_t k = 0; k < camera_refine_idx.size(); ++k) {
                        const size_t idx = camera_refine_idx[k];
                        J0[6 + k] = J_params(0, idx);
                        J1[6 + k] = J_params(1, idx);
                    }
                }
                local.add_2d(r0, r1, J0, J1, weight);
            }
            local.flush_to(acc);
        } else {
            Eigen::Matrix<double, 2, 3> Jproj;
            Eigen::Matrix<double, 2, Eigen::Dynamic> J_params;
            Eigen::Matrix<double, 2, JacDim> J(2, this->num_params);
            for (size_t i = 0; i < n; ++i) {
                const Eigen::Vector3d Xi = X[i];
                const Eigen::Vector3d Z = R * Xi + t;

                // Note this assumes points that are behind the camera will stay behind the camera
                // during the optimization
                if (Z(2) < 0)
                    continue;

                // Project with intrinsics
                Eigen::Vector2d zp;
                if (this->num_params > 6) {
                    CameraModel::project_with_jac(camera.params, Z, &zp, &Jproj, &J_params);
                } else {
                    CameraModel::project_with_jac(camera.params, Z, &zp, &Jproj);
                }

                // Compute reprojection error
                Eigen::Vector2d res = zp - x[i];

                // Jacobian w.r.t. rotation w
                Eigen::Matrix<double, 2, 3> dZ = Jproj * R;
                J.col(0) = -Xi(2) * dZ.col(1) + Xi(1) * dZ.col(2);
                J.col(1) = Xi(2) * dZ.col(0) - Xi(0) * dZ.col(2);
                J.col(2) = -Xi(1) * dZ.col(0) + Xi(0) * dZ.col(1);
                // Jacobian w.r.t. translation t
                J.template block<2, 3>(0, 3) = dZ;
                // Jacobian w.r.t. camera parameters
                for (size_t k = 0; k < camera_refine_idx.size(); ++k) {
                    J.col(6 + k) = J_params.col(camera_refine_idx[k]);
                }
                acc.add_jacobian(res, J, weights[i]);
            }
        }
    }

    template <typename CameraModel> void compute_jacobian_impl_dispatch(Accumulator &acc, const Image &image) {
        // We do this so that we can have stack allocated jacobians for small models
        // Initial tests suggests it's circa 20% faster
        switch (camera_refine_idx.size()) {
        case 0:
            compute_jacobian_impl<CameraModel, 6>(acc, image);
            return;
        case 1:
            compute_jacobian_impl<CameraModel, 7>(acc, image);
            return;
        case 2:
            compute_jacobian_impl<CameraModel, 8>(acc, image);
            return;
        default:
            compute_jacobian_impl<CameraModel, Eigen::Dynamic>(acc, image);
            return;
        }
    }
    void compute_jacobian(Accumulator &acc, const Image &image) {
        switch (image.camera.model_id) {
#define SWITCH_CAMERA_MODEL_CASE(Model)                                                                                \
    case Model::model_id: {                                                                                            \
        return compute_jacobian_impl_dispatch<Model>(acc, image);                                                      \
    }
            SWITCH_CAMERA_MODELS
#undef SWITCH_CAMERA_MODEL_CASE
        }
    }

    Image step(const Eigen::VectorXd &dp, const Image &image) const {
        Image image_new;
        image_new.camera = image.camera;
        // The rotation is parameterized via the lie-rep. and post-multiplication
        //   i.e. R(delta) = R * expm([delta]_x)
        // The pose is updated as
        //     R * dR * (X + dt) + t
        image_new.pose.q = quat_step_post(image.pose.q, dp.block<3, 1>(0, 0));
        image_new.pose.t = image.pose.t + image.pose.rotate(dp.block<3, 1>(3, 0));
        for (size_t i = 0; i < camera_refine_idx.size(); ++i) {
            image_new.camera.params[camera_refine_idx[i]] += dp(6 + i);
        }
        return image_new;
    }

    const std::vector<Point2D> &x;
    const std::vector<Point3D> &X;
    std::vector<size_t> camera_refine_idx = {};
    const ResidualWeightVector &weights;
    typedef Image param_t;
};

template <typename ResidualWeightVector = UniformWeightVector, typename Accumulator = NormalAccumulator>
class PinholeAbsolutePoseRefiner : public RefinerBase<CameraPose, Accumulator> {
  public:
    PinholeAbsolutePoseRefiner(const std::vector<Point2D> &points2D, const std::vector<Point3D> &points3D,
                               const ResidualWeightVector &w = ResidualWeightVector())
        : x(points2D), X(points3D), weights(w) {
        this->num_params = 6;
    }

    double compute_residual(Accumulator &acc, const CameraPose &pose) {
        const Eigen::Matrix3d R = pose.R();
        const Eigen::Vector3d &t = pose.t;
        const size_t n = x.size();
        if constexpr (std::is_same_v<Accumulator, NormalAccumulator>) {
            double res_sum = 0.0;
            size_t count = 0;
            detail::dispatch_robust_loss(acc.loss_fcn.get(), [&](const auto &loss_eval) {
                for (size_t i = 0; i < n; ++i) {
                    const Eigen::Vector3d Z = R * X[i] + t;
                    // Note this assumes points that are behind the camera will stay behind the camera
                    // during the optimization
                    if (Z(2) < 0)
                        continue;
                    const double inv_z = 1.0 / Z(2);
                    const double r0 = Z(0) * inv_z - x[i](0);
                    const double r1 = Z(1) * inv_z - x[i](1);
                    res_sum += weights[i] * loss_eval.loss(r0 * r0 + r1 * r1);
                    ++count;
                }
            });
            acc.add_residual_sum(res_sum, count);
        } else {
            for (size_t i = 0; i < n; ++i) {
                const Eigen::Vector3d Z = R * X[i] + t;
                // Note this assumes points that are behind the camera will stay behind the camera
                // during the optimization
                if (Z(2) < 0)
                    continue;
                const double inv_z = 1.0 / Z(2);
                const Eigen::Vector2d res(Z(0) * inv_z - x[i](0), Z(1) * inv_z - x[i](1));
                acc.add_residual(res, weights[i]);
            }
        }
        return acc.get_residual();
    }

    void compute_jacobian(Accumulator &acc, const CameraPose &pose) {
        const Eigen::Matrix3d R = pose.R();
        const Eigen::Vector3d &t = pose.t;
        const size_t n = x.size();

        if constexpr (std::is_same_v<Accumulator, NormalAccumulator>) {
            LocalNormalBlock<6> local;
            detail::dispatch_robust_loss(acc.loss_fcn.get(), [&](const auto &loss_eval) {
                for (size_t i = 0; i < n; ++i) {
                    const Eigen::Vector3d Xi = X[i];
                    const Eigen::Vector3d Z = R * Xi + t;

                    // Note this assumes points that are behind the camera will stay behind the camera
                    // during the optimization
                    if (Z(2) < 0)
                        continue;

                    const double inv_z = 1.0 / Z(2);
                    const double zp0 = Z(0) * inv_z;
                    const double zp1 = Z(1) * inv_z;
                    const double r0 = zp0 - x[i](0);
                    const double r1 = zp1 - x[i](1);
                    const double weight = weights[i] * loss_eval.weight(r0 * r0 + r1 * r1);
                    if (weight == 0.0) {
                        continue;
                    }

                    // dZ = Jproj * R where Jproj = [inv_z, 0, -zp0*inv_z; 0, inv_z, -zp1*inv_z]
                    const double dZ00 = (R(0, 0) - zp0 * R(2, 0)) * inv_z;
                    const double dZ01 = (R(0, 1) - zp0 * R(2, 1)) * inv_z;
                    const double dZ02 = (R(0, 2) - zp0 * R(2, 2)) * inv_z;
                    const double dZ10 = (R(1, 0) - zp1 * R(2, 0)) * inv_z;
                    const double dZ11 = (R(1, 1) - zp1 * R(2, 1)) * inv_z;
                    const double dZ12 = (R(1, 2) - zp1 * R(2, 2)) * inv_z;

                    const double J0[6] = {-Xi(2) * dZ01 + Xi(1) * dZ02,
                                          Xi(2) * dZ00 - Xi(0) * dZ02,
                                          -Xi(1) * dZ00 + Xi(0) * dZ01,
                                          dZ00,
                                          dZ01,
                                          dZ02};
                    const double J1[6] = {-Xi(2) * dZ11 + Xi(1) * dZ12,
                                          Xi(2) * dZ10 - Xi(0) * dZ12,
                                          -Xi(1) * dZ10 + Xi(0) * dZ11,
                                          dZ10,
                                          dZ11,
                                          dZ12};
                    local.add_2d(r0, r1, J0, J1, weight);
                }
            });
            local.flush_to(acc);
        } else {
            Eigen::Matrix<double, 2, 3> Jproj;
            Eigen::Matrix<double, 2, 6> J;

            for (size_t i = 0; i < n; ++i) {
                const Eigen::Vector3d Xi = X[i];
                const Eigen::Vector3d Z = R * Xi + t;

                // Note this assumes points that are behind the camera will stay behind the camera
                // during the optimization
                if (Z(2) < 0)
                    continue;

                // Project with intrinsics
                const double inv_z = 1.0 / Z(2);
                const Eigen::Vector2d zp(Z(0) * inv_z, Z(1) * inv_z);
                Jproj << inv_z, 0, -zp(0) * inv_z, 0, inv_z, -zp(1) * inv_z;

                // Compute reprojection error
                Eigen::Vector2d res = zp - x[i];

                // Jacobian w.r.t. rotation w
                Eigen::Matrix<double, 2, 3> dZ = Jproj * R;
                J.col(0) = -Xi(2) * dZ.col(1) + Xi(1) * dZ.col(2);
                J.col(1) = Xi(2) * dZ.col(0) - Xi(0) * dZ.col(2);
                J.col(2) = -Xi(1) * dZ.col(0) + Xi(0) * dZ.col(1);
                // Jacobian w.r.t. translation t
                J.template block<2, 3>(0, 3) = dZ;
                acc.add_jacobian(res, J, weights[i]);
            }
        }
    }

    CameraPose step(const Eigen::VectorXd &dp, const CameraPose &pose) const {
        CameraPose pose_new;
        // The rotation is parameterized via the lie-rep. and post-multiplication
        //   i.e. R(delta) = R * expm([delta]_x)
        // The pose is updated as
        //     R * dR * (X + dt) + t
        pose_new.q = quat_step_post(pose.q, dp.block<3, 1>(0, 0));
        pose_new.t = pose.t + pose.rotate(dp.block<3, 1>(3, 0));
        return pose_new;
    }

    const std::vector<Point2D> &x;
    const std::vector<Point3D> &X;
    const ResidualWeightVector &weights;
    typedef CameraPose param_t;
};

template <typename ResidualWeightVector = UniformWeightVector, typename Accumulator = NormalAccumulator>
class PinholeLineAbsolutePoseRefiner : public RefinerBase<CameraPose, Accumulator> {
  public:
    PinholeLineAbsolutePoseRefiner(const std::vector<Line2D> &lin2D, const std::vector<Line3D> &lin3D,
                                   const ResidualWeightVector &w = ResidualWeightVector())
        : lines2D(lin2D), lines3D(lin3D), weights(w) {
        this->num_params = 6;
    }

    double compute_residual(Accumulator &acc, const CameraPose &pose) {
        Eigen::Matrix3d R = pose.R();
        for (size_t i = 0; i < lines2D.size(); ++i) {
            const Eigen::Vector3d Z1 = R * lines3D[i].X1 + pose.t;
            const Eigen::Vector3d Z2 = R * lines3D[i].X2 + pose.t;
            Eigen::Vector3d l = Z1.cross(Z2);
            l /= l.topRows<2>().norm();

            const double r0 = l.dot(lines2D[i].x1.homogeneous());
            const double r1 = l.dot(lines2D[i].x2.homogeneous());
            acc.add_residual(Eigen::Vector2d(r0, r1), weights[i]);
        }
        return acc.get_residual();
    }

    void compute_jacobian(Accumulator &acc, const CameraPose &pose) {

        Eigen::Matrix3d E, R;
        R = pose.R();
        E << pose.t.cross(R.col(0)), pose.t.cross(R.col(1)), pose.t.cross(R.col(2));
        for (size_t k = 0; k < lines2D.size(); ++k) {
            const Eigen::Vector3d Z1 = R * lines3D[k].X1 + pose.t;
            const Eigen::Vector3d Z2 = R * lines3D[k].X2 + pose.t;

            const Eigen::Vector3d X12 = lines3D[k].X1.cross(lines3D[k].X2);
            const Eigen::Vector3d dX = lines3D[k].X1 - lines3D[k].X2;

            // Projected line
            const Eigen::Vector3d l = Z1.cross(Z2);

            // Normalized line by first two coordinates
            Eigen::Vector2d alpha = l.topRows<2>();
            double beta = l(2);
            const double n_alpha = alpha.norm();
            alpha /= n_alpha;
            beta /= n_alpha;

            // Compute residual
            Eigen::Vector2d r;
            r << alpha.dot(lines2D[k].x1) + beta, alpha.dot(lines2D[k].x2) + beta;

            Eigen::Matrix<double, 3, 6> dl_drt;
            // Differentiate line with respect to rotation parameters
            dl_drt.block<1, 3>(0, 0) = E.row(0).cross(dX) - R.row(0).cross(X12);
            dl_drt.block<1, 3>(1, 0) = E.row(1).cross(dX) - R.row(1).cross(X12);
            dl_drt.block<1, 3>(2, 0) = E.row(2).cross(dX) - R.row(2).cross(X12);
            // and translation params
            dl_drt.block<1, 3>(0, 3) = R.row(0).cross(dX);
            dl_drt.block<1, 3>(1, 3) = R.row(1).cross(dX);
            dl_drt.block<1, 3>(2, 3) = R.row(2).cross(dX);

            // Differentiate normalized line w.r.t. original line
            Eigen::Matrix3d dln_dl;
            dln_dl.block<2, 2>(0, 0) = (Eigen::Matrix2d::Identity() - alpha * alpha.transpose()) / n_alpha;
            dln_dl.block<1, 2>(2, 0) = -beta * alpha / n_alpha;
            dln_dl.block<2, 1>(0, 2).setZero();
            dln_dl(2, 2) = 1 / n_alpha;

            // Differentiate residual w.r.t. line
            Eigen::Matrix<double, 2, 3> dr_dl;
            dr_dl.row(0) << lines2D[k].x1.transpose(), 1.0;
            dr_dl.row(1) << lines2D[k].x2.transpose(), 1.0;

            Eigen::Matrix<double, 2, 6> J = dr_dl * dln_dl * dl_drt;
            acc.add_jacobian(r, J, weights[k]);
        }
    }

    CameraPose step(const Eigen::VectorXd &dp, const CameraPose &pose) const {
        CameraPose pose_new;
        // The rotation is parameterized via the lie-rep. and post-multiplication
        //   i.e. R(delta) = R * expm([delta]_x)
        // The pose is updated as
        //     R * dR * (X + dt) + t
        pose_new.q = quat_step_post(pose.q, dp.block<3, 1>(0, 0));
        pose_new.t = pose.t + pose.rotate(dp.block<3, 1>(3, 0));
        return pose_new;
    }

    typedef CameraPose param_t;
    const std::vector<Line2D> &lines2D;
    const std::vector<Line3D> &lines3D;
    const ResidualWeightVector &weights;
};

// Line (2D-3D) refiner with an Image model, i.e. supporting unknown (shared) focal length.
// Assumes a SIMPLE_PINHOLE style intrinsic K = diag(f, f, 1) with the principal point at (0, 0),
// matching the focal-length absolute pose estimators. The 2D line endpoints are given in pixels.
//
// In pixel coordinates the projected line is L = (K Z1) x (K Z2), which after normalization by its
// first two coordinates equals (alpha, f * beta) where (alpha, beta) is the normalized line of
// l = Z1 x Z2. Hence the per-endpoint residual is r_i = alpha . x_i + f * beta, i.e. the calibrated
// line residual with the constant term scaled by the focal length. This gives:
//   d r_i / d(pose) : the calibrated Jacobian but with dr/d(line) row = [x_i^T, f]
//   d r_i / d f     : beta
template <typename ResidualWeightVector = UniformWeightVector, typename Accumulator = NormalAccumulator>
class LineAbsolutePoseRefiner : public RefinerBase<Image, Accumulator> {
  public:
    LineAbsolutePoseRefiner(const std::vector<Line2D> &lin2D, const std::vector<Line3D> &lin3D,
                            const std::vector<size_t> &cam_ref_idx = {},
                            const ResidualWeightVector &w = ResidualWeightVector())
        : lines2D(lin2D), lines3D(lin3D), camera_refine_idx(cam_ref_idx), weights(w) {
        this->num_params = 6 + cam_ref_idx.size();
    }

    double compute_residual(Accumulator &acc, const Image &image) {
        const Eigen::Matrix3d R = image.pose.R();
        const double f = image.camera.focal();
        for (size_t i = 0; i < lines2D.size(); ++i) {
            const Eigen::Vector3d Z1 = R * lines3D[i].X1 + image.pose.t;
            const Eigen::Vector3d Z2 = R * lines3D[i].X2 + image.pose.t;
            Eigen::Vector3d l = Z1.cross(Z2);
            const double n_alpha = l.topRows<2>().norm();
            const Eigen::Vector2d alpha = l.topRows<2>() / n_alpha;
            const double beta = l(2) / n_alpha;

            const double r0 = alpha.dot(lines2D[i].x1) + f * beta;
            const double r1 = alpha.dot(lines2D[i].x2) + f * beta;
            acc.add_residual(Eigen::Vector2d(r0, r1), weights[i]);
        }
        return acc.get_residual();
    }

    void compute_jacobian(Accumulator &acc, const Image &image) {
        const double f = image.camera.focal();

        // Determine which (if any) of the refined camera parameters are focal lengths.
        const std::vector<size_t> foc_idx = image.camera.focal_idx();
        std::vector<char> cam_is_focal(camera_refine_idx.size(), 0);
        for (size_t c = 0; c < camera_refine_idx.size(); ++c) {
            for (size_t fi : foc_idx) {
                if (camera_refine_idx[c] == fi) {
                    cam_is_focal[c] = 1;
                    break;
                }
            }
        }

        Eigen::Matrix3d E, R;
        R = image.pose.R();
        E << image.pose.t.cross(R.col(0)), image.pose.t.cross(R.col(1)), image.pose.t.cross(R.col(2));
        Eigen::Matrix<double, 2, Eigen::Dynamic> J(2, this->num_params);
        for (size_t k = 0; k < lines2D.size(); ++k) {
            const Eigen::Vector3d X12 = lines3D[k].X1.cross(lines3D[k].X2);
            const Eigen::Vector3d dX = lines3D[k].X1 - lines3D[k].X2;

            // Projected line l = Z1 x Z2 (in normalized image coordinates)
            const Eigen::Vector3d Z1 = R * lines3D[k].X1 + image.pose.t;
            const Eigen::Vector3d Z2 = R * lines3D[k].X2 + image.pose.t;
            const Eigen::Vector3d l = Z1.cross(Z2);

            // Normalized line by first two coordinates
            Eigen::Vector2d alpha = l.topRows<2>();
            double beta = l(2);
            const double inv_n_alpha = 1.0 / alpha.norm();
            alpha *= inv_n_alpha;
            beta *= inv_n_alpha;

            // Residual (pixels): r_i = alpha . x_i + f * beta
            Eigen::Vector2d r;
            r << alpha.dot(lines2D[k].x1) + f * beta, alpha.dot(lines2D[k].x2) + f * beta;

            Eigen::Matrix<double, 3, 6> dl_drt;
            // Differentiate line with respect to rotation parameters
            dl_drt.block<1, 3>(0, 0) = E.row(0).cross(dX) - R.row(0).cross(X12);
            dl_drt.block<1, 3>(1, 0) = E.row(1).cross(dX) - R.row(1).cross(X12);
            dl_drt.block<1, 3>(2, 0) = E.row(2).cross(dX) - R.row(2).cross(X12);
            // and translation params
            dl_drt.block<1, 3>(0, 3) = R.row(0).cross(dX);
            dl_drt.block<1, 3>(1, 3) = R.row(1).cross(dX);
            dl_drt.block<1, 3>(2, 3) = R.row(2).cross(dX);

            // Differentiate normalized line w.r.t. original line
            Eigen::Matrix3d dln_dl;
            dln_dl.block<2, 2>(0, 0) = (Eigen::Matrix2d::Identity() - alpha * alpha.transpose()) * inv_n_alpha;
            dln_dl.block<1, 2>(2, 0) = (-beta * inv_n_alpha) * alpha;
            dln_dl.block<2, 1>(0, 2).setZero();
            dln_dl(2, 2) = inv_n_alpha;

            // Differentiate residual w.r.t. (normalized) line: r_i = (alpha, beta) . (x_i, f)
            Eigen::Matrix<double, 2, 3> dr_dl;
            dr_dl.row(0) << lines2D[k].x1.transpose(), f;
            dr_dl.row(1) << lines2D[k].x2.transpose(), f;

            J.template block<2, 6>(0, 0) = dr_dl * dln_dl * dl_drt;
            // Camera parameter columns: d r_i / d f = beta (for focal parameters; 0 otherwise)
            for (size_t c = 0; c < camera_refine_idx.size(); ++c) {
                J.col(6 + c) = Eigen::Vector2d(cam_is_focal[c] ? beta : 0.0, cam_is_focal[c] ? beta : 0.0);
            }
            acc.add_jacobian(r, J, weights[k]);
        }
    }

    Image step(const Eigen::VectorXd &dp, const Image &image) const {
        Image image_new;
        image_new.camera = image.camera;
        image_new.pose.q = quat_step_post(image.pose.q, dp.block<3, 1>(0, 0));
        image_new.pose.t = image.pose.t + image.pose.rotate(dp.block<3, 1>(3, 0));
        for (size_t i = 0; i < camera_refine_idx.size(); ++i) {
            image_new.camera.params[camera_refine_idx[i]] += dp(6 + i);
        }
        return image_new;
    }

    typedef Image param_t;
    const std::vector<Line2D> &lines2D;
    const std::vector<Line3D> &lines3D;
    std::vector<size_t> camera_refine_idx = {};
    const ResidualWeightVector &weights;
};

// Note this optimization is not consistent with the other 6 DoF optimization
template <typename ResidualWeightVector = UniformWeightVector, typename Accumulator = NormalAccumulator>
class Radial1DAbsolutePoseRefiner : public RefinerBase<CameraPose, Accumulator> {
  public:
    Radial1DAbsolutePoseRefiner(const std::vector<Point2D> &points2D, const std::vector<Point3D> &points3D,
                                const Camera &cam, const ResidualWeightVector &w = ResidualWeightVector())
        : x(points2D), X(points3D), camera(cam), weights(w) {
        this->num_params = 5;
    }

    double compute_residual(Accumulator &acc, const CameraPose &pose) {
        const Eigen::Matrix3d R = pose.R();
        const Eigen::Vector3d &t = pose.t;
        const Eigen::Vector2d pp = camera.principal_point();
        for (size_t i = 0; i < x.size(); ++i) {
            const Eigen::Vector3d Z = R * X[i] + t;
            Eigen::Vector2d xp;
            Radial1DCameraModel::project(camera.params, Z, &xp);
            const Eigen::Vector2d x0 = x[i] - pp;
            const double alpha = xp.dot(x0);
            if (alpha < 0)
                continue;
            const Eigen::Vector2d res = alpha * xp - x0;
            acc.add_residual(res, weights[i]);
        }
        return acc.get_residual();
    }

    void compute_jacobian(Accumulator &acc, const CameraPose &pose) {
        const Eigen::Matrix3d R = pose.R();
        const Eigen::Vector3d &t = pose.t;
        const Eigen::Vector2d pp = camera.principal_point();
        Eigen::Matrix<double, 2, 3> Jproj;
        Eigen::Matrix<double, 2, 5> J;
        for (size_t i = 0; i < x.size(); ++i) {
            const Eigen::Vector3d RX = R * X[i];
            const Eigen::Vector3d Z = RX + t;

            Eigen::Vector2d xp;
            Radial1DCameraModel::project_with_jac(camera.params, Z, &xp, &Jproj);
            const Eigen::Vector2d x0 = x[i] - pp;
            const double alpha = xp.dot(x0);
            if (alpha < 0)
                continue;
            const Eigen::Vector2d res = alpha * xp - x0;

            // differentiate residual with respect to z
            Eigen::Matrix2d dr_dz =
                (xp * x0.transpose() + alpha * Eigen::Matrix2d::Identity()) * Jproj.block<2, 2>(0, 0);
            Eigen::Matrix<double, 2, 5> dz;
            dz << 0.0, RX(2), -RX(1), 1.0, 0.0, -RX(2), 0.0, RX(0), 0.0, 1.0;
            J = dr_dz * dz;

            acc.add_jacobian(res, J, weights[i]);
        }
    }

    CameraPose step(const Eigen::VectorXd &dp, const CameraPose &pose) const {
        CameraPose pose_new;
        // The rotation is parameterized via the lie-rep. and post-multiplication
        //   i.e. R(delta) = expm([delta]_x) * R
        // The pose is updated as
        //     dR * R * X + t + dt
        pose_new.q = quat_step_pre(pose.q, dp.block<3, 1>(0, 0));
        pose_new.t.topRows<2>() = pose.t.topRows<2>() + dp.block<2, 1>(3, 0);
        pose_new.t(2) = pose.t(2);
        return pose_new;
    }

    typedef CameraPose param_t;
    const std::vector<Point2D> &x;
    const std::vector<Point3D> &X;
    const Camera &camera;
    const ResidualWeightVector &weights;
};

} // namespace poselib

#endif