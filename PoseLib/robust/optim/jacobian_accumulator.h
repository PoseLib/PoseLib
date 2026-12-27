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

#ifndef POSELIB_JAC_ACC_H_
#define POSELIB_JAC_ACC_H_

#include "../../types.h"
#include "../robust_loss.h"
#include "optim_utils.h"

#include <memory>

namespace poselib {

/*
Aggregator for jacobians for optimization.
Only store matrices for normal equations (J'*J)x = J'*r
This is separated out from the LM implementation to allow for testing.
TODO: Try something like QRAccumulator that solve J*x = r with QR
*/
class NormalAccumulator {
  public:
    NormalAccumulator() {}
    ~NormalAccumulator() {}

    // This must be called before any other method!
    void initialize(int num_params, std::shared_ptr<RobustLoss> loss = nullptr) {
        JtJ.resize(num_params, num_params);
        Jtr.resize(num_params, 1);
        loss_fcn = loss;
        if (loss_fcn.get() == nullptr) {
            loss_fcn.reset(new TrivialLoss());
        }
    }

    void reset_residual() {
        residual_acc = 0;
        residual_count = 0;
    }
    inline void add_residual(const double res, const double w = 1.0) {
        residual_acc += w * loss_fcn->loss(res * res);
        residual_count++;
    }
    template <int ResidualDim>
    inline void add_residual(const Eigen::Matrix<double, ResidualDim, 1> &res, const double w = 1.0) {
        const double r_squared = res.squaredNorm();
        residual_acc += w * loss_fcn->loss(r_squared);
        residual_count++;
    }
    inline void add_residual_sum(const double sum, const size_t count) {
        residual_acc += sum;
        residual_count += count;
    }
    double get_residual() const { return residual_acc * residual_scale(); }

    void reset_jacobian() {
        residual_count = 0;
        JtJ.setZero();
        Jtr.setZero();
    }
    template <int ResidualDim, int ParamsDim>
    inline void add_jacobian(const Eigen::Matrix<double, ResidualDim, 1> &res,
                             const Eigen::Matrix<double, ResidualDim, ParamsDim> &jac, const double w = 1.0) {
        const double r_squared = res.squaredNorm();
        const double weight = w * loss_fcn->weight(r_squared);
        if (weight == 0) {
            return;
        }
        const int cols = static_cast<int>(jac.cols());
        double *jtj_data = JtJ.data();
        const Eigen::Index stride = JtJ.outerStride();
        const Eigen::Matrix<double, ResidualDim, 1> w_res = weight * res;
        double *jtr_data = Jtr.data();
        for (int j = 0; j < cols; ++j) {
            const Eigen::Matrix<double, ResidualDim, 1> w_col_j = weight * jac.col(j);
            double *col_j = jtj_data + j * stride;
            for (int i = j; i < cols; ++i) {
                col_j[i] += w_col_j.dot(jac.col(i));
            }
            jtr_data[j] += jac.col(j).dot(w_res);
        }
        residual_count++;
    }

    template <int ResidualDim>
    inline void add_jacobian(const Eigen::Matrix<double, ResidualDim, 1> &res, const Eigen::MatrixXd &jac,
                             const double w = 1.0) {
        const double r_squared = res.squaredNorm();
        const double weight = w * loss_fcn->weight(r_squared);
        if (weight == 0) {
            return;
        }
        const int cols = static_cast<int>(jac.cols());
        double *jtj_data = JtJ.data();
        const Eigen::Index stride = JtJ.outerStride();
        const Eigen::Matrix<double, ResidualDim, 1> w_res = weight * res;
        double *jtr_data = Jtr.data();
        for (int j = 0; j < cols; ++j) {
            const Eigen::Matrix<double, ResidualDim, 1> w_col_j = weight * jac.col(j);
            double *col_j = jtj_data + j * stride;
            for (int i = j; i < cols; ++i) {
                col_j[i] += w_col_j.dot(jac.col(i));
            }
            jtr_data[j] += jac.col(j).dot(w_res);
        }
        residual_count++;
    }

    // Residuals that are 1-dim
    template <int ParamsDim, int StorageOrder, int MaxRows, int MaxCols>
    inline void add_jacobian(const double res,
                             const Eigen::Matrix<double, 1, ParamsDim, StorageOrder, MaxRows, MaxCols> &jac,
                             const double w = 1.0) {
        const double r_squared = res * res;
        const double weight = w * loss_fcn->weight(r_squared);
        if (weight == 0) {
            return;
        }
        const int cols = static_cast<int>(jac.cols());
        double *jtj_data = JtJ.data();
        const Eigen::Index stride = JtJ.outerStride();
        const double wr = weight * res;
        double *jtr_data = Jtr.data();
        for (int j = 0; j < cols; ++j) {
            const double jac_j = jac(j);
            const double w_jac_j = weight * jac_j;
            double *col_j = jtj_data + j * stride;
            for (int i = j; i < cols; ++i) {
                col_j[i] += w_jac_j * jac(i);
            }
            jtr_data[j] += wr * jac_j;
        }
        residual_count++;
    }

    template <int N>
    inline void add_local_block(const double (&local_JtJ)[N * (N + 1) / 2], const double (&local_Jtr)[N],
                                const size_t count) {
        double *jtj_data = JtJ.data();
        const Eigen::Index stride = JtJ.outerStride();
        int idx = 0;
        for (int j = 0; j < N; ++j) {
            double *col_j = jtj_data + j * stride;
            for (int i = j; i < N; ++i) {
                col_j[i] += local_JtJ[idx++];
            }
        }
        double *jtr_data = Jtr.data();
        for (int j = 0; j < N; ++j) {
            jtr_data[j] += local_Jtr[j];
        }
        residual_count += count;
    }

    double grad_norm() const { return residual_scale() * Jtr.norm(); }

    Eigen::VectorXd solve(double lambda, BundleOptions::DampingType damping = BundleOptions::LEVENBERG) {
        const double scale = residual_scale();
        const int n = static_cast<int>(JtJ.cols());
        scaled_JtJ_.resize(n, n);
        const double *src_data = JtJ.data();
        const Eigen::Index src_stride = JtJ.outerStride();
        double *dst_data = scaled_JtJ_.data();
        for (int j = 0; j < n; ++j) {
            const double *src_col = src_data + j * src_stride;
            double *dst_col = dst_data + j * n;
            double diag = scale * src_col[j];
            if (damping == BundleOptions::MARQUARDT) {
                diag += std::max(diag * lambda, 1e-8);
            } else {
                diag += lambda;
            }
            dst_col[j] = diag;
            for (int i = j + 1; i < n; ++i) {
                dst_col[i] = scale * src_col[i];
            }
        }
        scaled_Jtr_.resize(n);
        scaled_Jtr_.noalias() = (-scale) * Jtr;
        return scaled_JtJ_.template selfadjointView<Eigen::Lower>().llt().solve(scaled_Jtr_);
    }

    // Predicted decrease from the quadratic model: -step' * (lambda * step + scaled_Jtr)
    double predicted_decrease(const Eigen::VectorXd &step, double lambda) const {
        const double scale = residual_scale();
        return -step.dot(lambda * step + scale * Jtr);
    }

    double residual_acc;
    std::shared_ptr<RobustLoss> loss_fcn;
    size_t residual_count = 0;
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> JtJ;
    Eigen::Matrix<double, Eigen::Dynamic, 1> Jtr;

  private:
    double residual_scale() const { return 1.0 / std::max(1.0, static_cast<double>(residual_count)); }
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> scaled_JtJ_;
    Eigen::Matrix<double, Eigen::Dynamic, 1> scaled_Jtr_;
};

// Stack-resident packed lower-triangular normal equation accumulator for tight point loops.
template <int N> struct LocalNormalBlock {
    static constexpr int kTriSize = N * (N + 1) / 2;
    double JtJ[kTriSize] = {};
    double Jtr[N] = {};
    size_t count = 0;

    static constexpr int tri_index(int i, int j) { return j * N - (j * (j - 1)) / 2 + (i - j); }

    inline double &jtj(int i, int j) { return JtJ[tri_index(i, j)]; }

    // Accumulate 1D residual where JtJ += w_jtj * J^T * J and Jtr += w_jtr * J^T
    inline void add_1d_scaled(const double (&J)[N], const double w_jtj, const double w_jtr) {
        int idx = 0;
        for (int j = 0; j < N; ++j) {
            const double jj = J[j];
            const double wj = w_jtj * jj;
            Jtr[j] += w_jtr * jj;
            for (int i = j; i < N; ++i) {
                JtJ[idx++] += wj * J[i];
            }
        }
        ++count;
    }

    // Accumulate 2D residual where J is stored as two rows J0[N], J1[N]
    inline void add_2d(const double r0, const double r1, const double (&J0)[N], const double (&J1)[N],
                       const double weight) {
        const double wr0 = weight * r0;
        const double wr1 = weight * r1;
        int idx = 0;
        for (int j = 0; j < N; ++j) {
            const double j0j = J0[j];
            const double j1j = J1[j];
            const double w0 = weight * j0j;
            const double w1 = weight * j1j;
            Jtr[j] += wr0 * j0j + wr1 * j1j;
            for (int i = j; i < N; ++i) {
                JtJ[idx++] += w0 * J0[i] + w1 * J1[i];
            }
        }
        ++count;
    }

    // Accumulate 2D residual with pre-scaled JtJ weight and pre-scaled Jtr residuals
    inline void add_2d_scaled(const double (&J0)[N], const double (&J1)[N], const double w_jtj, const double w_r0,
                              const double w_r1) {
        int idx = 0;
        for (int j = 0; j < N; ++j) {
            const double j0j = J0[j];
            const double j1j = J1[j];
            const double w0 = w_jtj * j0j;
            const double w1 = w_jtj * j1j;
            Jtr[j] += w_r0 * j0j + w_r1 * j1j;
            for (int i = j; i < N; ++i) {
                JtJ[idx++] += w0 * J0[i] + w1 * J1[i];
            }
        }
        ++count;
    }

    inline void flush_to(NormalAccumulator &acc) const { acc.add_local_block<N>(JtJ, Jtr, count); }
};

} // namespace poselib

#endif