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

#pragma once

#include "PoseLib/types.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <typeinfo>

namespace poselib {

class RobustLoss {
  public:
    enum class LossKind { CUSTOM, TRIVIAL, TRUNCATED, TRUNCATED_LE_ZACH, HUBER, CAUCHY, TRUNCATED_CAUCHY };

    virtual ~RobustLoss() {};
    virtual double loss(double r2) const = 0;
    virtual double weight(double r2) const = 0;
    virtual LossKind loss_kind() const { return LossKind::CUSTOM; }

    static std::shared_ptr<RobustLoss> factory(const BundleOptions &opt);
    static std::shared_ptr<RobustLoss> factory(const BundleOptions &opt, double custom_scale);
};

// Robust loss functions
class TrivialLoss : public RobustLoss {
  public:
    TrivialLoss(double) {} // dummy to ensure we have consistent calling interface
    TrivialLoss() {}
    double loss(double r2) const override { return r2; }
    double weight(double r2) const override { return 1.0; }
    LossKind loss_kind() const override { return LossKind::TRIVIAL; }
};

class TruncatedLoss : public RobustLoss {
  public:
    TruncatedLoss(double threshold) : squared_thr(threshold * threshold) {}
    double loss(double r2) const override { return std::min(r2, squared_thr); }
    double weight(double r2) const override { return (r2 < squared_thr) ? 1.0 : 0.0; }
    LossKind loss_kind() const override { return LossKind::TRUNCATED; }
    double squared_threshold() const { return squared_thr; }

  private:
    const double squared_thr;
};

// The method from
//  Le and Zach, Robust Fitting with Truncated Least Squares: A Bilevel Optimization Approach, 3DV 2021
// for truncated least squares optimization with IRLS.
class TruncatedLossLeZach : public RobustLoss {
  public:
    TruncatedLossLeZach(double threshold) : squared_thr(threshold * threshold), mu(0.5) {}
    double loss(double r2) const override { return std::min(r2, squared_thr); }
    double weight(double r2) const override {
        double r2_hat = r2 / squared_thr;
        double zstar = std::min(r2_hat, 1.0);

        if (r2_hat < 1.0) {
            return 0.5;
        } else {
            // assumes mu > 0.5
            double r2m1 = r2_hat - 1.0;
            double rho = (2.0 * r2m1 + std::sqrt(4.0 * r2m1 * r2m1 * mu * mu + 2 * mu * r2m1)) / mu;
            double a = (r2_hat + mu * rho * zstar - 0.5 * rho) / (1 + mu * rho);
            double zbar = std::max(0.0, std::min(a, 1.0));
            return (zstar - zbar) / rho;
        }
    }
    LossKind loss_kind() const override { return LossKind::TRUNCATED_LE_ZACH; }
    double squared_threshold() const { return squared_thr; }

  private:
    const double squared_thr;

  public:
    // hyper-parameter for penalty strength
    double mu;
    // schedule for increasing mu in each iteration
    static constexpr double alpha = 1.5;
};

class HuberLoss : public RobustLoss {
  public:
    HuberLoss(double threshold) : thr(threshold), sq_thr(threshold * threshold) {}
    double loss(double r2) const override {
        if (r2 <= sq_thr) {
            return r2;
        } else {
            return thr * (2.0 * std::sqrt(r2) - thr);
        }
    }
    double weight(double r2) const override {
        if (r2 <= sq_thr) {
            return 1.0;
        } else {
            return thr / std::sqrt(r2);
        }
    }
    LossKind loss_kind() const override { return LossKind::HUBER; }
    double threshold() const { return thr; }
    double squared_threshold() const { return sq_thr; }

  private:
    const double thr;
    const double sq_thr;
};
class CauchyLoss : public RobustLoss {
  public:
    CauchyLoss(double threshold) : sq_thr(threshold * threshold), inv_sq_thr(1.0 / sq_thr) {}
    double loss(double r2) const override { return sq_thr * std::log1p(r2 * inv_sq_thr); }
    double weight(double r2) const override {
        return std::max(std::numeric_limits<double>::min(), 1.0 / (1.0 + r2 * inv_sq_thr));
    }
    LossKind loss_kind() const override { return LossKind::CAUCHY; }
    double squared_threshold() const { return sq_thr; }
    double inv_squared_threshold() const { return inv_sq_thr; }

  private:
    const double sq_thr;
    const double inv_sq_thr;
};

class TruncatedCauchyLoss : public RobustLoss {
  public:
    TruncatedCauchyLoss(double threshold)
        : sq_thr(threshold * threshold), inv_sq_thr(1.0 / sq_thr), max_loss(sq_thr * std::log1p(1.0)) {}
    double loss(double r2) const override {
        if (r2 > sq_thr)
            // return sq_thr * log(2.0)
            return max_loss;
        return sq_thr * std::log1p(r2 * inv_sq_thr);
    }
    double weight(double r2) const override {
        if (r2 > sq_thr) {
            return 0.0;
        }
        return std::max(std::numeric_limits<double>::min(), 1.0 / (1.0 + r2 * inv_sq_thr));
    }
    LossKind loss_kind() const override { return LossKind::TRUNCATED_CAUCHY; }
    double squared_threshold() const { return sq_thr; }
    double inv_squared_threshold() const { return inv_sq_thr; }
    double max_loss_val() const { return max_loss; }

  private:
    const double sq_thr, inv_sq_thr, max_loss;
};

namespace detail {

struct TrivialLossEval {
    static constexpr bool can_skip_outliers = false;
    inline double loss(double r2) const { return r2; }
    inline double weight(double) const { return 1.0; }
    inline double loss_ratio(double num_sq, double den_sq) const { return num_sq / den_sq; }
    inline bool is_outlier_ratio(double, double) const { return false; }
};

struct TruncatedLossEval {
    static constexpr bool can_skip_outliers = true;
    double sq_thr;
    inline double loss(double r2) const { return std::min(r2, sq_thr); }
    inline double weight(double r2) const { return (r2 < sq_thr) ? 1.0 : 0.0; }
    inline double loss_ratio(double num_sq, double den_sq) const {
        return (num_sq < sq_thr * den_sq) ? (num_sq / den_sq) : sq_thr;
    }
    inline bool is_outlier_ratio(double num_sq, double den_sq) const { return !(num_sq < sq_thr * den_sq); }
};

struct HuberLossEval {
    static constexpr bool can_skip_outliers = false;
    double thr;
    double sq_thr;
    inline double loss(double r2) const { return (r2 <= sq_thr) ? r2 : thr * (2.0 * std::sqrt(r2) - thr); }
    inline double weight(double r2) const { return (r2 <= sq_thr) ? 1.0 : (thr / std::sqrt(r2)); }
    inline double loss_ratio(double num_sq, double den_sq) const { return loss(num_sq / den_sq); }
    inline bool is_outlier_ratio(double, double) const { return false; }
};

struct CauchyLossEval {
    static constexpr bool can_skip_outliers = false;
    double sq_thr;
    double inv_sq_thr;
    inline double loss(double r2) const { return sq_thr * std::log1p(r2 * inv_sq_thr); }
    inline double weight(double r2) const {
        return std::max(std::numeric_limits<double>::min(), 1.0 / (1.0 + r2 * inv_sq_thr));
    }
    inline double loss_ratio(double num_sq, double den_sq) const { return loss(num_sq / den_sq); }
    inline bool is_outlier_ratio(double, double) const { return false; }
};

struct TruncatedCauchyLossEval {
    static constexpr bool can_skip_outliers = true;
    double sq_thr;
    double inv_sq_thr;
    double max_loss;
    inline double loss(double r2) const { return (r2 > sq_thr) ? max_loss : (sq_thr * std::log1p(r2 * inv_sq_thr)); }
    inline double weight(double r2) const {
        if (r2 > sq_thr) {
            return 0.0;
        }
        return std::max(std::numeric_limits<double>::min(), 1.0 / (1.0 + r2 * inv_sq_thr));
    }
    inline double loss_ratio(double num_sq, double den_sq) const {
        if (num_sq > sq_thr * den_sq) {
            return max_loss;
        }
        return sq_thr * std::log1p((num_sq / den_sq) * inv_sq_thr);
    }
    inline bool is_outlier_ratio(double num_sq, double den_sq) const { return num_sq > sq_thr * den_sq; }
};

struct VirtualLossEval {
    static constexpr bool can_skip_outliers = false;
    const RobustLoss *loss_fcn;
    inline double loss(double r2) const { return loss_fcn->loss(r2); }
    inline double weight(double r2) const { return loss_fcn->weight(r2); }
    inline double loss_ratio(double num_sq, double den_sq) const { return loss_fcn->loss(num_sq / den_sq); }
    inline bool is_outlier_ratio(double, double) const { return false; }
};

inline RobustLoss::LossKind exact_loss_kind(const RobustLoss *loss) {
    if (loss == nullptr) {
        return RobustLoss::LossKind::TRIVIAL;
    }
#if defined(__cpp_rtti) || defined(__GXX_RTTI) || defined(_CPPRTTI)
    const std::type_info &ti = typeid(*loss);
    if (ti == typeid(TrivialLoss)) {
        return RobustLoss::LossKind::TRIVIAL;
    } else if (ti == typeid(TruncatedLoss)) {
        return RobustLoss::LossKind::TRUNCATED;
    } else if (ti == typeid(CauchyLoss)) {
        return RobustLoss::LossKind::CAUCHY;
    } else if (ti == typeid(HuberLoss)) {
        return RobustLoss::LossKind::HUBER;
    } else if (ti == typeid(TruncatedCauchyLoss)) {
        return RobustLoss::LossKind::TRUNCATED_CAUCHY;
    }
    return RobustLoss::LossKind::CUSTOM;
#else
    return loss->loss_kind();
#endif
}

template <typename Fn> inline decltype(auto) dispatch_robust_loss(const RobustLoss *loss, Fn &&fn) {
    switch (exact_loss_kind(loss)) {
    case RobustLoss::LossKind::TRIVIAL:
        return fn(TrivialLossEval{});
    case RobustLoss::LossKind::TRUNCATED: {
        const auto *l = static_cast<const TruncatedLoss *>(loss);
        return fn(TruncatedLossEval{l->squared_threshold()});
    }
    case RobustLoss::LossKind::CAUCHY: {
        const auto *l = static_cast<const CauchyLoss *>(loss);
        return fn(CauchyLossEval{l->squared_threshold(), l->inv_squared_threshold()});
    }
    case RobustLoss::LossKind::HUBER: {
        const auto *l = static_cast<const HuberLoss *>(loss);
        return fn(HuberLossEval{l->threshold(), l->squared_threshold()});
    }
    case RobustLoss::LossKind::TRUNCATED_CAUCHY: {
        const auto *l = static_cast<const TruncatedCauchyLoss *>(loss);
        return fn(TruncatedCauchyLossEval{l->squared_threshold(), l->inv_squared_threshold(), l->max_loss_val()});
    }
    default:
        return fn(VirtualLossEval{loss});
    }
}

} // namespace detail

} // namespace poselib
