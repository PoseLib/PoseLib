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

#ifndef POSELIB_GEN_RELATIVE_H_
#define POSELIB_GEN_RELATIVE_H_

#include "../../types.h"
#include "optim_utils.h"
#include "refiner_base.h"
#include "relative.h"

namespace poselib {

inline void deriv_essential_wrt_pose(const Eigen::Matrix3d &R1, const Eigen::Vector3d &t1, const Eigen::Matrix3d &R2,
                                     const Eigen::Vector3d &t2, const Eigen::Matrix3d &R, const Eigen::Vector3d &t,
                                     Eigen::Matrix<double, 9, 3> &dR, Eigen::Matrix<double, 9, 3> &dt) {
    Eigen::Matrix3d R2R = R2 * R;
    Eigen::Vector3d Rt = R.transpose() * t;

    // The messy expressions below compute
    // dRdw = [vec(S1) vec(S2) vec(S3)];
    // dR = (kron(R1,skew(t2)*R2R+ R2*skew(t)*R) + kron(skew(t1)*R1,R2*R)) * dRdw
    // dt = [vec(R2*R*S1*R1.') vec(R2*R*S2*R1.') vec(R2*R*S3*R1.')]

    dR(0, 0) = R2R(0, 1) * (R1(1, 2) * t1(2) - R1(2, 2) * t1(1)) - R2R(0, 2) * (R1(1, 1) * t1(2) - R1(2, 1) * t1(1)) +
               R1(0, 1) * (R2R(0, 0) * Rt(1) - R2R(0, 1) * Rt(0) - R2R(1, 2) * t2(2) + R2R(2, 2) * t2(1)) +
               R1(0, 2) * (R2R(0, 0) * Rt(2) - R2R(0, 2) * Rt(0) + R2R(1, 1) * t2(2) - R2R(2, 1) * t2(1));
    dR(0, 1) = R2R(0, 2) * (R1(1, 0) * t1(2) - R1(2, 0) * t1(1)) - R2R(0, 0) * (R1(1, 2) * t1(2) - R1(2, 2) * t1(1)) -
               R1(0, 0) * (R2R(0, 0) * Rt(1) - R2R(0, 1) * Rt(0) - R2R(1, 2) * t2(2) + R2R(2, 2) * t2(1)) +
               R1(0, 2) * (R2R(0, 1) * Rt(2) - R2R(0, 2) * Rt(1) - R2R(1, 0) * t2(2) + R2R(2, 0) * t2(1));
    dR(0, 2) = R2R(0, 0) * (R1(1, 1) * t1(2) - R1(2, 1) * t1(1)) - R2R(0, 1) * (R1(1, 0) * t1(2) - R1(2, 0) * t1(1)) -
               R1(0, 0) * (R2R(0, 0) * Rt(2) - R2R(0, 2) * Rt(0) + R2R(1, 1) * t2(2) - R2R(2, 1) * t2(1)) -
               R1(0, 1) * (R2R(0, 1) * Rt(2) - R2R(0, 2) * Rt(1) - R2R(1, 0) * t2(2) + R2R(2, 0) * t2(1));
    dR(1, 0) = R2R(1, 1) * (R1(1, 2) * t1(2) - R1(2, 2) * t1(1)) - R2R(1, 2) * (R1(1, 1) * t1(2) - R1(2, 1) * t1(1)) +
               R1(0, 1) * (R2R(1, 0) * Rt(1) - R2R(1, 1) * Rt(0) + R2R(0, 2) * t2(2) - R2R(2, 2) * t2(0)) +
               R1(0, 2) * (R2R(1, 0) * Rt(2) - R2R(1, 2) * Rt(0) - R2R(0, 1) * t2(2) + R2R(2, 1) * t2(0));
    dR(1, 1) = R2R(1, 2) * (R1(1, 0) * t1(2) - R1(2, 0) * t1(1)) - R2R(1, 0) * (R1(1, 2) * t1(2) - R1(2, 2) * t1(1)) -
               R1(0, 0) * (R2R(1, 0) * Rt(1) - R2R(1, 1) * Rt(0) + R2R(0, 2) * t2(2) - R2R(2, 2) * t2(0)) +
               R1(0, 2) * (R2R(1, 1) * Rt(2) - R2R(1, 2) * Rt(1) + R2R(0, 0) * t2(2) - R2R(2, 0) * t2(0));
    dR(1, 2) = R2R(1, 0) * (R1(1, 1) * t1(2) - R1(2, 1) * t1(1)) - R2R(1, 1) * (R1(1, 0) * t1(2) - R1(2, 0) * t1(1)) -
               R1(0, 0) * (R2R(1, 0) * Rt(2) - R2R(1, 2) * Rt(0) - R2R(0, 1) * t2(2) + R2R(2, 1) * t2(0)) -
               R1(0, 1) * (R2R(1, 1) * Rt(2) - R2R(1, 2) * Rt(1) + R2R(0, 0) * t2(2) - R2R(2, 0) * t2(0));
    dR(2, 0) = R2R(2, 1) * (R1(1, 2) * t1(2) - R1(2, 2) * t1(1)) - R2R(2, 2) * (R1(1, 1) * t1(2) - R1(2, 1) * t1(1)) +
               R1(0, 1) * (R2R(2, 0) * Rt(1) - R2R(2, 1) * Rt(0) - R2R(0, 2) * t2(1) + R2R(1, 2) * t2(0)) +
               R1(0, 2) * (R2R(2, 0) * Rt(2) - R2R(2, 2) * Rt(0) + R2R(0, 1) * t2(1) - R2R(1, 1) * t2(0));
    dR(2, 1) = R2R(2, 2) * (R1(1, 0) * t1(2) - R1(2, 0) * t1(1)) - R2R(2, 0) * (R1(1, 2) * t1(2) - R1(2, 2) * t1(1)) -
               R1(0, 0) * (R2R(2, 0) * Rt(1) - R2R(2, 1) * Rt(0) - R2R(0, 2) * t2(1) + R2R(1, 2) * t2(0)) +
               R1(0, 2) * (R2R(2, 1) * Rt(2) - R2R(2, 2) * Rt(1) - R2R(0, 0) * t2(1) + R2R(1, 0) * t2(0));
    dR(2, 2) = R2R(2, 0) * (R1(1, 1) * t1(2) - R1(2, 1) * t1(1)) - R2R(2, 1) * (R1(1, 0) * t1(2) - R1(2, 0) * t1(1)) -
               R1(0, 0) * (R2R(2, 0) * Rt(2) - R2R(2, 2) * Rt(0) + R2R(0, 1) * t2(1) - R2R(1, 1) * t2(0)) -
               R1(0, 1) * (R2R(2, 1) * Rt(2) - R2R(2, 2) * Rt(1) - R2R(0, 0) * t2(1) + R2R(1, 0) * t2(0));
    dR(3, 0) = R2R(0, 2) * (R1(0, 1) * t1(2) - R1(2, 1) * t1(0)) - R2R(0, 1) * (R1(0, 2) * t1(2) - R1(2, 2) * t1(0)) +
               R1(1, 1) * (R2R(0, 0) * Rt(1) - R2R(0, 1) * Rt(0) - R2R(1, 2) * t2(2) + R2R(2, 2) * t2(1)) +
               R1(1, 2) * (R2R(0, 0) * Rt(2) - R2R(0, 2) * Rt(0) + R2R(1, 1) * t2(2) - R2R(2, 1) * t2(1));
    dR(3, 1) = R2R(0, 0) * (R1(0, 2) * t1(2) - R1(2, 2) * t1(0)) - R2R(0, 2) * (R1(0, 0) * t1(2) - R1(2, 0) * t1(0)) -
               R1(1, 0) * (R2R(0, 0) * Rt(1) - R2R(0, 1) * Rt(0) - R2R(1, 2) * t2(2) + R2R(2, 2) * t2(1)) +
               R1(1, 2) * (R2R(0, 1) * Rt(2) - R2R(0, 2) * Rt(1) - R2R(1, 0) * t2(2) + R2R(2, 0) * t2(1));
    dR(3, 2) = R2R(0, 1) * (R1(0, 0) * t1(2) - R1(2, 0) * t1(0)) - R2R(0, 0) * (R1(0, 1) * t1(2) - R1(2, 1) * t1(0)) -
               R1(1, 0) * (R2R(0, 0) * Rt(2) - R2R(0, 2) * Rt(0) + R2R(1, 1) * t2(2) - R2R(2, 1) * t2(1)) -
               R1(1, 1) * (R2R(0, 1) * Rt(2) - R2R(0, 2) * Rt(1) - R2R(1, 0) * t2(2) + R2R(2, 0) * t2(1));
    dR(4, 0) = R2R(1, 2) * (R1(0, 1) * t1(2) - R1(2, 1) * t1(0)) - R2R(1, 1) * (R1(0, 2) * t1(2) - R1(2, 2) * t1(0)) +
               R1(1, 1) * (R2R(1, 0) * Rt(1) - R2R(1, 1) * Rt(0) + R2R(0, 2) * t2(2) - R2R(2, 2) * t2(0)) +
               R1(1, 2) * (R2R(1, 0) * Rt(2) - R2R(1, 2) * Rt(0) - R2R(0, 1) * t2(2) + R2R(2, 1) * t2(0));
    dR(4, 1) = R2R(1, 0) * (R1(0, 2) * t1(2) - R1(2, 2) * t1(0)) - R2R(1, 2) * (R1(0, 0) * t1(2) - R1(2, 0) * t1(0)) -
               R1(1, 0) * (R2R(1, 0) * Rt(1) - R2R(1, 1) * Rt(0) + R2R(0, 2) * t2(2) - R2R(2, 2) * t2(0)) +
               R1(1, 2) * (R2R(1, 1) * Rt(2) - R2R(1, 2) * Rt(1) + R2R(0, 0) * t2(2) - R2R(2, 0) * t2(0));
    dR(4, 2) = R2R(1, 1) * (R1(0, 0) * t1(2) - R1(2, 0) * t1(0)) - R2R(1, 0) * (R1(0, 1) * t1(2) - R1(2, 1) * t1(0)) -
               R1(1, 0) * (R2R(1, 0) * Rt(2) - R2R(1, 2) * Rt(0) - R2R(0, 1) * t2(2) + R2R(2, 1) * t2(0)) -
               R1(1, 1) * (R2R(1, 1) * Rt(2) - R2R(1, 2) * Rt(1) + R2R(0, 0) * t2(2) - R2R(2, 0) * t2(0));
    dR(5, 0) = R2R(2, 2) * (R1(0, 1) * t1(2) - R1(2, 1) * t1(0)) - R2R(2, 1) * (R1(0, 2) * t1(2) - R1(2, 2) * t1(0)) +
               R1(1, 1) * (R2R(2, 0) * Rt(1) - R2R(2, 1) * Rt(0) - R2R(0, 2) * t2(1) + R2R(1, 2) * t2(0)) +
               R1(1, 2) * (R2R(2, 0) * Rt(2) - R2R(2, 2) * Rt(0) + R2R(0, 1) * t2(1) - R2R(1, 1) * t2(0));
    dR(5, 1) = R2R(2, 0) * (R1(0, 2) * t1(2) - R1(2, 2) * t1(0)) - R2R(2, 2) * (R1(0, 0) * t1(2) - R1(2, 0) * t1(0)) -
               R1(1, 0) * (R2R(2, 0) * Rt(1) - R2R(2, 1) * Rt(0) - R2R(0, 2) * t2(1) + R2R(1, 2) * t2(0)) +
               R1(1, 2) * (R2R(2, 1) * Rt(2) - R2R(2, 2) * Rt(1) - R2R(0, 0) * t2(1) + R2R(1, 0) * t2(0));
    dR(5, 2) = R2R(2, 1) * (R1(0, 0) * t1(2) - R1(2, 0) * t1(0)) - R2R(2, 0) * (R1(0, 1) * t1(2) - R1(2, 1) * t1(0)) -
               R1(1, 0) * (R2R(2, 0) * Rt(2) - R2R(2, 2) * Rt(0) + R2R(0, 1) * t2(1) - R2R(1, 1) * t2(0)) -
               R1(1, 1) * (R2R(2, 1) * Rt(2) - R2R(2, 2) * Rt(1) - R2R(0, 0) * t2(1) + R2R(1, 0) * t2(0));
    dR(6, 0) = R2R(0, 1) * (R1(0, 2) * t1(1) - R1(1, 2) * t1(0)) - R2R(0, 2) * (R1(0, 1) * t1(1) - R1(1, 1) * t1(0)) +
               R1(2, 1) * (R2R(0, 0) * Rt(1) - R2R(0, 1) * Rt(0) - R2R(1, 2) * t2(2) + R2R(2, 2) * t2(1)) +
               R1(2, 2) * (R2R(0, 0) * Rt(2) - R2R(0, 2) * Rt(0) + R2R(1, 1) * t2(2) - R2R(2, 1) * t2(1));
    dR(6, 1) = R2R(0, 2) * (R1(0, 0) * t1(1) - R1(1, 0) * t1(0)) - R2R(0, 0) * (R1(0, 2) * t1(1) - R1(1, 2) * t1(0)) -
               R1(2, 0) * (R2R(0, 0) * Rt(1) - R2R(0, 1) * Rt(0) - R2R(1, 2) * t2(2) + R2R(2, 2) * t2(1)) +
               R1(2, 2) * (R2R(0, 1) * Rt(2) - R2R(0, 2) * Rt(1) - R2R(1, 0) * t2(2) + R2R(2, 0) * t2(1));
    dR(6, 2) = R2R(0, 0) * (R1(0, 1) * t1(1) - R1(1, 1) * t1(0)) - R2R(0, 1) * (R1(0, 0) * t1(1) - R1(1, 0) * t1(0)) -
               R1(2, 0) * (R2R(0, 0) * Rt(2) - R2R(0, 2) * Rt(0) + R2R(1, 1) * t2(2) - R2R(2, 1) * t2(1)) -
               R1(2, 1) * (R2R(0, 1) * Rt(2) - R2R(0, 2) * Rt(1) - R2R(1, 0) * t2(2) + R2R(2, 0) * t2(1));
    dR(7, 0) = R2R(1, 1) * (R1(0, 2) * t1(1) - R1(1, 2) * t1(0)) - R2R(1, 2) * (R1(0, 1) * t1(1) - R1(1, 1) * t1(0)) +
               R1(2, 1) * (R2R(1, 0) * Rt(1) - R2R(1, 1) * Rt(0) + R2R(0, 2) * t2(2) - R2R(2, 2) * t2(0)) +
               R1(2, 2) * (R2R(1, 0) * Rt(2) - R2R(1, 2) * Rt(0) - R2R(0, 1) * t2(2) + R2R(2, 1) * t2(0));
    dR(7, 1) = R2R(1, 2) * (R1(0, 0) * t1(1) - R1(1, 0) * t1(0)) - R2R(1, 0) * (R1(0, 2) * t1(1) - R1(1, 2) * t1(0)) -
               R1(2, 0) * (R2R(1, 0) * Rt(1) - R2R(1, 1) * Rt(0) + R2R(0, 2) * t2(2) - R2R(2, 2) * t2(0)) +
               R1(2, 2) * (R2R(1, 1) * Rt(2) - R2R(1, 2) * Rt(1) + R2R(0, 0) * t2(2) - R2R(2, 0) * t2(0));
    dR(7, 2) = R2R(1, 0) * (R1(0, 1) * t1(1) - R1(1, 1) * t1(0)) - R2R(1, 1) * (R1(0, 0) * t1(1) - R1(1, 0) * t1(0)) -
               R1(2, 0) * (R2R(1, 0) * Rt(2) - R2R(1, 2) * Rt(0) - R2R(0, 1) * t2(2) + R2R(2, 1) * t2(0)) -
               R1(2, 1) * (R2R(1, 1) * Rt(2) - R2R(1, 2) * Rt(1) + R2R(0, 0) * t2(2) - R2R(2, 0) * t2(0));
    dR(8, 0) = R2R(2, 1) * (R1(0, 2) * t1(1) - R1(1, 2) * t1(0)) - R2R(2, 2) * (R1(0, 1) * t1(1) - R1(1, 1) * t1(0)) +
               R1(2, 1) * (R2R(2, 0) * Rt(1) - R2R(2, 1) * Rt(0) - R2R(0, 2) * t2(1) + R2R(1, 2) * t2(0)) +
               R1(2, 2) * (R2R(2, 0) * Rt(2) - R2R(2, 2) * Rt(0) + R2R(0, 1) * t2(1) - R2R(1, 1) * t2(0));
    dR(8, 1) = R2R(2, 2) * (R1(0, 0) * t1(1) - R1(1, 0) * t1(0)) - R2R(2, 0) * (R1(0, 2) * t1(1) - R1(1, 2) * t1(0)) -
               R1(2, 0) * (R2R(2, 0) * Rt(1) - R2R(2, 1) * Rt(0) - R2R(0, 2) * t2(1) + R2R(1, 2) * t2(0)) +
               R1(2, 2) * (R2R(2, 1) * Rt(2) - R2R(2, 2) * Rt(1) - R2R(0, 0) * t2(1) + R2R(1, 0) * t2(0));
    dR(8, 2) = R2R(2, 0) * (R1(0, 1) * t1(1) - R1(1, 1) * t1(0)) - R2R(2, 1) * (R1(0, 0) * t1(1) - R1(1, 0) * t1(0)) -
               R1(2, 0) * (R2R(2, 0) * Rt(2) - R2R(2, 2) * Rt(0) + R2R(0, 1) * t2(1) - R2R(1, 1) * t2(0)) -
               R1(2, 1) * (R2R(2, 1) * Rt(2) - R2R(2, 2) * Rt(1) - R2R(0, 0) * t2(1) + R2R(1, 0) * t2(0));
    dt(0, 0) = R2R(0, 2) * R1(0, 1) - R2R(0, 1) * R1(0, 2);
    dt(0, 1) = R2R(0, 0) * R1(0, 2) - R2R(0, 2) * R1(0, 0);
    dt(0, 2) = R2R(0, 1) * R1(0, 0) - R2R(0, 0) * R1(0, 1);
    dt(1, 0) = R2R(1, 2) * R1(0, 1) - R2R(1, 1) * R1(0, 2);
    dt(1, 1) = R2R(1, 0) * R1(0, 2) - R2R(1, 2) * R1(0, 0);
    dt(1, 2) = R2R(1, 1) * R1(0, 0) - R2R(1, 0) * R1(0, 1);
    dt(2, 0) = R2R(2, 2) * R1(0, 1) - R2R(2, 1) * R1(0, 2);
    dt(2, 1) = R2R(2, 0) * R1(0, 2) - R2R(2, 2) * R1(0, 0);
    dt(2, 2) = R2R(2, 1) * R1(0, 0) - R2R(2, 0) * R1(0, 1);
    dt(3, 0) = R2R(0, 2) * R1(1, 1) - R2R(0, 1) * R1(1, 2);
    dt(3, 1) = R2R(0, 0) * R1(1, 2) - R2R(0, 2) * R1(1, 0);
    dt(3, 2) = R2R(0, 1) * R1(1, 0) - R2R(0, 0) * R1(1, 1);
    dt(4, 0) = R2R(1, 2) * R1(1, 1) - R2R(1, 1) * R1(1, 2);
    dt(4, 1) = R2R(1, 0) * R1(1, 2) - R2R(1, 2) * R1(1, 0);
    dt(4, 2) = R2R(1, 1) * R1(1, 0) - R2R(1, 0) * R1(1, 1);
    dt(5, 0) = R2R(2, 2) * R1(1, 1) - R2R(2, 1) * R1(1, 2);
    dt(5, 1) = R2R(2, 0) * R1(1, 2) - R2R(2, 2) * R1(1, 0);
    dt(5, 2) = R2R(2, 1) * R1(1, 0) - R2R(2, 0) * R1(1, 1);
    dt(6, 0) = R2R(0, 2) * R1(2, 1) - R2R(0, 1) * R1(2, 2);
    dt(6, 1) = R2R(0, 0) * R1(2, 2) - R2R(0, 2) * R1(2, 0);
    dt(6, 2) = R2R(0, 1) * R1(2, 0) - R2R(0, 0) * R1(2, 1);
    dt(7, 0) = R2R(1, 2) * R1(2, 1) - R2R(1, 1) * R1(2, 2);
    dt(7, 1) = R2R(1, 0) * R1(2, 2) - R2R(1, 2) * R1(2, 0);
    dt(7, 2) = R2R(1, 1) * R1(2, 0) - R2R(1, 0) * R1(2, 1);
    dt(8, 0) = R2R(2, 2) * R1(2, 1) - R2R(2, 1) * R1(2, 2);
    dt(8, 1) = R2R(2, 0) * R1(2, 2) - R2R(2, 2) * R1(2, 0);
    dt(8, 2) = R2R(2, 1) * R1(2, 0) - R2R(2, 0) * R1(2, 1);
}

template <typename ResidualWeightVectors = UniformWeightVectors, typename Accumulator = NormalAccumulator>
class GeneralizedPinholeRelativePoseRefiner : public RefinerBase<CameraPose, Accumulator> {
  public:
    GeneralizedPinholeRelativePoseRefiner(const std::vector<PairwiseMatches> &pairwise_matches,
                                          const std::vector<CameraPose> &camera1_ext,
                                          const std::vector<CameraPose> &camera2_ext,
                                          const ResidualWeightVectors &w = ResidualWeightVectors())
        : matches(pairwise_matches), cam1_ext(camera1_ext), cam2_ext(camera2_ext), weights(w) {
        this->num_params = 6;
    }

    double compute_residual(Accumulator &acc, const CameraPose &pose) {
        if constexpr (std::is_same_v<Accumulator, NormalAccumulator>) {
            double res_sum = 0.0;
            size_t count = 0;
            detail::dispatch_robust_loss(acc.loss_fcn.get(), [&](const auto &loss_eval) {
                for (size_t match_k = 0; match_k < matches.size(); ++match_k) {
                    const PairwiseMatches &m = matches[match_k];
                    const size_t n = m.x1.size();
                    if (n == 0) {
                        continue;
                    }
                    const Eigen::Vector4d &q1 = cam1_ext[m.cam_id1].q;
                    const Eigen::Vector3d &t1 = cam1_ext[m.cam_id1].t;
                    const Eigen::Vector4d &q2 = cam2_ext[m.cam_id2].q;
                    const Eigen::Vector3d &t2 = cam2_ext[m.cam_id2].t;

                    CameraPose relpose;
                    // R0 = R2 * R * R1'
                    relpose.q = quat_multiply(q2, quat_multiply(pose.q, quat_conj(q1)));
                    // t0 = t2 + R2 * t - R2 * R * R1' * t1
                    relpose.t = t2 + quat_rotate(q2, pose.t) - relpose.rotate(t1);

                    Eigen::Matrix3d E;
                    essential_from_R_t(relpose.R(), relpose.t, &E);
                    const double e00 = E(0, 0), e01 = E(0, 1), e02 = E(0, 2);
                    const double e10 = E(1, 0), e11 = E(1, 1), e12 = E(1, 2);
                    const double e20 = E(2, 0), e21 = E(2, 1), e22 = E(2, 2);
                    const auto &wk = weights[match_k];

                    for (size_t k = 0; k < n; ++k) {
                        const double x1_0 = m.x1[k](0), x1_1 = m.x1[k](1);
                        const double x2_0 = m.x2[k](0), x2_1 = m.x2[k](1);
                        const double Ex1_0 = e00 * x1_0 + e01 * x1_1 + e02;
                        const double Ex1_1 = e10 * x1_0 + e11 * x1_1 + e12;
                        const double Ex1_2 = e20 * x1_0 + e21 * x1_1 + e22;
                        const double C = x2_0 * Ex1_0 + x2_1 * Ex1_1 + Ex1_2;
                        const double Etx2_0 = e00 * x2_0 + e10 * x2_1 + e20;
                        const double Etx2_1 = e01 * x2_0 + e11 * x2_1 + e21;
                        const double nJc_sq = Ex1_0 * Ex1_0 + Ex1_1 * Ex1_1 + Etx2_0 * Etx2_0 + Etx2_1 * Etx2_1;
                        res_sum += wk[k] * loss_eval.loss_ratio(C * C, nJc_sq);
                    }
                    count += n;
                }
            });
            acc.add_residual_sum(res_sum, count);
        } else {
            for (size_t match_k = 0; match_k < matches.size(); ++match_k) {
                if (matches[match_k].x1.size() == 0) {
                    continue;
                }
                const PairwiseMatches &m = matches[match_k];
                Eigen::Vector4d q1 = cam1_ext[m.cam_id1].q;
                Eigen::Vector3d t1 = cam1_ext[m.cam_id1].t;

                Eigen::Vector4d q2 = cam2_ext[m.cam_id2].q;
                Eigen::Vector3d t2 = cam2_ext[m.cam_id2].t;

                CameraPose relpose;
                // R0 = R2 * R * R1'
                relpose.q = quat_multiply(q2, quat_multiply(pose.q, quat_conj(q1)));
                // t0 = t2 + R2 * t - R2 * R * R1' * t1
                relpose.t = t2 + quat_rotate(q2, pose.t) - relpose.rotate(t1);

                Eigen::Matrix3d E;
                essential_from_R_t(relpose.R(), relpose.t, &E);
                const double e00 = E(0, 0), e01 = E(0, 1), e02 = E(0, 2);
                const double e10 = E(1, 0), e11 = E(1, 1), e12 = E(1, 2);
                const double e20 = E(2, 0), e21 = E(2, 1), e22 = E(2, 2);

                for (size_t k = 0; k < m.x1.size(); ++k) {
                    const double x1_0 = m.x1[k](0), x1_1 = m.x1[k](1);
                    const double x2_0 = m.x2[k](0), x2_1 = m.x2[k](1);
                    const double Ex1_0 = e00 * x1_0 + e01 * x1_1 + e02;
                    const double Ex1_1 = e10 * x1_0 + e11 * x1_1 + e12;
                    const double Ex1_2 = e20 * x1_0 + e21 * x1_1 + e22;
                    const double C = x2_0 * Ex1_0 + x2_1 * Ex1_1 + Ex1_2;
                    const double Etx2_0 = e00 * x2_0 + e10 * x2_1 + e20;
                    const double Etx2_1 = e01 * x2_0 + e11 * x2_1 + e21;
                    const double nJc_sq = Ex1_0 * Ex1_0 + Ex1_1 * Ex1_1 + Etx2_0 * Etx2_0 + Etx2_1 * Etx2_1;
                    acc.add_residual(C / std::sqrt(nJc_sq), weights[match_k][k]);
                }
            }
        }
        return acc.get_residual();
    }

    void compute_jacobian(Accumulator &acc, const CameraPose &pose) {
        const Eigen::Matrix3d R = pose.R();

        if constexpr (std::is_same_v<Accumulator, NormalAccumulator>) {
            LocalNormalBlock<6> local;
            detail::dispatch_robust_loss(acc.loss_fcn.get(), [&](const auto &loss_eval) {
                for (size_t match_k = 0; match_k < matches.size(); ++match_k) {
                    const PairwiseMatches &m = matches[match_k];
                    const size_t n = m.x1.size();
                    if (n == 0) {
                        continue;
                    }

                    const Eigen::Vector4d &q1 = cam1_ext[m.cam_id1].q;
                    const Eigen::Matrix3d R1 = quat_to_rotmat(q1);
                    const Eigen::Vector3d &t1 = cam1_ext[m.cam_id1].t;

                    const Eigen::Vector4d &q2 = cam2_ext[m.cam_id2].q;
                    const Eigen::Matrix3d R2 = quat_to_rotmat(q2);
                    const Eigen::Vector3d &t2 = cam2_ext[m.cam_id2].t;

                    CameraPose relpose;
                    relpose.q = quat_multiply(q2, quat_multiply(pose.q, quat_conj(q1)));
                    relpose.t = t2 + R2 * pose.t - relpose.rotate(t1);
                    Eigen::Matrix3d E;
                    essential_from_R_t(relpose.R(), relpose.t, &E);

                    Eigen::Matrix<double, 9, 3> dR;
                    Eigen::Matrix<double, 9, 3> dt;
                    deriv_essential_wrt_pose(R1, t1, R2, t2, R, pose.t, dR, dt);

                    const double e00 = E(0, 0), e01 = E(0, 1), e02 = E(0, 2);
                    const double e10 = E(1, 0), e11 = E(1, 1), e12 = E(1, 2);
                    const double e20 = E(2, 0), e21 = E(2, 1), e22 = E(2, 2);
                    const auto &wk = weights[match_k];

                    for (size_t k = 0; k < n; ++k) {
                        const double x1_0 = m.x1[k](0), x1_1 = m.x1[k](1);
                        const double x2_0 = m.x2[k](0), x2_1 = m.x2[k](1);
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
                        const double weight = wk[k] * loss_eval.weight(r2);
                        if (weight == 0.0) {
                            continue;
                        }

                        Eigen::Matrix<double, 1, 9> dF;
                        dF(0) = x1_0 * x2_0 - s * (Ex1_0 * x1_0 + Etx2_0 * x2_0);
                        dF(1) = x1_0 * x2_1 - s * (Ex1_1 * x1_0 + Etx2_0 * x2_1);
                        dF(2) = x1_0 - s * Etx2_0;
                        dF(3) = x1_1 * x2_0 - s * (Ex1_0 * x1_1 + Etx2_1 * x2_0);
                        dF(4) = x1_1 * x2_1 - s * (Ex1_1 * x1_1 + Etx2_1 * x2_1);
                        dF(5) = x1_1 - s * Etx2_1;
                        dF(6) = x2_0 - s * Ex1_0;
                        dF(7) = x2_1 - s * Ex1_1;
                        dF(8) = 1.0;

                        const Eigen::Matrix<double, 1, 3> j_rot = dF * dR;
                        const Eigen::Matrix<double, 1, 3> j_trans = dF * dt;
                        const double J_raw[6] = {j_rot(0), j_rot(1), j_rot(2), j_trans(0), j_trans(1), j_trans(2)};
                        local.add_1d_scaled(J_raw, weight * inv_nJc_sq, weight * s);
                    }
                }
            });
            local.flush_to(acc);
        } else {
            for (size_t match_k = 0; match_k < matches.size(); ++match_k) {
                const PairwiseMatches &m = matches[match_k];
                if (m.x1.size() == 0) {
                    continue;
                }

                Eigen::Vector4d q1 = cam1_ext[m.cam_id1].q;
                Eigen::Matrix3d R1 = quat_to_rotmat(q1);
                Eigen::Vector3d t1 = cam1_ext[m.cam_id1].t;

                Eigen::Vector4d q2 = cam2_ext[m.cam_id2].q;
                Eigen::Matrix3d R2 = quat_to_rotmat(q2);
                Eigen::Vector3d t2 = cam2_ext[m.cam_id2].t;

                CameraPose relpose;
                relpose.q = quat_multiply(q2, quat_multiply(pose.q, quat_conj(q1)));
                relpose.t = t2 + R2 * pose.t - relpose.rotate(t1);
                Eigen::Matrix3d E;
                essential_from_R_t(relpose.R(), relpose.t, &E);

                Eigen::Matrix<double, 9, 3> dR;
                Eigen::Matrix<double, 9, 3> dt;
                deriv_essential_wrt_pose(R1, t1, R2, t2, R, pose.t, dR, dt);

                const double e00 = E(0, 0), e01 = E(0, 1), e02 = E(0, 2);
                const double e10 = E(1, 0), e11 = E(1, 1), e12 = E(1, 2);
                const double e20 = E(2, 0), e21 = E(2, 1), e22 = E(2, 2);

                for (size_t k = 0; k < m.x1.size(); ++k) {
                    const double x1_0 = m.x1[k](0), x1_1 = m.x1[k](1);
                    const double x2_0 = m.x2[k](0), x2_1 = m.x2[k](1);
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

                    Eigen::Matrix<double, 1, 9> dF;
                    dF(0) = x1_0 * x2_0 - s * (Ex1_0 * x1_0 + Etx2_0 * x2_0);
                    dF(1) = x1_0 * x2_1 - s * (Ex1_1 * x1_0 + Etx2_0 * x2_1);
                    dF(2) = x1_0 - s * Etx2_0;
                    dF(3) = x1_1 * x2_0 - s * (Ex1_0 * x1_1 + Etx2_1 * x2_0);
                    dF(4) = x1_1 * x2_1 - s * (Ex1_1 * x1_1 + Etx2_1 * x2_1);
                    dF(5) = x1_1 - s * Etx2_1;
                    dF(6) = x2_0 - s * Ex1_0;
                    dF(7) = x2_1 - s * Ex1_1;
                    dF(8) = 1.0;
                    dF *= inv_nJ_C;

                    Eigen::Matrix<double, 1, 6> J;
                    J.block<1, 3>(0, 0) = dF * dR;
                    J.block<1, 3>(0, 3) = dF * dt;

                    acc.add_jacobian(r, J, weights[match_k][k]);
                }
            }
        }
    }

    CameraPose step(const Eigen::VectorXd &dp, const CameraPose &pose) const {
        CameraPose pose_new;
        pose_new.q = quat_step_post(pose.q, dp.block<3, 1>(0, 0));
        pose_new.t = pose.t + pose.rotate(dp.block<3, 1>(3, 0));
        return pose_new;
    }
    typedef CameraPose param_t;

  private:
    const std::vector<PairwiseMatches> &matches;
    const std::vector<CameraPose> &cam1_ext;
    const std::vector<CameraPose> &cam2_ext;
    const ResidualWeightVectors &weights;
};
} // namespace poselib

#endif