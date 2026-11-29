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

#ifndef POSELIB_CAMERA_MODELS_H_
#define POSELIB_CAMERA_MODELS_H_

#include <Eigen/Dense>
#include <PoseLib/types.h>
#include <string>
#include <vector>

namespace poselib {

// c.f. https://github.com/colmap/colmap/blob/main/src/colmap/sensor/models.h
enum CameraModelId {
    INVALID = -1,
    SIMPLE_PINHOLE = 0,
    PINHOLE = 1,
    SIMPLE_RADIAL = 2,
    RADIAL = 3,
    OPENCV = 4,
    OPENCV_FISHEYE = 5,
    FULL_OPENCV = 6,
    FOV = 7,
    SIMPLE_RADIAL_FISHEYE = 8,
    RADIAL_FISHEYE = 9,
    THIN_PRISM_FISHEYE = 10,
    RAD_TAN_THIN_PRISM_FISHEYE = 11,
    RADIAL_1D = 99,
    SPHERICAL = 100,
    DIVISION = 101,
    SIMPLE_DIVISION = 102
};

struct Camera;

// Camera::model_id. It converts to int, so it can be read and compared as before, but it can not be assigned:
// the model of a camera is fixed when the camera is constructed (assign a whole new Camera to change it).
class CameraModelIdValue {
  public:
    operator int() const { return id_; }

    CameraModelIdValue(const CameraModelIdValue &) = default;
    CameraModelIdValue &operator=(const CameraModelIdValue &) = delete;

  private:
    explicit CameraModelIdValue(int id) : id_(id) {}
    int id_;
    friend struct Camera;
};

// Camera::params. The number of parameters is fixed by the camera model: single parameters can be read and changed
// (params[i] = ...), and the whole vector can be replaced by one of the same length, but the length can not change.
class CameraParams {
  public:
    CameraParams(const CameraParams &) = default;
    CameraParams(CameraParams &&) noexcept = default;

    double &operator[](size_t i) { return values_[i]; }
    const double &operator[](size_t i) const { return values_[i]; }
    double &at(size_t i) { return values_.at(i); }
    const double &at(size_t i) const { return values_.at(i); }
    size_t size() const { return values_.size(); }
    bool empty() const { return values_.empty(); }
    double *data() { return values_.data(); }
    const double *data() const { return values_.data(); }
    std::vector<double>::iterator begin() { return values_.begin(); }
    std::vector<double>::iterator end() { return values_.end(); }
    std::vector<double>::const_iterator begin() const { return values_.begin(); }
    std::vector<double>::const_iterator end() const { return values_.end(); }

    // Read-only access as a std::vector, e.g. for the camera model functions
    const std::vector<double> &vector() const { return values_; }
    operator const std::vector<double> &() const { return values_; }

    // Replaces all parameters. Throws std::invalid_argument if the length differs.
    CameraParams &operator=(const std::vector<double> &p);
    CameraParams &operator=(const CameraParams &p) { return *this = p.values_; }

  private:
    CameraParams() = default;
    std::vector<double> values_;
    friend struct Camera;
};

struct Camera {
    CameraModelIdValue model_id;
    int width;
    int height;
    CameraParams params;

    // Throw std::invalid_argument for an unknown model or if params is non-empty and its length does not match the
    // model. Empty params are filled with defaults (see init_params).
    Camera();
    Camera(int model_id);
    Camera(const std::string &model_name, const std::vector<double> &params, int width = 0, int height = 0);
    Camera(int model_id, const std::vector<double> &params, int width = 0, int height = 0);
    Camera(const std::string &init_txt);

    // Whole cameras can be copied and assigned (this is the way to change the model of a camera)
    Camera(const Camera &other) = default;
    Camera(Camera &&other) noexcept = default;
    Camera &operator=(const Camera &other);
    Camera &operator=(Camera &&other) noexcept;

    // Ensures the parameters are valid
    // If params are empty they are initialized with defaults:
    // If width/height are non-zero
    //  focal = max(width, height) * 1.2
    //  principal point = (width,height)/2
    //  extra params = 0.0
    // Else
    //  focal = 1.0
    //  principal point = extra params = 0.0
    // Throws std::invalid_argument for an unknown model or if the number of params does not match the model.
    void init_params();

    // Projection and distortion (2d to 3d)
    void project(const Eigen::Vector3d &x, Eigen::Vector2d *xp) const;
    void project_with_jac(const Eigen::Vector3d &x, Eigen::Vector2d *xp, Eigen::Matrix<double, 2, 3> *jac,
                          Eigen::Matrix<double, 2, Eigen::Dynamic> *jac_params = nullptr) const;
    void unproject(const Eigen::Vector2d &xp, Eigen::Vector3d *x) const;
    void unproject_with_jac(const Eigen::Vector2d &xp, Eigen::Vector3d *x, Eigen::Matrix<double, 3, 2> *jac,
                            Eigen::Matrix<double, 3, Eigen::Dynamic> *jac_params = nullptr) const;

    // Pinhole wrappers (old colmap-style 2d to 2d)
    void project(const Eigen::Vector2d &x, Eigen::Vector2d *xp) const {
        Eigen::Vector3d x3d(x(0), x(1), 1.0);
        x3d.normalize();
        project(x3d, xp);
    }
    void project_with_jac(const Eigen::Vector2d &x, Eigen::Vector2d *xp, Eigen::Matrix2d *jac) const {
        throw std::runtime_error("old project_with_jac called. No longer supported.");
    }
    void unproject(const Eigen::Vector2d &xp, Eigen::Vector2d *x) const {
        Eigen::Vector3d x3d;
        unproject(xp, &x3d);
        *x = x3d.hnormalized();
    }

    // vector wrappers for the project/unprojection
    void project(const std::vector<Eigen::Vector3d> &x, std::vector<Eigen::Vector2d> *xp) const;
    void project_with_jac(const std::vector<Eigen::Vector3d> &x, std::vector<Eigen::Vector2d> *xp,
                          std::vector<Eigen::Matrix<double, 2, 3>> *jac_point,
                          std::vector<Eigen::Matrix<double, 2, Eigen::Dynamic>> *jac_param = nullptr) const;
    void unproject(const std::vector<Eigen::Vector2d> &xp, std::vector<Eigen::Vector3d> *x) const;
    void unproject_with_jac(const std::vector<Eigen::Vector2d> &xp, std::vector<Eigen::Vector3d> *x,
                            std::vector<Eigen::Matrix<double, 3, 2>> *jac_point,
                            std::vector<Eigen::Matrix<double, 3, Eigen::Dynamic>> *jac_param = nullptr) const;

    // Update the camera parameters such that the projections are rescaled
    void rescale(double scale);
    // Return camera model as string
    std::string model_name() const;
    // Returns focal length (average in case of non-unit aspect ratio)
    double focal() const;
    double focal_x() const;
    double focal_y() const;
    void set_focal(double f);
    Eigen::Vector2d principal_point() const;
    void set_principal_point(double cx, double cy);
    void set_principal_point(const Eigen::Vector2d &pp) { set_principal_point(pp(0), pp(1)); }

    Eigen::Matrix3d calib_matrix() const;

    double max_dim() const {
        int m_dim = std::max(width, height);
        if (m_dim <= 0) {
            return 1.0;
        } else {
            return static_cast<double>(m_dim);
        }
    }

    std::vector<size_t> focal_idx() const;
    std::vector<size_t> principal_point_idx() const;
    std::vector<size_t> extra_idx() const;

    // Parses a camera from a line from cameras.txt (replacing model, size and params), returns the camera_id
    // Throws std::invalid_argument for an unknown model or if the number of params does not match the model.
    int initialize_from_txt(const std::string &line);
    // Creates line for cameras.txt (inverse of initialize_from_txt)
    // If camera_id == -1 it is ommited
    std::string to_cameras_txt(int camera_id = -1) const;

    // Returns string explaining the params vector
    std::string params_info() const;

    // helpers for camera model ids
    static int id_from_string(const std::string &model_name);
    static std::string name_from_id(int id);

    // helper for refinement
    std::vector<size_t> get_param_refinement_idx(const BundleOptions &opt);
};

#define SETUP_CAMERA_SHARED_DEFS(ClassName, ModelName, ModelId)                                                        \
    class ClassName {                                                                                                  \
      public:                                                                                                          \
        static void project(const std::vector<double> &params, const Eigen::Vector3d &x, Eigen::Vector2d *xp);         \
        static void project_with_jac(const std::vector<double> &params, const Eigen::Vector3d &x, Eigen::Vector2d *xp, \
                                     Eigen::Matrix<double, 2, 3> *jac_point,                                           \
                                     Eigen::Matrix<double, 2, Eigen::Dynamic> *jac_param = nullptr);                   \
        static void unproject(const std::vector<double> &params, const Eigen::Vector2d &xp, Eigen::Vector3d *x);       \
        static void unproject_with_jac(const std::vector<double> &params, const Eigen::Vector2d &xp,                   \
                                       Eigen::Vector3d *x, Eigen::Matrix<double, 3, 2> *jac_point,                     \
                                       Eigen::Matrix<double, 3, Eigen::Dynamic> *jac_params = nullptr);                \
        static const std::vector<size_t> focal_idx;                                                                    \
        static const std::vector<size_t> principal_point_idx;                                                          \
        static const std::vector<size_t> extra_idx;                                                                    \
        static const size_t num_params;                                                                                \
        static const std::string params_info();                                                                        \
        static const int model_id = ModelId;                                                                           \
        static const std::string to_string() { return ModelName; }                                                     \
    };

SETUP_CAMERA_SHARED_DEFS(NullCameraModel, "NULL", CameraModelId::INVALID);
SETUP_CAMERA_SHARED_DEFS(SimplePinholeCameraModel, "SIMPLE_PINHOLE", CameraModelId::SIMPLE_PINHOLE);
SETUP_CAMERA_SHARED_DEFS(PinholeCameraModel, "PINHOLE", CameraModelId::PINHOLE);
SETUP_CAMERA_SHARED_DEFS(SimpleRadialCameraModel, "SIMPLE_RADIAL", CameraModelId::SIMPLE_RADIAL);
SETUP_CAMERA_SHARED_DEFS(RadialCameraModel, "RADIAL", CameraModelId::RADIAL);
SETUP_CAMERA_SHARED_DEFS(OpenCVCameraModel, "OPENCV", CameraModelId::OPENCV);
SETUP_CAMERA_SHARED_DEFS(OpenCVFisheyeCameraModel, "OPENCV_FISHEYE", CameraModelId::OPENCV_FISHEYE);
SETUP_CAMERA_SHARED_DEFS(FullOpenCVCameraModel, "FULL_OPENCV", CameraModelId::FULL_OPENCV);
SETUP_CAMERA_SHARED_DEFS(FOVCameraModel, "FOV", CameraModelId::FOV);
SETUP_CAMERA_SHARED_DEFS(SimpleRadialFisheyeCameraModel, "SIMPLE_RADIAL_FISHEYE", CameraModelId::SIMPLE_RADIAL_FISHEYE);
SETUP_CAMERA_SHARED_DEFS(RadialFisheyeCameraModel, "RADIAL_FISHEYE", CameraModelId::RADIAL_FISHEYE);
SETUP_CAMERA_SHARED_DEFS(ThinPrismFisheyeCameraModel, "THIN_PRISM_FISHEYE", CameraModelId::THIN_PRISM_FISHEYE);
SETUP_CAMERA_SHARED_DEFS(RadTanThinPrismFisheyeCameraModel, "RAD_TAN_THIN_PRISM_FISHEYE",
                         CameraModelId::RAD_TAN_THIN_PRISM_FISHEYE);
SETUP_CAMERA_SHARED_DEFS(Radial1DCameraModel, "1D_RADIAL", CameraModelId::RADIAL_1D);
SETUP_CAMERA_SHARED_DEFS(SphericalCameraModel, "SPHERICAL", CameraModelId::SPHERICAL);
SETUP_CAMERA_SHARED_DEFS(DivisionCameraModel, "DIVISION", CameraModelId::DIVISION);
SETUP_CAMERA_SHARED_DEFS(SimpleDivisionCameraModel, "SIMPLE_DIVISION", CameraModelId::SIMPLE_DIVISION);

#define SWITCH_CAMERA_MODELS                                                                                           \
    SWITCH_CAMERA_MODEL_CASE(NullCameraModel)                                                                          \
    SWITCH_CAMERA_MODEL_CASE(SimplePinholeCameraModel)                                                                 \
    SWITCH_CAMERA_MODEL_CASE(PinholeCameraModel)                                                                       \
    SWITCH_CAMERA_MODEL_CASE(SimpleRadialCameraModel)                                                                  \
    SWITCH_CAMERA_MODEL_CASE(RadialCameraModel)                                                                        \
    SWITCH_CAMERA_MODEL_CASE(OpenCVCameraModel)                                                                        \
    SWITCH_CAMERA_MODEL_CASE(FullOpenCVCameraModel)                                                                    \
    SWITCH_CAMERA_MODEL_CASE(OpenCVFisheyeCameraModel)                                                                 \
    SWITCH_CAMERA_MODEL_CASE(FOVCameraModel)                                                                           \
    SWITCH_CAMERA_MODEL_CASE(SimpleRadialFisheyeCameraModel)                                                           \
    SWITCH_CAMERA_MODEL_CASE(RadialFisheyeCameraModel)                                                                 \
    SWITCH_CAMERA_MODEL_CASE(ThinPrismFisheyeCameraModel)                                                              \
    SWITCH_CAMERA_MODEL_CASE(RadTanThinPrismFisheyeCameraModel)                                                        \
    SWITCH_CAMERA_MODEL_CASE(Radial1DCameraModel)                                                                      \
    SWITCH_CAMERA_MODEL_CASE(SphericalCameraModel)                                                                     \
    SWITCH_CAMERA_MODEL_CASE(DivisionCameraModel)                                                                      \
    SWITCH_CAMERA_MODEL_CASE(SimpleDivisionCameraModel);

#define SWITCH_CAMERA_MODELS_DEFAULT_UNPROJECT_WITH_JAC                                                                \
    SWITCH_CAMERA_MODEL_CASE(NullCameraModel)                                                                          \
    SWITCH_CAMERA_MODEL_CASE(SimplePinholeCameraModel)                                                                 \
    SWITCH_CAMERA_MODEL_CASE(PinholeCameraModel)                                                                       \
    SWITCH_CAMERA_MODEL_CASE(SimpleRadialCameraModel)                                                                  \
    SWITCH_CAMERA_MODEL_CASE(RadialCameraModel)                                                                        \
    SWITCH_CAMERA_MODEL_CASE(OpenCVCameraModel)                                                                        \
    SWITCH_CAMERA_MODEL_CASE(FullOpenCVCameraModel)                                                                    \
    SWITCH_CAMERA_MODEL_CASE(OpenCVFisheyeCameraModel)                                                                 \
    SWITCH_CAMERA_MODEL_CASE(FOVCameraModel)                                                                           \
    SWITCH_CAMERA_MODEL_CASE(SimpleRadialFisheyeCameraModel)                                                           \
    SWITCH_CAMERA_MODEL_CASE(RadialFisheyeCameraModel)                                                                 \
    SWITCH_CAMERA_MODEL_CASE(ThinPrismFisheyeCameraModel)                                                              \
    SWITCH_CAMERA_MODEL_CASE(RadTanThinPrismFisheyeCameraModel)                                                        \
    SWITCH_CAMERA_MODEL_CASE(Radial1DCameraModel)                                                                      \
    SWITCH_CAMERA_MODEL_CASE(SphericalCameraModel);

#undef SETUP_CAMERA_SHARED_DEFS

} // namespace poselib

#endif