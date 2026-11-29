#include "../helpers.h"
#include "../pybind11_extension.h"

#include <PoseLib/poselib.h>
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace poselib {
namespace {

py::dict RansacOptions_wrapper(py::dict overwrite) {
    RansacOptions opt;
    update_ransac_options(overwrite, opt);
    py::dict result;
    write_to_dict(opt, result);
    return result;
}

py::dict BundleOptions_wrapper(py::dict overwrite) {
    BundleOptions opt;
    update_bundle_options(overwrite, opt);
    py::dict result;
    write_to_dict(opt, result);
    return result;
}

} // namespace

void register_types(py::module &m) {
    py::classh<CameraPose>(m, "CameraPose")
        .def(py::init<>())
        .def_readwrite("q", &CameraPose::q)
        .def_readwrite("t", &CameraPose::t)
        .def_property("R", &CameraPose::R,
                      [](CameraPose &self, Eigen::Matrix3d R_new) { self.q = rotmat_to_quat(R_new); })
        .def_property("Rt", &CameraPose::Rt,
                      [](CameraPose &self, Eigen::Matrix<double, 3, 4> Rt_new) {
                          self.q = rotmat_to_quat(Rt_new.leftCols<3>());
                          self.t = Rt_new.col(3);
                      })
        .def("center", &CameraPose::center, "Returns the camera center (c=-R^T*t).")
        .def("__repr__", [](const CameraPose &a) {
            return "[q: " + toString(a.q.transpose()) + ", " + "t: " + toString(a.t.transpose()) + "]";
        });

    py::classh<MonoDepthTwoViewGeometry>(m, "MonoDepthTwoViewGeometry")
        .def(py::init<>())
        .def(py::init<const Eigen::Vector4d &, const Eigen::Vector3d &, double, double, double>())
        .def(py::init<const Eigen::Vector4d &, const Eigen::Vector3d &, double>())
        .def(py::init<const Eigen::Matrix3d &, const Eigen::Vector3d &, double, double, double>())
        .def(py::init<const Eigen::Matrix3d &, const Eigen::Vector3d &, double>())
        .def(py::init<const CameraPose &>())
        .def(py::init<const CameraPose &, double>())
        .def(py::init<const CameraPose &, double, double, double>())
        .def_readwrite("pose", &MonoDepthTwoViewGeometry::pose)
        .def_readwrite("scale", &MonoDepthTwoViewGeometry::scale)
        .def_readwrite("shift1", &MonoDepthTwoViewGeometry::shift1)
        .def_readwrite("shift2", &MonoDepthTwoViewGeometry::shift2)
        .def("__repr__", [](const MonoDepthTwoViewGeometry &a) {
            return "[q: " + toString(a.pose.q.transpose()) + ", " + "t: " + toString(a.pose.t.transpose()) + ", " +
                   "scale: " + std::to_string(a.scale) + ", " + "shift1: " + std::to_string(a.shift1) + ", " +
                   "shift2: " + std::to_string(a.shift2) + "]";
        });

    // Live view of Camera.params: items can be read and written in place, the length is fixed by the camera model
    auto normalize_index = [](const CameraParams &self, py::ssize_t i) {
        const py::ssize_t n = static_cast<py::ssize_t>(self.size());
        if (i < 0) {
            i += n;
        }
        if (i < 0 || i >= n) {
            throw py::index_error("Camera params index out of range");
        }
        return static_cast<size_t>(i);
    };
    py::classh<CameraParams>(m, "CameraParams")
        .def("__len__", &CameraParams::size)
        .def("__getitem__",
             [normalize_index](const CameraParams &self, py::ssize_t i) { return self[normalize_index(self, i)]; })
        .def("__getitem__",
             [](const CameraParams &self, const py::slice &slice) {
                 size_t start = 0, stop = 0, step = 0, length = 0;
                 if (!slice.compute(self.size(), &start, &stop, &step, &length)) {
                     throw py::error_already_set();
                 }
                 std::vector<double> out(length);
                 for (size_t k = 0; k < length; ++k, start += step) {
                     out[k] = self[start];
                 }
                 return out;
             })
        .def("__setitem__", [normalize_index](CameraParams &self, py::ssize_t i,
                                              double value) { self[normalize_index(self, i)] = value; })
        .def(
            "__iter__", [](const CameraParams &self) { return py::make_iterator(self.begin(), self.end()); },
            py::keep_alive<0, 1>())
        .def(
            "__eq__", [](const CameraParams &self, const std::vector<double> &other) { return self.vector() == other; },
            py::is_operator())
        .def("tolist", [](const CameraParams &self) { return self.vector(); }, "Returns a copy of the params as a list.")
        .def("__repr__", [](const CameraParams &self) { return py::repr(py::cast(self.vector())); });

    py::classh<Camera>(m, "Camera")
        .def(py::init<>(), "Camera with the null model (identity intrinsics).")
        .def(py::init<int>(), py::arg("model_id"), "Camera of the given model id with default params.")
        .def(py::init<const std::string &, const std::vector<double> &, int, int>(), py::arg("model_name"),
             py::arg("params"), py::arg("width") = 0, py::arg("height") = 0,
             "Camera of the given model. Empty params are filled with defaults.")
        .def(py::init<int, const std::vector<double> &, int, int>(), py::arg("model_id"), py::arg("params"),
             py::arg("width") = 0, py::arg("height") = 0,
             "Camera of the given model id. Empty params are filled with defaults.")
        .def(py::init<const std::string &>(), py::arg("init_txt"),
             "Camera from a model name (default params) or a cameras.txt line.")
        .def(py::init<const Camera &>(), py::arg("other"), "Copy of another camera.")
        .def(py::init([](const py::dict &dict) { return camera_from_dict(dict); }))
        .def_property_readonly("model_id", [](const Camera &self) { return static_cast<int>(self.model_id); },
                               "Camera model id. Fixed at construction: create a new Camera to change the model.")
        .def_readwrite("width", &Camera::width)
        .def_readwrite("height", &Camera::height)
        .def_property(
            "params",
            py::cpp_function([](Camera &self) -> CameraParams & { return self.params; },
                             py::return_value_policy::reference_internal),
            [](Camera &self, const std::vector<double> &params) { self.params = params; },
            "Camera parameters (see params_info()), a live view: camera.params[i] = v changes the camera. Can be "
            "replaced by a sequence of the same length only. Use params.tolist() for a copy.")
        .def("focal", &Camera::focal, "Returns the camera focal length.")
        .def("focal_x", &Camera::focal_x, "Returns the camera focal_x.")
        .def("focal_y", &Camera::focal_y, "Returns the camera focal_y.")
        .def("model_name", &Camera::model_name, "Returns the camera model name.")
        .def("principal_point", &Camera::principal_point, "Returns the camera principal point.")
        .def("set_focal", &Camera::set_focal, "Sets the camera focal length.")
        .def("set_principal_point", py::overload_cast<double, double>(&Camera::set_principal_point), "Sets the camera principal point.")
        .def("set_principal_point", py::overload_cast<const Eigen::Vector2d &>(&Camera::set_principal_point), "Sets the camera principal point.")
        .def("calib_matrix", &Camera::calib_matrix, "Returns the 3x3 calibration matrix.")
        .def("focal_idx", &Camera::focal_idx, "Returns indices of focal length parameters.")
        .def("principal_point_idx", &Camera::principal_point_idx, "Returns indices of principal point parameters.")
        .def("extra_idx", &Camera::extra_idx, "Returns indices of extra (distortion) parameters.")
        .def("initialize_from_txt", &Camera::initialize_from_txt, "Initialize camera from a cameras.txt line")
        .def("project",
             [](Camera &self, std::vector<Eigen::Vector3d> &x) {
                 std::vector<Eigen::Vector2d> xp;
                 self.project(x, &xp);
                 return xp;
             })
        .def("project_with_jac",
             [](Camera &self, std::vector<Eigen::Vector3d> &x) {
                 std::vector<Eigen::Vector2d> xp;
                 std::vector<Eigen::Matrix<double, 2, 3>> jac;
                 self.project_with_jac(x, &xp, &jac);
                 return std::make_pair(xp, jac);
             })
        .def("unproject",
             [](Camera &self, std::vector<Eigen::Vector2d> &xp) {
                 std::vector<Eigen::Vector3d> x;
                 self.unproject(xp, &x);
                 return x;
             })
        .def("todict",
             [](const Camera &self) {
                 py::dict dict;
                 dict["model"] = self.model_name();
                 dict["width"] = self.width;
                 dict["height"] = self.height;
                 dict["params"] = self.params.vector();
                 return dict;
             })
        .def("__repr__", [](const Camera &a) { return a.to_cameras_txt(); });

    py::classh<Image>(m, "Image")
        .def(py::init<>())
        .def(py::init<const CameraPose &, const Camera &>())
        .def_readwrite("camera", &Image::camera)
        .def_readwrite("pose", &Image::pose)
        .def("__repr__", [](const Image &a) {
            return "[pose q: " + toString(a.pose.q.transpose()) + ", t: " + toString(a.pose.t.transpose()) +
                   ", camera: " + a.camera.to_cameras_txt() + "]";
        });

    py::classh<ImagePair>(m, "ImagePair")
        .def(py::init<>())
        .def(py::init<const CameraPose &, const Camera &, const Camera &>())
        .def_readwrite("pose", &ImagePair::pose)
        .def_readwrite("camera1", &ImagePair::camera1)
        .def_readwrite("camera2", &ImagePair::camera2)
        .def("__repr__", [](const ImagePair &a) {
            return "[pose q: " + toString(a.pose.q.transpose()) + ", t: " + toString(a.pose.t.transpose()) +
                   ", camera1: " + a.camera1.to_cameras_txt() + ", camera2: " + a.camera2.to_cameras_txt() + "]";
        });

    py::classh<ProjectiveImagePair>(m, "ProjectiveImagePair")
        .def(py::init<>())
        .def(py::init<const Eigen::Matrix3d, const Camera &, const Camera &>())
        .def_readwrite("F", &ProjectiveImagePair::F)
        .def_readwrite("camera1", &ProjectiveImagePair::camera1)
        .def_readwrite("camera2", &ProjectiveImagePair::camera2)
        .def("__repr__", [](const ProjectiveImagePair &a) {
            return "[F: [3x3], camera1: " + a.camera1.to_cameras_txt() +
                   ", camera2: " + a.camera2.to_cameras_txt() + "]";
        });

    py::classh<MonoDepthImagePair>(m, "MonoDepthImagePair")
        .def(py::init<>())
        .def(py::init<const MonoDepthTwoViewGeometry &, const Camera &, const Camera &>())
        .def_readwrite("geometry", &MonoDepthImagePair::geometry)
        .def_readwrite("camera1", &MonoDepthImagePair::camera1)
        .def_readwrite("camera2", &MonoDepthImagePair::camera2)
        .def("__repr__", [](const MonoDepthImagePair &a) {
            return "[[pose q: " + toString(a.geometry.pose.q.transpose()) +
                   ", t: " + toString(a.geometry.pose.t.transpose()) + ", scale: " + std::to_string(a.geometry.scale) +
                   ", shift1: " + std::to_string(a.geometry.shift1) + ", shift2: " + std::to_string(a.geometry.shift2) +
                   "], camera1: " + a.camera1.to_cameras_txt() + ", camera2: " + a.camera2.to_cameras_txt() + "]";
        });

    py::classh<PairwiseMatches>(m, "PairwiseMatches")
        .def(py::init<>())
        .def_readwrite("cam_id1", &PairwiseMatches::cam_id1)
        .def_readwrite("cam_id2", &PairwiseMatches::cam_id2)
        .def_readwrite("x1", &PairwiseMatches::x1)
        .def_readwrite("x2", &PairwiseMatches::x2)
        .def("__repr__", [](const PairwiseMatches &a) {
            return "[cam_id1: " + std::to_string(a.cam_id1) + "\n" + "cam_id2: " + std::to_string(a.cam_id2) + "\n" +
                   "x1: [2x" + std::to_string(a.x1.size()) + "]\n" + "x2: [2x" + std::to_string(a.x2.size()) + "]]\n";
        });

    // Options factory functions
    m.def("RansacOptions", &RansacOptions_wrapper, py::arg("opt") = py::dict(), "Options for RANSAC.");
    m.def("BundleOptions", &BundleOptions_wrapper, py::arg("opt") = py::dict(), "Options for non-linear refinement.");

    // Decomposition utilities
    m.def(
        "motion_from_essential",
        [](const Eigen::Matrix3d &E, const std::vector<Eigen::Vector3d> &x1,
           const std::vector<Eigen::Vector3d> &x2) {
            CameraPoseVector poses;
            motion_from_essential(E, x1, x2, &poses);
            return poses;
        },
        py::arg("E"), py::arg("x1"), py::arg("x2"),
        "Decomposes an essential matrix into relative poses, filtering by cheirality.");
}

} // namespace poselib
