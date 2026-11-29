import poselib
import pytest


def test_camera_model_is_fixed_after_construction():
    camera = poselib.Camera("SIMPLE_PINHOLE", [500.0, 320.0, 240.0], 640, 480)
    with pytest.raises(AttributeError):
        camera.model_id = 4


def test_camera_constructors():
    by_name = poselib.Camera("SIMPLE_PINHOLE", [500.0, 320.0, 240.0])
    by_id = poselib.Camera(by_name.model_id, [500.0, 320.0, 240.0], width=640, height=480)
    assert by_id.model_name() == "SIMPLE_PINHOLE" and by_id.params == by_name.params
    assert (by_id.width, by_id.height) == (640, 480)
    assert poselib.Camera(by_name.model_id).params == poselib.Camera("SIMPLE_PINHOLE").params == [1.0, 0.0, 0.0]

    from_txt = poselib.Camera("PINHOLE 640 480 500 510 320 240")
    assert from_txt.params == [500.0, 510.0, 320.0, 240.0] and from_txt.width == 640

    copy = poselib.Camera(from_txt)
    copy.params[0] = 600.0
    assert from_txt.focal_x() == 500.0

    with pytest.raises(ValueError):
        poselib.Camera(12345)


def test_camera_params_keep_their_length():
    camera = poselib.Camera("SIMPLE_PINHOLE", [500.0, 320.0, 240.0], 640, 480)
    camera.params = [600.0, 320.0, 240.0]
    assert camera.focal() == 600.0
    with pytest.raises(ValueError, match=r"expected 3, got 4"):
        camera.params = [600.0, 320.0, 240.0, 0.1]

    # A default camera has the null model, which takes no params
    with pytest.raises(ValueError, match=r"expected 0, got 3"):
        poselib.Camera().params = [10.0, 3.0, 0.0]


def test_camera_params_are_editable_in_place():
    camera = poselib.Camera("SIMPLE_PINHOLE", [500.0, 320.0, 240.0], 640, 480)
    camera.params[0] = 600.0
    camera.params[-1] = 250.0
    assert camera.focal() == 600.0
    assert camera.params == [600.0, 320.0, 250.0]
    assert len(camera.params) == 3 and list(camera.params) == camera.params.tolist()
    assert camera.params[1:] == [320.0, 250.0]
    with pytest.raises(IndexError):
        camera.params[3] = 1.0

    # The view keeps its camera alive and also edits a camera held by an Image
    params = poselib.Camera("SIMPLE_PINHOLE", [500.0, 320.0, 240.0], 640, 480).params
    assert params[0] == 500.0
    image = poselib.Image(poselib.CameraPose(), camera)
    image.camera.params[0] = 700.0
    assert image.camera.focal() == 700.0


def test_camera_dict_is_validated():
    with pytest.raises(ValueError, match=r"OPENCV needs 8 params"):
        poselib.Camera(
            {
                "model": "OPENCV",
                "width": 640,
                "height": 480,
                "params": [500.0, 320.0, 240.0],
            }
        )
    with pytest.raises(ValueError, match=r'Unknown camera model "PINHOL"'):
        poselib.Camera({"model": "PINHOL", "params": [500.0, 500.0, 320.0, 240.0]})
