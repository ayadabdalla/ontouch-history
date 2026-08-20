"""Substituting corrected extrinsics into already-tracked poses.

The tracker freezes ``T_robot_from_cad = E_old @ pose_matrix`` into
``threed_object.npy``. These cover the load-time substitution that rebuilds it
from the camera-frame ``pose_matrix`` with a new ``E`` — the alternative to
re-tracking every recording whenever the hand-eye calibration changes.
"""
import numpy as np
import pytest

from perception.base import ObjectPoseResult
from touch.virtual.model_based.vision2touch.depth_patch.camera_3d_pose_renderer_utils import (
    load_threed_object_poses,
)
from touch.virtual.model_based.vision2touch.depth_patch.file_readers_utils import (
    load_extrinsics_override,
)


def _E(translation, angle=0.0):
    c, s = np.cos(angle), np.sin(angle)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = translation
    return T


def _pose_in_camera(translation):
    T = np.eye(4)
    T[:3, 3] = translation
    return T


@pytest.fixture
def recording(tmp_path):
    """Two frames tracked under ``E_old``, stored the way the offline tracker does."""
    E_old = _E([0.44, -0.20, 0.46], angle=0.3)
    cam_poses = [_pose_in_camera([0.01, 0.02, 0.12]), _pose_in_camera([0.02, 0.02, 0.13])]
    entries = np.empty(len(cam_poses), dtype=object)
    for i, T_cam in enumerate(cam_poses):
        entries[i] = {
            "rs_D405": ObjectPoseResult(
                pose_matrix=T_cam,
                mesh=None,
                extras={"T_robot_from_cad": E_old @ T_cam, "fitness": 0.9, "icp_rmse": 0.002},
            )
        }
    path = tmp_path / "threed_object.npy"
    np.save(path, entries, allow_pickle=True)
    return str(path), E_old, cam_poses


def test_without_override_the_stored_robot_pose_is_used(recording):
    path, E_old, cam_poses = recording
    poses, n = load_threed_object_poses(path, ["rs_D405"], camera_to_world=None)
    assert n == 2
    for (p, _q, _f, meta), T_cam in zip(poses["rs_D405"], cam_poses):
        assert np.allclose(p, (E_old @ T_cam)[:3, 3])
        assert "extrinsics_overridden" not in meta


def test_override_rebuilds_from_the_camera_frame_pose(recording):
    path, _E_old, cam_poses = recording
    E_new = _E([0.40, -0.18, 0.48], angle=0.35)
    poses, _n = load_threed_object_poses(
        path, ["rs_D405"], camera_to_world=None, extrinsics_override={"rs_D405": E_new}
    )
    for (p, _q, _f, meta), T_cam in zip(poses["rs_D405"], cam_poses):
        assert np.allclose(p, (E_new @ T_cam)[:3, 3])
        assert meta["extrinsics_overridden"] is True


def test_override_ignores_a_corrupt_stored_robot_pose(tmp_path):
    """The stored matrix is discarded, not corrected, so a wrong one cannot leak in.

    Guards the property that makes this safe: ``E_old`` is never read, so however
    badly the baked-in calibration was wrong, the result depends only on the
    camera-frame pose and the new ``E``.
    """
    T_cam = _pose_in_camera([0.01, 0.02, 0.12])
    entries = np.empty(1, dtype=object)
    entries[0] = {
        "rs_D405": ObjectPoseResult(
            pose_matrix=T_cam,
            mesh=None,
            extras={"T_robot_from_cad": np.full((4, 4), 99.0)},   # garbage
        )
    }
    path = tmp_path / "threed_object.npy"
    np.save(path, entries, allow_pickle=True)

    E_new = _E([0.40, -0.18, 0.48])
    poses, _n = load_threed_object_poses(
        str(path), ["rs_D405"], camera_to_world=None, extrinsics_override={"rs_D405": E_new}
    )
    assert np.allclose(poses["rs_D405"][0][0], (E_new @ T_cam)[:3, 3])


def test_override_applies_per_camera(recording):
    """A key with no override keeps its stored pose, even in the same load."""
    path, E_old, cam_poses = recording
    E_new = _E([0.40, -0.18, 0.48])
    poses, _n = load_threed_object_poses(
        path, ["rs_D405", "orbbec"], camera_to_world=None,
        extrinsics_override={"orbbec": E_new},
    )
    # rs_D405 was not overridden -> untouched
    assert np.allclose(poses["rs_D405"][0][0], (E_old @ cam_poses[0])[:3, 3])
    assert "extrinsics_overridden" not in poses["rs_D405"][0][3]
    # orbbec has no payload in this recording -> no pose, and nothing invented
    assert poses["orbbec"][0][0] is None


def test_override_rejects_a_non_4x4_matrix(recording):
    path, _E_old, _cam = recording
    with pytest.raises(ValueError, match="must be 4x4"):
        load_threed_object_poses(
            path, ["rs_D405"], camera_to_world=None,
            extrinsics_override={"rs_D405": np.eye(3)},
        )


# ── config resolution ────────────────────────────────────────────────────────

def test_empty_override_spec_is_a_no_op():
    assert load_extrinsics_override(None) == {}
    assert load_extrinsics_override({}) == {}
    assert load_extrinsics_override({"rs_D405": None}) == {}


def test_missing_override_file_raises_rather_than_falling_back(tmp_path):
    """Silently ignoring it would render a dataset against the calibration the
    caller just declared wrong, with nothing downstream to show it."""
    with pytest.raises(FileNotFoundError, match="rs_D405"):
        load_extrinsics_override({"rs_D405": str(tmp_path / "nope.npy")})


def test_override_spec_loads_a_matrix_from_disk(tmp_path):
    E = _E([0.4, -0.2, 0.5], angle=0.2)
    path = tmp_path / "corrected.npy"
    np.save(path, E)
    resolved = load_extrinsics_override({"rs_D405": str(path)})
    assert np.allclose(resolved["rs_D405"], E)


# ── ray basis under an override ──────────────────────────────────────────────

def test_camera_origin_follows_the_override_not_the_metadata(tmp_path):
    """The viewing ray must be measured from the E that produced the poses.

    ``ray = unit(p_robot - E[:3, 3])`` equals the camera-frame viewing direction
    rotated into the robot frame only when ``p_robot = E @ p_cam`` for that same
    ``E``. Reading the origin from metadata while the poses were rebuilt with an
    override tilts the ray — a 42 mm correction at 120 mm range swings it ~20°,
    enough to reshuffle lateral versus axial and make a before/after comparison
    meaningless.
    """
    from omegaconf import OmegaConf
    from touch.dataset.scripts.calibrate_extrinsics_from_first_contact import _camera_origins

    E_old = _E([0.44, -0.20, 0.46])
    E_new = _E([0.40, -0.18, 0.48])
    meta_dir = tmp_path / "metadata"
    meta_dir.mkdir()
    np.save(meta_dir / "metadata.npy",
            np.array({"camera_extrinsics": {"rs_D405": E_old, "orbbec": E_old}}, dtype=object),
            allow_pickle=True)
    cfg = OmegaConf.create({"data_layout": {"metadata": "metadata/metadata.npy"}})

    without = _camera_origins(str(tmp_path), cfg)
    assert np.allclose(without["rs_D405"], E_old[:3, 3])

    with_override = _camera_origins(str(tmp_path), cfg, {"rs_D405": E_new})
    assert np.allclose(with_override["rs_D405"], E_new[:3, 3]), "override must win over metadata"
    assert np.allclose(with_override["orbbec"], E_old[:3, 3]), "un-overridden camera untouched"
