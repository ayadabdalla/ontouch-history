"""Recovering a hand-set rotation from a PLY round trip.

The anchor is read back by comparing the exported CAD with the aligned copy,
index to index. That is only sound if the round trip through the alignment tool
changed nothing but the rigid pose, so every other way it can come back is
checked here — a wrong anchor misorients every frame after first contact, and
would look like a plausible pose rather than an error.
"""
import numpy as np
import pytest

o3d = pytest.importorskip("open3d")

from perception.threed.manual_alignment import (
    ALIGNED_NAME,
    LaunchResult,
    display_is_remote,
    external_tool_env,
    CAD_NAME,
    load_manual_pose,
    recover_rotation,
    rotation_is_identity,
    save_manual_pose,
    write_alignment_pair,
)

import cv2


def rot(axis, deg):
    v = np.asarray(axis, float)
    return cv2.Rodrigues(v / np.linalg.norm(v) * np.radians(deg))[0]


@pytest.fixture
def cloud():
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(500, 3)) * np.array([0.03, 0.02, 0.015])
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts - pts.mean(axis=0))
    return pcd


def _write(path, pts):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(pts, dtype=float))
    o3d.io.write_point_cloud(str(path), pcd)


def test_round_trip_recovers_the_rotation(tmp_path, cloud):
    cad_path, _obs = write_alignment_pair(tmp_path, cloud, cloud)
    R_true = rot([0.2, 1.0, -0.3], 47)
    # A hand alignment also moves the object; only the rotation is read back.
    _write(tmp_path / ALIGNED_NAME,
           np.asarray(cloud.points) @ R_true.T + np.array([0.1, -0.2, 0.05]))

    R = recover_rotation(tmp_path / CAD_NAME, tmp_path / ALIGNED_NAME)
    assert np.allclose(R, R_true, atol=1e-6)


def test_an_untouched_copy_is_reported_as_identity(tmp_path, cloud):
    cad_path, _obs = write_alignment_pair(tmp_path, cloud, cloud)
    _write(tmp_path / ALIGNED_NAME, np.asarray(cloud.points))
    assert rotation_is_identity(recover_rotation(cad_path, tmp_path / ALIGNED_NAME))


def test_a_stale_aligned_file_is_cleared_on_export(tmp_path, cloud):
    """Otherwise the previous attempt's answer is read back as this one's."""
    (tmp_path / ALIGNED_NAME).write_text("leftover")
    write_alignment_pair(tmp_path, cloud, cloud)
    assert not (tmp_path / ALIGNED_NAME).exists()


def test_a_resampled_cloud_is_rejected(tmp_path, cloud):
    cad_path, _obs = write_alignment_pair(tmp_path, cloud, cloud)
    _write(tmp_path / ALIGNED_NAME, np.asarray(cloud.points)[::2])
    with pytest.raises(ValueError, match="point count changed"):
        recover_rotation(cad_path, tmp_path / ALIGNED_NAME)


def test_a_scaled_cloud_is_rejected(tmp_path, cloud):
    cad_path, _obs = write_alignment_pair(tmp_path, cloud, cloud)
    _write(tmp_path / ALIGNED_NAME, np.asarray(cloud.points) * 1.5)
    with pytest.raises(ValueError, match="scaled"):
        recover_rotation(cad_path, tmp_path / ALIGNED_NAME)


def test_a_mirrored_cloud_is_rejected_not_absorbed(tmp_path, cloud):
    """Kabsch's usual reflection fix would return a wrong rotation silently."""
    cad_path, _obs = write_alignment_pair(tmp_path, cloud, cloud)
    _write(tmp_path / ALIGNED_NAME, np.asarray(cloud.points) * np.array([1.0, 1.0, -1.0]))
    with pytest.raises(ValueError, match="mirrored"):
        recover_rotation(cad_path, tmp_path / ALIGNED_NAME)


def test_a_non_rigid_change_is_rejected(tmp_path, cloud):
    cad_path, _obs = write_alignment_pair(tmp_path, cloud, cloud)
    # Rotate half the cloud and leave the rest: no single rotation fits, and the
    # cloud's size is unchanged, so this reaches the rigidity check rather than
    # tripping the scale check on the way.
    pts = np.asarray(cloud.points).copy()
    pts[: len(pts) // 2] = pts[: len(pts) // 2] @ rot([0, 0, 1], 30).T
    _write(tmp_path / ALIGNED_NAME, pts)
    with pytest.raises(ValueError, match="no rigid rotation"):
        recover_rotation(cad_path, tmp_path / ALIGNED_NAME)


def test_saved_anchor_round_trips_and_is_keyed_to_the_mesh(tmp_path):
    path = tmp_path / "manual_reference_pose.json"
    R = rot([1, 0, 0], 30)
    save_manual_pose(path, R, frame_idx=559, camera="rs_D405",
                     mesh_path="/data/mesh.ply", pca_scale=1.25, fitness=0.8, rmse=0.002)

    loaded = load_manual_pose(path, camera="rs_D405", mesh_path="/data/mesh.ply")
    assert loaded is not None
    R_back, frame = loaded
    assert np.allclose(R_back, R) and frame == 559

    # A different camera or a regenerated mesh must not reuse this alignment.
    assert load_manual_pose(path, camera="orbbec", mesh_path="/data/mesh.ply") is None
    assert load_manual_pose(path, camera="rs_D405", mesh_path="/data/new_mesh.ply") is None


def test_launch_env_drops_opencvs_qt_plugin_paths(monkeypatch):
    """cv2 points Qt at its own bundled plugins, which crashes system Qt apps.

    CloudCompare aborts with SIGABRT and "Could not load the Qt platform plugin
    xcb" if it inherits them, so the window never opens and the run falls through
    to waiting for a file that will never arrive.
    """
    monkeypatch.setenv("QT_QPA_PLATFORM_PLUGIN_PATH",
                       "/opt/ontouch/lib/python3.12/site-packages/cv2/qt/plugins")
    monkeypatch.setenv("QT_QPA_FONTDIR",
                       "/opt/ontouch/lib/python3.12/site-packages/cv2/qt/fonts")
    monkeypatch.setenv("QT_QPA_PLATFORM", "xcb")      # deliberate, must survive
    monkeypatch.setenv("PATH", "/usr/bin")

    env = external_tool_env()
    assert "QT_QPA_PLATFORM_PLUGIN_PATH" not in env
    assert "QT_QPA_FONTDIR" not in env
    assert env["QT_QPA_PLATFORM"] == "xcb"
    assert env["PATH"] == "/usr/bin"


@pytest.mark.parametrize("display, remote", [
    ("localhost:13.0", True),    # ssh -X hands out a TCP display on localhost
    ("air-tower:13.0", True),
    ("workstation.lan:0", True),
    (":0", False),
    (":0.0", False),
    ("unix:0", False),
    ("", False),
])
def test_display_is_remote(display, remote):
    assert display_is_remote(display) is remote


def test_launch_env_forces_mesa_on_a_forwarded_display(monkeypatch):
    """A forwarded display must not render through NVIDIA's GLX.

    nvidia-container-toolkit points libGLX_indirect.so.0 at libGLX_nvidia, and
    that is what libglvnd falls back to when it cannot read a vendor name off the
    X server -- the case for every forwarded display. NVIDIA's GLX will not render
    indirectly to a server it does not own, so CloudCompare's OpenGL 3.3 context
    fails and the 3-D view comes up black with nothing on stdout.
    """
    monkeypatch.setenv("DISPLAY", "localhost:13.0")
    monkeypatch.setenv("LIBGL_ALWAYS_INDIRECT", "1")   # would re-enter the same path

    env = external_tool_env()
    assert env["__GLX_VENDOR_LIBRARY_NAME"] == "mesa"
    assert env["LIBGL_ALWAYS_SOFTWARE"] == "1"
    assert env["GALLIUM_DRIVER"] == "llvmpipe"
    assert "LIBGL_ALWAYS_INDIRECT" not in env


def test_launch_env_keeps_the_gpu_on_a_local_display(monkeypatch):
    """Locally glvnd resolves the vendor properly, so leave hardware GL alone."""
    monkeypatch.setenv("DISPLAY", ":0")
    env = external_tool_env()
    assert "__GLX_VENDOR_LIBRARY_NAME" not in env
    assert "LIBGL_ALWAYS_SOFTWARE" not in env


@pytest.mark.parametrize("force, expect_mesa", [(True, True), (False, False)])
def test_launch_env_software_gl_override(monkeypatch, force, expect_mesa):
    """The config key decides regardless of what DISPLAY looks like."""
    monkeypatch.setenv("DISPLAY", ":0" if force else "localhost:13.0")
    env = external_tool_env(force_software_gl=force)
    assert ("__GLX_VENDOR_LIBRARY_NAME" in env) is expect_mesa


def test_launch_result_distinguishes_a_crash_from_a_clean_close():
    """The caller waits forever on a missing file, so a dead viewer must be seen."""
    assert LaunchResult(found=False).crashed is False
    assert LaunchResult(found=True, returncode=0).crashed is False
    assert LaunchResult(found=True, returncode=-6).crashed is True   # SIGABRT
