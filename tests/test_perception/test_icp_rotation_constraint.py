"""Rotation-delta constraint of the offline ICP tracker.

The constraint exists because a grasped object cannot rotate faster than the hand
moves it, while a symmetric, half-occluded fruit invites ICP to flip it. These
tests pin the two halves of that: the geodesic clamp itself, and the fact that the
constraint is applied when *choosing* among candidate alignments — a frame with a
good admissible fit must keep it, and a frame with none must be projected onto the
budget rather than shipping the jump.
"""
import cv2
import numpy as np
import pytest

o3d = pytest.importorskip("open3d")
OmegaConf = pytest.importorskip("omegaconf").OmegaConf

from perception.threed.scripts.threed_icp_track_object_offline import (
    clamp_rotation,
    pca_max_extent,
    rotation_budget,
    rotation_delta_deg,
    run_icp,
    select_alignment,
)


def rot(axis, deg: float) -> np.ndarray:
    v = np.asarray(axis, dtype=float)
    return cv2.Rodrigues(v / np.linalg.norm(v) * np.radians(deg))[0]


# --------------------------------------------------------------------------- #
# geodesic helpers
# --------------------------------------------------------------------------- #
def test_rotation_delta_is_the_geodesic_angle():
    ref = rot([0, 0, 1], 10)
    assert rotation_delta_deg(ref, ref) == pytest.approx(0.0, abs=1e-9)
    assert rotation_delta_deg(ref, rot([0, 0, 1], 190)) == pytest.approx(180.0, abs=1e-6)
    # Antisymmetric in its arguments only up to sign of the axis — the angle is not.
    a, b = rot([1, 2, 3], 37), rot([3, -1, 2], 12)
    assert rotation_delta_deg(a, b) == pytest.approx(rotation_delta_deg(b, a), abs=1e-9)


def test_clamp_leaves_an_admissible_rotation_untouched():
    ref, target = rot([0, 0, 1], 10), rot([0, 0, 1], 13)
    assert np.allclose(clamp_rotation(ref, target, 5.0), target)


def test_clamp_projects_onto_the_budget_along_the_same_geodesic():
    ref, target = rot([0, 0, 1], 10), rot([0, 0, 1], 190)
    clamped = clamp_rotation(ref, target, 5.0)

    assert rotation_delta_deg(ref, clamped) == pytest.approx(5.0, abs=1e-6)
    # Moved *towards* the target, not sideways: the two angles still add up.
    assert rotation_delta_deg(clamped, target) == pytest.approx(175.0, abs=1e-6)
    assert np.allclose(clamped @ clamped.T, np.eye(3), atol=1e-9)
    assert np.linalg.det(clamped) == pytest.approx(1.0, abs=1e-9)


# --------------------------------------------------------------------------- #
# budget vs frame gap
# --------------------------------------------------------------------------- #
def test_budget_scales_with_the_gap_between_saved_poses():
    assert rotation_budget(1, 5.0, max_gap_frames=5) == pytest.approx(5.0)
    assert rotation_budget(3, 5.0, max_gap_frames=5) == pytest.approx(15.0)
    assert rotation_budget(5, 5.0, max_gap_frames=5) == pytest.approx(25.0)


def test_budget_is_flat_when_gap_scaling_is_off():
    assert rotation_budget(4, 5.0, max_gap_frames=5, scale_with_gap=False) == pytest.approx(5.0)


def test_a_gap_past_the_limit_drops_the_constraint_entirely():
    """strawberry_11 frame 778: 170 frames after the previous saved pose.

    Under the old cap this got a 45 deg budget and admitted a 39 deg jump — a
    check that passed without testing anything. None means the frame is tracked
    unconstrained and the chain re-anchors on it.
    """
    assert rotation_budget(6, 5.0, max_gap_frames=5) is None
    assert rotation_budget(170, 5.0, max_gap_frames=5) is None


# --------------------------------------------------------------------------- #
# candidate selection
# --------------------------------------------------------------------------- #
def candidate(fitness: float, R: np.ndarray, rmse: float = 0.001):
    T = np.eye(4)
    T[:3, :3] = R
    return (fitness, rmse, T)


def test_selection_without_a_budget_is_pure_best_fitness():
    good, poor = candidate(0.9, rot([0, 0, 1], 120)), candidate(0.4, np.eye(3))
    best, admissible = select_alignment([poor, good])
    assert best is good and admissible is True


def test_an_admissible_candidate_beats_a_better_but_illegal_one():
    ref = rot([0, 0, 1], 10)
    illegal = candidate(0.95, rot([0, 0, 1], 100))   # 90° away
    legal = candidate(0.40, rot([0, 0, 1], 13))      # 3° away
    best, admissible = select_alignment([illegal, legal], ref, 5.0)
    assert best is legal and admissible is True


def test_nothing_admissible_reports_it_and_returns_the_best_overall():
    ref = rot([0, 0, 1], 10)
    worse, better = candidate(0.5, rot([0, 0, 1], 80)), candidate(0.9, rot([0, 0, 1], 100))
    best, admissible = select_alignment([worse, better], ref, 5.0)
    assert best is better and admissible is False


def test_a_failed_fit_never_wins_on_being_the_reference_rotation():
    """`_run_one` reports a raising colored_icp as its init with fitness 0.

    Seeded from the reference, that failure is exactly 0° away — always inside the
    budget. It must not out-rank a real fit that is only out of budget, or the
    frame is saved as a fitness-0 copy of the previous pose with clamped=False.
    """
    ref = rot([0, 0, 1], 10)
    failed = candidate(0.0, ref, rmse=0.0)
    real = candidate(0.85, rot([0, 0, 1], 100))

    best, admissible = select_alignment([failed, real], ref, 5.0)
    assert best is real
    assert admissible is False   # → caller projects onto the budget

    # With every candidate failed there is nothing else to pick, and the frame is
    # reported as unconstrained-but-degenerate rather than crashing.
    best, admissible = select_alignment([failed], ref, 5.0)
    assert best is failed and admissible is True


CFG_ICP = OmegaConf.create(
    dict(
        method="point_to_plane",
        swap_source_target=True,
        voxel_size_fraction=0.04,
        max_corr_dist_fraction=0.12,
        normal_radius_fraction=0.10,
        normal_max_nn=30,
        max_iterations=100,
        relative_fitness=1.0e-6,
        relative_rmse=1.0e-6,
        num_restarts=1,
    )
)


@pytest.fixture(scope="module")
def scene():
    """A centred CAD cloud and the same cloud rotated + translated into a camera."""
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(3000, 3)) * np.array([0.03, 0.02, 0.015])
    cad = o3d.geometry.PointCloud()
    cad.points = o3d.utility.Vector3dVector(pts - pts.mean(axis=0))

    R_true = rot([0.3, 1.0, 0.2], 40)
    centre = np.array([0.01, -0.02, 0.45])
    obs = o3d.geometry.PointCloud()
    obs.points = o3d.utility.Vector3dVector(np.asarray(cad.points) @ R_true.T + centre)
    return cad, obs, R_true, centre


def _run(scene, **kwargs):
    cad, obs, _R_true, centre = scene
    return run_icp(
        cad, obs, centre, CFG_ICP,
        scale_matrix=np.eye(3), obs_extent=pca_max_extent(obs), **kwargs,
    )


def test_unconstrained_run_reports_no_budget(scene):
    _T, _f, _r, _R, _method, rot_info = _run(scene)
    assert rot_info["clamped"] is False
    assert np.isnan(rot_info["budget_deg"])


def test_a_correct_reference_is_not_clamped_and_stays_on_truth(scene):
    _cad, _obs, R_true, _centre = scene
    _T, fitness, _r, R, _method, rot_info = _run(
        scene, rot_ref_R=R_true, rot_max_delta_deg=5.0
    )
    assert rot_info["clamped"] is False
    assert rotation_delta_deg(R_true, R) < 1.0
    assert fitness > 0.9


def test_no_admissible_candidate_is_projected_onto_the_budget(scene):
    """A reference 90° from the truth: every fit wants to jump, none may."""
    _cad, _obs, R_true, _centre = scene
    ref = rot([0, 0, 1], 90) @ R_true

    _T, fitness, _r, R, _method, rot_info = _run(
        scene, rot_ref_R=ref, rot_max_delta_deg=5.0
    )
    assert rot_info["clamped"] is True
    assert rot_info["budget_deg"] == pytest.approx(5.0)
    assert rotation_delta_deg(ref, R) <= 5.0 + 1e-6
    # The pose that is saved is re-scored, so its fitness describes itself rather
    # than the rejected jump — downstream gates on this number.
    assert 0.0 <= fitness <= 1.0
