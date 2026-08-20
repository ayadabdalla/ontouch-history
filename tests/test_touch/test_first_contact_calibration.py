"""Unit tests for the first-contact extrinsics calibration.

Only the parts that are pure functions of their inputs: the correction fits, the
first-contact rule, and the residual decomposition. Everything that touches a
recording (pose loading, MuJoCo FK) is covered by running the script itself on
real data — there are no fixtures for a 700-frame DIGIT stream, and mocking one
would be exactly the divergence this repo avoids.
"""
import numpy as np
import pytest

from touch.dataset.scripts.calibrate_extrinsics_from_first_contact import (
    FITTERS,
    apply,
    combine_sides,
    first_contact_index,
    fit_rigid,
    fit_translation,
    fit_translation_lateral,
    residual_stats,
    spread,
)


# ── contact ──────────────────────────────────────────────────────────────────

def test_first_contact_index_needs_a_sustained_run():
    flags = np.array([0, 1, 0, 0, 1, 1, 1, 1, 0], dtype=bool)
    assert first_contact_index(flags, min_run=3) == 4
    # A single frame is enough only when nothing sustained is demanded.
    assert first_contact_index(flags, min_run=1) == 1


def test_first_contact_index_returns_none_without_contact():
    assert first_contact_index(np.zeros(10, dtype=bool), min_run=3) is None
    # A run that never completes before the stream ends does not count.
    assert first_contact_index(np.array([0, 0, 1, 1], dtype=bool), min_run=3) is None


def test_combine_sides_truncates_to_the_shorter_stream():
    left = np.array([1, 1, 1, 1], dtype=bool)
    right = np.array([0, 1, 1], dtype=bool)
    assert combine_sides(left, right, "both").tolist() == [False, True, True]
    assert combine_sides(left, right, "either").tolist() == [True, True, True]
    assert combine_sides(left, right, "left").tolist() == [True, True, True]
    assert combine_sides(left, right, "right").tolist() == [False, True, True]


def test_combine_sides_rejects_an_unknown_rule():
    with pytest.raises(ValueError, match="both|either"):
        combine_sides(np.ones(2, dtype=bool), np.ones(2, dtype=bool), "neither")


# ── fits ─────────────────────────────────────────────────────────────────────

@pytest.fixture
def cloud():
    rng = np.random.default_rng(0)
    P = rng.uniform(-0.05, 0.05, (12, 3)) + np.array([0.45, 0.0, 0.4])
    W = np.full(len(P), 1.0 / len(P))
    camera = np.array([0.45, -0.2, 0.45])
    R = P - camera
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    return P, W, R


def test_translation_recovers_a_pure_offset(cloud):
    P, W, R = cloud
    offset = np.array([0.01, -0.02, 0.003])
    C = P + offset
    T = fit_translation(P, C, W, R)
    assert np.allclose(T[:3, 3], offset, atol=1e-12)
    assert np.allclose(T[:3, :3], np.eye(3))


def test_rigid_recovers_a_rotation_and_offset(cloud):
    P, W, R = cloud
    angle = 0.12
    truth = np.eye(4)
    truth[:3, :3] = np.array([
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ])
    truth[:3, 3] = [0.01, -0.02, 0.003]
    C = apply(truth, P)
    T = fit_rigid(P, C, W, R)
    assert np.allclose(T, truth, atol=1e-10)


def test_lateral_fit_ignores_noise_along_the_viewing_ray(cloud):
    """The point of the lateral model: depth scatter must not move the answer.

    A lateral offset is buried under per-sample noise pushed purely along each
    camera ray — the tracker's failure mode. The plain fit averages that noise
    into the correction; the lateral fit projects it out.
    """
    P, W, R = cloud
    rng = np.random.default_rng(7)
    offset = np.array([0.02, -0.015, 0.0])
    axial_noise = rng.normal(0.0, 0.04, len(P))
    C = P + offset + axial_noise[:, None] * R

    lateral = fit_translation_lateral(P, C, W, R)[:3, 3]
    plain = fit_translation(P, C, W, R)[:3, 3]

    # Compare only across the mean ray: the along-ray component of the lateral
    # fit is deliberately unconstrained (pinv drops it), so it carries no claim.
    mean_ray = R.mean(axis=0)
    mean_ray /= np.linalg.norm(mean_ray)
    projector = np.eye(3) - np.outer(mean_ray, mean_ray)
    lateral_error = np.linalg.norm(projector @ (lateral - offset))
    plain_error = np.linalg.norm(projector @ (plain - offset))
    assert lateral_error < 0.5 * plain_error
    assert lateral_error < 0.005


def test_lateral_fit_matches_plain_fit_without_axial_noise(cloud):
    P, W, R = cloud
    offset = np.array([0.012, -0.008, 0.004])
    C = P + offset
    lateral = fit_translation_lateral(P, C, W, R)[:3, 3]
    mean_ray = R.mean(axis=0)
    mean_ray /= np.linalg.norm(mean_ray)
    projector = np.eye(3) - np.outer(mean_ray, mean_ray)
    assert np.allclose(projector @ lateral, projector @ offset, atol=1e-3)


def test_every_registered_fitter_shares_one_signature(cloud):
    P, W, R = cloud
    C = P + np.array([0.01, 0.0, 0.0])
    for name, fitter in FITTERS.items():
        T = fitter(P, C, W, R)
        assert T.shape == (4, 4), name
        assert np.allclose(T[3], [0, 0, 0, 1]), name


def test_weights_make_one_instance_one_vote():
    """Two frames from one recording must not outweigh one frame from another."""
    P = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    C = np.array([[0.02, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.0, 0.0]])
    R = np.tile([0.0, 0.0, 1.0], (3, 1))
    unweighted = fit_translation(P, C, np.ones(3), R)[:3, 3]
    weighted = fit_translation(P, C, np.array([0.5, 0.5, 1.0]), R)[:3, 3]
    assert unweighted[0] == pytest.approx(0.02 * 2 / 3)
    assert weighted[0] == pytest.approx(0.01)


# ── reporting ────────────────────────────────────────────────────────────────

def test_residual_stats_splits_axial_from_lateral():
    P = np.zeros((2, 3))
    R = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    C = np.array([[0.0, 0.0, 0.03], [0.004, 0.0, 0.0]])   # one pure axial, one pure lateral
    W = np.full(2, 0.5)
    frames = [np.eye(3), np.eye(3)]
    stats = residual_stats(P, C, W, R, frames, ["a", "b"])
    assert stats["camera_axial_mean_mm"] == pytest.approx(15.0)
    assert stats["camera_lateral_mean_mm"] == pytest.approx(2.0)
    assert set(stats["per_instance_median_mm"]) == {"a", "b"}


def test_spread_reports_a_degenerate_cloud_as_degenerate():
    """A rigid fit is only identifiable off points that span a volume."""
    P = np.zeros((10, 3))
    P[:, 0] = np.linspace(-0.05, 0.05, 10)      # collinear
    W = np.full(10, 0.1)
    extents = spread(P, W)["principal_extent_mm"]
    assert extents[0] > 20.0
    assert max(extents[1:]) < 1e-6


def test_both_sides_required_means_the_later_onset_wins():
    """The right gel triggers hundreds of frames early on this rig.

    ``require: both`` is not a formality here: with ``either`` the anchor would be
    that early one-sided trigger, with the object not yet held between the gels.
    """
    left = np.zeros(20, dtype=bool)
    left[12:] = True
    right = np.zeros(20, dtype=bool)
    right[2:] = True                       # fires 10 frames early, as the real one does
    both = combine_sides(left, right, "both")
    assert first_contact_index(both, min_run=3) == 12
    assert first_contact_index(combine_sides(left, right, "either"), min_run=3) == 2
