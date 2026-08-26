"""The observation filter is deliberately duplicated -- keep the two copies equal.

`perception/threed/utils.filter_observation_pcd` and the inline block in
`perception/threed/scripts/threed_icp_track_object_offline.run_camera_pipeline`
clean the masked depth cloud the same three ways. The duplication is intentional
for now (the tracker's copy interleaves centroid updates and `continue` inside
its frame loop, so folding it into the helper would change control flow), but it
is exactly the kind of duplication that already caused one silent bug: the scale
estimator measured the RAW cloud while the tracker measured a filtered one, so a
leaked mask made strawberry_6 measure 299mm instead of 35mm and its mesh->metric
scale came out x9.30 instead of x1.11.

These tests compare the two by parsing the source, so they fail when someone
retunes one copy's parameters and not the other -- which is how they would drift.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TRACKER = REPO / "perception/threed/scripts/threed_icp_track_object_offline.py"
UTILS = REPO / "perception/threed/utils.py"

FILTER_KEYS = {
    "outlier_nb_neighbors",
    "outlier_std_ratio",
    "outlier_radius_nb_points",
    "outlier_radius_m",
    "dbscan_eps_m",
    "dbscan_min_points",
}


def _cfg_get_defaults(path: Path) -> dict:
    """{key: default} for every `cfg.get("<filter key>", <default>)` in a file."""
    found = {}
    for node in ast.walk(ast.parse(path.read_text())):
        if not (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and node.args
                and isinstance(node.args[0], ast.Constant)):
            continue
        key = node.args[0].value
        if key not in FILTER_KEYS:
            continue
        default = ast.literal_eval(node.args[1]) if len(node.args) > 1 else None
        if key in found and found[key] != default:
            pytest.fail(f"{path.name} uses two different defaults for {key!r}: "
                        f"{found[key]} and {default}")
        found[key] = default
    return found


def test_both_copies_read_every_filter_key():
    """Neither copy may quietly drop a pass the other still runs."""
    assert set(_cfg_get_defaults(TRACKER)) == FILTER_KEYS
    assert set(_cfg_get_defaults(UTILS)) == FILTER_KEYS


def test_filter_defaults_match_between_copies():
    """A default retuned in one copy and not the other is the drift to catch."""
    tracker, utils = _cfg_get_defaults(TRACKER), _cfg_get_defaults(UTILS)
    mismatched = {k: (tracker[k], utils[k]) for k in FILTER_KEYS if tracker[k] != utils[k]}
    assert not mismatched, (
        "observation-filter defaults have drifted between the tracker's inline "
        f"block and filter_observation_pcd: {mismatched}"
    )


def test_filter_order_matches_between_copies():
    """Order matters: DBSCAN before outlier removal keeps a different cluster."""
    def order(path: Path) -> list:
        src = path.read_text()
        return [k for k in sorted(FILTER_KEYS, key=lambda k: src.index(f'"{k}"'))]
    assert order(TRACKER) == order(UTILS)
