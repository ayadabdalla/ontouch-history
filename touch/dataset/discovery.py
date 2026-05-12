from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Protocol, Sequence, Union, runtime_checkable


@dataclass
class RecordingPaths:
    """
    Filesystem paths for one extracted recording.

    Fields mirror the extraction spec in collection/README.md §2.  Each dataset
    loader reads only the fields it needs; unused fields stay None.  A custom
    discovery function for a different collection format populates whatever subset it has.
    """
    root: str

    # Tactile sensors
    digit_right_dir: Optional[str] = None   # digit_right_frames/
    digit_left_dir: Optional[str] = None    # digit_left_frames/

    # Robot state
    robot_poses_dir: Optional[str] = None
    robot_joint_states_dir: Optional[str] = None
    gripper_widths_dir: Optional[str] = None
    timestamps_dir: Optional[str] = None
    active_camera_dir: Optional[str] = None

    # Perception outputs
    segmentation_masks_dir: Optional[str] = None
    segmentation_points_dir: Optional[str] = None
    threed_object_poses_dir: Optional[str] = None

    # Camera images (set to None when that camera was not used in the recording)
    orbbec_color_dir: Optional[str] = None
    orbbec_depth_dir: Optional[str] = None
    rs_d435_color_dir: Optional[str] = None
    rs_d435_depth_dir: Optional[str] = None
    rs_d405_color_dir: Optional[str] = None
    rs_d405_depth_dir: Optional[str] = None

    # D2T depth-patch renders (present only after gen_touched_depth_patch_real_to_sim.py)
    cam_renders_dir: Optional[str] = None


@runtime_checkable
class DiscoveryProtocol(Protocol):
    def __call__(self, source: Union[str, Sequence[str]]) -> List[RecordingPaths]: ...


def discover_interactive_controller(source: Union[str, Sequence[str]]) -> List[RecordingPaths]:
    """
    Finds extracted recordings from interactive controller recording roots.

    Walks each root for .npz files (excluding cam_renders_index.npz) that have a
    sibling extracted_<stem>/ directory, then returns RecordingPaths for each.

    Camera dirs (orbbec, rs_d435, rs_d405) are set only when the subdirectory
    actually exists, since they depend on which cameras were active during collection.
    All other dirs are set unconditionally from the known extraction layout.
    """
    roots: List[str] = [str(source)] if isinstance(source, (str, Path)) else [str(r) for r in source]
    results: List[RecordingPaths] = []
    for root in roots:
        for dirpath, _, files in os.walk(root):
            for f in files:
                if not f.endswith('.npz') or f == 'cam_renders_index.npz':
                    continue
                stem = f[:-4]
                extracted = Path(dirpath) / f"extracted_{stem}"
                if not extracted.is_dir():
                    continue

                def _opt(subdir: str) -> Optional[str]:
                    p = extracted / subdir
                    return str(p) if p.is_dir() else None

                results.append(RecordingPaths(
                    root=str(extracted),
                    digit_right_dir=str(extracted / "digit_right_frames"),
                    digit_left_dir=str(extracted / "digit_left_frames"),
                    robot_poses_dir=str(extracted / "robot_poses"),
                    robot_joint_states_dir=str(extracted / "robot_joint_states"),
                    gripper_widths_dir=str(extracted / "gripper_widths"),
                    timestamps_dir=str(extracted / "timestamps"),
                    active_camera_dir=str(extracted / "active_camera"),
                    segmentation_masks_dir=str(extracted / "segmentation_masks"),
                    segmentation_points_dir=str(extracted / "segmentation_points"),
                    threed_object_poses_dir=str(extracted / "threed_object_poses"),
                    orbbec_color_dir=_opt("orbbec_color_images"),
                    orbbec_depth_dir=_opt("orbbec_depth_data"),
                    rs_d435_color_dir=_opt("rsD435_color_images"),
                    rs_d435_depth_dir=_opt("rsD435_depth_data"),
                    rs_d405_color_dir=_opt("rsD405_color_images"),
                    rs_d405_depth_dir=_opt("rsD405_depth_data"),
                    cam_renders_dir=_opt("cam_renders"),
                ))
    results.sort(key=lambda p: p.root)
    return results
