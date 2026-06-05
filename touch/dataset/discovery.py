from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, List, Optional, Protocol, Sequence, TypeVar, Union


@dataclass
class RecordingPaths:
    root: str


@dataclass
class D2TRecordingPaths(RecordingPaths):
    digit_right_dir: Optional[str] = None
    digit_left_dir: Optional[str] = None
    contact_depth_patches_dir: Optional[str] = None


T_rec = TypeVar("T_rec", bound=RecordingPaths)


class DiscoveryProtocol(Protocol[T_rec]):
    def __call__(self, source: Union[str, Sequence[str]]) -> List[T_rec]: ...


def discover_interactive_controller(
    source: Union[str, Sequence[str]],
) -> List[D2TRecordingPaths]:
    """
    Finds D2T recordings from interactive controller recording roots.

    Walks each root for <recording>.npz files (excluding contact_depth_patches_index.npz, because they are components of each recording added by another script),
    then returns D2TRecordingPaths for each.
    contact_depth_patches_dir is set only when the subdirectory actually exists.
    """
    roots: List[str] = (
        [str(source)] if isinstance(source, (str, Path)) else [str(r) for r in source]
    )
    results: List[D2TRecordingPaths] = []
    for root in roots:
        for dirpath, _, files in os.walk(root):
            for f in files:
                if not f.endswith(".npz") or f == "contact_depth_patches_index.npz":
                    continue
                stem = f[:-4]
                extracted = Path(dirpath) / f"extracted_{stem}"
                if not extracted.is_dir():
                    continue

                contact_depth_patches = extracted / "contact_depth_patches"
                results.append(
                    D2TRecordingPaths(
                        root=str(extracted),
                        digit_right_dir=str(extracted / "digit_right_frames"),
                        digit_left_dir=str(extracted / "digit_left_frames"),
                        contact_depth_patches_dir=(
                            str(contact_depth_patches)
                            if contact_depth_patches.is_dir()
                            else None
                        ),
                    )
                )
    results.sort(key=lambda p: p.root)
    return results
