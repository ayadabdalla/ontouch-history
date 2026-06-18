"""Frozen instance-level train/val/test splits for D2T datasets.

The split file is the artifact of record: instance names pinned in YAML,
drawn once by ``scripts/draw_d2t_split.py`` and checked in. Code consumes the
file — it never re-runs the draw — so the split cannot silently shift when
recordings are added or retracked.

Split file format::

    meta:
      source: /d2t_data/fruits
      seed: 0
      rule: <human-readable eligibility/draw rule>
    splits:
      train: {orange: [orange_0, ...], ...}
      val:   {orange: [orange_5], ...}
      test:  {orange: [orange_2], ...}

Instance names are the per-specimen directory names
(``<source>/<type>/<instance>/extracted_*``) and must be unique across types.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Union

from omegaconf import OmegaConf

from .discovery import (
    D2TRecordingPaths,
    DiscoveryProtocol,
    discover_interactive_controller,
)

ROLES = ("train", "val", "test")


def instance_of(rec: D2TRecordingPaths) -> str:
    """Instance (specimen) name of a recording: parent dir of the extracted dir."""
    return Path(rec.root).parent.name


def type_of(rec: D2TRecordingPaths) -> str:
    """Object type name of a recording: grandparent dir of the extracted dir."""
    return Path(rec.root).parent.parent.name


def load_split(path: Union[str, Path]) -> Dict:
    """Load and validate a split file. Returns ``{'meta': ..., 'splits': {role: {type: [instances]}}}``."""
    split = OmegaConf.to_container(OmegaConf.load(str(path)), resolve=True)
    if "splits" not in split:
        raise ValueError(f"Split file missing 'splits' section: {path}")
    seen: Dict[str, str] = {}
    for role in ROLES:
        for typ, instances in (split["splits"].get(role) or {}).items():
            for inst in instances or []:
                if inst in seen:
                    raise ValueError(
                        f"Instance '{inst}' appears in both '{seen[inst]}' and '{role}' in {path}"
                    )
                seen[inst] = role
    return split


def split_instances(
    split: Dict,
    roles: Union[str, Sequence[str]],
    only_types: Optional[Iterable[str]] = None,
    exclude_types: Iterable[str] = (),
) -> Set[str]:
    """Instance names belonging to the given role(s), optionally filtered by type.

    ``roles`` may be a single role or a sequence (e.g. ``('train', 'val')`` to
    get all dev instances of a type for a leave-one-type-out fold).
    """
    if isinstance(roles, str):
        roles = (roles,)
    only = set(only_types) if only_types is not None else None
    exclude = set(exclude_types)
    names: Set[str] = set()
    for role in roles:
        if role not in ROLES:
            raise ValueError(f"Unknown role '{role}'; expected one of {ROLES}")
        for typ, instances in (split["splits"].get(role) or {}).items():
            if typ in exclude or (only is not None and typ not in only):
                continue
            names.update(instances or [])
    return names


def split_types(split: Dict) -> List[str]:
    """All object types named anywhere in the split, sorted."""
    types: Set[str] = set()
    for role in ROLES:
        types.update((split["splits"].get(role) or {}).keys())
    return sorted(types)


def make_instance_discovery(
    instances: Iterable[str],
    base: DiscoveryProtocol[D2TRecordingPaths] = discover_interactive_controller,
) -> DiscoveryProtocol[D2TRecordingPaths]:
    """Wrap a discovery so it only yields recordings of the given instances."""
    keep = set(instances)

    def discovery(source):
        return [rec for rec in base(source) if instance_of(rec) in keep]

    return discovery
