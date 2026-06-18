import pytest
from omegaconf import OmegaConf

from touch.dataset.discovery import D2TRecordingPaths
from touch.dataset.splits import (
    instance_of,
    load_split,
    make_instance_discovery,
    split_instances,
    split_types,
    type_of,
)


@pytest.fixture
def split_file(tmp_path):
    doc = {
        "meta": {"seed": 0},
        "splits": {
            "train": {
                "orange": ["orange_0", "orange_1"],
                "banana": ["banana_1"],
                "kiwi": ["kiwi_0"],
            },
            "val": {"orange": ["orange_5"], "kiwi": ["kiwi_6"]},
            "test": {"orange": ["orange_2"], "kiwi": ["kiwi_4"]},
        },
    }
    path = tmp_path / "split.yaml"
    OmegaConf.save(OmegaConf.create(doc), str(path))
    return str(path)


def _rec(root):
    return D2TRecordingPaths(root=root)


def test_instance_and_type_of():
    rec = _rec("/data/fruits/orange/orange_2/extracted_recording_123")
    assert instance_of(rec) == "orange_2"
    assert type_of(rec) == "orange"


def test_load_split_roles_disjoint(split_file):
    split = load_split(split_file)
    train = split_instances(split, "train")
    val = split_instances(split, "val")
    test = split_instances(split, "test")
    assert not train & val and not train & test and not val & test
    assert split_types(split) == ["banana", "kiwi", "orange"]


def test_load_split_rejects_duplicate_instance(tmp_path):
    doc = {"splits": {"train": {"orange": ["orange_0"]}, "test": {"orange": ["orange_0"]}}}
    path = tmp_path / "bad.yaml"
    OmegaConf.save(OmegaConf.create(doc), str(path))
    with pytest.raises(ValueError, match="orange_0"):
        load_split(str(path))


def test_split_instances_type_filters(split_file):
    split = load_split(split_file)
    # LOTO fold: held-out type's dev instances = its train+val roles, never test
    fold_test = split_instances(split, ("train", "val"), only_types=("kiwi",))
    assert fold_test == {"kiwi_0", "kiwi_6"}
    # fold train excludes the held-out type entirely
    fold_train = split_instances(split, "train", exclude_types=("kiwi",))
    assert fold_train == {"orange_0", "orange_1", "banana_1"}


def test_split_instances_unknown_role(split_file):
    split = load_split(split_file)
    with pytest.raises(ValueError, match="Unknown role"):
        split_instances(split, "validation")


def test_make_instance_discovery_filters():
    recs = [
        _rec("/data/fruits/orange/orange_0/extracted_recording_1"),
        _rec("/data/fruits/orange/orange_2/extracted_recording_2"),
        _rec("/data/fruits/kiwi/kiwi_0/extracted_recording_3"),
    ]
    discovery = make_instance_discovery({"orange_2", "kiwi_0"}, base=lambda source: recs)
    kept = discovery("/data/fruits")
    assert [instance_of(r) for r in kept] == ["orange_2", "kiwi_0"]
