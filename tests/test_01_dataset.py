"""Test 1 - dataset loading, validation, leakage-safe splitting, Phase 1 mapping."""
import shutil

import pandas as pd
import pytest

from src.data.dataset import (CLASSES, DatasetError, find_duplicates, scan_class_folders, split_dataset,
                              validate_images)
from src.data.naming import build_image_id, parse_image_id, unique_image_path
from src.data.phase1 import classify_folder


def test_scan_finds_images_and_plant_ids(synthetic_dir):
    df = scan_class_folders(synthetic_dir, {c: c for c in CLASSES})
    assert len(df) == 24
    assert set(df["class_name"]) == set(CLASSES)
    assert df["plant_id"].notna().all()
    assert df["plant_id"].str.match(r"^(CTRL|NDEF)_P\d{2}$").all()


def test_corrupt_image_removed(tmp_path, synthetic_dir):
    d = tmp_path / "ds"
    shutil.copytree(synthetic_dir, d)
    (d / "CONTROL" / "CTRL_W01_P01_20000101_000000.jpg").write_bytes(b"not an image")
    df = scan_class_folders(d, {c: c for c in CLASSES})
    clean, bad = validate_images(df)
    assert len(bad) == 1 and len(clean) == len(df) - 1


def test_duplicates_detected(tmp_path, synthetic_dir):
    d = tmp_path / "ds"
    shutil.copytree(synthetic_dir, d)
    src = next((d / "CONTROL").glob("*.jpg"))
    shutil.copy(src, d / "CONTROL" / "copy.jpg")
    df = scan_class_folders(d, {c: c for c in CLASSES})
    assert len(find_duplicates(df)) == 1


def test_group_split_has_no_plant_leakage(synthetic_dir):
    df = scan_class_folders(synthetic_dir, {c: c for c in CLASSES})
    out, info = split_dataset(df, 0.25, 0.25, seed=1)
    assert info.method.startswith("group")
    assert out.groupby("group")["split"].nunique().max() == 1
    for split in ("train", "val", "test"):
        assert set(out.loc[out.split == split, "class_name"]) == set(CLASSES)


def test_split_is_reproducible(synthetic_dir):
    df = scan_class_folders(synthetic_dir, {c: c for c in CLASSES})
    a, _ = split_dataset(df, 0.25, 0.25, seed=7)
    b, _ = split_dataset(df, 0.25, 0.25, seed=7)
    assert (a["split"] == b["split"]).all()


def test_image_level_fallback_warns_about_leakage(synthetic_dir):
    df = scan_class_folders(synthetic_dir, {c: c for c in CLASSES})
    df["plant_id"] = df["group"] = None
    out, info = split_dataset(df, 0.2, 0.2, seed=0)
    assert info.method.startswith("stratified")
    assert any("LEAKAGE" in w for w in info.warnings)
    assert set(out["split"]) == {"train", "val", "test"}


def test_too_few_images_raises():
    df = pd.DataFrame({"path": ["a", "b", "c", "d"], "class_name": ["CONTROL"] * 2 + ["NITROGEN_WITHHELD"] * 2,
                       "plant_id": [None] * 4})
    df["label"], df["group"] = [0, 0, 1, 1], None
    with pytest.raises(DatasetError):
        split_dataset(df, 0.2, 0.2, 0)


@pytest.mark.parametrize("folder,expected", [
    (("FNNPK", "FN"), "CONTROL"), (("FNNPK", "-N"), "NITROGEN_WITHHELD"),
    (("FNNPK", "-P"), "EXCLUDE"), (("FNNPK", "-K"), "EXCLUDE"),
    (("Fully Nutritional",), "CONTROL"), (("Nitrogen_Deficient",), "NITROGEN_WITHHELD"),
    (("Phosphorus Deficient",), "EXCLUDE"), (("random",), None),
])
def test_phase1_folder_mapping(folder, expected):
    assert classify_folder(folder) == expected


def test_naming_roundtrip_and_no_overwrite(tmp_path):
    from datetime import datetime

    ts = datetime(2026, 9, 29, 19, 35, 1)
    iid = build_image_id("CONTROL", 2, 3, ts)
    assert iid == "CTRL_W02_P03_20260929_193501"
    parsed = parse_image_id(iid)
    assert parsed["plant_id"] == "CTRL_P03" and parsed["collection_week"] == 2 and parsed["timestamp"] == ts
    p1, _ = unique_image_path(tmp_path, iid)
    p1.write_bytes(b"x")
    p2, id2 = unique_image_path(tmp_path, iid)
    assert p2 != p1 and id2 == iid + "_01"
