from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.dataset_loader import DatasetLoader
from src.data.label_mapping import LabelMapper
from src.utils import get_project_root, load_config, load_json


@pytest.fixture(scope="module")
def loader() -> DatasetLoader:
    return DatasetLoader("dataset/dataset_nhom3_v1")


@pytest.fixture(scope="module")
def mapper() -> LabelMapper:
    return LabelMapper("dataset/dataset_nhom3_v1/classes.csv")


def test_config_and_active_classes(mapper: LabelMapper) -> None:
    cfg = load_config("configs/config.yaml")
    assert cfg["project"]["seed"] == 42
    assert cfg["data"]["active_num_classes"] == 51
    assert 38 in cfg["data"]["excluded_class_ids"]

    assert len(mapper.active_class_ids) == 51
    assert 38 not in mapper.active_class_ids
    excluded_ids = [item["class_id"] for item in mapper.excluded_classes]
    assert excluded_ids == [38]
    assert mapper.excluded_classes[0]["class_name"] == "38_ln"
    assert mapper.excluded_classes[0]["latex"] == r"\ln"
    assert mapper.latex_to_class_id(r"\ln") is None


def test_label_normalization_and_roundtrip(mapper: LabelMapper, tmp_path: Path) -> None:
    assert mapper.normalize_label(r"\lt") == "<"
    assert mapper.normalize_label(r"\gt") == ">"
    assert mapper.normalize_label(r"\to") == r"\rightarrow"
    assert mapper.normalize_label(r"\sqrt{}") == r"\sqrt"
    assert mapper.normalize_label("COMMA") == ","
    assert mapper.latex_to_class_id(r"\to") == 51
    assert mapper.latex_to_class_id(r"\sqrt{}") == 33

    for cid in mapper.active_class_ids:
        ltx = mapper.class_id_to_latex(cid)
        cname = mapper.class_id_to_name(cid)
        assert isinstance(ltx, str) and len(ltx) > 0
        assert isinstance(cname, str) and len(cname) > 0
        assert mapper.latex_to_class_id(ltx) == cid

    out_file = tmp_path / "label_mapping.json"
    exported = mapper.export_json(out_file)
    assert out_file.exists()
    assert exported["num_active_classes"] == 51
    assert len(exported["excluded_classes"]) == 1


def test_dataset_dataframes_and_zero_writer_overlap(loader: DatasetLoader) -> None:
    classes_df = loader.load_classes_df()
    assert len(classes_df) == 52

    sym_df = loader.load_symbols_df(only_valid_images=True, only_in_label_set=True)
    assert len(sym_df) == 33952
    assert sym_df["class_id"].nunique() == 51
    assert 38 not in set(sym_df["class_id"].astype(int))
    for col in (
        "original_label",
        "normalized_label",
        "writer_id",
        "source_dataset",
        "source_expr_id",
    ):
        assert col in sym_df.columns
    assert (sym_df["writer_id"] == sym_df["writer"].astype(str)).all()
    assert (sym_df["source_dataset"] == sym_df["source"].astype(str)).all()
    hasy_rows = sym_df[sym_df["source_dataset"] == "HASYv2"]
    assert hasy_rows["source_expr_id"].isna().all()
    crohme_rows = sym_df[sym_df["source_dataset"] == "CROHME2023"]
    assert crohme_rows["source_expr_id"].notna().all()

    sym_writers = {
        s: set(sym_df[sym_df["split"] == s]["writer"].astype(str))
        for s in ("train", "val", "test")
    }
    assert len(sym_writers["train"] & sym_writers["val"]) == 0
    assert len(sym_writers["train"] & sym_writers["test"]) == 0
    assert len(sym_writers["val"] & sym_writers["test"]) == 0

    expr_all = loader.load_expressions_df(only_all_in_label_set=False)
    expr_in = loader.load_expressions_df(only_all_in_label_set=True)
    assert len(expr_all) == 3727
    assert len(expr_in) == 1298

    expr_writers = {
        s: set(expr_all[expr_all["split"] == s]["writer"].astype(str))
        for s in ("train", "val", "test")
    }
    assert len(expr_writers["train"] & expr_writers["val"]) == 0
    assert len(expr_writers["train"] & expr_writers["test"]) == 0
    assert len(expr_writers["val"] & expr_writers["test"]) == 0


def test_expression_annotations_bbox_conversion(loader: DatasetLoader) -> None:
    anns = loader.get_expression_annotations("c23_form_001_E2")
    assert len(anns) == 7
    required_keys = {
        "sym_id",
        "label",
        "original_label",
        "normalized_label",
        "writer_id",
        "source_dataset",
        "source_expr_id",
        "in_label_set",
        "class_id",
        "bbox_xyxy",
        "bbox_xywh",
        "bbox_from",
        "touching",
    }
    for ann in anns:
        assert required_keys.issubset(ann.keys())
        assert ann["source_dataset"] == "CROHME2023"
        assert ann["source_expr_id"] == "c23_form_001_E2"
        assert isinstance(ann["writer_id"], str) and len(ann["writer_id"]) > 0
        x0, y0, x1, y1 = ann["bbox_xyxy"]
        x, y, w, h = ann["bbox_xywh"]
        assert x == pytest.approx(x0)
        assert y == pytest.approx(y0)
        assert w == pytest.approx(x1 - x0)
        assert h == pytest.approx(y1 - y0)
        assert w > 0 and h > 0


def test_load_symbol_arrays_shapes_and_dtypes(loader: DatasetLoader) -> None:
    X_val, y_val, w_val, meta_val = loader.load_symbol_arrays(splits=("val",))
    assert X_val.shape == (5425, 32, 32)
    assert X_val.dtype == np.uint8
    assert y_val.shape == (5425,)
    assert np.issubdtype(y_val.dtype, np.integer)
    assert w_val.shape == (5425,)
    assert len(meta_val) == 5425
    assert (X_val == 255).mean() > 0.5
    assert (X_val == 0).any()


def test_symbol_record_contract_and_iter(loader: DatasetLoader) -> None:
    expected_keys = {
        "image",
        "normalized_label",
        "original_label",
        "writer_id",
        "source_dataset",
        "source_expr_id",
        "class_id",
    }
    rec0 = loader.get_symbol_record(0, split="train")
    assert set(rec0.keys()) == expected_keys
    assert rec0["image"].shape == (32, 32)
    assert rec0["image"].dtype == np.uint8
    assert isinstance(rec0["normalized_label"], str)
    assert isinstance(rec0["original_label"], str)
    assert isinstance(rec0["writer_id"], str)
    assert isinstance(rec0["source_dataset"], str)
    assert isinstance(rec0["class_id"], int)
    assert rec0["source_dataset"] == "CROHME2023"
    assert isinstance(rec0["source_expr_id"], str)

    val_df = loader.load_symbols_df(only_valid_images=True, only_in_label_set=True)
    val_df = val_df[val_df["split"] == "val"].reset_index(drop=True)
    hasy_idx = int(val_df[val_df["source_dataset"] == "HASYv2"].index[0])
    rec_hasy = loader.get_symbol_record(hasy_idx, split="val")
    assert set(rec_hasy.keys()) == expected_keys
    assert rec_hasy["source_dataset"] == "HASYv2"
    assert rec_hasy["source_expr_id"] is None

    it = loader.iter_symbol_records(splits=("train",))
    first = next(it)
    assert first["class_id"] == rec0["class_id"]
    assert first["writer_id"] == rec0["writer_id"]
    assert np.array_equal(first["image"], rec0["image"])

    with pytest.raises(IndexError):
        loader.get_symbol_record(-1, split="val")


def test_fold_safe_augmentation_pool_and_writer_preservation(
    loader: DatasetLoader,
) -> None:
    from sklearn.model_selection import StratifiedGroupKFold

    X_tr, y_tr, w_tr, _ = loader.load_symbol_arrays(splits=("train",))
    assert X_tr.shape == (24078, 32, 32)

    with pytest.raises(ValueError):
        loader.generate_augmented_minority_pool(
            X_tr[:10], y_tr[:10], w_tr[:10], split="val"
        )
    with pytest.raises(ValueError):
        loader.augment_training_data(X_tr[:10], y_tr[:10], w_tr[:10], split="val")
    with pytest.raises(ValueError):
        loader.augment_training_data(X_tr[:10], y_tr[:10], w_tr[:10], split="test")

    mask = np.isin(y_tr, [26, 35])
    X_sub, y_sub, w_sub = X_tr[mask], y_tr[mask], w_tr[mask]

    cv = StratifiedGroupKFold(n_splits=3)
    fold_tr_idx, fold_val_idx = next(cv.split(X_sub, y_sub, groups=w_sub))
    X_fold_tr, y_fold_tr, w_fold_tr = (
        X_sub[fold_tr_idx],
        y_sub[fold_tr_idx],
        w_sub[fold_tr_idx],
    )
    w_fold_val_set = set(w_sub[fold_val_idx].tolist())

    X_extra, y_extra, w_extra, parent_idx = loader.generate_augmented_minority_pool(
        X_fold_tr, y_fold_tr, w_fold_tr, target_min_per_class=140, seed=42
    )
    assert X_extra.dtype == np.uint8
    assert X_extra.shape[1:] == (32, 32)
    assert len(X_extra) == len(y_extra) == len(w_extra) == len(parent_idx)
    assert len(X_extra) == (140 - int((y_fold_tr == 26).sum())) + (
        140 - int((y_fold_tr == 35).sum())
    )
    assert np.all((parent_idx >= 0) & (parent_idx < len(X_fold_tr)))
    assert np.array_equal(w_extra, w_fold_tr[parent_idx])
    assert np.array_equal(y_extra, y_fold_tr[parent_idx])
    assert len(set(w_extra.tolist()) & w_fold_val_set) == 0

    X_aug, y_aug, w_aug = loader.augment_training_data(
        X_sub, y_sub, w_sub, target_min_per_class=140, seed=42
    )
    assert X_aug.dtype == np.uint8
    assert X_aug.shape[1:] == (32, 32)
    assert len(X_aug) == len(y_aug) == len(w_aug) == 280

    for cid in (26, 35):
        assert int((y_aug == cid).sum()) == 140
        orig_writers = set(w_sub[y_sub == cid].tolist())
        aug_writers = set(w_aug[y_aug == cid].tolist())
        assert aug_writers == orig_writers


def test_phase1_exported_artifacts_exist_and_valid() -> None:
    root = get_project_root()
    expected_files = [
        "data/processed/label_mapping.json",
        "data/processed/splits_manifest.json",
        "data/custom_test/manifest.json",
        "results/phase1_dataset_stats.json",
        "results/phase1_class_counts.csv",
        "results/figures/class_distribution.png",
        "results/figures/symbol_samples_grid.png",
    ]
    for rel in expected_files:
        p = root / rel
        assert p.exists(), f"Missing exported artifact: {rel}"
        assert p.stat().st_size > 0, f"Empty exported artifact: {rel}"

    splits = load_json("data/processed/splits_manifest.json")
    assert splits["writer_overlap_checks"]["zero_leakage_verified"] is True
    assert splits["image_readability_checks"]["all_images_readable"] is True

    stats = load_json("results/phase1_dataset_stats.json")
    assert stats["classes"]["active_count"] == 51
    assert stats["classes"]["excluded"][0]["class_id"] == 38

    custom = load_json("data/custom_test/manifest.json")
    assert custom["total_curated_expressions"] >= 10
    for item in custom["expressions"]:
        assert item["split"] == "test"
        assert (root / item["image_path"]).exists()

    counts_df = pd.read_csv(root / "results/phase1_class_counts.csv", encoding="utf-8-sig")
    assert len(counts_df) == 52
    assert int(counts_df["active"].sum()) == 51
