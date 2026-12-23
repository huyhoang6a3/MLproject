from __future__ import annotations

import csv
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.dataset_loader import DatasetLoader
from src.features.feature_extractor import SymbolFeatureExtractor
from src.models import (
    HARD_CONFUSION_PAIRS,
    MODEL_IDS,
    AugmentedStratifiedGroupKFold,
    SymbolPrediction,
    SymbolPredictor,
    build_or_load_feature_cache,
)
from src.structure.spatial_analyzer import SpatialAnalyzer
from src.utils import load_json

CACHE_PATH = Path("data/processed/symbol_features_cache.npz")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")


def test_feature_cache_provenance_and_zero_writer_overlap() -> None:
    assert CACHE_PATH.exists(), "Feature cache data/processed/symbol_features_cache.npz must exist"
    ext = SymbolFeatureExtractor()
    cache = build_or_load_feature_cache(cache_path=CACHE_PATH, force_rebuild=False)

    assert cache["feature_dim"] == ext.feature_dim == 390
    assert cache["X_train_feat"].shape == (24078, ext.feature_dim)
    assert cache["X_val_feat"].shape == (5425, ext.feature_dim)
    assert cache["X_test_feat"].shape == (4449, ext.feature_dim)
    assert len(cache["active_class_ids"]) == 51
    assert 38 not in cache["active_class_ids"]

    for key in ("X_train_feat", "X_val_feat", "X_test_feat", "X_aug_feat"):
        assert np.all(np.isfinite(cache[key]))

    w_tr = set(cache["writers_train"].tolist())
    w_va = set(cache["writers_val"].tolist())
    w_te = set(cache["writers_test"].tolist())
    assert len(w_tr & w_va) == 0
    assert len(w_tr & w_te) == 0
    assert len(w_va & w_te) == 0


def test_augmented_sgkf_fold_isolation_and_no_leakage() -> None:
    cache = build_or_load_feature_cache(cache_path=CACHE_PATH, force_rebuild=False)
    n_orig = len(cache["y_train"])
    X_comb = np.vstack([cache["X_train_feat"], cache["X_aug_feat"]])
    y_comb = np.concatenate([cache["y_train"], cache["y_aug"]], axis=0)
    w_comb = np.concatenate([cache["writers_train"], cache["writers_aug"]], axis=0)
    parent_idx = cache["parent_train_idx"]

    cv = AugmentedStratifiedGroupKFold(
        n_splits=5,
        n_orig=n_orig,
        parent_train_idx=parent_idx,
        shuffle=True,
        random_state=42,
    )
    folds = list(cv.split(X_comb, y_comb, w_comb))
    assert len(folds) == 5

    all_va_indices: list[np.ndarray] = []
    for tr_idx, va_idx in folds:
        assert np.all(va_idx < n_orig)
        assert len(set(tr_idx.tolist()) & set(va_idx.tolist())) == 0
        assert len(set(w_comb[tr_idx].tolist()) & set(w_comb[va_idx].tolist())) == 0

        aug_in_tr = tr_idx[tr_idx >= n_orig] - n_orig
        assert np.all(np.isin(parent_idx[aug_in_tr], tr_idx[tr_idx < n_orig]))
        assert not np.any(np.isin(parent_idx[aug_in_tr], va_idx))
        all_va_indices.append(va_idx)

    concat_va = np.concatenate(all_va_indices)
    assert len(concat_va) == n_orig
    assert len(np.unique(concat_va)) == n_orig


def test_pipeline_scaler_pca_fit_strictly_inside_fold() -> None:
    cache = build_or_load_feature_cache(cache_path=CACHE_PATH, force_rebuild=False)
    n_orig = len(cache["y_train"])
    X_comb = np.vstack([cache["X_train_feat"], cache["X_aug_feat"]])
    y_comb = np.concatenate([cache["y_train"], cache["y_aug"]], axis=0)
    w_comb = np.concatenate([cache["writers_train"], cache["writers_aug"]], axis=0)

    cv = AugmentedStratifiedGroupKFold(
        n_splits=5,
        n_orig=n_orig,
        parent_train_idx=cache["parent_train_idx"],
        shuffle=True,
        random_state=42,
    )
    tr_idx, va_idx = next(cv.split(X_comb, y_comb, w_comb))

    for model_id in MODEL_IDS:
        ckpt = joblib.load(MODELS_DIR / f"{model_id}.joblib")
        pipe: Pipeline = ckpt["pipeline"]
        assert isinstance(pipe, Pipeline)
        assert isinstance(pipe.named_steps["scaler"], StandardScaler)

    knn_pipe: Pipeline = clone(joblib.load(MODELS_DIR / "knn.joblib")["pipeline"])
    knn_pipe.fit(X_comb[tr_idx], y_comb[tr_idx])
    assert int(knn_pipe.named_steps["scaler"].n_samples_seen_) == len(tr_idx)
    assert int(knn_pipe.named_steps["pca"].n_samples_) == len(tr_idx)
    assert len(tr_idx) < len(X_comb)
    assert len(va_idx) > 0


def test_cv_selection_and_all4_saved_models_predict() -> None:
    cv_res = load_json(RESULTS_DIR / "cv_gridsearch_results.json")
    selected_id = cv_res["selected_best_model"]
    assert selected_id in MODEL_IDS

    val_scores = {
        mid: cv_res["models"][mid]["val_metrics"]["macro_f1"] for mid in MODEL_IDS
    }
    assert selected_id == max(MODEL_IDS, key=lambda m: (val_scores[m], cv_res["models"][m]["cv_macro_f1_mean"]))

    best_ckpt = joblib.load(MODELS_DIR / "best_model.joblib")
    assert best_ckpt["model_id"] == selected_id

    loader = DatasetLoader()
    sample_rec = loader.get_symbol_record(0, split="val")
    sample_img = sample_rec["image"]

    for model_id in (*MODEL_IDS, "best_model"):
        ckpt_path = MODELS_DIR / f"{model_id}.joblib"
        assert ckpt_path.exists()
        predictor = SymbolPredictor(ckpt_path)
        expected_id = selected_id if model_id == "best_model" else model_id
        assert predictor.model_id == expected_id

        pred = predictor.predict_symbol(sample_img)
        assert isinstance(pred, SymbolPrediction)
        assert pred.model_id == expected_id
        assert pred.class_id != 38
        assert isinstance(pred.label, str) and len(pred.label) > 0
        assert 0.0 <= pred.confidence <= 1.0
        assert len(pred.class_probabilities) == 51
        assert sum(pred.class_probabilities.values()) == pytest.approx(1.0, abs=1e-5)
        assert len(pred.top_k) == 5
        assert pred.top_k[0][0] == pred.label
        assert pred.top_k[0][1] == pytest.approx(pred.confidence, abs=1e-9)
        scores = [s for _, s in pred.top_k]
        assert scores == sorted(scores, reverse=True)


def test_symbol_predictor_from_real_val_expression_image() -> None:
    loader = DatasetLoader()
    expr_df = loader.load_expressions_df(only_all_in_label_set=True)
    val_exprs = expr_df[expr_df["split"] == "val"]
    assert not val_exprs.empty
    sample_row = val_exprs.iloc[0]
    img_path = loader.resolve_path(str(sample_row["image"]))

    predictor = SymbolPredictor(MODELS_DIR / "best_model.joblib")
    out = predictor.predict_from_image(img_path)

    assert out["num_predictions"] == len(out["predictions"]) > 0
    assert out["num_components"] >= out["num_regions"] >= out["num_predictions"]
    assert out["model_id"] == predictor.model_id

    for pred in out["predictions"]:
        assert isinstance(pred, SymbolPrediction)
        x, y, w, h = pred.bbox
        assert w > 0 and h > 0
        assert pred.normalized_32x32 is not None
        assert pred.normalized_32x32.shape == (32, 32)
        assert pred.normalized_32x32.dtype == np.uint8
        assert sum(pred.class_probabilities.values()) == pytest.approx(1.0, abs=1e-5)

    analysis = SpatialAnalyzer().analyze(out["predictions"])
    assert analysis["expression_tree"] is not None


def test_evaluation_artifacts_and_reports_exist() -> None:
    comp_json = RESULTS_DIR / "model_comparison.json"
    comp_csv = RESULTS_DIR / "model_comparison.csv"
    assert comp_json.exists()
    assert comp_csv.exists()

    payload = load_json(comp_json)
    assert payload["test_samples"] == 4449
    assert payload["num_active_classes"] == 51
    assert len(payload["models"]) == 4

    for rec in payload["models"]:
        assert rec["model_id"] in MODEL_IDS
        assert 0.0 < rec["test_accuracy"] <= 1.0
        assert 0.0 < rec["test_macro_f1"] <= 1.0
        assert len(rec["hard_pairs"]) == len(HARD_CONFUSION_PAIRS)
        assert (RESULTS_DIR / "classification_reports" / f"{rec['model_id']}_report.txt").exists()
        assert (RESULTS_DIR / "classification_reports" / f"{rec['model_id']}_report.json").exists()

    with comp_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4

    for fig_name in (
        "model_comparison_bar.png",
        "confusion_matrix_best.png",
        "confusion_matrices_all4.png",
        "hard_pairs_confusion.png",
    ):
        fig_path = RESULTS_DIR / "figures" / fig_name
        assert fig_path.exists()
        assert fig_path.stat().st_size > 10_000
