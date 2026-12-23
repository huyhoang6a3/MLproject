from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import BaseCrossValidator, GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.data.dataset_loader import DEFAULT_DATASET_ROOT, DatasetLoader
from src.features.feature_extractor import SymbolFeatureExtractor
from src.utils import (
    RANDOM_SEED,
    ensure_dir,
    get_logger,
    get_project_root,
    save_json,
    set_global_seed,
)

LOGGER = get_logger("src.models.train")

DEFAULT_CACHE_PATH = Path("data/processed/symbol_features_cache.npz")
DEFAULT_MODELS_DIR = Path("models")
DEFAULT_RESULTS_DIR = Path("results")
TARGET_MIN_PER_CLASS = 140
N_CV_SPLITS = 5
MODEL_IDS: tuple[str, ...] = ("logistic_regression", "knn", "decision_tree", "svm_rbf")


def _resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else get_project_root() / p


class AugmentedStratifiedGroupKFold(BaseCrossValidator):

    def __init__(
        self,
        n_splits: int = N_CV_SPLITS,
        n_orig: int = 0,
        parent_train_idx: np.ndarray | None = None,
        shuffle: bool = True,
        random_state: int | None = RANDOM_SEED,
    ) -> None:
        self.n_splits = int(n_splits)
        self.n_orig = int(n_orig)
        self.parent_train_idx = (
            np.asarray(parent_train_idx, dtype=np.int64)
            if parent_train_idx is not None
            else np.empty((0,), dtype=np.int64)
        )
        self.shuffle = bool(shuffle)
        self.random_state = random_state

    def get_n_splits(
        self,
        X: np.ndarray | None = None,
        y: np.ndarray | None = None,
        groups: np.ndarray | None = None,
    ) -> int:
        del X, y, groups
        return self.n_splits

    def split(
        self,
        X: np.ndarray,
        y: np.ndarray | None = None,
        groups: np.ndarray | None = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        if y is None or groups is None:
            raise ValueError("y and groups (writer IDs) are required for AugmentedStratifiedGroupKFold.")

        y_arr = np.asarray(y)
        groups_arr = np.asarray(groups)
        n_total = len(y_arr)
        n_expected = self.n_orig + len(self.parent_train_idx)
        if self.n_orig <= 0 or n_total != n_expected:
            raise ValueError(
                f"Expected combined length {n_expected} (n_orig={self.n_orig} + "
                f"n_aug={len(self.parent_train_idx)}), got {n_total}."
            )

        y_orig = y_arr[: self.n_orig]
        groups_orig = groups_arr[: self.n_orig]
        X_orig_stub = np.zeros(self.n_orig, dtype=np.int8)

        sgkf = StratifiedGroupKFold(
            n_splits=self.n_splits,
            shuffle=self.shuffle,
            random_state=self.random_state,
        )
        for tr_orig, va_orig in sgkf.split(X_orig_stub, y_orig, groups_orig):
            tr_orig_arr = np.asarray(tr_orig, dtype=np.int64)
            va_orig_arr = np.asarray(va_orig, dtype=np.int64)
            if len(self.parent_train_idx) > 0:
                aug_mask = np.isin(self.parent_train_idx, tr_orig_arr)
                aug_idx = self.n_orig + np.nonzero(aug_mask)[0].astype(np.int64)
                tr_idx = np.concatenate([tr_orig_arr, aug_idx], axis=0)
            else:
                tr_idx = tr_orig_arr
            yield tr_idx, va_orig_arr


def build_or_load_feature_cache(
    dataset_root: str | Path = DEFAULT_DATASET_ROOT,
    cache_path: str | Path = DEFAULT_CACHE_PATH,
    target_min_per_class: int = TARGET_MIN_PER_CLASS,
    seed: int = RANDOM_SEED,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    resolved_cache = _resolve_path(cache_path)
    extractor = SymbolFeatureExtractor()
    expected_dim = extractor.feature_dim

    required_keys = {
        "X_train_feat",
        "y_train",
        "writers_train",
        "X_val_feat",
        "y_val",
        "X_test_feat",
        "y_test",
        "X_aug_feat",
        "y_aug",
        "writers_aug",
        "parent_train_idx",
        "active_class_ids",
        "feature_dim",
        "metadata_json",
    }

    if resolved_cache.exists() and not force_rebuild:
        with np.load(resolved_cache, allow_pickle=False) as data:
            if required_keys.issubset(set(data.files)):
                cached_dim = int(data["feature_dim"].item())
                if cached_dim == expected_dim:
                    LOGGER.info("Loaded cached features from %s (dim=%d)", resolved_cache, cached_dim)
                    return {
                        "X_train_feat": data["X_train_feat"].astype(np.float64, copy=False),
                        "y_train": data["y_train"].astype(np.int64, copy=False),
                        "writers_train": data["writers_train"].astype(str, copy=False),
                        "X_val_feat": data["X_val_feat"].astype(np.float64, copy=False),
                        "y_val": data["y_val"].astype(np.int64, copy=False),
                        "writers_val": data["writers_val"].astype(str, copy=False)
                        if "writers_val" in data.files
                        else np.empty((0,), dtype=str),
                        "X_test_feat": data["X_test_feat"].astype(np.float64, copy=False),
                        "y_test": data["y_test"].astype(np.int64, copy=False),
                        "writers_test": data["writers_test"].astype(str, copy=False)
                        if "writers_test" in data.files
                        else np.empty((0,), dtype=str),
                        "X_aug_feat": data["X_aug_feat"].astype(np.float64, copy=False),
                        "y_aug": data["y_aug"].astype(np.int64, copy=False),
                        "writers_aug": data["writers_aug"].astype(str, copy=False),
                        "parent_train_idx": data["parent_train_idx"].astype(np.int64, copy=False),
                        "active_class_ids": data["active_class_ids"].astype(np.int64, copy=False).tolist(),
                        "feature_dim": cached_dim,
                        "metadata": json.loads(str(data["metadata_json"].item())),
                    }

    LOGGER.info("Extracting features from %s and writing cache to %s", dataset_root, resolved_cache)
    t0 = time.perf_counter()
    loader = DatasetLoader(dataset_root)

    X_train_imgs, y_train, writers_train, _ = loader.load_symbol_arrays("train")
    X_val_imgs, y_val, writers_val, _ = loader.load_symbol_arrays("val")
    X_test_imgs, y_test, writers_test, _ = loader.load_symbol_arrays("test")

    X_aug_imgs, y_aug, writers_aug, parent_train_idx = DatasetLoader.generate_augmented_minority_pool(
        X_train=X_train_imgs,
        y_train=y_train,
        writers_train=writers_train,
        target_min_per_class=target_min_per_class,
        seed=seed,
        split="train",
    )

    train_res = extractor.extract_with_metadata(X_train_imgs)
    val_res = extractor.extract_with_metadata(X_val_imgs)
    test_res = extractor.extract_with_metadata(X_test_imgs)
    if len(X_aug_imgs) > 0:
        aug_res = extractor.extract_with_metadata(X_aug_imgs)
        X_aug_feat = aug_res["features"]
    else:
        X_aug_feat = np.empty((0, int(train_res["feature_dim"])), dtype=np.float64)

    feature_dim = int(train_res["feature_dim"])
    if val_res["feature_dim"] != feature_dim or test_res["feature_dim"] != feature_dim:
        raise RuntimeError("Inconsistent feature dimensionality across splits.")

    X_train_feat = train_res["features"]
    X_val_feat = val_res["features"]
    X_test_feat = test_res["features"]

    active_class_ids = loader.label_mapper.active_class_ids
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(loader.dataset_root),
        "feature_dim": feature_dim,
        "feature_extractor_metadata": train_res["metadata"],
        "active_num_classes": len(active_class_ids),
        "active_class_ids": active_class_ids,
        "excluded_classes": loader.label_mapper.excluded_classes,
        "target_min_per_class": int(target_min_per_class),
        "augmentation_seed": int(seed),
        "counts": {
            "train_orig": int(len(y_train)),
            "train_aug_extra": int(len(y_aug)),
            "val": int(len(y_val)),
            "test": int(len(y_test)),
        },
        "writer_counts": {
            "train": int(len(set(writers_train.tolist()))),
            "val": int(len(set(writers_val.tolist()))),
            "test": int(len(set(writers_test.tolist()))),
        },
        "extraction_seconds": round(time.perf_counter() - t0, 3),
    }

    ensure_dir(resolved_cache.parent)
    np.savez_compressed(
        resolved_cache,
        X_train_feat=X_train_feat,
        y_train=y_train,
        writers_train=np.asarray(writers_train, dtype=np.str_),
        X_val_feat=X_val_feat,
        y_val=y_val,
        writers_val=np.asarray(writers_val, dtype=np.str_),
        X_test_feat=X_test_feat,
        y_test=y_test,
        writers_test=np.asarray(writers_test, dtype=np.str_),
        X_aug_feat=X_aug_feat,
        y_aug=y_aug,
        writers_aug=np.asarray(writers_aug, dtype=np.str_),
        parent_train_idx=parent_train_idx,
        active_class_ids=np.asarray(active_class_ids, dtype=np.int64),
        feature_dim=np.asarray(feature_dim, dtype=np.int64),
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    LOGGER.info(
        "Cached features (dim=%d, train=%d, aug=%d, val=%d, test=%d) in %.2fs",
        feature_dim,
        len(y_train),
        len(y_aug),
        len(y_val),
        len(y_test),
        metadata["extraction_seconds"],
    )

    return {
        "X_train_feat": X_train_feat,
        "y_train": y_train,
        "writers_train": writers_train,
        "X_val_feat": X_val_feat,
        "y_val": y_val,
        "writers_val": writers_val,
        "X_test_feat": X_test_feat,
        "y_test": y_test,
        "writers_test": writers_test,
        "X_aug_feat": X_aug_feat,
        "y_aug": y_aug,
        "writers_aug": writers_aug,
        "parent_train_idx": parent_train_idx,
        "active_class_ids": active_class_ids,
        "feature_dim": feature_dim,
        "metadata": metadata,
    }


def build_model_specs(seed: int = RANDOM_SEED) -> dict[str, dict[str, Any]]:
    return {
        "logistic_regression": {
            "pipeline": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            solver="lbfgs",
                            max_iter=1000,
                            class_weight="balanced",
                            random_state=seed,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "clf__C": [0.1, 1.0, 5.0],
            },
        },
        "knn": {
            "pipeline": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("pca", PCA(random_state=seed)),
                    ("clf", KNeighborsClassifier()),
                ]
            ),
            "param_grid": {
                "pca__n_components": [80, 140, 200],
                "clf__n_neighbors": [3, 5, 7],
                "clf__weights": ["distance"],
                "clf__metric": ["euclidean", "cosine"],
            },
        },
        "decision_tree": {
            "pipeline": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        DecisionTreeClassifier(
                            class_weight="balanced",
                            random_state=seed,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "clf__criterion": ["gini", "entropy"],
                "clf__max_depth": [18, 28, None],
                "clf__min_samples_split": [2, 5],
                "clf__min_samples_leaf": [1, 3],
                "clf__ccp_alpha": [0.0, 0.0005],
            },
        },
        "svm_rbf": {
            "pipeline": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("pca", PCA(random_state=seed)),
                    (
                        "clf",
                        SVC(
                            kernel="rbf",
                            decision_function_shape="ovo",
                            class_weight="balanced",
                            cache_size=1000,
                            probability=False,
                            random_state=seed,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "pca__n_components": [120, 180],
                "clf__C": [2.0, 5.0, 10.0],
                "clf__gamma": ["scale", 0.005],
            },
        },
    }


def _compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def _serialize_cv_results(cv_results: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n_cands = len(cv_results["params"])
    for idx in range(n_cands):
        params = {
            k: (v.item() if isinstance(v, np.generic) else v)
            for k, v in cv_results["params"][idx].items()
        }
        rows.append(
            {
                "rank": int(cv_results["rank_test_score"][idx]),
                "params": params,
                "mean_test_macro_f1": float(cv_results["mean_test_score"][idx]),
                "std_test_macro_f1": float(cv_results["std_test_score"][idx]),
                "mean_fit_time_s": float(cv_results["mean_fit_time"][idx]),
                "mean_score_time_s": float(cv_results["mean_score_time"][idx]),
            }
        )
    rows.sort(key=lambda r: r["rank"])
    return rows


def _verify_cv_folds_no_leakage(
    cv: AugmentedStratifiedGroupKFold,
    X_comb: np.ndarray,
    y_comb: np.ndarray,
    writers_comb: np.ndarray,
    n_orig: int,
) -> list[dict[str, Any]]:
    fold_stats: list[dict[str, Any]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(cv.split(X_comb, y_comb, writers_comb)):
        if np.any(va_idx >= n_orig):
            raise AssertionError(f"Leakage detected: fold {fold_idx} val contains augmented indices.")
        tr_writers = set(writers_comb[tr_idx].tolist())
        va_writers = set(writers_comb[va_idx].tolist())
        overlap = tr_writers & va_writers
        if overlap:
            raise AssertionError(
                f"Leakage detected: fold {fold_idx} shares {len(overlap)} writers across train/val."
            )
        fold_stats.append(
            {
                "fold": fold_idx,
                "n_train_total": int(len(tr_idx)),
                "n_train_orig": int(np.sum(tr_idx < n_orig)),
                "n_train_aug": int(np.sum(tr_idx >= n_orig)),
                "n_val_orig": int(len(va_idx)),
                "n_train_classes": int(len(np.unique(y_comb[tr_idx]))),
                "n_val_classes": int(len(np.unique(y_comb[va_idx]))),
                "writer_overlap": 0,
            }
        )
    return fold_stats


def train_and_select_models(
    dataset_root: str | Path = DEFAULT_DATASET_ROOT,
    cache_path: str | Path = DEFAULT_CACHE_PATH,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    seed: int = RANDOM_SEED,
    n_jobs: int = -1,
    force_rebuild_cache: bool = False,
) -> dict[str, Any]:
    set_global_seed(seed)
    cache = build_or_load_feature_cache(
        dataset_root=dataset_root,
        cache_path=cache_path,
        target_min_per_class=TARGET_MIN_PER_CLASS,
        seed=seed,
        force_rebuild=force_rebuild_cache,
    )

    X_train_feat = cache["X_train_feat"]
    y_train = cache["y_train"]
    writers_train = cache["writers_train"]
    X_val_feat = cache["X_val_feat"]
    y_val = cache["y_val"]
    X_aug_feat = cache["X_aug_feat"]
    y_aug = cache["y_aug"]
    writers_aug = cache["writers_aug"]
    parent_train_idx = cache["parent_train_idx"]

    n_orig = len(y_train)
    if len(X_aug_feat) > 0:
        X_comb = np.vstack([X_train_feat, X_aug_feat])
        y_comb = np.concatenate([y_train, y_aug], axis=0)
        writers_comb = np.concatenate([writers_train, writers_aug], axis=0)
    else:
        X_comb = X_train_feat
        y_comb = y_train
        writers_comb = writers_train

    cv = AugmentedStratifiedGroupKFold(
        n_splits=N_CV_SPLITS,
        n_orig=n_orig,
        parent_train_idx=parent_train_idx,
        shuffle=True,
        random_state=seed,
    )
    fold_audit = _verify_cv_folds_no_leakage(cv, X_comb, y_comb, writers_comb, n_orig)
    LOGGER.info("Verified 5 CV folds with 0 writer overlap and 0 augmented val samples.")

    loader = DatasetLoader(dataset_root)
    mapper = loader.label_mapper
    active_class_ids = mapper.active_class_ids
    id_to_latex = {int(cid): mapper.class_id_to_latex(cid) for cid in active_class_ids}
    extractor = SymbolFeatureExtractor()
    extractor_cfg = {
        "orientations": extractor.orientations,
        "pixels_per_cell": extractor.pixels_per_cell,
        "cells_per_block": extractor.cells_per_block,
        "zoning_grid": extractor.zoning_grid,
        "ink_threshold": extractor.ink_threshold,
    }

    specs = build_model_specs(seed=seed)
    resolved_models_dir = ensure_dir(models_dir)
    resolved_results_dir = ensure_dir(results_dir)

    cv_summary: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": seed,
        "cv_strategy": "AugmentedStratifiedGroupKFold(StratifiedGroupKFold, n_splits=5, group=writer)",
        "scoring": "f1_macro",
        "feature_dim": int(cache["feature_dim"]),
        "train_orig_samples": int(n_orig),
        "train_aug_extra_samples": int(len(y_aug)),
        "val_samples": int(len(y_val)),
        "fold_audit": fold_audit,
        "models": {},
    }

    val_selection_records: list[dict[str, Any]] = []
    saved_artifacts: dict[str, dict[str, Any]] = {}

    for model_id in MODEL_IDS:
        spec = specs[model_id]
        LOGGER.info("Starting GridSearchCV for %s ...", model_id)
        t_start = time.perf_counter()

        gs = GridSearchCV(
            estimator=spec["pipeline"],
            param_grid=spec["param_grid"],
            cv=cv,
            scoring="f1_macro",
            n_jobs=n_jobs,
            refit=True,
            return_train_score=False,
        )
        gs.fit(X_comb, y_comb, groups=writers_comb)
        gridsearch_seconds = time.perf_counter() - t_start

        best_params = {
            k: (v.item() if isinstance(v, np.generic) else v)
            for k, v in gs.best_params_.items()
        }
        cv_best_macro_f1 = float(gs.best_score_)
        cv_candidates = _serialize_cv_results(gs.cv_results_)
        cv_best_std = float(cv_candidates[0]["std_test_macro_f1"])

        refit_seconds = 0.0
        final_pipeline: Pipeline = gs.best_estimator_

        if model_id == "svm_rbf":
            LOGGER.info(
                "Refitting winning svm_rbf (%s) on train+aug with probability=True ...",
                best_params,
            )
            t_refit = time.perf_counter()
            prob_svm = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "pca",
                        PCA(
                            n_components=int(best_params["pca__n_components"]),
                            random_state=seed,
                        ),
                    ),
                    (
                        "clf",
                        SVC(
                            kernel="rbf",
                            decision_function_shape="ovo",
                            class_weight="balanced",
                            cache_size=1000,
                            probability=True,
                            C=float(best_params["clf__C"]),
                            gamma=best_params["clf__gamma"],
                            random_state=seed,
                        ),
                    ),
                ]
            )
            prob_svm.fit(X_comb, y_comb)
            refit_seconds = time.perf_counter() - t_refit
            final_pipeline = prob_svm

        total_train_seconds = gridsearch_seconds + refit_seconds

        y_val_pred = final_pipeline.predict(X_val_feat)
        val_metrics = _compute_classification_metrics(y_val, y_val_pred)

        val_probs_sample = final_pipeline.predict_proba(X_val_feat[:16])
        if val_probs_sample.shape != (16, len(active_class_ids)):
            raise RuntimeError(
                f"{model_id} predict_proba shape mismatch: {val_probs_sample.shape}"
            )

        LOGGER.info(
            "[%s] CV Macro F1=%.4f (+/-%.4f) | Val Acc=%.4f, Val Macro F1=%.4f | Time=%.2fs",
            model_id,
            cv_best_macro_f1,
            cv_best_std,
            val_metrics["accuracy"],
            val_metrics["macro_f1"],
            total_train_seconds,
        )

        cv_summary["models"][model_id] = {
            "best_params": best_params,
            "cv_macro_f1_mean": round(cv_best_macro_f1, 6),
            "cv_macro_f1_std": round(cv_best_std, 6),
            "val_metrics": {k: round(v, 6) for k, v in val_metrics.items()},
            "gridsearch_seconds": round(gridsearch_seconds, 3),
            "prob_refit_seconds": round(refit_seconds, 3),
            "total_train_seconds": round(total_train_seconds, 3),
            "candidates": cv_candidates,
        }

        val_selection_records.append(
            {
                "model_id": model_id,
                "cv_macro_f1": cv_best_macro_f1,
                "val_macro_f1": val_metrics["macro_f1"],
                "val_accuracy": val_metrics["accuracy"],
                "combined_selection_score": 0.5 * (cv_best_macro_f1 + val_metrics["macro_f1"]),
            }
        )

        artifact = {
            "model_id": model_id,
            "pipeline": final_pipeline,
            "active_class_ids": active_class_ids,
            "id_to_latex": id_to_latex,
            "feature_extractor_config": extractor_cfg,
            "feature_dim": int(cache["feature_dim"]),
            "best_params": best_params,
            "cv_macro_f1_mean": cv_best_macro_f1,
            "cv_macro_f1_std": cv_best_std,
            "val_metrics": val_metrics,
            "gridsearch_seconds": gridsearch_seconds,
            "prob_refit_seconds": refit_seconds,
            "total_train_seconds": total_train_seconds,
            "random_seed": seed,
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        saved_artifacts[model_id] = artifact
        joblib.dump(artifact, resolved_models_dir / f"{model_id}.joblib", compress=3)

    val_selection_records.sort(
        key=lambda r: (r["val_macro_f1"], r["cv_macro_f1"]),
        reverse=True,
    )
    best_record = val_selection_records[0]
    best_model_id = best_record["model_id"]
    best_artifact = saved_artifacts[best_model_id]
    joblib.dump(best_artifact, resolved_models_dir / "best_model.joblib", compress=3)

    cv_summary["selection_policy"] = "Highest (val_macro_f1, cv_macro_f1) — test set untouched"
    cv_summary["selection_ranking"] = val_selection_records
    cv_summary["selected_best_model"] = best_model_id

    save_json(cv_summary, resolved_results_dir / "cv_gridsearch_results.json")
    LOGGER.info(
        "Selected best_model=%s (Val Macro F1=%.4f, CV Macro F1=%.4f). Saved to %s",
        best_model_id,
        best_record["val_macro_f1"],
        best_record["cv_macro_f1"],
        resolved_models_dir / "best_model.joblib",
    )
    return cv_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and tune 4 classical ML models.")
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--cache-path", default=str(DEFAULT_CACHE_PATH))
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--force-rebuild-cache", action="store_true")
    args = parser.parse_args()

    train_and_select_models(
        dataset_root=args.dataset_root,
        cache_path=args.cache_path,
        models_dir=args.models_dir,
        results_dir=args.results_dir,
        seed=args.seed,
        n_jobs=args.n_jobs,
        force_rebuild_cache=args.force_rebuild_cache,
    )


if __name__ == "__main__":
    main()
