from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Iterator

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src.data.label_mapping import LabelMapper
from src.utils import RANDOM_SEED, get_project_root

DEFAULT_DATASET_ROOT = "dataset/dataset_nhom3_v1"


class DatasetLoader:

    def __init__(self, dataset_root: str | Path = DEFAULT_DATASET_ROOT) -> None:
        root = Path(dataset_root)
        if not root.is_absolute() and not root.exists():
            root = get_project_root() / root
        self.dataset_root = root
        self.classes_csv_path = self.dataset_root / "classes.csv"
        self.symbols_csv_path = self.dataset_root / "symbols.csv"
        self.expressions_csv_path = self.dataset_root / "expressions.csv"
        self.label_mapper = LabelMapper(self.classes_csv_path)

        self._symbols_df_cache: pd.DataFrame | None = None
        self._expressions_df_cache: pd.DataFrame | None = None
        self._expr_groups_cache: dict[str, pd.DataFrame] | None = None
        self._split_symbols_cache: dict[str, pd.DataFrame] = {}

    def resolve_path(self, rel_or_abs: str | Path) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else self.dataset_root / p

    def load_classes_df(self) -> pd.DataFrame:
        return pd.read_csv(self.classes_csv_path, encoding="utf-8-sig")

    def _get_raw_symbols_df(self) -> pd.DataFrame:
        if self._symbols_df_cache is None:
            self._symbols_df_cache = pd.read_csv(
                self.symbols_csv_path, encoding="utf-8-sig", low_memory=False
            )
        return self._symbols_df_cache

    def _enrich_symbol_contract_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        orig = out["label"].astype(str)
        out["original_label"] = orig
        out["normalized_label"] = orig.map(self.label_mapper.normalize_label)
        out["writer_id"] = out["writer"].astype(str)
        out["source_dataset"] = out["source"].astype(str)
        out["source_expr_id"] = out["expr_id"].where(out["expr_id"].notna(), None)
        return out

    def load_symbols_df(
        self,
        only_valid_images: bool = True,
        only_in_label_set: bool = True,
    ) -> pd.DataFrame:
        df = self._get_raw_symbols_df().copy()
        if only_in_label_set:
            active_ids = set(self.label_mapper.active_class_ids)
            df = df[df["in_label_set"].fillna(0).astype(int) == 1]
            df = df[df["class_id"].notna()]
            df = df[df["class_id"].astype(int).isin(active_ids)]
        if only_valid_images:
            img_col = df["image"]
            df = df[img_col.notna() & (img_col.astype(str).str.strip() != "")]
        df = self._enrich_symbol_contract_columns(df)
        return df.reset_index(drop=True)

    def load_expressions_df(
        self, only_all_in_label_set: bool = False
    ) -> pd.DataFrame:
        if self._expressions_df_cache is None:
            self._expressions_df_cache = pd.read_csv(
                self.expressions_csv_path, encoding="utf-8-sig"
            )
        df = self._expressions_df_cache.copy()
        if only_all_in_label_set:
            df = df[df["all_in_label_set"].fillna(0).astype(int) == 1]
        return df.reset_index(drop=True)

    def get_expression_annotations(self, expr_id: str) -> list[dict[str, Any]]:
        if self._expr_groups_cache is None:
            raw = self._get_raw_symbols_df()
            with_expr = raw[raw["expr_id"].notna()]
            self._expr_groups_cache = {
                str(eid): grp for eid, grp in with_expr.groupby("expr_id", sort=False)
            }

        grp = self._expr_groups_cache.get(str(expr_id))
        if grp is None or grp.empty:
            return []

        active_ids = set(self.label_mapper.active_class_ids)
        annotations: list[dict[str, Any]] = []
        for _, row in grp.iterrows():
            in_set = (
                bool(int(row["in_label_set"]))
                if pd.notna(row["in_label_set"])
                else False
            )
            cid: int | None = None
            if in_set and pd.notna(row["class_id"]):
                cand = int(row["class_id"])
                if cand in active_ids:
                    cid = cand

            if (
                pd.notna(row["x0"])
                and pd.notna(row["y0"])
                and pd.notna(row["x1"])
                and pd.notna(row["y1"])
            ):
                x0 = float(row["x0"])
                y0 = float(row["y0"])
                x1 = float(row["x1"])
                y1 = float(row["y1"])
                bbox_xyxy: tuple[float, float, float, float] | None = (x0, y0, x1, y1)
                bbox_xywh: tuple[float, float, float, float] | None = (
                    x0,
                    y0,
                    max(0.0, x1 - x0),
                    max(0.0, y1 - y0),
                )
            else:
                bbox_xyxy = None
                bbox_xywh = None

            orig_label = str(row["label"])
            norm_label = self.label_mapper.normalize_label(orig_label)
            source_eid = None if pd.isna(row["expr_id"]) else str(row["expr_id"])

            annotations.append(
                {
                    "sym_id": str(row["sym_id"]),
                    "label": norm_label,
                    "original_label": orig_label,
                    "normalized_label": norm_label,
                    "writer_id": str(row["writer"]),
                    "source_dataset": str(row["source"]),
                    "source_expr_id": source_eid,
                    "in_label_set": in_set,
                    "class_id": cid,
                    "bbox_xyxy": bbox_xyxy,
                    "bbox_xywh": bbox_xywh,
                    "bbox_from": str(row["bbox_from"]) if pd.notna(row["bbox_from"]) else "",
                    "touching": int(row["touching"]) if pd.notna(row["touching"]) else 0,
                }
            )
        return annotations

    def _load_single_symbol_image(self, rel_path: str) -> np.ndarray:
        img_path = self.resolve_path(rel_path)
        with Image.open(img_path) as im:
            arr = np.asarray(im.convert("L"), dtype=np.uint8)
        if arr.shape != (32, 32):
            arr = cv2.resize(arr, (32, 32), interpolation=cv2.INTER_NEAREST)
        return arr

    def _row_to_symbol_record(self, row: pd.Series) -> dict[str, Any]:
        arr = self._load_single_symbol_image(str(row["image"]))
        source_eid = None if pd.isna(row["source_expr_id"]) else str(row["source_expr_id"])
        return {
            "image": arr,
            "normalized_label": str(row["normalized_label"]),
            "original_label": str(row["original_label"]),
            "writer_id": str(row["writer_id"]),
            "source_dataset": str(row["source_dataset"]),
            "source_expr_id": source_eid,
            "class_id": int(row["class_id"]),
        }

    def get_symbol_record(self, idx: int, split: str = "train") -> dict[str, Any]:
        if split not in self._split_symbols_cache:
            df = self.load_symbols_df(only_valid_images=True, only_in_label_set=True)
            self._split_symbols_cache[split] = df[df["split"] == split].reset_index(
                drop=True
            )
        split_df = self._split_symbols_cache[split]
        if idx < 0 or idx >= len(split_df):
            raise IndexError(
                f"Index {idx} out of range for split={split!r} (len={len(split_df)})"
            )
        return self._row_to_symbol_record(split_df.iloc[idx])

    def iter_symbol_records(
        self, splits: Iterable[str] | str = ("train",)
    ) -> Iterator[dict[str, Any]]:
        if isinstance(splits, str):
            split_set = {splits}
        else:
            split_set = {str(s) for s in splits}

        df = self.load_symbols_df(only_valid_images=True, only_in_label_set=True)
        df = df[df["split"].isin(split_set)].reset_index(drop=True)
        for _, row in df.iterrows():
            yield self._row_to_symbol_record(row)

    def load_symbol_arrays(
        self, splits: Iterable[str] | str = ("train",)
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
        if isinstance(splits, str):
            split_set = {splits}
        else:
            split_set = {str(s) for s in splits}

        df = self.load_symbols_df(only_valid_images=True, only_in_label_set=True)
        df = df[df["split"].isin(split_set)].reset_index(drop=True)

        if df.empty:
            return (
                np.empty((0, 32, 32), dtype=np.uint8),
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=str),
                df,
            )

        imgs = [self._load_single_symbol_image(str(p)) for p in df["image"].tolist()]
        X_imgs = np.stack(imgs, axis=0).astype(np.uint8)
        y_class_ids = df["class_id"].astype(np.int64).to_numpy()
        writer_groups = df["writer_id"].astype(str).to_numpy()
        return X_imgs, y_class_ids, writer_groups, df

    @staticmethod
    def _augment_single_image(src: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        kernel = np.ones((2, 2), dtype=np.uint8)
        angle = float(rng.uniform(-6.0, 6.0))
        scale = float(rng.uniform(0.92, 1.08))
        dx = float(rng.uniform(-2.0, 2.0))
        dy = float(rng.uniform(-2.0, 2.0))

        mat = cv2.getRotationMatrix2D((15.5, 15.5), angle, scale)
        mat[0, 2] += dx
        mat[1, 2] += dy

        warped = cv2.warpAffine(
            src,
            mat,
            (32, 32),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )
        fg = (warped < 128).astype(np.uint8) * 255

        if rng.random() < 0.35 and fg.any():
            if rng.random() < 0.5:
                fg_cand = cv2.dilate(fg, kernel, iterations=1)
            else:
                fg_cand = cv2.erode(fg, kernel, iterations=1)
            if fg_cand.any():
                fg = fg_cand

        return np.where(fg > 0, 0, 255).astype(np.uint8)

    @classmethod
    def generate_augmented_minority_pool(
        cls,
        X_train: np.ndarray,
        y_train: np.ndarray,
        writers_train: np.ndarray,
        target_min_per_class: int = 140,
        seed: int = RANDOM_SEED,
        split: str = "train",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if split != "train":
            raise ValueError(
                f"Augmentation is strictly restricted to split='train', got split={split!r}."
            )
        if X_train.ndim != 3 or X_train.shape[1:] != (32, 32):
            raise ValueError(f"Expected X_train shape (N, 32, 32), got {X_train.shape}")
        if not (len(X_train) == len(y_train) == len(writers_train)):
            raise ValueError("X_train, y_train, and writers_train must have identical lengths.")

        X_arr = np.asarray(X_train, dtype=np.uint8)
        y_arr = np.asarray(y_train, dtype=np.int64)
        w_arr = np.asarray(writers_train, dtype=str)

        rng = np.random.default_rng(seed)
        aug_imgs: list[np.ndarray] = []
        aug_labels: list[int] = []
        aug_writers: list[str] = []
        parent_indices: list[int] = []

        for cid in sorted(np.unique(y_arr).tolist()):
            cls_indices = np.where(y_arr == cid)[0]
            n_cur = len(cls_indices)
            if n_cur >= target_min_per_class:
                continue

            n_needed = target_min_per_class - n_cur
            chosen = rng.choice(cls_indices, size=n_needed, replace=True)

            for p_idx in chosen:
                p_int = int(p_idx)
                aug_imgs.append(cls._augment_single_image(X_arr[p_int], rng))
                aug_labels.append(int(cid))
                aug_writers.append(str(w_arr[p_int]))
                parent_indices.append(p_int)

        if not aug_imgs:
            return (
                np.empty((0, 32, 32), dtype=np.uint8),
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=str),
                np.empty((0,), dtype=np.int64),
            )

        return (
            np.stack(aug_imgs, axis=0).astype(np.uint8),
            np.asarray(aug_labels, dtype=np.int64),
            np.asarray(aug_writers, dtype=str),
            np.asarray(parent_indices, dtype=np.int64),
        )

    @classmethod
    def augment_training_data(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        writers: np.ndarray,
        target_min_per_class: int = 140,
        seed: int = RANDOM_SEED,
        split: str = "train",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_arr = np.asarray(X, dtype=np.uint8)
        y_arr = np.asarray(y, dtype=np.int64)
        w_arr = np.asarray(writers, dtype=str)

        X_extra, y_extra, w_extra, _ = cls.generate_augmented_minority_pool(
            X_train=X_arr,
            y_train=y_arr,
            writers_train=w_arr,
            target_min_per_class=target_min_per_class,
            seed=seed,
            split=split,
        )
        if len(X_extra) == 0:
            return X_arr, y_arr, w_arr

        X_aug = np.concatenate([X_arr, X_extra], axis=0).astype(np.uint8)
        y_aug = np.concatenate([y_arr, y_extra], axis=0)
        w_aug = np.concatenate([w_arr, w_extra], axis=0)
        return X_aug, y_aug, w_aug
