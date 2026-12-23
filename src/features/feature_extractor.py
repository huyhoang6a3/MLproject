from __future__ import annotations

from typing import Any, Iterable

import numpy as np
from skimage.feature import hog
from skimage.measure import euler_number
from sklearn.base import BaseEstimator, TransformerMixin

from src.preprocessing.image_processor import ensure_symbol_32x32


class SymbolFeatureExtractor(BaseEstimator, TransformerMixin):

    def __init__(
        self,
        orientations: int = 9,
        pixels_per_cell: tuple[int, int] = (8, 8),
        cells_per_block: tuple[int, int] = (2, 2),
        zoning_grid: tuple[int, int] = (8, 8),
        ink_threshold: int = 128,
    ) -> None:
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block
        self.zoning_grid = zoning_grid
        self.ink_threshold = ink_threshold

    def _compute_feature_dims(self) -> dict[str, int]:
        dummy_hog = hog(
            np.zeros((32, 32), dtype=np.float64),
            orientations=self.orientations,
            pixels_per_cell=self.pixels_per_cell,
            cells_per_block=self.cells_per_block,
            block_norm="L2-Hys",
            feature_vector=True,
        )
        hog_dim = int(dummy_hog.shape[0])
        zoning_dim = int(self.zoning_grid[0] * self.zoning_grid[1])
        aspect_ratio_dim = 1
        euler_dim = 1
        total_dim = hog_dim + zoning_dim + aspect_ratio_dim + euler_dim
        return {
            "hog_dim": hog_dim,
            "zoning_dim": zoning_dim,
            "aspect_ratio_dim": aspect_ratio_dim,
            "euler_dim": euler_dim,
            "feature_dim": total_dim,
        }

    @property
    def feature_dim(self) -> int:
        return self._compute_feature_dims()["feature_dim"]

    def fit(self, X: np.ndarray | Iterable[np.ndarray], y: np.ndarray | None = None) -> "SymbolFeatureExtractor":
        del X, y
        return self

    def _normalize_batch(self, X: np.ndarray | Iterable[np.ndarray]) -> list[np.ndarray]:
        if isinstance(X, np.ndarray):
            if X.ndim == 2:
                if X.shape == (32, 32):
                    return [ensure_symbol_32x32(X)]
                if X.shape[1] == 1024:
                    return [ensure_symbol_32x32(row.reshape(32, 32)) for row in X]
                raise ValueError(f"Expected 2D input shape (32, 32) or (N, 1024), got {X.shape}")
            if X.ndim == 3:
                return [ensure_symbol_32x32(img) for img in X]
            if X.ndim == 4 and X.shape[3] in (1, 3, 4):
                return [ensure_symbol_32x32(img) for img in X]
            raise ValueError(f"Unsupported ndarray shape for SymbolFeatureExtractor: {X.shape}")
        return [ensure_symbol_32x32(img) for img in X]

    def extract_single(self, img_32x32: np.ndarray) -> np.ndarray:
        img = ensure_symbol_32x32(img_32x32)
        fg = img < self.ink_threshold

        hog_input = (255.0 - img.astype(np.float64)) / 255.0
        hog_vec = hog(
            hog_input,
            orientations=self.orientations,
            pixels_per_cell=self.pixels_per_cell,
            cells_per_block=self.cells_per_block,
            block_norm="L2-Hys",
            feature_vector=True,
        ).astype(np.float64, copy=False)

        gz_r, gz_c = self.zoning_grid
        if 32 % gz_r == 0 and 32 % gz_c == 0:
            cell_h = 32 // gz_r
            cell_w = 32 // gz_c
            zoning_vec = (
                fg.astype(np.float64)
                .reshape(gz_r, cell_h, gz_c, cell_w)
                .mean(axis=(1, 3))
                .ravel()
            )
        else:
            row_edges = np.linspace(0, 32, gz_r + 1, dtype=int)
            col_edges = np.linspace(0, 32, gz_c + 1, dtype=int)
            fg_f = fg.astype(np.float64)
            zoning_vec = np.array(
                [
                    fg_f[row_edges[r] : row_edges[r + 1], col_edges[c] : col_edges[c + 1]].mean()
                    for r in range(gz_r)
                    for c in range(gz_c)
                ],
                dtype=np.float64,
            )

        ys, xs = np.nonzero(fg)
        if ys.size == 0:
            aspect_ratio = 1.0
        else:
            fg_w = float(xs.max() - xs.min() + 1)
            fg_h = float(ys.max() - ys.min() + 1)
            aspect_ratio = fg_w / max(fg_h, 1.0)

        euler_val = float(euler_number(fg, connectivity=2)) if fg.any() else 0.0

        feat = np.concatenate(
            [
                hog_vec,
                zoning_vec,
                np.array([aspect_ratio, euler_val], dtype=np.float64),
            ]
        )
        if not np.all(np.isfinite(feat)):
            feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
        return feat

    def transform(self, X: np.ndarray | Iterable[np.ndarray]) -> np.ndarray:
        imgs = self._normalize_batch(X)
        if not imgs:
            return np.empty((0, self.feature_dim), dtype=np.float64)
        feats = np.vstack([self.extract_single(im) for im in imgs]).astype(np.float64, copy=False)
        return feats

    def extract_with_metadata(self, X: np.ndarray | Iterable[np.ndarray]) -> dict[str, Any]:
        feats = self.transform(X)
        dims = self._compute_feature_dims()
        return {
            "features": feats,
            "feature_dim": int(feats.shape[-1]),
            "metadata": {
                "hog_dim": dims["hog_dim"],
                "zoning_dim": dims["zoning_dim"],
                "aspect_ratio_dim": dims["aspect_ratio_dim"],
                "euler_dim": dims["euler_dim"],
                "hog_params": {
                    "orientations": int(self.orientations),
                    "pixels_per_cell": tuple(int(v) for v in self.pixels_per_cell),
                    "cells_per_block": tuple(int(v) for v in self.cells_per_block),
                    "block_norm": "L2-Hys",
                },
                "zoning_grid": tuple(int(v) for v in self.zoning_grid),
                "ink_threshold": int(self.ink_threshold),
                "n_samples": int(feats.shape[0]),
            },
        }

    def get_feature_names_out(self, input_features: Iterable[str] | None = None) -> np.ndarray:
        del input_features
        dims = self._compute_feature_dims()
        names: list[str] = [f"hog_{i}" for i in range(dims["hog_dim"])]
        gz_r, gz_c = self.zoning_grid
        for r in range(gz_r):
            for c in range(gz_c):
                names.append(f"zone_{r}_{c}")
        names.extend(["aspect_ratio", "euler_number"])
        return np.asarray(names, dtype=object)
