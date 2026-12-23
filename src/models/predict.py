from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from PIL import Image

from src.data.label_mapping import LabelMapper
from src.features.feature_extractor import SymbolFeatureExtractor
from src.preprocessing.component_grouping import SymbolRegion, group_disconnected_components
from src.preprocessing.image_processor import (
    ensure_symbol_32x32,
    load_image,
    normalize_symbol_to_32x32,
    preprocess_expression_image,
)
from src.preprocessing.segmentation import extract_connected_components
from src.utils import get_project_root

DEFAULT_CHECKPOINT_PATH = Path("models/best_model.joblib")
MULTILETTER_FUNCTION_LABELS = frozenset({r"\sin", r"\cos", r"\lim"})


def _resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() or p.exists() else get_project_root() / p


@dataclass
class SymbolPrediction:

    bbox: tuple[int, int, int, int]
    label: str
    class_id: int
    confidence: float
    class_probabilities: dict[str, float]
    top_k: list[tuple[str, float]]
    model_id: str
    normalized_32x32: np.ndarray | None = None
    group_rule: str = "single"
    metadata: dict[str, Any] = field(default_factory=dict)


class SymbolPredictor:

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
        top_k: int = 5,
        enable_multiletter_merge: bool = True,
        merge_min_confidence: float = 0.60,
    ) -> None:
        self.checkpoint_path = _resolve_path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {self.checkpoint_path}")

        loaded = joblib.load(self.checkpoint_path)
        if isinstance(loaded, dict) and "pipeline" in loaded:
            self.pipeline = loaded["pipeline"]
            self.model_id = str(loaded.get("model_id", self.checkpoint_path.stem))
            ext_cfg = dict(loaded.get("feature_extractor_config", {}))
            raw_map = loaded.get("id_to_latex", {})
            self._id_to_latex = {int(k): str(v) for k, v in raw_map.items()}
        else:
            self.pipeline = loaded
            self.model_id = self.checkpoint_path.stem
            ext_cfg = {}
            self._id_to_latex = {}

        if not self._id_to_latex:
            mapper = LabelMapper()
            self._id_to_latex = {
                int(cid): mapper.class_id_to_latex(cid) for cid in mapper.active_class_ids
            }

        self.extractor = SymbolFeatureExtractor(
            orientations=int(ext_cfg.get("orientations", 9)),
            pixels_per_cell=tuple(ext_cfg.get("pixels_per_cell", (8, 8))),
            cells_per_block=tuple(ext_cfg.get("cells_per_block", (2, 2))),
            zoning_grid=tuple(ext_cfg.get("zoning_grid", (8, 8))),
            ink_threshold=int(ext_cfg.get("ink_threshold", 128)),
        )
        self.top_k = max(1, int(top_k))
        self.enable_multiletter_merge = bool(enable_multiletter_merge)
        self.merge_min_confidence = float(merge_min_confidence)

        self.classes_ = np.asarray(self.pipeline.classes_, dtype=np.int64)
        self.class_labels = [
            self._id_to_latex.get(int(cid), str(int(cid))) for cid in self.classes_
        ]

    def _probs_to_prediction(
        self,
        probs: np.ndarray,
        bbox: tuple[int, int, int, int],
        normalized_32x32: np.ndarray,
        group_rule: str = "single",
        metadata: dict[str, Any] | None = None,
    ) -> SymbolPrediction:
        p = np.asarray(probs, dtype=np.float64).ravel()
        p = np.clip(p, 0.0, 1.0)
        total = float(p.sum())
        if total > 0.0 and np.isfinite(total):
            p = p / total
        else:
            p = np.full(len(self.classes_), 1.0 / max(len(self.classes_), 1), dtype=np.float64)

        order = np.argsort(-p, kind="mergesort")
        best_idx = int(order[0])
        best_cid = int(self.classes_[best_idx])
        best_label = self.class_labels[best_idx]
        best_conf = float(p[best_idx])

        class_probabilities = {
            self.class_labels[i]: float(p[i]) for i in range(len(self.classes_))
        }
        top_k_list = [
            (self.class_labels[int(idx)], float(p[int(idx)]))
            for idx in order[: min(self.top_k, len(order))]
        ]

        return SymbolPrediction(
            bbox=(int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])),
            label=best_label,
            class_id=best_cid,
            confidence=best_conf,
            class_probabilities=class_probabilities,
            top_k=top_k_list,
            model_id=self.model_id,
            normalized_32x32=normalized_32x32,
            group_rule=group_rule,
            metadata=dict(metadata) if metadata else {},
        )

    def predict_symbol(
        self,
        img_32x32: np.ndarray,
        bbox: tuple[int, int, int, int] = (0, 0, 32, 32),
        group_rule: str = "single",
        metadata: dict[str, Any] | None = None,
    ) -> SymbolPrediction:
        norm = ensure_symbol_32x32(img_32x32)
        feats = self.extractor.transform(norm[None, ...])
        probs = self.pipeline.predict_proba(feats)[0]
        return self._probs_to_prediction(
            probs=probs,
            bbox=bbox,
            normalized_32x32=norm,
            group_rule=group_rule,
            metadata=metadata,
        )

    def predict_batch(
        self,
        imgs_32x32: np.ndarray | Sequence[np.ndarray],
        bboxes: Sequence[tuple[int, int, int, int]] | None = None,
        group_rules: Sequence[str] | None = None,
    ) -> list[SymbolPrediction]:
        norms = [ensure_symbol_32x32(im) for im in imgs_32x32]
        if not norms:
            return []
        feats = self.extractor.transform(np.stack(norms, axis=0))
        probs_mat = self.pipeline.predict_proba(feats)

        results: list[SymbolPrediction] = []
        for idx, norm in enumerate(norms):
            bbox = bboxes[idx] if bboxes is not None else (0, 0, 32, 32)
            rule = group_rules[idx] if group_rules is not None else "single"
            results.append(
                self._probs_to_prediction(
                    probs=probs_mat[idx],
                    bbox=bbox,
                    normalized_32x32=norm,
                    group_rule=rule,
                )
            )
        return results

    @staticmethod
    def _can_merge_horizontally(window: Sequence[SymbolRegion]) -> bool:
        if len(window) < 2 or len(window) > 3:
            return False
        for r in window:
            if r.group_rule in ("div_symbol", "equal_sign", "neq_symbol", "inequality_bar"):
                return False

        heights = [max(1, r.bbox[3]) for r in window]
        med_h = float(np.median(heights))
        min_h, max_h = min(heights), max(heights)
        if min_h / max(max_h, 1) < 0.42:
            return False

        y0_min = min(r.bbox[1] for r in window)
        y1_max = max(r.bbox[1] + r.bbox[3] for r in window)
        total_h = max(1, y1_max - y0_min)
        if total_h > 1.9 * med_h:
            return False

        for left, right in zip(window[:-1], window[1:]):
            lx, ly, lw, lh = left.bbox
            rx, ry, rw, rh = right.bbox
            gap = rx - (lx + lw)
            local_h = max(lh, rh, 1)
            if gap > max(0.45 * med_h, 8.0) or gap < -0.4 * min(lw, rw):
                return False
            y_ov = max(0, min(ly + lh, ry + rh) - max(ly, ry))
            if y_ov <= 0 or abs((ly + lh * 0.5) - (ry + rh * 0.5)) > 0.45 * local_h:
                return False

        x0 = min(r.bbox[0] for r in window)
        x1 = max(r.bbox[0] + r.bbox[2] for r in window)
        total_w = x1 - x0
        return total_w >= 1.35 * total_h

    @staticmethod
    def _merge_region_mask(
        window: Sequence[SymbolRegion],
        fg_mask: np.ndarray | None = None,
    ) -> tuple[tuple[int, int, int, int], np.ndarray, np.ndarray]:
        x0 = min(r.bbox[0] for r in window)
        y0 = min(r.bbox[1] for r in window)
        x1 = max(r.bbox[0] + r.bbox[2] for r in window)
        y1 = max(r.bbox[1] + r.bbox[3] for r in window)
        w = max(1, x1 - x0)
        h = max(1, y1 - y0)
        if fg_mask is not None:
            combined_mask = fg_mask[y0:y1, x0:x1].astype(bool)
        else:
            combined_mask = np.zeros((h, w), dtype=bool)
            for r in window:
                rx, ry, rw, rh = r.bbox
                combined_mask[ry - y0 : ry - y0 + rh, rx - x0 : rx - x0 + rw] |= r.mask
        norm = normalize_symbol_to_32x32(combined_mask)
        return (x0, y0, w, h), combined_mask, norm

    def _apply_multiletter_merge(
        self,
        regions: Sequence[SymbolRegion],
        base_preds: list[SymbolPrediction],
        fg_mask: np.ndarray | None = None,
    ) -> list[SymbolPrediction]:
        if len(regions) < 2:
            return base_preds

        order = sorted(range(len(regions)), key=lambda idx: (regions[idx].bbox[0], regions[idx].bbox[1]))
        sorted_regions = [regions[i] for i in order]
        sorted_preds = [base_preds[i] for i in order]

        merged_preds: list[SymbolPrediction] = []
        i = 0
        n = len(sorted_regions)
        while i < n:
            best_window_len = 1
            best_merged_pred: SymbolPrediction | None = None
            best_score = -1.0

            for win_len in (3, 2):
                if i + win_len > n:
                    continue
                window = sorted_regions[i : i + win_len]
                window_preds = sorted_preds[i : i + win_len]
                blocked_ops = {"+", "-", r"\times", r"\div", "=", r"\neq", r"\leq", r"\geq", "(", ")", "[", "]", "|", r"\sqrt", r"\int", r"\sum"}
                if any(p.label in blocked_ops and p.confidence >= 0.45 for p in window_preds):
                    continue
                mean_frag_conf = float(np.mean([p.confidence for p in window_preds]))
                if mean_frag_conf >= 0.88:
                    continue
                if not self._can_merge_horizontally(window):
                    continue

                bbox, _, norm = self._merge_region_mask(window, fg_mask=fg_mask)
                cand_pred = self.predict_symbol(
                    norm,
                    bbox=bbox,
                    group_rule="multiletter_merge",
                    metadata={
                        "merged_from_count": win_len,
                        "merged_component_ids": [
                            cid for r in window for cid in r.component_ids
                        ],
                    },
                )
                func_prob = max(
                    cand_pred.class_probabilities.get(lbl, 0.0)
                    for lbl in MULTILETTER_FUNCTION_LABELS
                )
                if (
                    cand_pred.label in MULTILETTER_FUNCTION_LABELS
                    and func_prob >= self.merge_min_confidence
                    and func_prob > mean_frag_conf
                ):
                    score = func_prob + (0.05 if win_len == 3 else 0.0)
                    if score > best_score:
                        best_score = score
                        best_window_len = win_len
                        best_merged_pred = cand_pred

            if best_merged_pred is not None:
                merged_preds.append(best_merged_pred)
                i += best_window_len
            else:
                merged_preds.append(sorted_preds[i])
                i += 1

        return merged_preds

    def predict_regions(
        self,
        regions: Sequence[SymbolRegion],
        fg_mask: np.ndarray | None = None,
    ) -> list[SymbolPrediction]:
        if not regions:
            return []

        norms: list[np.ndarray] = []
        for r in regions:
            if r.normalized_32x32 is not None:
                norms.append(ensure_symbol_32x32(r.normalized_32x32))
            elif fg_mask is not None:
                x, y, w, h = r.bbox
                norms.append(normalize_symbol_to_32x32(fg_mask[y : y + h, x : x + w]))
            else:
                norms.append(normalize_symbol_to_32x32(r.mask))

        feats = self.extractor.transform(np.stack(norms, axis=0))
        probs_mat = self.pipeline.predict_proba(feats)

        base_preds: list[SymbolPrediction] = []
        for idx, region in enumerate(regions):
            meta = dict(region.metadata)
            meta["component_ids"] = list(region.component_ids)
            base_preds.append(
                self._probs_to_prediction(
                    probs=probs_mat[idx],
                    bbox=region.bbox,
                    normalized_32x32=norms[idx],
                    group_rule=region.group_rule,
                    metadata=meta,
                )
            )

        if self.enable_multiletter_merge:
            return self._apply_multiletter_merge(regions, base_preds, fg_mask=fg_mask)
        return base_preds

    def predict_from_image(
        self,
        image: str | Path | Image.Image | np.ndarray,
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cfg = config or {}
        if isinstance(image, (str, Path, Image.Image)):
            arr = load_image(image)
        else:
            arr = np.asarray(image)

        seg_cfg = cfg.get("segmentation") or {}
        prep = preprocess_expression_image(arr, config=cfg.get("preprocessing"))
        components = extract_connected_components(
            prep["fg_mask"],
            min_area=int(seg_cfg.get("min_area", 6)),
            border_margin=int(seg_cfg.get("border_margin", 2)),
        )
        regions = group_disconnected_components(
            components,
            image_shape=prep["fg_mask"].shape,
            config=cfg.get("grouping"),
        )
        predictions = self.predict_regions(regions, fg_mask=prep["fg_mask"])

        return {
            "predictions": predictions,
            "regions": regions,
            "components": components,
            "preprocessing": prep,
            "model_id": self.model_id,
            "num_components": len(components),
            "num_regions": len(regions),
            "num_predictions": len(predictions),
        }
