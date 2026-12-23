from __future__ import annotations

import collections
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.features.feature_extractor import SymbolFeatureExtractor
from src.preprocessing.component_grouping import group_disconnected_components
from src.preprocessing.image_processor import (
    ensure_symbol_32x32,
    load_image,
    preprocess_expression_image,
)
from src.preprocessing.segmentation import extract_connected_components


def _bbox_iou(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> float:
    x0 = max(b1[0], b2[0])
    y0 = max(b1[1], b2[1])
    x1 = min(b1[0] + b1[2], b2[0] + b2[2])
    y1 = min(b1[1] + b1[3], b2[1] + b2[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = b1[2] * b1[3] + b2[2] * b2[3] - inter
    return float(inter / union) if union > 0.0 else 0.0


def _load_val_metadata(
    dataset_root: Path,
) -> tuple[list[dict[str, str]], dict[str, list[dict[str, str]]]]:
    with open(dataset_root / "expressions.csv", encoding="utf-8-sig", newline="") as f:
        val_exprs = [
            row
            for row in csv.DictReader(f)
            if row["split"] == "val" and int(row["n_touching"]) == 0
        ]

    syms_by_expr: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    with open(dataset_root / "symbols.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] == "val":
                syms_by_expr[row["expr_id"]].append(row)
    return val_exprs, syms_by_expr


def benchmark_val_segmentation_and_grouping(
    dataset_root: Path,
    max_exprs: int = 100,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    val_exprs, syms_by_expr = _load_val_metadata(dataset_root)
    selected = val_exprs[:max_exprs]

    ious: list[float] = []
    matched_50 = 0
    matched_70 = 0
    total_gt = 0
    total_pred = 0
    methods = collections.Counter()
    rules = collections.Counter()
    sample_records: list[dict[str, Any]] = []
    segmented_crops_32: list[np.ndarray] = []

    for expr in selected:
        expr_id = expr["expr_id"]
        img = load_image(dataset_root / expr["image"])
        prep = preprocess_expression_image(img)
        methods[prep["method_used"]] += 1

        comps = extract_connected_components(prep["fg_mask"])
        regions = group_disconnected_components(comps, image_shape=img.shape[:2])
        for reg in regions:
            rules[reg.group_rule] += 1
            segmented_crops_32.append(reg.normalized_32x32)

        pred_bboxes = [tuple(float(v) for v in reg.bbox) for reg in regions]
        gt_rows = syms_by_expr[expr_id]
        gt_bboxes = [
            (
                float(s["x0"]),
                float(s["y0"]),
                max(1.0, float(s["x1"]) - float(s["x0"])),
                max(1.0, float(s["y1"]) - float(s["y0"])),
            )
            for s in gt_rows
        ]
        total_gt += len(gt_bboxes)
        total_pred += len(pred_bboxes)

        used_pred: set[int] = set()
        expr_ious: list[float] = []
        for gt_box in gt_bboxes:
            best_iou = 0.0
            best_idx = -1
            for j, pred_box in enumerate(pred_bboxes):
                if j in used_pred:
                    continue
                val = _bbox_iou(gt_box, pred_box)
                if val > best_iou:
                    best_iou = val
                    best_idx = j
            if best_idx >= 0:
                used_pred.add(best_idx)
            ious.append(best_iou)
            expr_ious.append(best_iou)
            if best_iou >= 0.5:
                matched_50 += 1
            if best_iou >= 0.7:
                matched_70 += 1

        sample_records.append(
            {
                "expr_id": expr_id,
                "image": expr["image"],
                "latex": expr["latex"],
                "n_gt": len(gt_bboxes),
                "n_comps": len(comps),
                "n_regions": len(regions),
                "mean_iou": float(np.mean(expr_ious)) if expr_ious else 0.0,
                "rules": [r.group_rule for r in regions],
            }
        )

    extractor = SymbolFeatureExtractor()
    seg_feats = extractor.transform(segmented_crops_32)
    seg_valid = bool(
        np.all(np.isfinite(seg_feats))
        and seg_feats.shape == (len(segmented_crops_32), extractor.feature_dim)
    )

    metrics = {
        "n_val_expressions": len(selected),
        "total_gt_symbols": total_gt,
        "total_predicted_regions": total_pred,
        "mean_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "median_iou": round(float(np.median(ious)), 4) if ious else 0.0,
        "recall_iou_0_50": round(matched_50 / max(total_gt, 1), 4),
        "recall_iou_0_70": round(matched_70 / max(total_gt, 1), 4),
        "preprocessing_methods": dict(methods),
        "grouping_rules_counts": dict(rules),
        "segmented_crop_features_valid": seg_valid,
        "segmented_crop_count": len(segmented_crops_32),
    }
    return metrics, sample_records


def validate_val_symbol_features(dataset_root: Path, max_symbols: int = 1000) -> dict[str, Any]:
    val_rows: list[dict[str, str]] = []
    with open(dataset_root / "symbols.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] == "val" and row["image"]:
                val_rows.append(row)

    rng = np.random.default_rng(42)
    if len(val_rows) > max_symbols:
        idx = rng.choice(len(val_rows), size=max_symbols, replace=False)
        val_rows = [val_rows[int(i)] for i in sorted(idx)]

    imgs: list[np.ndarray] = []
    labels: list[str] = []
    for row in val_rows:
        arr = np.asarray(Image.open(dataset_root / row["image"]).convert("L"), dtype=np.uint8)
        imgs.append(arr)
        labels.append(row["label"])

    batch = np.stack(imgs, axis=0)
    extractor = SymbolFeatureExtractor()
    extracted = extractor.extract_with_metadata(batch)
    feats = extracted["features"]
    meta = extracted["metadata"]
    names = extractor.get_feature_names_out()

    minus_idx = [i for i, lb in enumerate(labels) if lb == "-"]
    one_idx = [i for i, lb in enumerate(labels) if lb == "1"]
    zero_idx = [i for i, lb in enumerate(labels) if lb == "0"]
    eight_idx = [i for i, lb in enumerate(labels) if lb == "8"]

    exact_diff_max = 0.0
    for im in imgs[:50]:
        f1 = extractor.extract_single(im)
        f2 = extractor.extract_single(ensure_symbol_32x32(im))
        exact_diff_max = max(exact_diff_max, float(np.max(np.abs(f1 - f2))))

    cos_sims: list[float] = []
    val_exprs, syms_by_expr = _load_val_metadata(dataset_root)
    for expr in val_exprs[:20]:
        img = load_image(dataset_root / expr["image"])
        prep = preprocess_expression_image(img)
        comps = extract_connected_components(prep["fg_mask"])
        regions = group_disconnected_components(comps, image_shape=img.shape[:2])
        for s in syms_by_expr[expr["expr_id"]]:
            if not s["image"] or s["bbox_from"] != "muc" or s["touching"] != "0":
                continue
            gt_box = (
                float(s["x0"]),
                float(s["y0"]),
                max(1.0, float(s["x1"]) - float(s["x0"])),
                max(1.0, float(s["y1"]) - float(s["y0"])),
            )
            best_reg = None
            best_iou = 0.0
            for reg in regions:
                v = _bbox_iou(gt_box, tuple(float(x) for x in reg.bbox))
                if v > best_iou:
                    best_iou = v
                    best_reg = reg
            if best_reg is not None and best_iou >= 0.8:
                ds_sym = np.asarray(Image.open(dataset_root / s["image"]).convert("L"), dtype=np.uint8)
                f_ds = extractor.extract_single(ds_sym)
                f_seg = extractor.extract_single(best_reg.normalized_32x32)
                denom = float(np.linalg.norm(f_ds) * np.linalg.norm(f_seg))
                if denom > 0:
                    cos_sims.append(float(np.dot(f_ds, f_seg) / denom))

    return {
        "n_val_symbols_tested": len(imgs),
        "feature_shape": list(feats.shape),
        "feature_dtype": str(feats.dtype),
        "n_feature_names": int(len(names)),
        "nan_count": int(np.isnan(feats).sum()),
        "inf_count": int(np.isinf(feats).sum()),
        "hog_dim": meta["hog_dim"],
        "zoning_dim": meta["zoning_dim"],
        "aspect_ratio_dim": meta["aspect_ratio_dim"],
        "euler_number_dim": meta["euler_dim"],
        "dynamic_feature_dim": extracted["feature_dim"],
        "mean_aspect_ratio_minus": round(float(np.mean(feats[minus_idx, -2])), 4) if minus_idx else None,
        "mean_aspect_ratio_one": round(float(np.mean(feats[one_idx, -2])), 4) if one_idx else None,
        "mean_euler_zero": round(float(np.mean(feats[zero_idx, -1])), 4) if zero_idx else None,
        "mean_euler_eight": round(float(np.mean(feats[eight_idx, -1])), 4) if eight_idx else None,
        "mean_euler_one": round(float(np.mean(feats[one_idx, -1])), 4) if one_idx else None,
        "dataset_32x32_ensure_max_abs_diff": exact_diff_max,
        "dataset_vs_segmented_crop_cosine_mean": round(float(np.mean(cos_sims)), 4) if cos_sims else None,
        "dataset_vs_segmented_crop_pairs": len(cos_sims),
    }


def generate_preprocessing_demo(dataset_root: Path, out_path: Path) -> None:
    val_exprs, _ = _load_val_metadata(dataset_root)
    clean_path = dataset_root / val_exprs[0]["image"]
    clean_img = load_image(clean_path)

    h, w = clean_img.shape[:2]
    grad = np.linspace(1.0, 0.42, w, dtype=np.float32)[None, :]
    shadow_img = np.clip(clean_img.astype(np.float32) * grad, 0, 255).astype(np.uint8)

    inverted_img = 255 - clean_img

    cases = [
        (f"Clean CROHME Scan ({val_exprs[0]['expr_id']})", clean_img),
        ("Uneven Shadow Gradient", shadow_img),
        ("Inverted Polarity (White on Dark)", inverted_img),
    ]

    fig, axes = plt.subplots(len(cases), 4, figsize=(15, 9))
    col_titles = ["Input Grayscale", "Denoised", "Binary (0=ink, 255=bg)", "Skeleton"]
    for row_idx, (title, img) in enumerate(cases):
        res = preprocess_expression_image(img)
        panels = [
            res["original"] if res["original"].ndim == 2 else res["grayscale"],
            res["denoised"],
            res["binary_uint8"],
            np.where(res["skeleton"], 0, 255).astype(np.uint8),
        ]
        for col_idx, panel in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.imshow(panel, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=11, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(f"{title}\n[{res['method_used']}]", fontsize=9)

    fig.suptitle("Phase 2 Preprocessing Pipeline Validation (CROHME Val + Challenging Conditions)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_grouping_demo(dataset_root: Path, out_path: Path) -> None:
    val_exprs, _ = _load_val_metadata(dataset_root)
    chosen: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    target_tokens = [r"\sqrt", "=", "i", r"\leq"]
    for tok in target_tokens:
        for expr in val_exprs:
            if expr["expr_id"] in seen_ids:
                continue
            if tok in expr["latex"]:
                img = load_image(dataset_root / expr["image"])
                prep = preprocess_expression_image(img)
                comps = extract_connected_components(prep["fg_mask"])
                regs = group_disconnected_components(comps, image_shape=img.shape[:2])
                rules = {r.group_rule for r in regs}
                if (
                    (tok == r"\sqrt" and len(regs) >= 6)
                    or (tok == "=" and "equal_sign" in rules)
                    or (tok == "i" and "i_dot" in rules)
                    or (tok == r"\leq" and "inequality_bar" in rules)
                ):
                    chosen.append(expr)
                    seen_ids.add(expr["expr_id"])
                    break
    if len(chosen) < 4:
        for expr in val_exprs:
            if expr["expr_id"] not in seen_ids:
                chosen.append(expr)
                seen_ids.add(expr["expr_id"])
            if len(chosen) >= 4:
                break

    fig, axes = plt.subplots(len(chosen), 2, figsize=(14, 3.2 * len(chosen)))
    if len(chosen) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, expr in enumerate(chosen):
        img = load_image(dataset_root / expr["image"])
        prep = preprocess_expression_image(img)
        comps = extract_connected_components(prep["fg_mask"])
        regions = group_disconnected_components(comps, image_shape=img.shape[:2])

        ax_raw = axes[row_idx, 0]
        ax_grp = axes[row_idx, 1]
        ax_raw.imshow(prep["binary_uint8"], cmap="gray", vmin=0, vmax=255)
        ax_grp.imshow(prep["binary_uint8"], cmap="gray", vmin=0, vmax=255)

        for c in comps:
            x, y, w, h = c.bbox
            ax_raw.add_patch(patches.Rectangle((x, y), w, h, linewidth=1.2, edgecolor="#1f77b4", facecolor="none"))

        for r in regions:
            x, y, w, h = r.bbox
            color = "#2ca02c" if r.group_rule == "single" else "#d62728"
            ax_grp.add_patch(patches.Rectangle((x, y), w, h, linewidth=1.6, edgecolor=color, facecolor="none"))
            if r.group_rule != "single":
                ax_grp.text(x, max(0, y - 3), r.group_rule, color="#d62728", fontsize=7, fontweight="bold")

        ax_raw.set_title(f"{expr['expr_id']} | Raw Components ({len(comps)})", fontsize=10)
        ax_grp.set_title(f"Grouped SymbolRegions ({len(regions)}) | LaTeX: {expr['latex'][:35]}", fontsize=10)
        ax_raw.set_xticks([])
        ax_raw.set_yticks([])
        ax_grp.set_xticks([])
        ax_grp.set_yticks([])

    fig.suptitle("Phase 2 Connected Components vs Geometric Grouping (CROHME Val)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_phase2_validation(dataset_root: Path | str = "dataset/dataset_nhom3_v1") -> dict[str, Any]:
    root = Path(dataset_root)
    seg_metrics, _ = benchmark_val_segmentation_and_grouping(root, max_exprs=100)
    feat_metrics = validate_val_symbol_features(root, max_symbols=1000)

    report = {
        "split_used": "val_only_never_test",
        "segmentation_and_grouping_val_100": seg_metrics,
        "feature_validation_val": feat_metrics,
    }

    results_path = Path("results/phase2_feature_validation.json")
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    generate_preprocessing_demo(root, Path("results/figures/preprocessing_demo.png"))
    generate_grouping_demo(root, Path("results/figures/grouping_demo.png"))
    return report


if __name__ == "__main__":
    summary = run_phase2_validation()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
