from __future__ import annotations

import argparse
import collections
import csv
import math
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.data.label_mapping import LabelMapper
from src.latex.latex_generator import (
    _read_single_token_or_group,
    convert_tree_to_latex,
    normalize_latex_for_eval,
)
from src.models.predict import DEFAULT_CHECKPOINT_PATH, SymbolPrediction, SymbolPredictor
from src.preprocessing.component_grouping import SymbolRegion, group_disconnected_components
from src.preprocessing.image_processor import load_image, preprocess_expression_image
from src.preprocessing.segmentation import ComponentInfo, extract_connected_components
from src.structure.spatial_analyzer import SpatialAnalyzer
from src.symbolic.sympy_engine import SymPyEngine, SymPyResult
from src.utils import get_logger, get_project_root, save_json

LOGGER = get_logger("src.evaluation.pipeline_eval")

DISCONNECTED_TARGET_CLASSES: tuple[str, ...] = (
    "=",
    "i",
    r"\div",
    r"\leq",
    r"\geq",
    r"\neq",
)

_EVAL_DATASET_ROOT = Path("dataset/dataset_nhom3_v1")
_EVAL_RESULTS_DIR = Path("results")


def _resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() or p.exists() else get_project_root() / p


def _bbox_iou(
    b1: tuple[float, float, float, float],
    b2: tuple[float, float, float, float],
) -> float:
    x0 = max(b1[0], b2[0])
    y0 = max(b1[1], b2[1])
    x1 = min(b1[0] + b1[2], b2[0] + b2[2])
    y1 = min(b1[1] + b1[3], b2[1] + b2[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0.0:
        return 0.0
    union = max(0.0, b1[2]) * max(0.0, b1[3]) + max(0.0, b2[2]) * max(0.0, b2[3]) - inter
    return float(inter / union) if union > 0.0 else 0.0


def _match_boxes_optimal(
    gt_boxes: Sequence[tuple[float, float, float, float]],
    pred_boxes: Sequence[tuple[float, float, float, float]],
) -> tuple[list[tuple[int, int, float]], list[float]]:
    n_gt = len(gt_boxes)
    n_pred = len(pred_boxes)
    gt_ious = [0.0] * n_gt
    if n_gt == 0 or n_pred == 0:
        return [], gt_ious

    iou_mat = np.zeros((n_gt, n_pred), dtype=np.float64)
    for i, gb in enumerate(gt_boxes):
        for j, pb in enumerate(pred_boxes):
            iou_mat[i, j] = _bbox_iou(gb, pb)

    row_ind, col_ind = linear_sum_assignment(-iou_mat)
    matches: list[tuple[int, int, float]] = []
    for gi, pi in zip(row_ind.tolist(), col_ind.tolist()):
        val = float(iou_mat[gi, pi])
        if val > 0.0:
            matches.append((gi, pi, val))
            gt_ious[gi] = val
    return matches, gt_ious


def _canonical_label(label: str) -> str:
    return LabelMapper.normalize_label(label)


def _gt_row_to_xywh(row: dict[str, Any]) -> tuple[float, float, float, float]:
    x0 = float(row["x0"])
    y0 = float(row["y0"])
    x1 = float(row["x1"])
    y1 = float(row["y1"])
    return (x0, y0, max(1.0, x1 - x0), max(1.0, y1 - y0))


def _load_test_dataset(
    dataset_root: str | Path = _EVAL_DATASET_ROOT,
) -> tuple[list[dict[str, str]], dict[str, list[dict[str, str]]]]:
    root = _resolve_path(dataset_root)
    exprs_csv = root / "expressions.csv"
    syms_csv = root / "symbols.csv"

    with exprs_csv.open("r", encoding="utf-8-sig", newline="") as f:
        test_exprs = [row for row in csv.DictReader(f) if row["split"] == "test"]

    syms_by_expr: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    with syms_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] == "test" and row["expr_id"] and row["x0"] != "":
                syms_by_expr[row["expr_id"]].append(row)

    return test_exprs, syms_by_expr


def _eligibility_summary(test_exprs: Sequence[dict[str, str]]) -> dict[str, int]:
    total = len(test_exprs)
    eligible = [e for e in test_exprs if e["all_in_label_set"] == "1"]
    elig_non_touch = [e for e in eligible if int(e["n_touching"]) == 0]
    elig_touch = [e for e in eligible if int(e["n_touching"]) > 0]
    all_non_touch = [e for e in test_exprs if int(e["n_touching"]) == 0]
    all_touch = [e for e in test_exprs if int(e["n_touching"]) > 0]
    return {
        "total_test_expressions": total,
        "eligible_all_in_label_set": len(eligible),
        "eligible_non_touching": len(elig_non_touch),
        "eligible_touching": len(elig_touch),
        "excluded_oov_expressions": total - len(eligible),
        "all_test_non_touching": len(all_non_touch),
        "all_test_touching": len(all_touch),
    }


@dataclass
class _DetectionAccumulator:

    n_expressions: int = 0
    total_gt: int = 0
    total_pred: int = 0
    total_components: int = 0
    tp_50: int = 0
    tp_70: int = 0
    gt_ious: list[float] = field(default_factory=list)
    matched_ious: list[float] = field(default_factory=list)
    prep_methods: collections.Counter[str] = field(default_factory=collections.Counter)
    group_rules: collections.Counter[str] = field(default_factory=collections.Counter)

    def add(
        self,
        n_gt: int,
        n_pred: int,
        n_comp: int,
        matches: Sequence[tuple[int, int, float]],
        gt_ious: Sequence[float],
        method_used: str,
        rules: Sequence[str],
    ) -> None:
        self.n_expressions += 1
        self.total_gt += n_gt
        self.total_pred += n_pred
        self.total_components += n_comp
        self.tp_50 += sum(1 for _, _, iou in matches if iou >= 0.50)
        self.tp_70 += sum(1 for _, _, iou in matches if iou >= 0.70)
        self.gt_ious.extend(gt_ious)
        self.matched_ious.extend(iou for _, _, iou in matches)
        self.prep_methods[method_used] += 1
        for r in rules:
            self.group_rules[r] += 1

    def to_dict(self) -> dict[str, Any]:
        p50 = self.tp_50 / self.total_pred if self.total_pred else 0.0
        r50 = self.tp_50 / self.total_gt if self.total_gt else 0.0
        f1_50 = (2 * p50 * r50 / (p50 + r50)) if (p50 + r50) > 0 else 0.0

        p70 = self.tp_70 / self.total_pred if self.total_pred else 0.0
        r70 = self.tp_70 / self.total_gt if self.total_gt else 0.0
        f1_70 = (2 * p70 * r70 / (p70 + r70)) if (p70 + r70) > 0 else 0.0

        return {
            "n_expressions": self.n_expressions,
            "total_gt_symbols": self.total_gt,
            "total_components": self.total_components,
            "total_predicted_regions": self.total_pred,
            "tp_iou_0_50": self.tp_50,
            "precision_iou_0_50": round(p50, 4),
            "recall_iou_0_50": round(r50, 4),
            "f1_iou_0_50": round(f1_50, 4),
            "tp_iou_0_70": self.tp_70,
            "precision_iou_0_70": round(p70, 4),
            "recall_iou_0_70": round(r70, 4),
            "f1_iou_0_70": round(f1_70, 4),
            "mean_iou": round(float(np.mean(self.gt_ious)), 4) if self.gt_ious else 0.0,
            "median_iou": round(float(np.median(self.gt_ious)), 4) if self.gt_ious else 0.0,
            "matched_mean_iou": (
                round(float(np.mean(self.matched_ious)), 4) if self.matched_ious else 0.0
            ),
            "preprocessing_methods": dict(self.prep_methods),
            "grouping_rules_counts": dict(self.group_rules),
        }


def _comp_center_inside_bbox(
    comp_bbox: tuple[int, int, int, int],
    gt_bbox: tuple[float, float, float, float],
    pad: float = 2.0,
) -> bool:
    cx = comp_bbox[0] + 0.5 * comp_bbox[2]
    cy = comp_bbox[1] + 0.5 * comp_bbox[3]
    gx, gy, gw, gh = gt_bbox
    return (gx - pad) <= cx <= (gx + gw + pad) and (gy - pad) <= cy <= (gy + gh + pad)


def _gt_center_inside_bbox(
    inner: tuple[float, float, float, float],
    outer: tuple[float, float, float, float],
) -> bool:
    cx = inner[0] + 0.5 * inner[2]
    cy = inner[1] + 0.5 * inner[3]
    return outer[0] <= cx <= (outer[0] + outer[2]) and outer[1] <= cy <= (outer[1] + outer[3])


def _evaluate_special_grouping_for_expr(
    gt_rows: Sequence[dict[str, str]],
    gt_boxes: Sequence[tuple[float, float, float, float]],
    comps: Sequence[ComponentInfo],
    regions: Sequence[SymbolRegion],
    matches: Sequence[tuple[int, int, float]],
    disconn_stats: dict[str, dict[str, Any]],
    sqrt_stats: dict[str, int],
) -> None:
    gt_to_pred = {gi: (pi, iou) for gi, pi, iou in matches}
    pred_to_gt = {pi: (gi, iou) for gi, pi, iou in matches}

    for gi, (row, gbox) in enumerate(zip(gt_rows, gt_boxes)):
        lbl = _canonical_label(row["label"])
        if lbl in disconn_stats:
            st = disconn_stats[lbl]
            st["total_gt"] += 1
            n_comps_in = sum(1 for c in comps if _comp_center_inside_bbox(c.bbox, gbox))
            is_multi = n_comps_in >= 2
            if is_multi:
                st["multi_component_gt_count"] += 1

            match = gt_to_pred.get(gi)
            best_iou = match[1] if match is not None else 0.0
            if match is not None and best_iou >= 0.50:
                st["matched_iou_0_50"] += 1
                reg = regions[match[0]]
                st["rule_counts"][reg.group_rule] += 1
                if is_multi:
                    st["multi_component_grouped_0_50"] += 1
            if match is not None and best_iou >= 0.70:
                st["matched_iou_0_70"] += 1

        elif lbl == r"\sqrt":
            sqrt_stats["total_sqrt"] += 1
            match = gt_to_pred.get(gi)
            sqrt_pi = match[0] if (match is not None and match[1] >= 0.50) else None
            if sqrt_pi is not None:
                sqrt_stats["sqrt_matched_0_50"] += 1

            inner_indices = [
                oi
                for oi, (orow, obox) in enumerate(zip(gt_rows, gt_boxes))
                if oi != gi
                and _canonical_label(orow["label"]) != r"\sqrt"
                and _gt_center_inside_bbox(obox, gbox)
            ]
            if inner_indices:
                sqrt_stats["sqrt_with_inner_radicand_symbols"] += 1
                sqrt_stats["inner_radicand_symbols_total"] += len(inner_indices)
                all_separate = sqrt_pi is not None
                for oi in inner_indices:
                    omatch = gt_to_pred.get(oi)
                    if omatch is not None and omatch[1] >= 0.50 and omatch[0] != sqrt_pi:
                        sqrt_stats["inner_radicand_symbols_separate_region_count"] += 1
                    else:
                        all_separate = False
                if all_separate:
                    sqrt_stats["sqrt_non_merging_preserved"] += 1
            elif sqrt_pi is not None:
                sqrt_reg = regions[sqrt_pi]
                if len(sqrt_reg.component_ids) == 1 or pred_to_gt.get(sqrt_pi, (gi, 0.0))[0] == gi:
                    pass


def _finalize_disconn_stats(raw: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    agg_total = 0
    agg_m50 = 0
    agg_m70 = 0
    agg_multi = 0
    agg_multi_ok = 0

    for lbl, st in raw.items():
        tot = st["total_gt"]
        m50 = st["matched_iou_0_50"]
        m70 = st["matched_iou_0_70"]
        multi = st["multi_component_gt_count"]
        multi_ok = st["multi_component_grouped_0_50"]
        agg_total += tot
        agg_m50 += m50
        agg_m70 += m70
        agg_multi += multi
        agg_multi_ok += multi_ok
        out[lbl] = {
            "total_gt": tot,
            "matched_iou_0_50": m50,
            "matched_iou_0_70": m70,
            "grouped_accuracy_0_50": round(m50 / tot, 4) if tot else None,
            "grouped_accuracy_0_70": round(m70 / tot, 4) if tot else None,
            "multi_component_gt_count": multi,
            "multi_component_grouped_0_50": multi_ok,
            "multi_component_grouped_accuracy_0_50": (
                round(multi_ok / multi, 4) if multi else None
            ),
            "matched_group_rules": dict(st["rule_counts"]),
        }

    out["_aggregate_disconnected_classes"] = {
        "total_gt": agg_total,
        "matched_iou_0_50": agg_m50,
        "matched_iou_0_70": agg_m70,
        "grouped_accuracy_0_50": round(agg_m50 / agg_total, 4) if agg_total else 0.0,
        "grouped_accuracy_0_70": round(agg_m70 / agg_total, 4) if agg_total else 0.0,
        "multi_component_gt_count": agg_multi,
        "multi_component_grouped_0_50": agg_multi_ok,
        "multi_component_grouped_accuracy_0_50": (
            round(agg_multi_ok / agg_multi, 4) if agg_multi else 0.0
        ),
    }
    return out


def _make_disconn_template() -> dict[str, dict[str, Any]]:
    return {
        lbl: {
            "total_gt": 0,
            "matched_iou_0_50": 0,
            "matched_iou_0_70": 0,
            "multi_component_gt_count": 0,
            "multi_component_grouped_0_50": 0,
            "rule_counts": collections.Counter(),
        }
        for lbl in DISCONNECTED_TARGET_CLASSES
    }


def _make_sqrt_template() -> dict[str, int]:
    return {
        "total_sqrt": 0,
        "sqrt_matched_0_50": 0,
        "sqrt_with_inner_radicand_symbols": 0,
        "sqrt_non_merging_preserved": 0,
        "inner_radicand_symbols_total": 0,
        "inner_radicand_symbols_separate_region_count": 0,
    }


def _finalize_sqrt_stats(st: dict[str, int]) -> dict[str, Any]:
    with_inner = st["sqrt_with_inner_radicand_symbols"]
    inner_tot = st["inner_radicand_symbols_total"]
    return {
        **st,
        "sqrt_recall_0_50": round(st["sqrt_matched_0_50"] / st["total_sqrt"], 4)
        if st["total_sqrt"]
        else None,
        "sqrt_non_merging_rate": (
            round(st["sqrt_non_merging_preserved"] / with_inner, 4)
            if with_inner
            else None
        ),
        "inner_radicand_separate_rate": (
            round(st["inner_radicand_symbols_separate_region_count"] / inner_tot, 4)
            if inner_tot
            else None
        ),
    }


def evaluate_level2_segmentation(
    dataset_root: str | Path = _EVAL_DATASET_ROOT,
    out_path: str | Path = _EVAL_RESULTS_DIR / "level2_segmentation_eval.json",
) -> dict[str, Any]:
    root = _resolve_path(dataset_root)
    test_exprs, syms_by_expr = _load_test_dataset(root)

    slices = {
        "all_test": _DetectionAccumulator(),
        "non_touching_test": _DetectionAccumulator(),
        "touching_test": _DetectionAccumulator(),
        "eligible_test": _DetectionAccumulator(),
        "eligible_non_touching": _DetectionAccumulator(),
        "eligible_touching": _DetectionAccumulator(),
    }

    disconn_all = _make_disconn_template()
    disconn_non_touch = _make_disconn_template()
    disconn_eligible = _make_disconn_template()

    sqrt_all = _make_sqrt_template()
    sqrt_eligible = _make_sqrt_template()

    for expr in test_exprs:
        eid = expr["expr_id"]
        is_elig = expr["all_in_label_set"] == "1"
        is_touch = int(expr["n_touching"]) > 0

        img = load_image(root / expr["image"])
        prep = preprocess_expression_image(img)
        comps = extract_connected_components(prep["fg_mask"])
        regions = group_disconnected_components(comps, image_shape=prep["fg_mask"].shape)

        gt_rows = syms_by_expr[eid]
        gt_boxes = [_gt_row_to_xywh(r) for r in gt_rows]
        pred_boxes = [tuple(float(v) for v in reg.bbox) for reg in regions]
        matches, gt_ious = _match_boxes_optimal(gt_boxes, pred_boxes)
        rules = [reg.group_rule for reg in regions]

        active_slices = ["all_test"]
        active_slices.append("touching_test" if is_touch else "non_touching_test")
        if is_elig:
            active_slices.append("eligible_test")
            active_slices.append("eligible_touching" if is_touch else "eligible_non_touching")

        for skey in active_slices:
            slices[skey].add(
                n_gt=len(gt_boxes),
                n_pred=len(pred_boxes),
                n_comp=len(comps),
                matches=matches,
                gt_ious=gt_ious,
                method_used=prep["method_used"],
                rules=rules,
            )

        _evaluate_special_grouping_for_expr(
            gt_rows, gt_boxes, comps, regions, matches, disconn_all, sqrt_all
        )
        if not is_touch:
            _evaluate_special_grouping_for_expr(
                gt_rows,
                gt_boxes,
                comps,
                regions,
                matches,
                disconn_non_touch,
                _make_sqrt_template(),
            )
        if is_elig:
            _evaluate_special_grouping_for_expr(
                gt_rows, gt_boxes, comps, regions, matches, disconn_eligible, sqrt_eligible
            )

    report: dict[str, Any] = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "split": "test",
        "path": "level2_segmentation_and_grouping",
        "matching_method": "optimal_1to1_linear_sum_assignment_by_iou",
        "eligibility_criteria": _eligibility_summary(test_exprs),
        "subsets": {k: v.to_dict() for k, v in slices.items()},
        "disconnected_grouping": {
            "all_test_487": _finalize_disconn_stats(disconn_all),
            "non_touching_test_426": _finalize_disconn_stats(disconn_non_touch),
            "eligible_test_171": _finalize_disconn_stats(disconn_eligible),
        },
        "sqrt_non_merging": {
            "all_test_487": _finalize_sqrt_stats(sqrt_all),
            "eligible_test_171": _finalize_sqrt_stats(sqrt_eligible),
        },
    }
    save_json(report, out_path)
    return report


def _has_nested_fraction(latex: str) -> bool:
    i = 0
    n = len(latex)
    while i < n:
        if latex.startswith(r"\frac", i) and (i + 5 == n or not latex[i + 5].isalpha()):
            num, pos1, _ = _read_single_token_or_group(latex, i + 5)
            den, pos2, _ = _read_single_token_or_group(latex, pos1)
            if (num and r"\frac" in num) or (den and r"\frac" in den):
                return True
            i = max(i + 5, pos2)
        else:
            i += 1
    return False


def _classify_gt_constructs(gt_raw: str) -> list[str]:
    buckets: list[str] = []
    if r"\frac" in gt_raw:
        buckets.append("fractions")
    if _has_nested_fraction(gt_raw):
        buckets.append("nested_fractions")
    if "^" in gt_raw:
        buckets.append("superscripts")
    if "_" in gt_raw:
        buckets.append("subscripts")
    if "^" in gt_raw or "_" in gt_raw:
        buckets.append("sup_sub")
    if r"\sqrt" in gt_raw:
        buckets.append("radicals")
    if r"\int" in gt_raw:
        buckets.append("integrals")
    if r"\sum" in gt_raw:
        buckets.append("summations")
    if r"\int" in gt_raw or r"\sum" in gt_raw:
        buckets.append("integrals_summations")
    if r"\lim" in gt_raw:
        buckets.append("limits")
    if any(d in gt_raw for d in ("(", "[", "|")):
        buckets.append("groups")
    return buckets


def _summarize_sympy_results(results: Sequence[SymPyResult]) -> dict[str, Any]:
    n = len(results)
    latex_parse_ok = sum(1 for r in results if r.latex_parse_ok)
    expr_conv_ok = sum(1 for r in results if r.expr_conversion_ok)
    comp_ok = sum(1 for r in results if r.computation_success)

    def _op_summary(attr: str) -> dict[str, Any]:
        counts = collections.Counter(getattr(r, attr) for r in results)
        succ = counts.get("success", 0)
        fail = counts.get("failed", 0)
        unsup = counts.get("unsupported", 0)
        not_run = counts.get("not_run", 0)
        applicable = succ + fail
        return {
            "success": succ,
            "failed": fail,
            "unsupported": unsup,
            "not_run": not_run,
            "success_rate_over_all": round(succ / n, 4) if n else 0.0,
            "success_rate_over_parsed": round(succ / expr_conv_ok, 4) if expr_conv_ok else 0.0,
            "success_rate_over_applicable": round(succ / applicable, 4) if applicable else None,
        }

    return {
        "n_expressions": n,
        "latex_parse_ok_count": latex_parse_ok,
        "latex_parse_ok_rate": round(latex_parse_ok / n, 4) if n else 0.0,
        "expr_conversion_ok_count": expr_conv_ok,
        "expr_conversion_ok_rate": round(expr_conv_ok / n, 4) if n else 0.0,
        "computation_success_count": comp_ok,
        "computation_success_rate": round(comp_ok / n, 4) if n else 0.0,
        "operations": {
            "simplification": _op_summary("simplification_status"),
            "differentiation": _op_summary("differentiation_status"),
            "integration": _op_summary("integration_status"),
            "solving": _op_summary("solving_status"),
        },
        "error_stages": dict(
            collections.Counter(r.error_stage for r in results if r.error_stage is not None)
        ),
    }


def evaluate_level2_oracle_structure(
    dataset_root: str | Path = _EVAL_DATASET_ROOT,
    out_path: str | Path = _EVAL_RESULTS_DIR / "level2_oracle_structure_eval.json",
) -> dict[str, Any]:
    root = _resolve_path(dataset_root)
    test_exprs, syms_by_expr = _load_test_dataset(root)
    elig_exprs = [e for e in test_exprs if e["all_in_label_set"] == "1"]

    analyzer = SpatialAnalyzer()
    engine = SymPyEngine()

    construct_names = (
        "fractions",
        "nested_fractions",
        "superscripts",
        "subscripts",
        "sup_sub",
        "radicals",
        "integrals",
        "summations",
        "integrals_summations",
        "limits",
        "groups",
    )

    def _run_subset(expr_list: Sequence[dict[str, str]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        n_total = len(expr_list)
        exact_norm = 0
        exact_raw = 0
        latex_valid_cnt = 0
        sympy_results: list[SymPyResult] = []
        mismatches: list[dict[str, Any]] = []

        buckets: dict[str, dict[str, int]] = {
            name: {
                "total": 0,
                "exact": 0,
                "strict_raw_exact": 0,
                "latex_valid": 0,
                "sympy_parse": 0,
            }
            for name in construct_names
        }

        for row in expr_list:
            eid = row["expr_id"]
            gt_raw = row["latex"]
            gt_norm = normalize_latex_for_eval(gt_raw)
            gt_syms = [
                {
                    "label": s["label"],
                    "x0": float(s["x0"]),
                    "y0": float(s["y0"]),
                    "x1": float(s["x1"]),
                    "y1": float(s["y1"]),
                    "confidence": 1.0,
                }
                for s in syms_by_expr[eid]
            ]

            analysis = analyzer.analyze(gt_syms)
            tree = analysis["expression_tree"]
            latex_res = convert_tree_to_latex(tree)
            pred_raw = str(latex_res["latex"])
            pred_norm = str(latex_res["normalized_latex"])
            is_valid = bool(latex_res["is_valid"])

            sym_res = engine.analyze(pred_raw)
            sympy_results.append(sym_res)

            is_exact_norm = pred_norm == gt_norm
            is_exact_raw = pred_raw.strip() == gt_raw.strip()
            if is_exact_norm:
                exact_norm += 1
            else:
                mismatches.append(
                    {
                        "expr_id": eid,
                        "n_touching": int(row["n_touching"]),
                        "constructs": _classify_gt_constructs(gt_raw),
                        "gt_latex": gt_raw,
                        "gt_normalized": gt_norm,
                        "pred_latex": pred_raw,
                        "pred_normalized": pred_norm,
                        "latex_valid": is_valid,
                        "sympy_parse_ok": sym_res.expr_conversion_ok,
                    }
                )
            if is_exact_raw:
                exact_raw += 1
            if is_valid:
                latex_valid_cnt += 1

            for b in _classify_gt_constructs(gt_raw):
                buckets[b]["total"] += 1
                if is_exact_norm:
                    buckets[b]["exact"] += 1
                if is_exact_raw:
                    buckets[b]["strict_raw_exact"] += 1
                if is_valid:
                    buckets[b]["latex_valid"] += 1
                if sym_res.expr_conversion_ok:
                    buckets[b]["sympy_parse"] += 1

        construct_summary: dict[str, dict[str, Any]] = {}
        for b, st in buckets.items():
            tot = st["total"]
            construct_summary[b] = {
                **st,
                "exact_match_rate": round(st["exact"] / tot, 4) if tot else None,
                "strict_raw_match_rate": round(st["strict_raw_exact"] / tot, 4) if tot else None,
                "latex_valid_rate": round(st["latex_valid"] / tot, 4) if tot else None,
                "sympy_parse_rate": round(st["sympy_parse"] / tot, 4) if tot else None,
            }

        sym_summary = _summarize_sympy_results(sympy_results)
        metrics = {
            "n_expressions": n_total,
            "exact_match_norm_count": exact_norm,
            "oracle_expr_rate": round(exact_norm / n_total, 4) if n_total else 0.0,
            "strict_raw_match_count": exact_raw,
            "strict_raw_match_rate": round(exact_raw / n_total, 4) if n_total else 0.0,
            "latex_valid_count": latex_valid_cnt,
            "latex_valid_rate": round(latex_valid_cnt / n_total, 4) if n_total else 0.0,
            "sympy_latex_parse_ok_count": sym_summary["latex_parse_ok_count"],
            "sympy_latex_parse_ok_rate": sym_summary["latex_parse_ok_rate"],
            "sympy_parse_count": sym_summary["expr_conversion_ok_count"],
            "sympy_parse_rate": sym_summary["expr_conversion_ok_rate"],
            "sympy_computation_success_count": sym_summary["computation_success_count"],
            "sympy_computation_success_rate": sym_summary["computation_success_rate"],
            "sympy_operations": sym_summary["operations"],
            "sympy_error_stages": sym_summary["error_stages"],
            "construct_breakdown": construct_summary,
        }
        return metrics, mismatches

    overall_metrics, overall_mismatches = _run_subset(elig_exprs)
    non_touch_metrics, _ = _run_subset([e for e in elig_exprs if int(e["n_touching"]) == 0])
    touch_metrics, _ = _run_subset([e for e in elig_exprs if int(e["n_touching"]) > 0])

    report: dict[str, Any] = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "split": "test",
        "path": "level2_oracle_structure",
        "filter": "all_in_label_set == 1",
        "oracle_mode": "ground_truth_labels_and_bboxes",
        "eligibility_criteria": _eligibility_summary(test_exprs),
        **overall_metrics,
        "stratified_by_touching": {
            "non_touching_155": non_touch_metrics,
            "touching_16": touch_metrics,
        },
        "mismatches": overall_mismatches,
    }
    save_json(report, out_path)
    return report


def _categorize_e2e_error(
    exact_match_norm: bool,
    n_touching: int,
    n_gt: int,
    n_pred: int,
    matched_iou50: int,
    correct_iou50: int,
    latex_valid: bool,
    sympy_parse_ok: bool,
    oracle_exact: bool,
) -> str:
    if exact_match_norm:
        return "correct"
    if n_touching > 0 and matched_iou50 < n_gt:
        return "touching_segmentation_failure"
    if matched_iou50 < n_gt or n_pred != n_gt:
        return "segmentation_or_grouping_mismatch"
    if correct_iou50 < n_gt:
        return "symbol_classification_error"
    if not latex_valid:
        return "latex_syntax_invalid"
    if not oracle_exact:
        return "spatial_or_normalization_mismatch"
    if not sympy_parse_ok:
        return "sympy_parse_boundary"
    return "spatial_or_ambiguity_shift"


def evaluate_level3_end_to_end(
    dataset_root: str | Path = _EVAL_DATASET_ROOT,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    out_json_path: str | Path = _EVAL_RESULTS_DIR / "level3_end_to_end_eval.json",
    out_csv_path: str | Path = _EVAL_RESULTS_DIR / "level3_predictions.csv",
    oov_sample_size: int = 50,
) -> dict[str, Any]:
    root = _resolve_path(dataset_root)
    test_exprs, syms_by_expr = _load_test_dataset(root)
    elig_exprs = [e for e in test_exprs if e["all_in_label_set"] == "1"]
    oov_exprs = sorted(
        [e for e in test_exprs if e["all_in_label_set"] != "1"],
        key=lambda r: r["expr_id"],
    )[: max(0, int(oov_sample_size))]

    predictor = SymbolPredictor(checkpoint_path)
    analyzer = SpatialAnalyzer()
    engine = SymPyEngine()

    records: list[dict[str, Any]] = []
    sympy_results_all: list[SymPyResult] = []
    confusion_counter: collections.Counter[tuple[str, str]] = collections.Counter()
    oracle_cache: dict[str, bool] = {}

    if elig_exprs:
        _ = predictor.predict_from_image(root / elig_exprs[0]["image"])

    for row in elig_exprs:
        eid = row["expr_id"]
        gt_raw = row["latex"]
        gt_norm = normalize_latex_for_eval(gt_raw)
        gt_rows = syms_by_expr[eid]
        gt_boxes = [_gt_row_to_xywh(r) for r in gt_rows]
        n_touching = int(row["n_touching"])

        gt_syms_oracle = [
            {
                "label": s["label"],
                "x0": float(s["x0"]),
                "y0": float(s["y0"]),
                "x1": float(s["x1"]),
                "y1": float(s["y1"]),
                "confidence": 1.0,
            }
            for s in gt_rows
        ]
        oracle_tree = analyzer.analyze(gt_syms_oracle)["expression_tree"]
        oracle_norm = str(convert_tree_to_latex(oracle_tree)["normalized_latex"])
        oracle_exact = oracle_norm == gt_norm
        oracle_cache[eid] = oracle_exact

        t0 = time.perf_counter()
        pred_out = predictor.predict_from_image(root / row["image"])
        t1 = time.perf_counter()

        predictions: list[SymbolPrediction] = pred_out["predictions"]
        spatial_out = analyzer.analyze(predictions)
        tree = spatial_out["expression_tree"]
        latex_res = convert_tree_to_latex(tree)
        pred_raw = str(latex_res["latex"])
        pred_norm = str(latex_res["normalized_latex"])
        is_valid = bool(latex_res["is_valid"])
        t2 = time.perf_counter()

        sym_res = engine.analyze(pred_raw)
        t3 = time.perf_counter()
        sympy_results_all.append(sym_res)

        pred_boxes = [tuple(float(v) for v in p.bbox) for p in predictions]
        matches, _ = _match_boxes_optimal(gt_boxes, pred_boxes)
        matched_50 = 0
        correct_50 = 0
        for gi, pi, iou in matches:
            if iou >= 0.50:
                matched_50 += 1
                gt_lbl = _canonical_label(gt_rows[gi]["label"])
                pred_lbl = _canonical_label(predictions[pi].label)
                if pred_lbl == gt_lbl:
                    correct_50 += 1
                else:
                    confusion_counter[(gt_lbl, pred_lbl)] += 1

        is_exact_norm = pred_norm == gt_norm
        is_exact_raw = pred_raw.strip() == gt_raw.strip()

        ambig_entries = spatial_out["unresolved_or_ambiguous"]
        n_ambig_resolved = sum(1 for a in ambig_entries if a.get("status") == "resolved")
        n_ambig_unadj = sum(
            1 for a in ambig_entries if a.get("status") == "ambiguous_unadjusted"
        )

        primary_err = _categorize_e2e_error(
            exact_match_norm=is_exact_norm,
            n_touching=n_touching,
            n_gt=len(gt_rows),
            n_pred=len(predictions),
            matched_iou50=matched_50,
            correct_iou50=correct_50,
            latex_valid=is_valid,
            sympy_parse_ok=sym_res.expr_conversion_ok,
            oracle_exact=oracle_exact,
        )

        records.append(
            {
                "expr_id": eid,
                "writer": row["writer"],
                "image": row["image"],
                "n_touching": n_touching,
                "n_gt_symbols": len(gt_rows),
                "n_components": int(pred_out["num_components"]),
                "n_regions": int(pred_out["num_regions"]),
                "n_predictions": len(predictions),
                "matched_iou50": matched_50,
                "correct_symbols_iou50": correct_50,
                "symbol_recognition_rate": (
                    round(correct_50 / len(gt_rows), 4) if gt_rows else 0.0
                ),
                "gt_latex": gt_raw,
                "gt_normalized": gt_norm,
                "pred_latex": pred_raw,
                "pred_normalized": pred_norm,
                "exact_match_norm": int(is_exact_norm),
                "exact_match_raw": int(is_exact_raw),
                "oracle_exact_norm": int(oracle_exact),
                "latex_valid": int(is_valid),
                "sympy_latex_parse_ok": int(sym_res.latex_parse_ok),
                "sympy_expr_conversion_ok": int(sym_res.expr_conversion_ok),
                "sympy_computation_success": int(sym_res.computation_success),
                "simplification_status": sym_res.simplification_status,
                "differentiation_status": sym_res.differentiation_status,
                "integration_status": sym_res.integration_status,
                "solving_status": sym_res.solving_status,
                "sympy_error_stage": sym_res.error_stage or "",
                "n_ambiguity_resolved": n_ambig_resolved,
                "n_ambiguity_unadjusted": n_ambig_unadj,
                "latency_predict_ms": round((t1 - t0) * 1000.0, 2),
                "latency_structure_ms": round((t2 - t1) * 1000.0, 2),
                "latency_sympy_ms": round((t3 - t2) * 1000.0, 2),
                "latency_total_ms": round((t3 - t0) * 1000.0, 2),
                "primary_error_category": primary_err,
            }
        )

    def _aggregate_records(
        subset_recs: Sequence[dict[str, Any]],
        subset_sym_results: Sequence[SymPyResult],
    ) -> dict[str, Any]:
        n_expr = len(subset_recs)
        tot_gt = sum(r["n_gt_symbols"] for r in subset_recs)
        tot_pred = sum(r["n_predictions"] for r in subset_recs)
        tot_m50 = sum(r["matched_iou50"] for r in subset_recs)
        tot_c50 = sum(r["correct_symbols_iou50"] for r in subset_recs)
        exact_n = sum(r["exact_match_norm"] for r in subset_recs)
        exact_r = sum(r["exact_match_raw"] for r in subset_recs)
        l_valid = sum(r["latex_valid"] for r in subset_recs)
        tot_lat = [r["latency_total_ms"] for r in subset_recs]
        pred_lat = [r["latency_predict_ms"] for r in subset_recs]
        str_lat = [r["latency_structure_ms"] for r in subset_recs]
        sym_lat = [r["latency_sympy_ms"] for r in subset_recs]

        sym_summary = _summarize_sympy_results(subset_sym_results)
        err_cats = collections.Counter(r["primary_error_category"] for r in subset_recs)

        return {
            "n_expressions": n_expr,
            "total_gt_symbols": tot_gt,
            "total_predicted_symbols": tot_pred,
            "matched_symbols_iou_0_50": tot_m50,
            "correct_symbols_iou_0_50": tot_c50,
            "symbol_recognition_rate": round(tot_c50 / tot_gt, 4) if tot_gt else 0.0,
            "matched_recall_iou_0_50": round(tot_m50 / tot_gt, 4) if tot_gt else 0.0,
            "conditional_symbol_accuracy_given_matched": (
                round(tot_c50 / tot_m50, 4) if tot_m50 else 0.0
            ),
            "exact_match_norm_count": exact_n,
            "expr_rate_normalized": round(exact_n / n_expr, 4) if n_expr else 0.0,
            "exact_match_raw_count": exact_r,
            "expr_rate_strict_raw": round(exact_r / n_expr, 4) if n_expr else 0.0,
            "latex_valid_count": l_valid,
            "latex_valid_rate": round(l_valid / n_expr, 4) if n_expr else 0.0,
            "sympy": sym_summary,
            "latency_ms": {
                "avg_total_ms": round(float(np.mean(tot_lat)), 2) if tot_lat else 0.0,
                "median_total_ms": round(float(np.median(tot_lat)), 2) if tot_lat else 0.0,
                "p95_total_ms": round(float(np.percentile(tot_lat, 95)), 2) if tot_lat else 0.0,
                "avg_predict_ms": round(float(np.mean(pred_lat)), 2) if pred_lat else 0.0,
                "avg_structure_latex_ms": round(float(np.mean(str_lat)), 2) if str_lat else 0.0,
                "avg_sympy_ms": round(float(np.mean(sym_lat)), 2) if sym_lat else 0.0,
                "total_seconds": round(sum(tot_lat) / 1000.0, 2),
            },
            "error_category_breakdown": dict(err_cats),
        }

    non_touch_idx = [i for i, r in enumerate(records) if r["n_touching"] == 0]
    touch_idx = [i for i, r in enumerate(records) if r["n_touching"] > 0]

    construct_stats: dict[str, dict[str, int]] = {}
    for b_name in (
        "fractions",
        "nested_fractions",
        "superscripts",
        "subscripts",
        "sup_sub",
        "radicals",
        "integrals",
        "summations",
        "integrals_summations",
        "groups",
    ):
        construct_stats[b_name] = {
            "total": 0,
            "exact_norm": 0,
            "latex_valid": 0,
            "sympy_parse": 0,
        }
    for r in records:
        for b_name in _classify_gt_constructs(r["gt_latex"]):
            if b_name in construct_stats:
                construct_stats[b_name]["total"] += 1
                construct_stats[b_name]["exact_norm"] += r["exact_match_norm"]
                construct_stats[b_name]["latex_valid"] += r["latex_valid"]
                construct_stats[b_name]["sympy_parse"] += r["sympy_expr_conversion_ok"]

    construct_summary = {
        k: {
            **v,
            "expr_rate_normalized": round(v["exact_norm"] / v["total"], 4)
            if v["total"]
            else None,
            "latex_valid_rate": round(v["latex_valid"] / v["total"], 4)
            if v["total"]
            else None,
        }
        for k, v in construct_stats.items()
    }

    oov_diag: dict[str, Any] = {
        "note": "Diagnostic-only sample from the 316 out-of-vocabulary test expressions (all_in_label_set == 0); strictly excluded from the 171-expression eligible benchmark.",
        "n_sampled": len(oov_exprs),
    }
    if oov_exprs:
        oov_gt_syms = 0
        oov_in_vocab_syms = 0
        oov_in_vocab_correct = 0
        oov_latex_valid = 0
        oov_sympy_parse = 0
        oov_exact = 0
        for row in oov_exprs:
            eid = row["expr_id"]
            gt_rows = syms_by_expr[eid]
            gt_boxes = [_gt_row_to_xywh(r) for r in gt_rows]
            pred_out = predictor.predict_from_image(root / row["image"])
            preds = pred_out["predictions"]
            tree = analyzer.analyze(preds)["expression_tree"]
            lres = convert_tree_to_latex(tree)
            sres = engine.analyze(str(lres["latex"]))
            if lres["is_valid"]:
                oov_latex_valid += 1
            if sres.expr_conversion_ok:
                oov_sympy_parse += 1
            if str(lres["normalized_latex"]) == normalize_latex_for_eval(row["latex"]):
                oov_exact += 1
            oov_gt_syms += len(gt_rows)
            matches, _ = _match_boxes_optimal(gt_boxes, [tuple(float(v) for v in p.bbox) for p in preds])
            for s in gt_rows:
                if s["in_label_set"] == "1":
                    oov_in_vocab_syms += 1
            for gi, pi, iou in matches:
                if iou >= 0.50 and gt_rows[gi]["in_label_set"] == "1":
                    if _canonical_label(preds[pi].label) == _canonical_label(gt_rows[gi]["label"]):
                        oov_in_vocab_correct += 1
        oov_diag.update(
            {
                "total_gt_symbols": oov_gt_syms,
                "in_vocab_gt_symbols": oov_in_vocab_syms,
                "oov_gt_symbols": oov_gt_syms - oov_in_vocab_syms,
                "in_vocab_symbol_recognition_rate": (
                    round(oov_in_vocab_correct / oov_in_vocab_syms, 4)
                    if oov_in_vocab_syms
                    else 0.0
                ),
                "latex_valid_rate": round(oov_latex_valid / len(oov_exprs), 4),
                "sympy_parse_rate": round(oov_sympy_parse / len(oov_exprs), 4),
                "expr_rate_normalized": round(oov_exact / len(oov_exprs), 4),
            }
        )

    csv_path = _resolve_path(out_csv_path) if Path(out_csv_path).is_absolute() else get_project_root() / out_csv_path
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if records:
        fieldnames = list(records[0].keys())
        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)

    top_confusions = [
        {"gt_label": gt_l, "pred_label": pr_l, "count": cnt}
        for (gt_l, pr_l), cnt in confusion_counter.most_common(25)
    ]

    report: dict[str, Any] = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "split": "test",
        "path": "level3_end_to_end_predicted",
        "filter": "all_in_label_set == 1",
        "model_id": predictor.model_id,
        "checkpoint_path": str(checkpoint_path),
        "eligibility_criteria": _eligibility_summary(test_exprs),
        "overall_eligible_171": _aggregate_records(records, sympy_results_all),
        "stratified_by_touching": {
            "non_touching_155": _aggregate_records(
                [records[i] for i in non_touch_idx],
                [sympy_results_all[i] for i in non_touch_idx],
            ),
            "touching_16": _aggregate_records(
                [records[i] for i in touch_idx],
                [sympy_results_all[i] for i in touch_idx],
            ),
        },
        "construct_breakdown": construct_summary,
        "top_symbol_confusions_iou50": top_confusions,
        "ambiguity_resolution_summary": {
            "total_resolved_overrides": sum(r["n_ambiguity_resolved"] for r in records),
            "total_unadjusted_ambiguous": sum(r["n_ambiguity_unadjusted"] for r in records),
        },
        "oov_diagnostic_sample": oov_diag,
        "predictions_csv": str(out_csv_path),
    }
    save_json(report, out_json_path)
    return report


def _draw_gallery(
    cases: Sequence[dict[str, Any]],
    dataset_root: Path,
    predictor: SymbolPredictor,
    analyzer: SpatialAnalyzer,
    engine: SymPyEngine,
    syms_by_expr: dict[str, list[dict[str, str]]],
    out_path: Path,
    title: str,
    is_success: bool,
) -> Path:
    n = len(cases)
    if n == 0:
        raise ValueError("Cannot generate gallery from 0 cases.")
    cols = 2
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4.3 * rows))
    axes_flat = np.asarray(axes).ravel()

    for ax in axes_flat[n:]:
        ax.axis("off")

    for ax, rec in zip(axes_flat, cases):
        eid = rec["expr_id"]
        img = load_image(dataset_root / rec["image"])
        pred_out = predictor.predict_from_image(img)
        preds: list[SymbolPrediction] = pred_out["predictions"]
        tree = analyzer.analyze(preds)["expression_tree"]
        lres = convert_tree_to_latex(tree)
        sres = engine.analyze(str(lres["latex"]))

        ax.imshow(img, cmap="gray" if img.ndim == 2 else None)

        if not is_success:
            for s in syms_by_expr[eid]:
                gx0, gy0, gw, gh = _gt_row_to_xywh(s)
                gt_rect = patches.Rectangle(
                    (gx0, gy0),
                    gw,
                    gh,
                    linewidth=1.1,
                    edgecolor="#ef4444",
                    linestyle="--",
                    facecolor="none",
                    alpha=0.85,
                )
                ax.add_patch(gt_rect)

        box_color = "#16a34a" if is_success else "#2563eb"
        for p in preds:
            px, py, pw, ph = p.bbox
            rect = patches.Rectangle(
                (px, py),
                pw,
                ph,
                linewidth=1.5,
                edgecolor=box_color,
                facecolor="none",
            )
            ax.add_patch(rect)
            ax.text(
                px,
                max(2, py - 3),
                f"{p.label} ({p.confidence:.2f})",
                fontsize=7.5,
                color=box_color,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.82, edgecolor="none"),
            )

        ax.set_xticks([])
        ax.set_yticks([])
        sym_acc = f"{rec['correct_symbols_iou50']}/{rec['n_gt_symbols']}"
        gt_disp = re.sub(r"\s+", " ", str(rec["gt_latex"])).strip()
        pred_disp = re.sub(r"\s+", " ", str(rec["pred_latex"])).strip()
        if is_success:
            sympy_note = (
                f"SymPy: {sres.simplified}"
                if sres.simplified
                else f"SymPy parse={sres.expr_conversion_ok}"
            )
            if len(sympy_note) > 48:
                sympy_note = sympy_note[:45] + "..."
            hdr = f"{eid} | Syms {sym_acc} | {rec['latency_total_ms']:.0f} ms\nGT: {gt_disp}\nPred: {pred_disp} | {sympy_note}"
            ax.set_title(hdr, fontsize=8.5, loc="left", color="#14532d")
        else:
            hdr = (
                f"{eid} [{rec['primary_error_category']}] | Syms {sym_acc}\n"
                f"GT: {gt_disp}\nPred: {pred_disp} (blue=Pred, red--=GT)"
            )
            ax.set_title(hdr, fontsize=8.2, loc="left", color="#7f1d1d")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def generate_e2e_figures(
    predictions_csv: str | Path = _EVAL_RESULTS_DIR / "level3_predictions.csv",
    dataset_root: str | Path = _EVAL_DATASET_ROOT,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    success_out: str | Path = _EVAL_RESULTS_DIR / "figures/e2e_success_examples.png",
    error_out: str | Path = _EVAL_RESULTS_DIR / "figures/e2e_error_analysis.png",
) -> dict[str, str]:
    root = _resolve_path(dataset_root)
    csv_path = _resolve_path(predictions_csv)
    _, syms_by_expr = _load_test_dataset(root)

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("n_touching", "n_gt_symbols", "correct_symbols_iou50", "exact_match_norm", "latex_valid", "sympy_expr_conversion_ok"):
            r[k] = int(r[k])
        r["latency_total_ms"] = float(r["latency_total_ms"])

    predictor = SymbolPredictor(checkpoint_path)
    analyzer = SpatialAnalyzer()
    engine = SymPyEngine()

    successes = [r for r in rows if r["exact_match_norm"] == 1]
    chosen_succ: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    construct_preds = [
        lambda r: r"\frac" in r["gt_latex"],
        lambda r: r"\sqrt" in r["gt_latex"],
        lambda r: "^" in r["gt_latex"] or "_" in r["gt_latex"],
        lambda r: r"\int" in r["gt_latex"] or r"\sum" in r["gt_latex"],
        lambda r: "=" in r["gt_latex"],
        lambda r: any(fn in r["gt_latex"] for fn in (r"\sin", r"\cos", r"\pi", r"\alpha")),
    ]
    for pred_fn in construct_preds:
        for r in successes:
            if r["expr_id"] not in seen_ids and pred_fn(r):
                chosen_succ.append(r)
                seen_ids.add(r["expr_id"])
                break
    for r in successes:
        if len(chosen_succ) >= 6:
            break
        if r["expr_id"] not in seen_ids:
            chosen_succ.append(r)
            seen_ids.add(r["expr_id"])

    failures = [r for r in rows if r["exact_match_norm"] == 0]
    chosen_fail: list[dict[str, Any]] = []
    seen_fail: set[str] = set()
    preferred_cats = (
        "touching_segmentation_failure",
        "segmentation_or_grouping_mismatch",
        "symbol_classification_error",
        "spatial_or_normalization_mismatch",
        "latex_syntax_invalid",
        "sympy_parse_boundary",
    )
    for cat in preferred_cats:
        for r in failures:
            if r["expr_id"] not in seen_fail and r["primary_error_category"] == cat:
                chosen_fail.append(r)
                seen_fail.add(r["expr_id"])
                break
    for r in failures:
        if len(chosen_fail) >= 6:
            break
        if r["expr_id"] not in seen_fail:
            chosen_fail.append(r)
            seen_fail.add(r["expr_id"])

    succ_path = _draw_gallery(
        chosen_succ,
        root,
        predictor,
        analyzer,
        engine,
        syms_by_expr,
        get_project_root() / success_out if not Path(success_out).is_absolute() else Path(success_out),
        "End-to-End HMER Success Examples (CROHME Test, SVM-RBF + SpatialAnalyzer + SymPy)",
        is_success=True,
    )
    err_path = _draw_gallery(
        chosen_fail,
        root,
        predictor,
        analyzer,
        engine,
        syms_by_expr,
        get_project_root() / error_out if not Path(error_out).is_absolute() else Path(error_out),
        "End-to-End HMER Error Analysis Examples (CROHME Test Failure Categories)",
        is_success=False,
    )
    return {
        "success_figure": str(succ_path),
        "error_figure": str(err_path),
    }


def run_all_evaluations(
    dataset_root: str | Path = _EVAL_DATASET_ROOT,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
) -> dict[str, Any]:
    LOGGER.info("Running Level 2 Path 1: Segmentation & Grouping evaluation (487 test)...")
    seg_res = evaluate_level2_segmentation(dataset_root=dataset_root)

    LOGGER.info("Running Level 2 Path 2: Oracle Structure evaluation (171 eligible test)...")
    oracle_res = evaluate_level2_oracle_structure(dataset_root=dataset_root)

    LOGGER.info("Running Level 3 Path 3: End-to-End Predicted evaluation (171 eligible test)...")
    e2e_res = evaluate_level3_end_to_end(
        dataset_root=dataset_root, checkpoint_path=checkpoint_path
    )

    LOGGER.info("Generating Level 3 success & error galleries...")
    figs = generate_e2e_figures(dataset_root=dataset_root, checkpoint_path=checkpoint_path)

    return {
        "level2_segmentation": seg_res,
        "level2_oracle_structure": oracle_res,
        "level3_end_to_end": e2e_res,
        "figures": figs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Level 2 & Level 3 HMER evaluations.")
    parser.add_argument("--dataset-root", default=str(_EVAL_DATASET_ROOT))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT_PATH))
    args = parser.parse_args()
    run_all_evaluations(dataset_root=args.dataset_root, checkpoint_path=args.checkpoint)


if __name__ == "__main__":
    main()
