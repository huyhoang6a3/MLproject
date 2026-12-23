from __future__ import annotations

import collections
import csv
import json
from pathlib import Path
from typing import Any

from src.latex.latex_generator import convert_tree_to_latex, normalize_latex_for_eval
from src.structure.spatial_analyzer import SpatialAnalyzer
from src.symbolic.sympy_engine import SymPyEngine


def run_val_oracle_validation(
    dataset_root: str | Path = "dataset/dataset_nhom3_v1",
    out_path: str | Path = "results/phase4_dev_validation.json",
) -> dict[str, Any]:
    root = Path(dataset_root)
    exprs_csv = root / "expressions.csv"
    syms_csv = root / "symbols.csv"

    with exprs_csv.open("r", encoding="utf-8-sig", newline="") as f:
        val_exprs = [
            row
            for row in csv.DictReader(f)
            if row["split"] == "val" and row["all_in_label_set"] == "1"
        ]

    syms_by_expr: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    with syms_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] == "val" and row["expr_id"] and row["x0"] != "":
                syms_by_expr[row["expr_id"]].append(
                    {
                        "label": row["label"],
                        "x0": float(row["x0"]),
                        "y0": float(row["y0"]),
                        "x1": float(row["x1"]),
                        "y1": float(row["y1"]),
                        "confidence": 1.0,
                    }
                )

    analyzer = SpatialAnalyzer()
    engine = SymPyEngine()

    n_total = len(val_exprs)
    exact_matches = 0
    latex_valid_count = 0
    sympy_parse_count = 0
    sympy_comp_count = 0

    construct_buckets: dict[str, dict[str, int]] = {
        "fractions": {"total": 0, "exact": 0, "latex_valid": 0, "sympy_parse": 0},
        "sup_sub": {"total": 0, "exact": 0, "latex_valid": 0, "sympy_parse": 0},
        "radicals": {"total": 0, "exact": 0, "latex_valid": 0, "sympy_parse": 0},
        "integrals_summations": {"total": 0, "exact": 0, "latex_valid": 0, "sympy_parse": 0},
        "limits": {"total": 0, "exact": 0, "latex_valid": 0, "sympy_parse": 0},
        "groups": {"total": 0, "exact": 0, "latex_valid": 0, "sympy_parse": 0},
    }
    mismatches: list[dict[str, str]] = []

    for row in val_exprs:
        eid = row["expr_id"]
        gt_raw = row["latex"]
        gt_norm = normalize_latex_for_eval(gt_raw)
        syms = syms_by_expr[eid]

        analysis = analyzer.analyze(syms)
        tree = analysis["expression_tree"]
        latex_res = convert_tree_to_latex(tree)
        pred_raw = str(latex_res["latex"])
        pred_norm = str(latex_res["normalized_latex"])
        is_valid = bool(latex_res["is_valid"])

        sym_res = engine.analyze(pred_raw)
        is_exact = pred_norm == gt_norm

        if is_exact:
            exact_matches += 1
        else:
            mismatches.append(
                {
                    "expr_id": eid,
                    "gt_latex": gt_raw,
                    "gt_normalized": gt_norm,
                    "pred_latex": pred_raw,
                    "pred_normalized": pred_norm,
                }
            )
        if is_valid:
            latex_valid_count += 1
        if sym_res.parse_success:
            sympy_parse_count += 1
        if sym_res.computation_success:
            sympy_comp_count += 1

        active_buckets: list[str] = []
        if r"\frac" in gt_raw:
            active_buckets.append("fractions")
        if "^" in gt_raw or "_" in gt_raw:
            active_buckets.append("sup_sub")
        if r"\sqrt" in gt_raw:
            active_buckets.append("radicals")
        if r"\int" in gt_raw or r"\sum" in gt_raw:
            active_buckets.append("integrals_summations")
        if r"\lim" in gt_raw:
            active_buckets.append("limits")
        if any(d in gt_raw for d in ("(", "[", "|")):
            active_buckets.append("groups")

        for b in active_buckets:
            construct_buckets[b]["total"] += 1
            if is_exact:
                construct_buckets[b]["exact"] += 1
            if is_valid:
                construct_buckets[b]["latex_valid"] += 1
            if sym_res.parse_success:
                construct_buckets[b]["sympy_parse"] += 1

    construct_summary: dict[str, dict[str, Any]] = {}
    for b, stats in construct_buckets.items():
        tot = stats["total"]
        construct_summary[b] = {
            **stats,
            "exact_match_rate": round(stats["exact"] / tot, 4) if tot else None,
            "latex_valid_rate": round(stats["latex_valid"] / tot, 4) if tot else None,
            "sympy_parse_rate": round(stats["sympy_parse"] / tot, 4) if tot else None,
        }

    report: dict[str, Any] = {
        "split": "val",
        "filter": "all_in_label_set == 1",
        "test_split_touched": False,
        "oracle_mode": "ground_truth_labels_and_bboxes",
        "n_expressions": n_total,
        "exact_match_count": exact_matches,
        "oracle_exact_match_rate": round(exact_matches / n_total, 4) if n_total else 0.0,
        "latex_valid_count": latex_valid_count,
        "latex_valid_rate": round(latex_valid_count / n_total, 4) if n_total else 0.0,
        "sympy_parse_count": sympy_parse_count,
        "sympy_parse_rate": round(sympy_parse_count / n_total, 4) if n_total else 0.0,
        "sympy_computation_success_count": sympy_comp_count,
        "sympy_computation_success_rate": round(sympy_comp_count / n_total, 4)
        if n_total
        else 0.0,
        "construct_breakdown": construct_summary,
        "sample_mismatches": mismatches[:15],
    }

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


if __name__ == "__main__":
    summary = run_val_oracle_validation()
    print(json.dumps({k: v for k, v in summary.items() if k != "sample_mismatches"}, indent=2))
