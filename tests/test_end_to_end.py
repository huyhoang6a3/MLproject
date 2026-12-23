from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.pipeline_eval import (
    _bbox_iou,
    _has_nested_fraction,
    _match_boxes_optimal,
)
from src.latex.latex_generator import convert_tree_to_latex, normalize_latex_for_eval
from src.models.predict import SymbolPredictor
from src.structure.expression_tree import FractionNode, MatrixNode, SquareRootNode
from src.structure.spatial_analyzer import SpatialAnalyzer
from src.symbolic.sympy_engine import SymPyEngine


def _sym(label: str, x0: float, y0: float, x1: float, y1: float, conf: float = 1.0) -> dict:
    return {
        "label": label,
        "bbox": (x0, y0, x1 - x0, y1 - y0),
        "confidence": conf,
        "top_k": [],
    }


class TestControlledStructuralIntegration:

    def setup_method(self) -> None:
        self.analyzer = SpatialAnalyzer()
        self.engine = SymPyEngine()

    def test_controlled_matrix_and_determinant_to_sympy(self) -> None:
        mat_syms = [
            _sym("[", 10, 10, 24, 130),
            _sym("2", 40, 22, 62, 55),
            _sym("1", 95, 22, 112, 55),
            _sym("1", 40, 82, 58, 115),
            _sym("3", 92, 82, 114, 115),
            _sym("]", 128, 10, 142, 130),
        ]
        res_mat = self.analyzer.analyze(mat_syms)
        assert isinstance(res_mat["expression_tree"], MatrixNode)
        ltx_mat = convert_tree_to_latex(res_mat["expression_tree"])
        assert ltx_mat["is_valid"] is True
        assert ltx_mat["latex"] == r"\begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix}"

        sym_mat = self.engine.analyze(str(ltx_mat["latex"]))
        assert sym_mat.latex_parse_ok is True
        assert sym_mat.expr_conversion_ok is True
        assert sym_mat.computation_success is True
        assert sym_mat.matrix_info is not None
        assert sym_mat.matrix_info["shape"] == [2, 2]
        assert sym_mat.matrix_info["rank"] == 2
        assert sym_mat.matrix_info["determinant"] == "5"

        det_syms = [
            _sym("|", 10, 10, 18, 130),
            _sym("4", 35, 22, 58, 55),
            _sym("2", 90, 22, 112, 55),
            _sym("1", 38, 82, 54, 115),
            _sym("3", 90, 82, 112, 115),
            _sym("|", 130, 10, 138, 130),
        ]
        res_det = self.analyzer.analyze(det_syms)
        assert isinstance(res_det["expression_tree"], MatrixNode)
        ltx_det = convert_tree_to_latex(res_det["expression_tree"])
        assert ltx_det["latex"] == r"\begin{vmatrix} 4 & 2 \\ 1 & 3 \end{vmatrix}"
        sym_det = self.engine.analyze(str(ltx_det["latex"]))
        assert sym_det.computation_success is True
        assert sym_det.matrix_info is not None
        assert sym_det.matrix_info["is_determinant"] is True
        assert sym_det.evaluated == "10"

    def test_controlled_nested_fraction_inside_radical_to_sympy(self) -> None:
        syms = [
            _sym(r"\sqrt", 10, 10, 170, 180),
            _sym("1", 72, 24, 92, 50),
            _sym("-", 55, 56, 112, 62),
            _sym("2", 72, 68, 95, 96),
            _sym("-", 35, 106, 135, 114),
            _sym("8", 72, 124, 96, 158),
        ]
        out = self.analyzer.analyze(syms)
        tree = out["expression_tree"]
        assert isinstance(tree, SquareRootNode)
        assert isinstance(tree.radicand, FractionNode)
        assert isinstance(tree.radicand.numerator, FractionNode)
        assert out["spatial_metadata"]["nested_fractions"] == 1

        ltx = convert_tree_to_latex(tree)
        assert ltx["is_valid"] is True
        assert ltx["normalized_latex"] == r"\sqrt{\frac{\frac{1}{2}}{8}}"
        sym = self.engine.analyze(str(ltx["latex"]))
        assert sym.expr_conversion_ok is True
        assert sym.computation_success is True
        assert sym.simplified == "1/4"


class TestRealCrohmeEndToEndPipeline:

    @classmethod
    def setup_class(cls) -> None:
        cls.predictor = SymbolPredictor("models/best_model.joblib")
        cls.analyzer = SpatialAnalyzer()
        cls.engine = SymPyEngine()

    @pytest.mark.parametrize(
        "image_rel,expected_norm_latex",
        [
            ("dataset/dataset_nhom3_v1/expressions/test/c23_form_029_E228.png", r"c=-\frac{3}{5}"),
            ("dataset/dataset_nhom3_v1/expressions/test/c23_form_063_E502.png", r"\sqrt{n\theta}"),
            ("dataset/dataset_nhom3_v1/expressions/test/c23_form_028_E217.png", r"y^{1}x^{3}"),
            ("dataset/dataset_nhom3_v1/expressions/test/c23_form_5_f_293_E1465.png", r"\int dc"),
            ("dataset/dataset_nhom3_v1/expressions/test/c23_form_029_E225.png", r"c-(c-3)=3"),
        ],
    )
    def test_real_crohme_test_expressions_end_to_end(
        self, image_rel: str, expected_norm_latex: str
    ) -> None:
        img_path = Path(image_rel)
        assert img_path.exists(), f"Missing CROHME test image: {img_path}"

        pred_out = self.predictor.predict_from_image(img_path)
        assert pred_out["model_id"] == "svm_rbf"
        assert pred_out["num_predictions"] >= 3

        spatial_out = self.analyzer.analyze(pred_out["predictions"])
        ltx = convert_tree_to_latex(spatial_out["expression_tree"])
        assert ltx["is_valid"] is True
        assert ltx["normalized_latex"] == normalize_latex_for_eval(expected_norm_latex)

        sym = self.engine.analyze(str(ltx["latex"]))
        assert sym.latex_parse_ok is True
        assert sym.expr_conversion_ok is True

    def test_blank_image_fails_gracefully_without_crash(self) -> None:
        blank = np.full((120, 240), 255, dtype=np.uint8)
        pred_out = self.predictor.predict_from_image(blank)
        assert pred_out["predictions"] == []
        spatial_out = self.analyzer.analyze(pred_out["predictions"])
        ltx = convert_tree_to_latex(spatial_out["expression_tree"])
        assert ltx["is_valid"] is False
        sym = self.engine.analyze(str(ltx["latex"]))
        assert sym.latex_parse_ok is False
        assert sym.expr_conversion_ok is False
        assert sym.error_stage == "latex_validation"


class TestEvaluationHelpersAndSavedReports:

    def test_eval_helpers(self) -> None:
        assert _bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
        assert _bbox_iou((0, 0, 10, 10), (20, 20, 10, 10)) == pytest.approx(0.0)
        matches, gt_ious = _match_boxes_optimal(
            [(0, 0, 10, 10), (30, 0, 10, 10)],
            [(30, 0, 10, 10), (0, 0, 10, 10)],
        )
        assert len(matches) == 2
        assert all(v == pytest.approx(1.0) for v in gt_ious)
        assert _has_nested_fraction(r"\frac{\frac{1}{2}}{3}") is True
        assert _has_nested_fraction(r"\frac{n}{2}+\frac{5}{2}") is False

    def test_saved_evaluation_artifacts_and_eligibility_counts(self) -> None:
        seg_path = Path("results/level2_segmentation_eval.json")
        ora_path = Path("results/level2_oracle_structure_eval.json")
        e2e_path = Path("results/level3_end_to_end_eval.json")
        csv_path = Path("results/level3_predictions.csv")
        rep_path = Path("results/error_analysis_report.md")
        fig_succ = Path("results/figures/e2e_success_examples.png")
        fig_err = Path("results/figures/e2e_error_analysis.png")

        for p in (seg_path, ora_path, e2e_path, csv_path, rep_path, fig_succ, fig_err):
            assert p.exists(), f"Missing evaluation deliverable: {p}"
            assert p.stat().st_size > 0

        seg = json.loads(seg_path.read_text(encoding="utf-8"))
        ora = json.loads(ora_path.read_text(encoding="utf-8"))
        e2e = json.loads(e2e_path.read_text(encoding="utf-8"))

        for obj in (seg, ora, e2e):
            elig = obj["eligibility_criteria"]
            assert elig["total_test_expressions"] == 487
            assert elig["eligible_all_in_label_set"] == 171
            assert elig["eligible_non_touching"] == 155
            assert elig["eligible_touching"] == 16
            assert elig["excluded_oov_expressions"] == 316

        assert seg["subsets"]["all_test"]["n_expressions"] == 487
        assert seg["subsets"]["non_touching_test"]["n_expressions"] == 426
        assert seg["subsets"]["eligible_test"]["n_expressions"] == 171
        assert "disconnected_grouping" in seg and "sqrt_non_merging" in seg

        assert ora["n_expressions"] == 171
        assert 0.0 <= ora["oracle_expr_rate"] <= 1.0
        assert 0.0 <= ora["strict_raw_match_rate"] <= 1.0
        assert 0.0 <= ora["latex_valid_rate"] <= 1.0

        ov = e2e["overall_eligible_171"]
        assert ov["n_expressions"] == 171
        assert 0.0 <= ov["symbol_recognition_rate"] <= 1.0
        assert 0.0 <= ov["expr_rate_normalized"] <= 1.0
        assert ov["sympy"]["n_expressions"] == 171
        assert set(ov["sympy"]["operations"].keys()) == {
            "simplification",
            "differentiation",
            "integration",
            "solving",
        }
        assert ov["latency_ms"]["avg_total_ms"] > 0.0
        assert e2e["stratified_by_touching"]["non_touching_155"]["n_expressions"] == 155
        assert e2e["stratified_by_touching"]["touching_16"]["n_expressions"] == 16

        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            csv_rows = list(csv.DictReader(f))
        assert len(csv_rows) == 171
