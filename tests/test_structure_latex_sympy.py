from __future__ import annotations

import pytest

from src.latex.latex_generator import (
    convert_tree_to_latex,
    generate_latex,
    normalize_latex_for_eval,
    validate_latex_syntax,
)
from src.structure.expression_tree import (
    FractionNode,
    GroupNode,
    IntegralNode,
    LimitNode,
    MatrixNode,
    SequenceNode,
    SquareRootNode,
    SubscriptNode,
    SubSupNode,
    SuperscriptNode,
    SymbolNode,
    SummationNode,
)
from src.structure.spatial_analyzer import SpatialAnalyzer
from src.symbolic.sympy_engine import SymPyEngine, SymPyResult


def _sym(label: str, x0: float, y0: float, x1: float, y1: float, conf: float = 1.0, top_k=None):
    return {
        "label": label,
        "bbox": (x0, y0, x1 - x0, y1 - y0),
        "confidence": conf,
        "top_k": top_k or [],
    }


class TestExpressionTree:
    def test_tree_serialization_and_pretty_print(self):
        tree = SequenceNode(
            [
                SymbolNode("y", (0, 10, 20, 30), 0.99),
                SymbolNode("=", (30, 20, 20, 10), 0.98),
                FractionNode(
                    numerator=SuperscriptNode(SymbolNode("x"), SymbolNode("2")),
                    denominator=SquareRootNode(SymbolNode("3")),
                ),
            ]
        )
        d = tree.to_dict()
        assert d["type"] == "Sequence"
        assert len(d["items"]) == 3
        assert d["items"][2]["type"] == "Fraction"
        assert d["items"][2]["numerator"]["type"] == "Superscript"
        assert d["items"][2]["denominator"]["type"] == "SquareRoot"

        pretty = tree.pretty_tree()
        assert "Sequence(" in pretty
        assert "Fraction(" in pretty
        assert "Superscript(" in pretty
        assert "SquareRoot(" in pretty


class TestSpatialAnalyzer:
    def setup_method(self):
        self.analyzer = SpatialAnalyzer()

    def test_accepts_xyxy_dict_and_object_inputs(self):
        class ObjSym:
            def __init__(self, label, bbox, confidence=1.0):
                self.label = label
                self.bbox = bbox
                self.confidence = confidence

        syms_xyxy = [
            {"label": "x", "x0": 10, "y0": 20, "x1": 30, "y1": 50},
            {"label": "+", "x0": 40, "y0": 25, "x1": 60, "y1": 45},
            {"label": "1", "x0": 70, "y0": 20, "x1": 85, "y1": 50},
        ]
        tree1, _ = self.analyzer.reconstruct(syms_xyxy)
        assert normalize_latex_for_eval(generate_latex(tree1)) == "x+1"

        objs = [
            ObjSym("x", (10, 20, 20, 30)),
            ObjSym("+", (40, 25, 20, 20)),
            ObjSym("1", (70, 20, 15, 30)),
        ]
        tree2, _ = self.analyzer.reconstruct(objs)
        assert normalize_latex_for_eval(generate_latex(tree2)) == "x+1"

    def test_fraction_and_leading_minus_disambiguation(self):
        syms = [
            _sym("-", 10, 58, 35, 64),
            _sym("5", 60, 15, 90, 48),
            _sym("-", 45, 58, 110, 66),
            _sym("4", 62, 74, 92, 108),
        ]
        tree, _ = self.analyzer.reconstruct(syms)
        latex = generate_latex(tree)
        assert normalize_latex_for_eval(latex) == r"-\frac{5}{4}"

    def test_nested_fractions(self):
        syms = [
            _sym("1", 55, 10, 75, 35),
            _sym("-", 40, 42, 95, 48),
            _sym("2", 55, 55, 78, 80),
            _sym("-", 20, 90, 115, 98),
            _sym("3", 55, 108, 78, 138),
        ]
        tree, _ = self.analyzer.reconstruct(syms)
        assert isinstance(tree, FractionNode)
        assert isinstance(tree.numerator, FractionNode)
        assert normalize_latex_for_eval(generate_latex(tree)) == r"\frac{\frac{1}{2}}{3}"

    def test_superscripts_subscripts_and_chained(self):
        syms = [
            _sym("x", 10, 50, 40, 80),
            _sym("i", 45, 72, 58, 95),
            _sym("2", 48, 25, 68, 45),
            _sym("+", 85, 55, 110, 75),
            _sym("1", 125, 50, 140, 80),
            _sym("0", 145, 50, 170, 80),
            _sym("-", 178, 35, 195, 40),
            _sym("5", 198, 22, 218, 46),
        ]
        tree, _ = self.analyzer.reconstruct(syms)
        assert isinstance(tree, SequenceNode)
        assert isinstance(tree.items[0], SubSupNode)
        assert normalize_latex_for_eval(generate_latex(tree)) == r"x_{i}^{2}+10^{-5}"

    def test_square_root_with_nested_fraction_and_index(self):
        syms = [
            _sym("3", 10, 18, 24, 38),
            _sym(r"\sqrt", 25, 20, 140, 130),
            _sym("x", 70, 40, 95, 68),
            _sym("-", 55, 75, 115, 83),
            _sym("2", 72, 92, 95, 122),
        ]
        tree, _ = self.analyzer.reconstruct(syms)
        assert isinstance(tree, SquareRootNode)
        assert tree.index is not None
        assert isinstance(tree.radicand, FractionNode)
        assert normalize_latex_for_eval(generate_latex(tree)) == r"\sqrt[3]{\frac{x}{2}}"

    def test_integral_with_limits_and_equation(self):
        syms = [
            _sym(r"\int", 20, 35, 34, 105),
            _sym("0", 28, 112, 42, 132),
            _sym("1", 36, 12, 50, 34),
            _sym("x", 65, 52, 90, 82),
            _sym("d", 100, 42, 122, 82),
            _sym("x", 128, 52, 152, 82),
            _sym("=", 170, 60, 195, 72),
            _sym("1", 210, 45, 225, 82),
        ]
        tree, _ = self.analyzer.reconstruct(syms)
        assert isinstance(tree, SequenceNode)
        assert isinstance(tree.items[0], IntegralNode)
        assert normalize_latex_for_eval(generate_latex(tree)) == r"\int_{0}^{1}xdx=1"

    def test_summation_with_limits(self):
        syms = [
            _sym(r"\sum", 20, 50, 70, 100),
            _sym("n", 38, 20, 56, 40),
            _sym("i", 24, 110, 36, 135),
            _sym("=", 40, 116, 56, 128),
            _sym("1", 60, 110, 72, 135),
            _sym("x", 90, 60, 120, 92),
            _sym("i", 125, 80, 138, 105),
        ]
        tree, _ = self.analyzer.reconstruct(syms)
        assert isinstance(tree, SummationNode)
        assert normalize_latex_for_eval(generate_latex(tree)) == r"\sum_{i=1}^{n}x_{i}"

    def test_limit_expression(self):
        syms = [
            _sym(r"\lim", 20, 20, 95, 65),
            _sym("n", 24, 75, 42, 98),
            _sym(r"\rightarrow", 48, 78, 70, 95),
            _sym(r"\infty", 74, 75, 102, 98),
            _sym("x", 118, 30, 150, 65),
            _sym("n", 155, 52, 174, 72),
        ]
        tree, _ = self.analyzer.reconstruct(syms)
        assert isinstance(tree, LimitNode)
        assert (
            normalize_latex_for_eval(generate_latex(tree))
            == r"\lim_{n\rightarrow\infty}x_{n}"
        )

    def test_matrix_and_determinant(self):
        syms = [
            _sym("[", 10, 15, 25, 120),
            _sym("1", 40, 25, 60, 55),
            _sym("2", 90, 25, 110, 55),
            _sym("3", 40, 80, 60, 110),
            _sym("4", 90, 80, 110, 110),
            _sym("]", 125, 15, 140, 120),
        ]
        tree, _ = self.analyzer.reconstruct(syms)
        assert isinstance(tree, MatrixNode)
        assert len(tree.rows) == 2
        assert len(tree.rows[0]) == 2
        assert generate_latex(tree) == r"\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}"

        det_syms = [
            _sym("|", 10, 15, 18, 120),
            _sym("x", 35, 25, 60, 55),
            _sym("1", 90, 25, 110, 55),
            _sym("0", 35, 80, 60, 110),
            _sym("y", 90, 80, 112, 110),
            _sym("|", 130, 15, 138, 120),
        ]
        det_tree, _ = self.analyzer.reconstruct(det_syms)
        assert isinstance(det_tree, MatrixNode)
        assert generate_latex(det_tree) == r"\begin{vmatrix} x & 1 \\ 0 & y \end{vmatrix}"

    def test_ambiguity_resolution_logs_and_respects_high_confidence(self):
        syms_sum = [
            _sym("E", 20, 50, 70, 100, conf=0.55, top_k=[("E", 0.55), (r"\sum", 0.40)]),
            _sym("n", 38, 20, 56, 40),
            _sym("i", 24, 110, 36, 135),
            _sym("=", 40, 116, 56, 128),
            _sym("1", 60, 110, 72, 135),
            _sym("x", 90, 60, 120, 92),
        ]
        tree_sum, log_sum = self.analyzer.reconstruct(syms_sum)
        assert isinstance(tree_sum, SummationNode)
        assert len(log_sum) == 1
        assert log_sum[0]["original_label"] == "E"
        assert log_sum[0]["resolved_label"] == r"\sum"

        syms_mul = [
            _sym("3", 10, 20, 30, 55),
            _sym("x", 45, 28, 65, 48, conf=0.52, top_k=[("x", 0.52), (r"\times", 0.44)]),
            _sym("5", 80, 20, 100, 55),
        ]
        tree_mul, log_mul = self.analyzer.reconstruct(syms_mul)
        assert normalize_latex_for_eval(generate_latex(tree_mul)) == r"3\times 5"
        assert len(log_mul) == 1 and log_mul[0]["resolved_label"] == r"\times"

        syms_high = [
            _sym("2", 10, 20, 30, 55),
            _sym("+", 40, 25, 60, 45),
            _sym("E", 75, 20, 105, 55, conf=0.98, top_k=[("E", 0.98), (r"\sum", 0.01)]),
        ]
        tree_high, log_high = self.analyzer.reconstruct(syms_high)
        assert log_high == []
        assert generate_latex(tree_high) == "2+E"

    def test_analyze_returns_spatial_metadata_and_ambiguous_report(self):
        syms = [
            _sym("x", 10, 50, 40, 80),
            _sym("2", 45, 20, 62, 42),
            _sym("+", 80, 55, 105, 75),
            _sym("E", 120, 48, 150, 80, conf=0.60, top_k=[("E", 0.60), (r"\sum", 0.25)]),
        ]
        out = self.analyzer.analyze(syms)
        assert set(out.keys()) == {
            "expression_tree",
            "spatial_metadata",
            "unresolved_or_ambiguous",
        }
        meta = out["spatial_metadata"]
        assert meta["symbol_count"] == 4
        assert meta["superscripts"] == 1
        assert "superscripts" in meta["detected_relations"]
        assert len(out["unresolved_or_ambiguous"]) == 1
        assert out["unresolved_or_ambiguous"][0]["status"] == "ambiguous_unadjusted"


class TestLatexGeneratorAndValidator:
    def test_validate_latex_syntax(self):
        assert validate_latex_syntax(r"\frac{x^{2}}{y+1}")[0] is True
        assert validate_latex_syntax(r"\left| x - y \right|")[0] is True
        assert validate_latex_syntax(r"\sqrt[3]{8}")[0] is True

        ok_brace, err_brace = validate_latex_syntax(r"\frac{1}{2")
        assert ok_brace is False and "braces" in err_brace.lower()

        ok_frac, _ = validate_latex_syntax(r"\frac{}{2}")
        assert ok_frac is False

        ok_lr, _ = validate_latex_syntax(r"\left( x + 1")
        assert ok_lr is False

        ok_cmd, _ = validate_latex_syntax(r"\boguscmd{x}")
        assert ok_cmd is False

    def test_normalize_latex_for_eval(self):
        assert normalize_latex_for_eval(r"\frac {17 }{ 44}") == r"\frac{17}{44}"
        assert normalize_latex_for_eval(r"x^2 + x_i") == r"x^{2}+x_{i}"
        assert normalize_latex_for_eval(r"\sum^n_{i=1} x_i") == r"\sum_{i=1}^{n}x_{i}"
        assert normalize_latex_for_eval(r"\left| x - y \right|") == r"|x-y|"
        assert normalize_latex_for_eval(r"\frac{1}{2\sqrt 3}") == r"\frac{1}{2\sqrt{3}}"

    def test_convert_tree_to_latex_contract(self):
        tree = FractionNode(SymbolNode("1"), SymbolNode("2"))
        res = convert_tree_to_latex(tree)
        assert res["latex"] == r"\frac{1}{2}"
        assert res["is_valid"] is True
        assert res["validation_error"] is None
        assert res["normalized_latex"] == r"\frac{1}{2}"

        incomplete = FractionNode(SequenceNode([]), SymbolNode("2"))
        bad_res = convert_tree_to_latex(incomplete)
        assert bad_res["is_valid"] is False
        assert bad_res["validation_error"] is not None


class TestSymPyEngine:
    def setup_method(self):
        self.engine = SymPyEngine()

    def test_simplify_diff_integrate_and_solve(self):
        res_alg = self.engine.analyze(r"x^{2} + 2x + 1")
        assert isinstance(res_alg, SymPyResult)
        assert res_alg.latex_valid is True
        assert res_alg.latex_parse_ok is True
        assert res_alg.parse_success is True
        assert res_alg.expr_conversion_ok is True
        assert res_alg.computation_success is True
        assert res_alg.simplification_status == "success"
        assert res_alg.differentiation_status == "success"
        assert res_alg.integration_status == "success"
        assert res_alg.derivatives["x"] == "2*x + 2"
        assert "x**3/3" in res_alg.integrals["x"]

        res_eq = self.engine.solve_equation(r"x^{2} - 4 = 0", variable="x")
        assert res_eq.parse_success is True
        assert res_eq.computation_success is True
        assert res_eq.solving_status == "success"
        assert res_eq.solutions["x"] == "[-2, 2]"

        res_int = self.engine.analyze(r"\int_{0}^{1} x^{2} dx")
        assert res_int.parse_success is True
        assert res_int.computation_success is True
        assert res_int.evaluated == "1/3"

        res_mat = self.engine.analyze(r"\begin{vmatrix} 1 & 2 \\ 3 & 4 \end{vmatrix}")
        assert res_mat.parse_success is True
        assert res_mat.computation_success is True
        assert res_mat.matrix_info["determinant"] == "-2"
        assert res_mat.evaluated == "-2"

    def test_error_stage_separation(self):
        bad_latex = self.engine.analyze(r"\frac{1}{")
        assert bad_latex.latex_valid is False
        assert bad_latex.latex_parse_ok is False
        assert bad_latex.parse_success is False
        assert bad_latex.expr_conversion_ok is False
        assert bad_latex.computation_success is False
        assert bad_latex.simplification_status == "not_run"
        assert bad_latex.error_stage == "latex_validation"

        dangling = self.engine.analyze(r"\nabla \times")
        assert dangling.latex_valid is False
        assert dangling.error_stage == "latex_validation"

        unparseable = self.engine.analyze(r"\begin{bmatrix} 1 & 2 \\ 3 \end{bmatrix}")
        assert unparseable.latex_valid is True
        assert unparseable.latex_parse_ok is True
        assert unparseable.parse_success is False
        assert unparseable.expr_conversion_ok is False
        assert unparseable.computation_supported is False
        assert unparseable.computation_success is False
        assert unparseable.error_stage == "sympy_parse"

        bad_op = self.engine.differentiate(r"x^{2} = 1")
        assert bad_op.latex_valid is True
        assert bad_op.parse_success is True
        assert bad_op.expr_conversion_ok is True
        assert bad_op.computation_supported is False
        assert bad_op.computation_success is False
        assert bad_op.differentiation_status == "unsupported"
        assert bad_op.error_stage == "computation"
