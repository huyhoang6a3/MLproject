from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import sympy
from sympy.core.relational import Relational
from sympy.parsing.latex import parse_latex

from src.latex.latex_generator import validate_latex_syntax


@dataclass
class SymPyResult:

    latex_input: str
    latex_valid: bool
    parse_success: bool
    sympy_expr_str: str | None = None
    computation_supported: bool = False
    computation_success: bool = False
    simplified: str | None = None
    derivatives: dict[str, str] = field(default_factory=dict)
    integrals: dict[str, str] = field(default_factory=dict)
    solutions: dict[str, str] = field(default_factory=dict)
    evaluated: str | None = None
    matrix_info: dict[str, Any] | None = None
    error_stage: str | None = None
    error_message: str | None = None
    latex_parse_ok: bool = False
    expr_conversion_ok: bool = False
    simplification_status: str = "not_run"
    differentiation_status: str = "not_run"
    integration_status: str = "not_run"
    solving_status: str = "not_run"


_MATRIX_RE = re.compile(
    r"^\\begin\{(bmatrix|pmatrix|vmatrix|Bmatrix)\}(.*?)\\end\{\1\}$",
    re.DOTALL,
)


def _preprocess_for_sympy(latex_str: str) -> str:
    s = latex_str.strip()
    s = re.sub(r"\\left\s*\(", "(", s)
    s = re.sub(r"\\right\s*\)", ")", s)
    s = re.sub(r"\\left\s*\[", "[", s)
    s = re.sub(r"\\right\s*\]", "]", s)
    s = re.sub(r"\\left\s*\|", "|", s)
    s = re.sub(r"\\right\s*\|", "|", s)
    s = re.sub(r"\\lt(?![A-Za-z])", "<", s)
    s = re.sub(r"\\gt(?![A-Za-z])", ">", s)
    return s


def _split_matrix_body(body: str) -> list[list[str]]:
    raw_rows = [r.strip() for r in re.split(r"\\\\", body.strip()) if r.strip()]
    return [[cell.strip() for cell in row.split("&")] for row in raw_rows]


class SymPyEngine:

    def _parse_latex_safe(
        self, latex_str: str
    ) -> tuple[bool, Any, dict[str, Any] | None, str | None, str | None]:
        valid, val_err = validate_latex_syntax(latex_str)
        if not valid:
            return False, None, None, "latex_validation", val_err

        cleaned = _preprocess_for_sympy(latex_str)

        m_mat = _MATRIX_RE.match(cleaned)
        if m_mat:
            env = m_mat.group(1)
            body = m_mat.group(2)
            try:
                cell_grid = _split_matrix_body(body)
                if not cell_grid or any(len(r) == 0 for r in cell_grid):
                    return True, None, None, "sympy_parse", "Empty matrix body"
                n_cols = len(cell_grid[0])
                if any(len(r) != n_cols for r in cell_grid):
                    return (
                        True,
                        None,
                        None,
                        "sympy_parse",
                        "Inconsistent column counts across matrix rows",
                    )
                parsed_rows = [
                    [parse_latex(_preprocess_for_sympy(cell)) for cell in row]
                    for row in cell_grid
                ]
                mat = sympy.Matrix(parsed_rows)
                meta = {"env": env, "is_determinant": env == "vmatrix"}
                return True, mat, meta, None, None
            except Exception as exc:
                return True, None, None, "sympy_parse", f"Matrix parse error: {exc}"

        try:
            expr = parse_latex(cleaned)
            if expr is None:
                return True, None, None, "sympy_parse", "parse_latex returned None"
            return True, expr, None, None, None
        except Exception as exc:
            return True, None, None, "sympy_parse", f"SymPy parse error: {exc}"

    @staticmethod
    def _select_variables(
        expr: sympy.Basic, variable: str | None = None
    ) -> list[sympy.Symbol]:
        if variable is not None:
            for s in expr.free_symbols:
                if s.name == variable:
                    return [s]
            return [sympy.Symbol(variable)]
        syms = sorted(expr.free_symbols, key=lambda s: s.name)
        return syms[:3]

    def _base_failed_result(
        self,
        latex_str: str,
        latex_valid: bool,
        parse_success: bool,
        error_stage: str | None,
        error_message: str | None,
        sympy_expr_str: str | None = None,
    ) -> SymPyResult:
        return SymPyResult(
            latex_input=latex_str,
            latex_valid=latex_valid,
            parse_success=parse_success,
            sympy_expr_str=sympy_expr_str,
            computation_supported=False,
            computation_success=False,
            error_stage=error_stage,
            error_message=error_message,
            latex_parse_ok=latex_valid,
            expr_conversion_ok=parse_success,
            simplification_status="not_run",
            differentiation_status="not_run",
            integration_status="not_run",
            solving_status="not_run",
        )

    def _new_parsed_result(self, latex_str: str, obj: Any) -> SymPyResult:
        return SymPyResult(
            latex_input=latex_str,
            latex_valid=True,
            parse_success=True,
            sympy_expr_str=str(obj),
            latex_parse_ok=True,
            expr_conversion_ok=True,
        )

    def analyze(self, latex_str: str, variable: str | None = None) -> SymPyResult:
        valid, obj, mat_meta, err_stage, err_msg = self._parse_latex_safe(latex_str)
        if not valid or obj is None:
            return self._base_failed_result(
                latex_str,
                latex_valid=valid,
                parse_success=False,
                error_stage=err_stage,
                error_message=err_msg,
            )

        result = self._new_parsed_result(latex_str, obj)

        if isinstance(obj, sympy.MatrixBase):
            return self._analyze_matrix(obj, mat_meta or {}, result)

        if isinstance(obj, Relational):
            return self._analyze_relational(obj, variable, result)

        try:
            working = obj
            evaluated_str: str | None = None
            if isinstance(obj, (sympy.Integral, sympy.Sum, sympy.Limit)):
                try:
                    doit_val = obj.doit()
                    evaluated_str = str(doit_val)
                    working = doit_val
                except Exception:
                    pass

            simplified_val = sympy.simplify(working)
            result.simplified = str(simplified_val)
            result.simplification_status = "success"
            if evaluated_str is not None:
                result.evaluated = evaluated_str
            elif not working.free_symbols:
                result.evaluated = str(sympy.N(simplified_val, 10))

            target_vars = self._select_variables(working, variable)
            if not target_vars:
                result.differentiation_status = "unsupported"
                result.integration_status = "unsupported"
            else:
                diff_ok = False
                for v in target_vars:
                    try:
                        d_val = sympy.simplify(sympy.diff(working, v))
                        result.derivatives[v.name] = str(d_val)
                        diff_ok = True
                    except Exception:
                        pass
                result.differentiation_status = "success" if diff_ok else "failed"

                if working.count_ops() <= 35 and len(str(working)) <= 160:
                    int_ok = False
                    for v in target_vars:
                        try:
                            i_val = sympy.integrate(working, v)
                            if not isinstance(i_val, sympy.Integral):
                                result.integrals[v.name] = str(i_val)
                                int_ok = True
                        except Exception:
                            pass
                    result.integration_status = (
                        "success" if int_ok else "unsupported"
                    )
                else:
                    result.integration_status = "unsupported"

            result.solving_status = "not_run"
            result.computation_supported = True
            result.computation_success = True
            return result
        except Exception as exc:
            result.simplification_status = "failed"
            result.computation_supported = False
            result.computation_success = False
            result.error_stage = "computation"
            result.error_message = f"Computation error: {exc}"
            return result

    def _analyze_matrix(
        self, mat: sympy.MatrixBase, mat_meta: dict[str, Any], result: SymPyResult
    ) -> SymPyResult:
        try:
            n_rows, n_cols = mat.shape
            is_square = n_rows == n_cols
            det_str: str | None = None
            if is_square:
                det_val = sympy.simplify(mat.det())
                det_str = str(det_val)

            simp_mat = mat.applyfunc(sympy.simplify)
            result.matrix_info = {
                "shape": [int(n_rows), int(n_cols)],
                "is_square": bool(is_square),
                "is_determinant": bool(mat_meta.get("is_determinant", False)),
                "rank": int(mat.rank()),
                "determinant": det_str,
                "simplified_matrix": str(simp_mat),
            }
            if mat_meta.get("is_determinant") and is_square and det_str is not None:
                result.evaluated = det_str
                result.simplified = det_str
            else:
                result.simplified = str(simp_mat)
            result.simplification_status = "success"
            result.differentiation_status = "unsupported"
            result.integration_status = "unsupported"
            result.solving_status = "unsupported"
            result.computation_supported = True
            result.computation_success = True
            return result
        except Exception as exc:
            result.simplification_status = "failed"
            result.computation_supported = False
            result.computation_success = False
            result.error_stage = "computation"
            result.error_message = f"Matrix computation error: {exc}"
            return result

    def _analyze_relational(
        self, rel: Relational, variable: str | None, result: SymPyResult
    ) -> SymPyResult:
        try:
            lhs_s = sympy.simplify(rel.lhs)
            rhs_s = sympy.simplify(rel.rhs)
            result.simplified = str(type(rel)(lhs_s, rhs_s))
            result.simplification_status = "success"
            result.differentiation_status = "unsupported"
            result.integration_status = "unsupported"

            if isinstance(rel, sympy.Eq):
                target_vars = self._select_variables(rel, variable)
                if not target_vars:
                    result.evaluated = str(bool(sympy.simplify(lhs_s - rhs_s) == 0))
                    result.solving_status = "unsupported"
                    result.computation_supported = True
                    result.computation_success = True
                    return result

                solved_any = False
                last_err: str | None = None
                for v in target_vars:
                    try:
                        sol = sympy.solve(rel, v)
                        result.solutions[v.name] = str(sol)
                        solved_any = True
                    except Exception as exc:
                        last_err = str(exc)

                result.solving_status = "success" if solved_any else "failed"
                result.computation_supported = solved_any
                result.computation_success = solved_any
                if not solved_any:
                    result.error_stage = "computation"
                    result.error_message = last_err or "Equation could not be solved"
                return result

            if isinstance(rel, sympy.Ne):
                result.solving_status = "unsupported"
                result.computation_supported = True
                result.computation_success = True
                return result

            target_vars = self._select_variables(rel, variable)
            solved_ineq = False
            if len(target_vars) == 1:
                try:
                    sol = sympy.solve(rel, target_vars[0])
                    result.solutions[target_vars[0].name] = str(sol)
                    solved_ineq = True
                except Exception:
                    pass
            result.solving_status = "success" if solved_ineq else "unsupported"
            result.computation_supported = True
            result.computation_success = True
            return result
        except Exception as exc:
            result.simplification_status = "failed"
            result.solving_status = "failed"
            result.computation_supported = False
            result.computation_success = False
            result.error_stage = "computation"
            result.error_message = f"Relational computation error: {exc}"
            return result

    def simplify(self, latex_str: str) -> SymPyResult:
        valid, obj, mat_meta, err_stage, err_msg = self._parse_latex_safe(latex_str)
        if not valid or obj is None:
            return self._base_failed_result(
                latex_str, valid, False, err_stage, err_msg
            )
        result = self._new_parsed_result(latex_str, obj)
        try:
            if isinstance(obj, sympy.MatrixBase):
                return self._analyze_matrix(obj, mat_meta or {}, result)
            if isinstance(obj, Relational):
                lhs_s = sympy.simplify(obj.lhs)
                rhs_s = sympy.simplify(obj.rhs)
                result.simplified = str(type(obj)(lhs_s, rhs_s))
            else:
                val = (
                    obj.doit()
                    if isinstance(obj, (sympy.Integral, sympy.Sum, sympy.Limit))
                    else obj
                )
                result.simplified = str(sympy.simplify(val))
            result.simplification_status = "success"
            result.computation_supported = True
            result.computation_success = True
            return result
        except Exception as exc:
            result.simplification_status = "failed"
            result.error_stage = "computation"
            result.error_message = f"Simplification error: {exc}"
            return result

    def differentiate(
        self, latex_str: str, variable: str | None = None
    ) -> SymPyResult:
        valid, obj, _, err_stage, err_msg = self._parse_latex_safe(latex_str)
        if not valid or obj is None:
            return self._base_failed_result(
                latex_str, valid, False, err_stage, err_msg
            )
        result = self._new_parsed_result(latex_str, obj)
        if isinstance(obj, (Relational, sympy.MatrixBase)):
            result.differentiation_status = "unsupported"
            result.error_stage = "computation"
            result.error_message = (
                f"Differentiation is not supported for {type(obj).__name__}"
            )
            return result

        try:
            target_vars = self._select_variables(obj, variable)
            if not target_vars:
                var_name = variable or "x"
                result.derivatives[var_name] = "0"
            else:
                for v in target_vars:
                    result.derivatives[v.name] = str(sympy.simplify(sympy.diff(obj, v)))
            result.differentiation_status = "success"
            result.computation_supported = True
            result.computation_success = True
            return result
        except Exception as exc:
            result.differentiation_status = "failed"
            result.error_stage = "computation"
            result.error_message = f"Differentiation error: {exc}"
            return result

    def integrate(
        self, latex_str: str, variable: str | None = None
    ) -> SymPyResult:
        valid, obj, _, err_stage, err_msg = self._parse_latex_safe(latex_str)
        if not valid or obj is None:
            return self._base_failed_result(
                latex_str, valid, False, err_stage, err_msg
            )
        result = self._new_parsed_result(latex_str, obj)
        if isinstance(obj, (Relational, sympy.MatrixBase)):
            result.integration_status = "unsupported"
            result.error_stage = "computation"
            result.error_message = (
                f"Integration is not supported for {type(obj).__name__}"
            )
            return result

        try:
            if isinstance(obj, sympy.Integral):
                val = obj.doit()
                if isinstance(val, sympy.Integral):
                    result.integration_status = "unsupported"
                    result.computation_supported = False
                    result.computation_success = False
                    result.error_stage = "computation"
                    result.error_message = "SymPy could not find closed-form integral"
                    return result
                result.evaluated = str(sympy.simplify(val))
                key = str(obj.variables[0]) if obj.variables else (variable or "x")
                result.integrals[key] = result.evaluated
                result.integration_status = "success"
                result.computation_supported = True
                result.computation_success = True
                return result

            target_vars = self._select_variables(obj, variable)
            if not target_vars:
                v = sympy.Symbol(variable or "x")
                result.integrals[v.name] = str(sympy.integrate(obj, v))
            else:
                for v in target_vars:
                    val = sympy.integrate(obj, v)
                    if isinstance(val, sympy.Integral):
                        result.integration_status = "unsupported"
                        result.error_stage = "computation"
                        result.error_message = (
                            f"No elementary antiderivative found with respect to {v.name}"
                        )
                        return result
                    result.integrals[v.name] = str(val)
            result.integration_status = "success"
            result.computation_supported = True
            result.computation_success = True
            return result
        except Exception as exc:
            result.integration_status = "failed"
            result.error_stage = "computation"
            result.error_message = f"Integration error: {exc}"
            return result

    def solve_equation(
        self, latex_str: str, variable: str | None = None
    ) -> SymPyResult:
        valid, obj, _, err_stage, err_msg = self._parse_latex_safe(latex_str)
        if not valid or obj is None:
            return self._base_failed_result(
                latex_str, valid, False, err_stage, err_msg
            )
        result = self._new_parsed_result(latex_str, obj)
        if isinstance(obj, sympy.MatrixBase):
            result.solving_status = "unsupported"
            result.error_stage = "computation"
            result.error_message = "Equation solving is not supported for Matrix"
            return result

        if isinstance(obj, sympy.Ne):
            result.solving_status = "unsupported"
            result.error_stage = "computation"
            result.error_message = "Solving '!=' relations is not supported"
            return result

        try:
            target_vars = self._select_variables(obj, variable)
            if not target_vars:
                result.solving_status = "unsupported"
                result.error_stage = "computation"
                result.error_message = "No free variable to solve for"
                return result

            solved_any = False
            last_err: str | None = None
            for v in target_vars:
                try:
                    sol = sympy.solve(obj, v)
                    result.solutions[v.name] = str(sol)
                    solved_any = True
                except Exception as exc:
                    last_err = str(exc)

            if not solved_any:
                result.solving_status = "failed"
                result.computation_supported = False
                result.computation_success = False
                result.error_stage = "computation"
                result.error_message = last_err or "Equation could not be solved"
                return result

            result.solving_status = "success"
            result.computation_supported = True
            result.computation_success = True
            return result
        except Exception as exc:
            result.solving_status = "failed"
            result.computation_supported = False
            result.computation_success = False
            result.error_stage = "computation"
            result.error_message = f"Equation solve error: {exc}"
            return result
