from __future__ import annotations

import re

from src.structure.expression_tree import (
    ExprNode,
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

_VALID_LATEX_COMMANDS: set[str] = {
    "frac",
    "sqrt",
    "int",
    "sum",
    "lim",
    "sin",
    "cos",
    "tan",
    "ln",
    "log",
    "exp",
    "alpha",
    "beta",
    "gamma",
    "theta",
    "lambda",
    "omega",
    "pi",
    "mu",
    "sigma",
    "Delta",
    "partial",
    "nabla",
    "times",
    "div",
    "cdot",
    "pm",
    "mp",
    "neq",
    "leq",
    "geq",
    "infty",
    "rightarrow",
    "leftarrow",
    "to",
    "lt",
    "gt",
    "left",
    "right",
    "begin",
    "end",
    "ldots",
    "cdots",
    "vdots",
    "ddots",
    "text",
    "mathrm",
}

_MATRIX_ENV_BY_DELIMS: dict[tuple[str, str], str] = {
    ("[", "]"): "bmatrix",
    ("(", ")"): "pmatrix",
    ("|", "|"): "vmatrix",
    ("{", "}"): "Bmatrix",
}


def _needs_space_between(left: str, right: str) -> bool:
    if not left or not right:
        return False
    if re.search(r"\\[A-Za-z]+$", left) and re.match(r"^[A-Za-z]", right):
        return True
    if re.search(r"\\[A-Za-z]+$", left) and re.match(r"^[0-9]", right):
        return True
    return False


def _join_latex_tokens(parts: list[str]) -> str:
    cleaned = [p for p in parts if p != ""]
    if not cleaned:
        return ""
    out = cleaned[0]
    for nxt in cleaned[1:]:
        if _needs_space_between(out, nxt):
            out += " " + nxt
        else:
            out += nxt
    return out


def generate_latex(tree: ExprNode | None) -> str:
    if tree is None:
        return ""

    if isinstance(tree, SymbolNode):
        return str(tree.label).strip()

    if isinstance(tree, SequenceNode):
        parts = [generate_latex(item) for item in tree.items]
        return _join_latex_tokens(parts)

    if isinstance(tree, FractionNode):
        num = generate_latex(tree.numerator)
        den = generate_latex(tree.denominator)
        return f"\\frac{{{num}}}{{{den}}}"

    if isinstance(tree, SuperscriptNode):
        base = generate_latex(tree.base)
        sup = generate_latex(tree.superscript)
        return f"{base}^{{{sup}}}"

    if isinstance(tree, SubscriptNode):
        base = generate_latex(tree.base)
        sub = generate_latex(tree.subscript)
        return f"{base}_{{{sub}}}"

    if isinstance(tree, SubSupNode):
        base = generate_latex(tree.base)
        out = base
        if tree.subscript is not None:
            sub = generate_latex(tree.subscript)
            if sub != "":
                out += f"_{{{sub}}}"
        if tree.superscript is not None:
            sup = generate_latex(tree.superscript)
            if sup != "":
                out += f"^{{{sup}}}"
        return out

    if isinstance(tree, SquareRootNode):
        rad = generate_latex(tree.radicand)
        if tree.index is not None:
            idx = generate_latex(tree.index)
            if idx != "":
                return f"\\sqrt[{idx}]{{{rad}}}"
        return f"\\sqrt{{{rad}}}"

    if isinstance(tree, IntegralNode):
        out = "\\int"
        if tree.lower is not None:
            low = generate_latex(tree.lower)
            if low != "":
                out += f"_{{{low}}}"
        if tree.upper is not None:
            up = generate_latex(tree.upper)
            if up != "":
                out += f"^{{{up}}}"
        if tree.integrand is not None:
            body = generate_latex(tree.integrand)
            if body != "":
                out = _join_latex_tokens([out, body])
        return out

    if isinstance(tree, SummationNode):
        out = "\\sum"
        if tree.lower is not None:
            low = generate_latex(tree.lower)
            if low != "":
                out += f"_{{{low}}}"
        if tree.upper is not None:
            up = generate_latex(tree.upper)
            if up != "":
                out += f"^{{{up}}}"
        if tree.body is not None:
            body = generate_latex(tree.body)
            if body != "":
                out = _join_latex_tokens([out, body])
        return out

    if isinstance(tree, LimitNode):
        out = "\\lim"
        if tree.target is not None:
            tgt = generate_latex(tree.target)
            if tgt != "":
                out += f"_{{{tgt}}}"
        if tree.body is not None:
            body = generate_latex(tree.body)
            if body != "":
                out = _join_latex_tokens([out, body])
        return out

    if isinstance(tree, GroupNode):
        inner = generate_latex(tree.inner)
        if tree.left_delim == "|" and tree.right_delim == "|":
            return f"\\left| {inner} \\right|"
        return f"{tree.left_delim}{inner}{tree.right_delim}"

    if isinstance(tree, MatrixNode):
        env = _MATRIX_ENV_BY_DELIMS.get(
            (tree.left_delim, tree.right_delim), "bmatrix"
        )
        row_strs = []
        for row in tree.rows:
            cell_strs = [generate_latex(cell) for cell in row]
            row_strs.append(" & ".join(cell_strs))
        body = " \\\\ ".join(row_strs)
        return f"\\begin{{{env}}} {body} \\end{{{env}}}"

    raise TypeError(f"Unsupported ExprNode subclass: {type(tree)!r}")


def _read_braced_group(s: str, pos: int) -> tuple[str | None, int]:
    n = len(s)
    while pos < n and s[pos].isspace():
        pos += 1
    if pos >= n or s[pos] != "{":
        return None, pos
    depth = 0
    start = pos + 1
    i = pos
    while i < n:
        ch = s[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start:i], i + 1
        i += 1
    return None, pos


def _read_single_token_or_group(s: str, pos: int) -> tuple[str | None, int, bool]:
    n = len(s)
    while pos < n and s[pos].isspace():
        pos += 1
    if pos >= n:
        return None, pos, False
    if s[pos] == "{":
        inner, nxt = _read_braced_group(s, pos)
        return inner, nxt, True
    if s[pos] == "\\":
        m = re.match(r"\\([A-Za-z]+|.)", s[pos:])
        if m:
            tok = m.group(0)
            return tok, pos + len(tok), False
    return s[pos], pos + 1, False


def validate_latex_syntax(latex: str) -> tuple[bool, str | None]:
    if not isinstance(latex, str) or not latex.strip():
        return False, "Empty LaTeX expression"

    s = latex.strip()

    depth = 0
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s) and s[i + 1] in "{}":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False, "Unbalanced braces: unexpected '}'"
        i += 1
    if depth != 0:
        return False, f"Unbalanced braces: {depth} unclosed '{{'"

    for m in re.finditer(r"\\([A-Za-z]+)", s):
        cmd = m.group(1)
        if cmd not in _VALID_LATEX_COMMANDS:
            return False, f"Unknown or unsupported LaTeX command '\\{cmd}'"

    left_right_tokens = re.findall(r"\\(left|right)\b", s)
    lr_depth = 0
    for tok in left_right_tokens:
        if tok == "left":
            lr_depth += 1
        else:
            lr_depth -= 1
            if lr_depth < 0:
                return False, "Unmatched \\right delimiter"
    if lr_depth != 0:
        return False, "Unmatched \\left delimiter"

    for m in re.finditer(r"\\(left|right)\b", s):
        rest = s[m.end() :].lstrip()
        if not rest or rest[0] in "{}":
            return False, f"Missing delimiter after \\{m.group(1)}"

    env_stack: list[str] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]*)\}", s):
        kind, env = m.group(1), m.group(2).strip()
        if not env:
            return False, f"Empty environment name in \\{kind}{{}}"
        if kind == "begin":
            env_stack.append(env)
        else:
            if not env_stack or env_stack[-1] != env:
                return False, f"Mismatched \\end{{{env}}}"
            env_stack.pop()
    if env_stack:
        return False, f"Unclosed environment \\begin{{{env_stack[-1]}}}"

    for m in re.finditer(r"\\frac(?![A-Za-z])", s):
        pos = m.end()
        arg1, pos1, _ = _read_single_token_or_group(s, pos)
        if arg1 is None or not arg1.strip():
            return False, "Missing or empty numerator in \\frac"
        arg2, _, _ = _read_single_token_or_group(s, pos1)
        if arg2 is None or not arg2.strip():
            return False, "Missing or empty denominator in \\frac"

    for m in re.finditer(r"\\sqrt(?![A-Za-z])", s):
        pos = m.end()
        while pos < len(s) and s[pos].isspace():
            pos += 1
        if pos < len(s) and s[pos] == "[":
            close_idx = s.find("]", pos + 1)
            if close_idx == -1:
                return False, "Unclosed optional index '[' in \\sqrt"
            pos = close_idx + 1
        arg, _, _ = _read_single_token_or_group(s, pos)
        if arg is None or not arg.strip():
            return False, "Missing or empty radicand in \\sqrt"

    for m in re.finditer(r"[\^_]", s):
        pos = m.end()
        arg, _, _ = _read_single_token_or_group(s, pos)
        if arg is None or not arg.strip():
            return False, f"Missing or empty argument after '{m.group(0)}'"

    if re.search(r"(?:\\(?:times|div|neq|leq|geq|rightarrow|to|lt|gt)|[+\-=<>])\s*$", s):
        return False, "Incomplete expression: dangling trailing operator"
    if re.match(r"^\s*(?:\\(?:times|div|neq|leq|geq|rightarrow|to|lt|gt)|[=<>])", s):
        return False, "Incomplete expression: unexpected leading operator"

    return True, None


def _canonicalize_scripts_and_macros(s: str) -> str:
    out: list[str] = []
    i = 0
    n = len(s)

    while i < n:
        if s.startswith("\\frac", i) and (
            i + 5 == n or not s[i + 5].isalpha()
        ):
            num, nxt1, _ = _read_single_token_or_group(s, i + 5)
            den, nxt2, _ = _read_single_token_or_group(s, nxt1)
            if num is not None and den is not None:
                c_num = _canonicalize_scripts_and_macros(num)
                c_den = _canonicalize_scripts_and_macros(den)
                out.append(f"\\frac{{{c_num}}}{{{c_den}}}")
                i = nxt2
                continue

        if s.startswith("\\sqrt", i) and (
            i + 5 == n or not s[i + 5].isalpha()
        ):
            pos = i + 5
            while pos < n and s[pos].isspace():
                pos += 1
            opt = ""
            if pos < n and s[pos] == "[":
                end_b = s.find("]", pos + 1)
                if end_b != -1:
                    opt = f"[{_canonicalize_scripts_and_macros(s[pos + 1 : end_b])}]"
                    pos = end_b + 1
            rad, nxt, _ = _read_single_token_or_group(s, pos)
            if rad is not None:
                c_rad = _canonicalize_scripts_and_macros(rad)
                out.append(f"\\sqrt{opt}{{{c_rad}}}")
                i = nxt
                continue

        if s[i] in ("^", "_"):
            sub_val: str | None = None
            sup_val: str | None = None
            pos = i
            while pos < n and s[pos] in ("^", "_"):
                kind = s[pos]
                arg, nxt, _ = _read_single_token_or_group(s, pos + 1)
                if arg is None:
                    break
                c_arg = _canonicalize_scripts_and_macros(arg)
                if kind == "_" and sub_val is None:
                    sub_val = c_arg
                elif kind == "^" and sup_val is None:
                    sup_val = c_arg
                else:
                    if sub_val is not None:
                        out.append(f"_{{{sub_val}}}")
                        sub_val = None
                    if sup_val is not None:
                        out.append(f"^{{{sup_val}}}")
                        sup_val = None
                    if kind == "_":
                        sub_val = c_arg
                    else:
                        sup_val = c_arg
                pos = nxt
                while pos < n and s[pos].isspace() and pos + 1 < n and s[pos + 1] in ("^", "_"):
                    pos += 1
            if sub_val is not None:
                out.append(f"_{{{sub_val}}}")
            if sup_val is not None:
                out.append(f"^{{{sup_val}}}")
            if pos > i:
                i = pos
                continue

        out.append(s[i])
        i += 1

    return "".join(out)


def normalize_latex_for_eval(latex: str) -> str:
    if not latex:
        return ""
    s = latex.strip()

    s = re.sub(r"\\lt(?![A-Za-z])", "<", s)
    s = re.sub(r"\\gt(?![A-Za-z])", ">", s)
    s = re.sub(r"\\to(?![A-Za-z])", r"\\rightarrow", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = s.replace("COMMA", ",")

    s = re.sub(r"\\left\s*\(", "(", s)
    s = re.sub(r"\\right\s*\)", ")", s)
    s = re.sub(r"\\left\s*\[", "[", s)
    s = re.sub(r"\\right\s*\]", "]", s)
    s = re.sub(r"\\left\s*\|", "|", s)
    s = re.sub(r"\\right\s*\|", "|", s)

    s = re.sub(r"\s+", " ", s)
    s = _canonicalize_scripts_and_macros(s)
    s = re.sub(
        r"(\\(?:sin|cos|tan|ln|log)(?:\^\{[^}]+\})?)\s*\{((?:[^{}+=\-<>]|\{[^{}+=\-<>]*\})+)\}",
        r"\1 \2",
        s,
    )

    tokens = re.findall(r"\\[A-Za-z]+|\\.|[^\s\\]", s)
    if not tokens:
        return ""
    res = tokens[0]
    for tok in tokens[1:]:
        if re.search(r"\\[A-Za-z]+$", res) and re.match(r"^[A-Za-z0-9]", tok):
            res += " " + tok
        else:
            res += tok
    return res


def convert_tree_to_latex(tree: ExprNode | None) -> dict[str, object]:
    latex = generate_latex(tree)
    is_valid, err = validate_latex_syntax(latex)
    normalized = normalize_latex_for_eval(latex)
    return {
        "latex": latex,
        "is_valid": is_valid,
        "validation_error": err,
        "normalized_latex": normalized,
    }
