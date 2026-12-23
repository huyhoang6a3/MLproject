from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

BBox = tuple[float, float, float, float]


def _serialize_bbox(bbox: BBox | None) -> list[float] | None:
    if bbox is None:
        return None
    return [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])]


def _indent_str(indent: int) -> str:
    return "  " * indent


class ExprNode:

    node_type: str = "ExprNode"

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    def pretty_tree(self, indent: int = 0) -> str:
        raise NotImplementedError


@dataclass
class SymbolNode(ExprNode):

    label: str
    bbox: BBox | None = None
    confidence: float = 1.0
    node_type: str = field(default="Symbol", init=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.node_type,
            "label": self.label,
            "bbox": _serialize_bbox(self.bbox),
            "confidence": float(self.confidence),
        }

    def pretty_tree(self, indent: int = 0) -> str:
        pad = _indent_str(indent)
        return f"{pad}Symbol({self.label!r}, conf={self.confidence:.3f})"


@dataclass
class SequenceNode(ExprNode):

    items: list[ExprNode] = field(default_factory=list)
    node_type: str = field(default="Sequence", init=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.node_type,
            "items": [item.to_dict() for item in self.items],
        }

    def pretty_tree(self, indent: int = 0) -> str:
        pad = _indent_str(indent)
        if not self.items:
            return f"{pad}Sequence[]"
        lines = [f"{pad}Sequence("]
        for item in self.items:
            lines.append(item.pretty_tree(indent + 1))
        lines.append(f"{pad})")
        return "\n".join(lines)


@dataclass
class FractionNode(ExprNode):

    numerator: ExprNode
    denominator: ExprNode
    bar_bbox: BBox | None = None
    node_type: str = field(default="Fraction", init=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.node_type,
            "numerator": self.numerator.to_dict(),
            "denominator": self.denominator.to_dict(),
            "bar_bbox": _serialize_bbox(self.bar_bbox),
        }

    def pretty_tree(self, indent: int = 0) -> str:
        pad = _indent_str(indent)
        c_pad = _indent_str(indent + 1)
        return "\n".join(
            [
                f"{pad}Fraction(",
                f"{c_pad}numerator:",
                self.numerator.pretty_tree(indent + 2),
                f"{c_pad}denominator:",
                self.denominator.pretty_tree(indent + 2),
                f"{pad})",
            ]
        )


@dataclass
class SuperscriptNode(ExprNode):

    base: ExprNode
    superscript: ExprNode
    node_type: str = field(default="Superscript", init=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.node_type,
            "base": self.base.to_dict(),
            "superscript": self.superscript.to_dict(),
        }

    def pretty_tree(self, indent: int = 0) -> str:
        pad = _indent_str(indent)
        c_pad = _indent_str(indent + 1)
        return "\n".join(
            [
                f"{pad}Superscript(",
                f"{c_pad}base:",
                self.base.pretty_tree(indent + 2),
                f"{c_pad}superscript:",
                self.superscript.pretty_tree(indent + 2),
                f"{pad})",
            ]
        )


@dataclass
class SubscriptNode(ExprNode):

    base: ExprNode
    subscript: ExprNode
    node_type: str = field(default="Subscript", init=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.node_type,
            "base": self.base.to_dict(),
            "subscript": self.subscript.to_dict(),
        }

    def pretty_tree(self, indent: int = 0) -> str:
        pad = _indent_str(indent)
        c_pad = _indent_str(indent + 1)
        return "\n".join(
            [
                f"{pad}Subscript(",
                f"{c_pad}base:",
                self.base.pretty_tree(indent + 2),
                f"{c_pad}subscript:",
                self.subscript.pretty_tree(indent + 2),
                f"{pad})",
            ]
        )


@dataclass
class SubSupNode(ExprNode):

    base: ExprNode
    subscript: ExprNode | None = None
    superscript: ExprNode | None = None
    node_type: str = field(default="SubSup", init=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.node_type,
            "base": self.base.to_dict(),
            "subscript": self.subscript.to_dict() if self.subscript is not None else None,
            "superscript": (
                self.superscript.to_dict() if self.superscript is not None else None
            ),
        }

    def pretty_tree(self, indent: int = 0) -> str:
        pad = _indent_str(indent)
        c_pad = _indent_str(indent + 1)
        lines = [f"{pad}SubSup(", f"{c_pad}base:", self.base.pretty_tree(indent + 2)]
        if self.subscript is not None:
            lines.append(f"{c_pad}subscript:")
            lines.append(self.subscript.pretty_tree(indent + 2))
        if self.superscript is not None:
            lines.append(f"{c_pad}superscript:")
            lines.append(self.superscript.pretty_tree(indent + 2))
        lines.append(f"{pad})")
        return "\n".join(lines)


@dataclass
class SquareRootNode(ExprNode):

    radicand: ExprNode
    index: ExprNode | None = None
    radical_bbox: BBox | None = None
    node_type: str = field(default="SquareRoot", init=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.node_type,
            "radicand": self.radicand.to_dict(),
            "index": self.index.to_dict() if self.index is not None else None,
            "radical_bbox": _serialize_bbox(self.radical_bbox),
        }

    def pretty_tree(self, indent: int = 0) -> str:
        pad = _indent_str(indent)
        c_pad = _indent_str(indent + 1)
        lines = [f"{pad}SquareRoot("]
        if self.index is not None:
            lines.append(f"{c_pad}index:")
            lines.append(self.index.pretty_tree(indent + 2))
        lines.append(f"{c_pad}radicand:")
        lines.append(self.radicand.pretty_tree(indent + 2))
        lines.append(f"{pad})")
        return "\n".join(lines)


@dataclass
class IntegralNode(ExprNode):

    lower: ExprNode | None = None
    upper: ExprNode | None = None
    integrand: ExprNode | None = None
    symbol_bbox: BBox | None = None
    node_type: str = field(default="Integral", init=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.node_type,
            "lower": self.lower.to_dict() if self.lower is not None else None,
            "upper": self.upper.to_dict() if self.upper is not None else None,
            "integrand": self.integrand.to_dict() if self.integrand is not None else None,
            "symbol_bbox": _serialize_bbox(self.symbol_bbox),
        }

    def pretty_tree(self, indent: int = 0) -> str:
        pad = _indent_str(indent)
        c_pad = _indent_str(indent + 1)
        lines = [f"{pad}Integral("]
        if self.lower is not None:
            lines.append(f"{c_pad}lower:")
            lines.append(self.lower.pretty_tree(indent + 2))
        if self.upper is not None:
            lines.append(f"{c_pad}upper:")
            lines.append(self.upper.pretty_tree(indent + 2))
        if self.integrand is not None:
            lines.append(f"{c_pad}integrand:")
            lines.append(self.integrand.pretty_tree(indent + 2))
        lines.append(f"{pad})")
        return "\n".join(lines)


@dataclass
class SummationNode(ExprNode):

    lower: ExprNode | None = None
    upper: ExprNode | None = None
    body: ExprNode | None = None
    symbol_bbox: BBox | None = None
    node_type: str = field(default="Summation", init=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.node_type,
            "lower": self.lower.to_dict() if self.lower is not None else None,
            "upper": self.upper.to_dict() if self.upper is not None else None,
            "body": self.body.to_dict() if self.body is not None else None,
            "symbol_bbox": _serialize_bbox(self.symbol_bbox),
        }

    def pretty_tree(self, indent: int = 0) -> str:
        pad = _indent_str(indent)
        c_pad = _indent_str(indent + 1)
        lines = [f"{pad}Summation("]
        if self.lower is not None:
            lines.append(f"{c_pad}lower:")
            lines.append(self.lower.pretty_tree(indent + 2))
        if self.upper is not None:
            lines.append(f"{c_pad}upper:")
            lines.append(self.upper.pretty_tree(indent + 2))
        if self.body is not None:
            lines.append(f"{c_pad}body:")
            lines.append(self.body.pretty_tree(indent + 2))
        lines.append(f"{pad})")
        return "\n".join(lines)


@dataclass
class LimitNode(ExprNode):

    target: ExprNode | None = None
    body: ExprNode | None = None
    symbol_bbox: BBox | None = None
    node_type: str = field(default="Limit", init=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.node_type,
            "target": self.target.to_dict() if self.target is not None else None,
            "body": self.body.to_dict() if self.body is not None else None,
            "symbol_bbox": _serialize_bbox(self.symbol_bbox),
        }

    def pretty_tree(self, indent: int = 0) -> str:
        pad = _indent_str(indent)
        c_pad = _indent_str(indent + 1)
        lines = [f"{pad}Limit("]
        if self.target is not None:
            lines.append(f"{c_pad}target:")
            lines.append(self.target.pretty_tree(indent + 2))
        if self.body is not None:
            lines.append(f"{c_pad}body:")
            lines.append(self.body.pretty_tree(indent + 2))
        lines.append(f"{pad})")
        return "\n".join(lines)


@dataclass
class GroupNode(ExprNode):

    left_delim: str
    inner: ExprNode
    right_delim: str
    node_type: str = field(default="Group", init=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.node_type,
            "left_delim": self.left_delim,
            "inner": self.inner.to_dict(),
            "right_delim": self.right_delim,
        }

    def pretty_tree(self, indent: int = 0) -> str:
        pad = _indent_str(indent)
        return "\n".join(
            [
                f"{pad}Group({self.left_delim!r} ... {self.right_delim!r}:",
                self.inner.pretty_tree(indent + 1),
                f"{pad})",
            ]
        )


@dataclass
class MatrixNode(ExprNode):

    rows: list[list[ExprNode]]
    left_delim: str = "["
    right_delim: str = "]"
    node_type: str = field(default="Matrix", init=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.node_type,
            "left_delim": self.left_delim,
            "right_delim": self.right_delim,
            "rows": [[cell.to_dict() for cell in row] for row in self.rows],
        }

    def pretty_tree(self, indent: int = 0) -> str:
        pad = _indent_str(indent)
        r_pad = _indent_str(indent + 1)
        c_pad = _indent_str(indent + 2)
        lines = [f"{pad}Matrix({self.left_delim!r} ... {self.right_delim!r}:"]
        for r_idx, row in enumerate(self.rows):
            lines.append(f"{r_pad}row[{r_idx}]:")
            for cell in row:
                lines.append(cell.pretty_tree(indent + 2))
                if not cell.pretty_tree(0):
                    lines.append(f"{c_pad}<empty>")
        lines.append(f"{pad})")
        return "\n".join(lines)
