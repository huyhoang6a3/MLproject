from __future__ import annotations

from dataclasses import dataclass, field
from statistics import median
from typing import Any, Sequence

from src.structure.expression_tree import (
    BBox,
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

_LABEL_ALIASES: dict[str, str] = {
    r"\lt": "<",
    r"\gt": ">",
    r"\to": r"\rightarrow",
    r"\sqrt{}": r"\sqrt",
    "COMMA": ",",
}

_RELATION_LABELS = {"=", r"\neq", r"\leq", r"\geq", r"\rightarrow", "<", ">"}
_BINARY_OP_LABELS = {"+", "-", r"\times", r"\div", ",", "="} | _RELATION_LABELS
_DESCENDER_LABELS = {"y", "f", r"\beta", "p", "q", "g", "j"}
_ASCENDER_LABELS = {"d", "t", r"\lambda"}
_MATCHING_DELIMS: dict[str, str] = {"(": ")", "[": "]", "|": "|"}
_OPEN_DELIMS = set(_MATCHING_DELIMS.keys())
_CLOSE_DELIMS = set(_MATCHING_DELIMS.values())

_AMBIGUITY_PAIRS: dict[str, str] = {
    r"\partial": "2",
    "2": r"\partial",
    r"\sum": "E",
    "E": r"\sum",
    r"\times": "x",
    "x": r"\times",
    r"\int": "f",
    "f": r"\int",
}


def _normalize_label(raw: str) -> str:
    s = str(raw).strip()
    return _LABEL_ALIASES.get(s, s)


def _extract_bbox_xywh(sym: Any) -> BBox:
    if isinstance(sym, dict):
        if "bbox" in sym and sym["bbox"] is not None:
            x, y, w, h = sym["bbox"]
            return (float(x), float(y), max(float(w), 1e-3), max(float(h), 1e-3))
        if "bbox_xywh" in sym and sym["bbox_xywh"] is not None:
            x, y, w, h = sym["bbox_xywh"]
            return (float(x), float(y), max(float(w), 1e-3), max(float(h), 1e-3))
        if "bbox_xyxy" in sym and sym["bbox_xyxy"] is not None:
            x0, y0, x1, y1 = sym["bbox_xyxy"]
            return (
                float(x0),
                float(y0),
                max(float(x1) - float(x0), 1e-3),
                max(float(y1) - float(y0), 1e-3),
            )
        if all(k in sym for k in ("x0", "y0", "x1", "y1")):
            x0, y0, x1, y1 = (
                float(sym["x0"]),
                float(sym["y0"]),
                float(sym["x1"]),
                float(sym["y1"]),
            )
            return (x0, y0, max(x1 - x0, 1e-3), max(y1 - y0, 1e-3))
        raise ValueError(f"Symbol dict missing bounding box fields: {sym}")

    if hasattr(sym, "bbox") and getattr(sym, "bbox") is not None:
        x, y, w, h = getattr(sym, "bbox")
        return (float(x), float(y), max(float(w), 1e-3), max(float(h), 1e-3))
    if hasattr(sym, "bbox_xywh") and getattr(sym, "bbox_xywh") is not None:
        x, y, w, h = getattr(sym, "bbox_xywh")
        return (float(x), float(y), max(float(w), 1e-3), max(float(h), 1e-3))
    raise ValueError(f"Unsupported symbol object without bbox: {sym!r}")


@dataclass
class _Item:

    uid: int
    label: str
    x: float
    y: float
    w: float
    h: float
    confidence: float = 1.0
    top_k: list[tuple[str, float]] = field(default_factory=list)
    node: ExprNode | None = None
    right_anchor: BBox | None = None
    is_composite: bool = False

    @property
    def x0(self) -> float:
        return self.x

    @property
    def y0(self) -> float:
        return self.y

    @property
    def x1(self) -> float:
        return self.x + self.w

    @property
    def y1(self) -> float:
        return self.y + self.h

    @property
    def cx(self) -> float:
        return self.x + 0.5 * self.w

    @property
    def cy(self) -> float:
        return self.y + 0.5 * self.h

    @property
    def bbox_xywh(self) -> BBox:
        return (self.x, self.y, self.w, self.h)

    @property
    def eff_cy(self) -> float:
        if self.is_composite:
            return self.cy
        if self.label in _DESCENDER_LABELS:
            return self.y0 + 0.34 * self.h
        if self.label in _ASCENDER_LABELS:
            return self.y0 + 0.62 * self.h
        return self.cy

    def to_node(self) -> ExprNode:
        if self.node is not None:
            return self.node
        return SymbolNode(
            label=self.label,
            bbox=self.bbox_xywh,
            confidence=self.confidence,
        )


def _union_bbox(items: Sequence[_Item]) -> BBox:
    x0 = min(it.x0 for it in items)
    y0 = min(it.y0 for it in items)
    x1 = max(it.x1 for it in items)
    y1 = max(it.y1 for it in items)
    return (x0, y0, max(x1 - x0, 1e-3), max(y1 - y0, 1e-3))


class SpatialAnalyzer:

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = dict(config or {})
        self.ambiguity_conf_threshold = float(
            self.config.get("ambiguity_conf_threshold", 0.85)
        )

    def reconstruct(
        self, symbols: Sequence[Any]
    ) -> tuple[ExprNode, list[dict[str, Any]]]:
        if not symbols:
            return SequenceNode([]), []

        items: list[_Item] = []
        for idx, raw_sym in enumerate(symbols):
            if isinstance(raw_sym, dict):
                raw_label = raw_sym["label"]
                conf = float(raw_sym.get("confidence", 1.0))
                raw_top_k = raw_sym.get("top_k") or []
            else:
                raw_label = getattr(raw_sym, "label")
                conf = float(getattr(raw_sym, "confidence", 1.0))
                raw_top_k = getattr(raw_sym, "top_k", None) or []

            x, y, w, h = _extract_bbox_xywh(raw_sym)
            top_k = [(_normalize_label(lbl), float(sc)) for lbl, sc in raw_top_k]
            items.append(
                _Item(
                    uid=idx,
                    label=_normalize_label(raw_label),
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    confidence=conf,
                    top_k=top_k,
                )
            )

        resolved_log = self._resolve_ambiguities(items)
        tree = self._parse_items(items)
        return tree, resolved_log

    def analyze(self, symbols: Sequence[Any]) -> dict[str, Any]:
        tree, resolved_log = self.reconstruct(symbols)

        resolved_indices = {entry["symbol_index"]: entry for entry in resolved_log}
        unresolved_or_ambiguous: list[dict[str, Any]] = []
        for entry in resolved_log:
            e = dict(entry)
            e["status"] = "resolved"
            unresolved_or_ambiguous.append(e)

        for idx, raw_sym in enumerate(symbols):
            if idx in resolved_indices:
                continue
            if isinstance(raw_sym, dict):
                lbl = _normalize_label(raw_sym["label"])
                conf = float(raw_sym.get("confidence", 1.0))
                top_k = raw_sym.get("top_k") or []
            else:
                lbl = _normalize_label(getattr(raw_sym, "label"))
                conf = float(getattr(raw_sym, "confidence", 1.0))
                top_k = getattr(raw_sym, "top_k", None) or []
            if lbl in _AMBIGUITY_PAIRS and conf < self.ambiguity_conf_threshold:
                unresolved_or_ambiguous.append(
                    {
                        "symbol_index": idx,
                        "bbox": list(_extract_bbox_xywh(raw_sym)),
                        "original_label": lbl,
                        "resolved_label": lbl,
                        "original_confidence": conf,
                        "top_k": [[_normalize_label(k), float(v)] for k, v in top_k],
                        "status": "ambiguous_unadjusted",
                    }
                )

        meta = self._collect_tree_metadata(tree, symbol_count=len(symbols))
        return {
            "expression_tree": tree,
            "spatial_metadata": meta,
            "unresolved_or_ambiguous": unresolved_or_ambiguous,
        }

    def _collect_tree_metadata(
        self, tree: ExprNode, symbol_count: int
    ) -> dict[str, Any]:
        counts: dict[str, int] = {
            "total_nodes": 0,
            "max_depth": 0,
            "fractions": 0,
            "nested_fractions": 0,
            "superscripts": 0,
            "subscripts": 0,
            "sub_sups": 0,
            "radicals": 0,
            "integrals": 0,
            "summations": 0,
            "limits": 0,
            "groups": 0,
            "matrices": 0,
        }

        def _walk(node: ExprNode | None, depth: int, in_fraction: bool) -> None:
            if node is None:
                return
            counts["total_nodes"] += 1
            if depth > counts["max_depth"]:
                counts["max_depth"] = depth

            if isinstance(node, SequenceNode):
                for ch in node.items:
                    _walk(ch, depth + 1, in_fraction)
            elif isinstance(node, FractionNode):
                counts["fractions"] += 1
                if in_fraction:
                    counts["nested_fractions"] += 1
                _walk(node.numerator, depth + 1, True)
                _walk(node.denominator, depth + 1, True)
            elif isinstance(node, SuperscriptNode):
                counts["superscripts"] += 1
                _walk(node.base, depth + 1, in_fraction)
                _walk(node.superscript, depth + 1, in_fraction)
            elif isinstance(node, SubscriptNode):
                counts["subscripts"] += 1
                _walk(node.base, depth + 1, in_fraction)
                _walk(node.subscript, depth + 1, in_fraction)
            elif isinstance(node, SubSupNode):
                counts["sub_sups"] += 1
                _walk(node.base, depth + 1, in_fraction)
                _walk(node.subscript, depth + 1, in_fraction)
                _walk(node.superscript, depth + 1, in_fraction)
            elif isinstance(node, SquareRootNode):
                counts["radicals"] += 1
                _walk(node.index, depth + 1, in_fraction)
                _walk(node.radicand, depth + 1, in_fraction)
            elif isinstance(node, IntegralNode):
                counts["integrals"] += 1
                _walk(node.lower, depth + 1, in_fraction)
                _walk(node.upper, depth + 1, in_fraction)
                _walk(node.integrand, depth + 1, in_fraction)
            elif isinstance(node, SummationNode):
                counts["summations"] += 1
                _walk(node.lower, depth + 1, in_fraction)
                _walk(node.upper, depth + 1, in_fraction)
                _walk(node.body, depth + 1, in_fraction)
            elif isinstance(node, LimitNode):
                counts["limits"] += 1
                _walk(node.target, depth + 1, in_fraction)
                _walk(node.body, depth + 1, in_fraction)
            elif isinstance(node, GroupNode):
                counts["groups"] += 1
                _walk(node.inner, depth + 1, in_fraction)
            elif isinstance(node, MatrixNode):
                counts["matrices"] += 1
                for row in node.rows:
                    for cell in row:
                        _walk(cell, depth + 1, in_fraction)

        _walk(tree, depth=1, in_fraction=False)
        detected_relations = [
            k
            for k in (
                "fractions",
                "nested_fractions",
                "superscripts",
                "subscripts",
                "sub_sups",
                "radicals",
                "integrals",
                "summations",
                "limits",
                "groups",
                "matrices",
            )
            if counts[k] > 0
        ]
        return {
            "symbol_count": int(symbol_count),
            **counts,
            "detected_relations": detected_relations,
        }

    def _resolve_ambiguities(self, items: list[_Item]) -> list[dict[str, Any]]:
        log: list[dict[str, Any]] = []
        if len(items) < 2:
            return log

        sorted_items = sorted(items, key=lambda it: (it.x0, it.y0))
        med_h = max(median(it.h for it in items), 10.0)

        for idx, it in enumerate(sorted_items):
            if it.label not in _AMBIGUITY_PAIRS:
                continue
            if it.confidence >= self.ambiguity_conf_threshold:
                continue

            alt_label = _AMBIGUITY_PAIRS[it.label]
            top_k_map = dict(it.top_k)
            if top_k_map and alt_label not in top_k_map and it.confidence >= 0.65:
                continue
            if top_k_map and alt_label in top_k_map and top_k_map[alt_label] < 0.08:
                continue

            new_label: str | None = None
            reason: str = ""

            if it.label in (r"\sum", "E"):
                new_label, reason = self._disambiguate_sum_vs_E(
                    it, sorted_items, med_h
                )
            elif it.label in (r"\int", "f"):
                new_label, reason = self._disambiguate_int_vs_f(
                    it, idx, sorted_items, med_h
                )
            elif it.label in (r"\times", "x"):
                new_label, reason = self._disambiguate_times_vs_x(
                    it, idx, sorted_items, med_h
                )
            elif it.label in (r"\partial", "2"):
                new_label, reason = self._disambiguate_partial_vs_2(
                    it, idx, sorted_items, med_h
                )

            if new_label and new_label != it.label:
                log.append(
                    {
                        "symbol_index": it.uid,
                        "bbox": list(it.bbox_xywh),
                        "original_label": it.label,
                        "resolved_label": new_label,
                        "original_confidence": float(it.confidence),
                        "alt_confidence": top_k_map.get(new_label),
                        "reason": reason,
                    }
                )
                it.label = new_label

        return log

    def _has_vertical_limits(
        self, op: _Item, all_items: list[_Item], med_h: float
    ) -> bool:
        h_span = max(op.w, 0.7 * op.h, med_h)
        for other in all_items:
            if other is op:
                continue
            if other.x0 < op.x0 - 0.35 * h_span or other.x0 > op.x1 + 0.65 * h_span:
                continue
            is_above = other.cy < op.y0 + 0.15 * op.h and other.y1 <= op.cy
            is_below = other.cy > op.y1 - 0.15 * op.h and other.y0 >= op.cy
            if is_above or is_below:
                return True
        return False

    def _disambiguate_sum_vs_E(
        self, it: _Item, all_items: list[_Item], med_h: float
    ) -> tuple[str | None, str]:
        has_limits = self._has_vertical_limits(it, all_items, med_h)
        if it.label == "E" and has_limits:
            return r"\sum", "vertical upper/lower bounds detected around symbol"
        if it.label == r"\sum" and not has_limits and it.h <= 1.25 * med_h:
            neighbors = [
                o
                for o in all_items
                if o is not it and abs(o.cy - it.cy) < 0.6 * med_h
            ]
            has_eq_or_plus = any(
                o.label in {"+", "-", "=", r"\frac"} for o in neighbors
            )
            if has_eq_or_plus and it.confidence < 0.75:
                return "E", "no summation bounds and scalar algebraic neighbors"
        return None, ""

    def _disambiguate_int_vs_f(
        self, it: _Item, idx: int, sorted_items: list[_Item], med_h: float
    ) -> tuple[str | None, str]:
        has_limits = self._has_vertical_limits(it, sorted_items, med_h)
        nxt = sorted_items[idx + 1] if idx + 1 < len(sorted_items) else None
        has_diff = False
        for j in range(idx + 1, len(sorted_items) - 1):
            if (
                sorted_items[j].label == "d"
                and abs(sorted_items[j].cy - it.cy) < 0.8 * max(it.h, med_h)
                and sorted_items[j + 1].label in {"x", "y", "z", "t", "u"}
            ):
                has_diff = True
                break

        followed_by_paren = (
            nxt is not None
            and nxt.label == "("
            and abs(nxt.cy - it.cy) < 0.6 * max(it.h, med_h)
        )
        aspect_tall = (it.h / it.w) >= 2.1 and it.h >= 1.25 * med_h

        if it.label == "f" and not followed_by_paren:
            if has_limits or (aspect_tall and has_diff):
                return r"\int", "tall aspect/limits/differential context without f(...)"
        if it.label == r"\int" and not has_limits:
            if followed_by_paren or (not aspect_tall and not has_diff and it.confidence < 0.75):
                return "f", "function-call '(' or compact letter aspect without limits/differential"
        return None, ""

    def _disambiguate_times_vs_x(
        self, it: _Item, idx: int, sorted_items: list[_Item], med_h: float
    ) -> tuple[str | None, str]:
        prev_it = sorted_items[idx - 1] if idx > 0 else None
        next_it = sorted_items[idx + 1] if idx + 1 < len(sorted_items) else None

        def _is_numeric_end(o: _Item | None) -> bool:
            return o is not None and (o.label.isdigit() or o.label == ")")

        def _is_numeric_start(o: _Item | None) -> bool:
            return o is not None and (o.label.isdigit() or o.label == "(")

        has_sup_or_sub = (
            next_it is not None
            and (
                next_it.cy < it.cy - 0.30 * it.h
                or next_it.cy > it.cy + 0.28 * it.h
            )
            and next_it.x0 - it.x1 < 1.2 * med_h
        )
        after_diff_d = (
            prev_it is not None
            and prev_it.label == "d"
            and abs(prev_it.cy - it.cy) < 0.6 * med_h
        )

        if it.label == "x":
            if (
                _is_numeric_end(prev_it)
                and _is_numeric_start(next_it)
                and not has_sup_or_sub
                and not after_diff_d
                and abs(prev_it.cy - it.cy) < 0.5 * med_h
                and abs(next_it.cy - it.cy) < 0.5 * med_h
            ):
                return r"\times", "centered binary operator between numeric operands"
        elif it.label == r"\times":
            if has_sup_or_sub or after_diff_d:
                return "x", "variable context (exponent/subscript or differential dx)"
            if (
                prev_it is not None
                and prev_it.label in {"+", "-", "=", "(", r"\sin", r"\cos"}
                and (next_it is None or next_it.label in {"+", "-", "=", ")", ","})
            ):
                return "x", "standalone variable between operators/delimiters"
        return None, ""

    def _disambiguate_partial_vs_2(
        self, it: _Item, idx: int, sorted_items: list[_Item], med_h: float
    ) -> tuple[str | None, str]:
        prev_it = sorted_items[idx - 1] if idx > 0 else None
        next_it = sorted_items[idx + 1] if idx + 1 < len(sorted_items) else None
        other_partials = [
            o for o in sorted_items if o is not it and o.label == r"\partial"
        ]
        has_frac_bar = any(
            o.label == "-" and o.w > 1.3 * med_h for o in sorted_items
        )
        adjacent_digit = (
            (prev_it is not None and prev_it.label.isdigit() and abs(prev_it.cy - it.cy) < 0.5 * med_h)
            or (next_it is not None and next_it.label.isdigit() and abs(next_it.cy - it.cy) < 0.5 * med_h)
        )

        if it.label == "2":
            if (
                other_partials
                and has_frac_bar
                and not adjacent_digit
                and next_it is not None
                and next_it.label in {"x", "y", "z", "t", "u", "f"}
            ):
                return r"\partial", "paired partial derivative notation in fraction"
        elif it.label == r"\partial":
            if adjacent_digit or (not other_partials and not has_frac_bar and it.confidence < 0.78):
                return "2", "numeric context without matching partial differential"
        return None, ""

    def _parse_items(self, items: list[_Item]) -> ExprNode:
        if not items:
            return SequenceNode([])
        if len(items) == 1:
            return items[0].to_node()

        work = list(items)
        while True:
            collapsed = self._collapse_outermost_container(work)
            if collapsed is None:
                break
            work = collapsed

        if len(work) == 1:
            return work[0].to_node()

        return self._parse_horizontal_sequence(work)

    def _collapse_outermost_container(
        self, items: list[_Item]
    ) -> list[_Item] | None:
        med_h = max(median(it.h for it in items), 10.0)

        frac_candidates = self._find_fraction_candidates(items, med_h)
        sqrt_candidates = self._find_sqrt_candidates(items, med_h)
        delim_candidates = self._find_delimiter_candidates(items, med_h)

        all_candidates: list[dict[str, Any]] = []
        for fc in frac_candidates:
            all_candidates.append(
                {
                    "kind": "fraction",
                    "anchor_uid": fc["bar"].uid,
                    "owned_uids": fc["owned_uids"],
                    "inner_uids": fc["inner_uids"],
                    "spec": fc,
                    "size": fc["bar"].w,
                }
            )
        for sc in sqrt_candidates:
            all_candidates.append(
                {
                    "kind": "sqrt",
                    "anchor_uid": sc["sqrt"].uid,
                    "owned_uids": sc["owned_uids"],
                    "inner_uids": sc["inner_uids"],
                    "spec": sc,
                    "size": sc["sqrt"].w,
                }
            )
        for dc in delim_candidates:
            all_candidates.append(
                {
                    "kind": "delim",
                    "anchor_uid": dc["left"].uid,
                    "owned_uids": dc["owned_uids"],
                    "inner_uids": dc["inner_uids"],
                    "spec": dc,
                    "size": dc["right"].x1 - dc["left"].x0,
                }
            )

        if not all_candidates:
            return None

        uncontained: list[dict[str, Any]] = []
        for c in all_candidates:
            contained = False
            for other in all_candidates:
                if other is c:
                    continue
                if c["owned_uids"].issubset(other["inner_uids"]):
                    contained = True
                    break
            if not contained:
                uncontained.append(c)

        if not uncontained:
            uncontained = all_candidates

        def _rank(c: dict[str, Any]) -> tuple[int, float]:
            kind_order = {"delim": 2, "fraction": 1, "sqrt": 1}
            contains_other = int(
                any(
                    o is not c and o["owned_uids"].issubset(c["inner_uids"])
                    for o in all_candidates
                )
            )
            return (contains_other, kind_order.get(c["kind"], 0), c["size"])

        chosen = max(uncontained, key=_rank)
        return self._apply_container_collapse(items, chosen, med_h)

    def _apply_container_collapse(
        self, items: list[_Item], chosen: dict[str, Any], med_h: float
    ) -> list[_Item]:
        uid_to_item = {it.uid: it for it in items}
        owned_uids: set[int] = chosen["owned_uids"]
        spec = chosen["spec"]
        kind = chosen["kind"]

        if kind == "fraction":
            num_items = [uid_to_item[u] for u in spec["num_uids"]]
            den_items = [uid_to_item[u] for u in spec["den_uids"]]
            num_node = self._parse_items(num_items)
            den_node = self._parse_items(den_items)
            node: ExprNode = FractionNode(
                numerator=num_node,
                denominator=den_node,
                bar_bbox=spec["bar"].bbox_xywh,
            )
            right_anchor = None
        elif kind == "sqrt":
            rad_items = [uid_to_item[u] for u in spec["rad_uids"]]
            idx_items = [uid_to_item[u] for u in spec["idx_uids"]]
            rad_node = self._parse_items(rad_items)
            idx_node = self._parse_items(idx_items) if idx_items else None
            node = SquareRootNode(
                radicand=rad_node,
                index=idx_node,
                radical_bbox=spec["sqrt"].bbox_xywh,
            )
            right_anchor = None
        elif kind == "delim":
            left_it: _Item = spec["left"]
            right_it: _Item = spec["right"]
            inner_items = [uid_to_item[u] for u in spec["inner_uids"]]
            node = self._build_group_or_matrix(left_it, right_it, inner_items, med_h)
            right_anchor = right_it.bbox_xywh
        else:
            raise ValueError(f"Unknown container kind: {kind}")

        owned_items = [uid_to_item[u] for u in owned_uids]
        bx, by, bw, bh = _union_bbox(owned_items)
        new_uid = max(it.uid for it in items) + 1
        chunk = _Item(
            uid=new_uid,
            label="<COMPOSITE>",
            x=bx,
            y=by,
            w=bw,
            h=bh,
            confidence=min(it.confidence for it in owned_items),
            node=node,
            right_anchor=right_anchor,
            is_composite=True,
        )
        remaining = [it for it in items if it.uid not in owned_uids]
        remaining.append(chunk)
        return remaining

    def _find_fraction_candidates(
        self, items: list[_Item], med_h: float
    ) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        sorted_x = sorted(items, key=lambda it: it.x0)

        for bar in items:
            if bar.is_composite or bar.label != "-":
                continue
            if bar.w < max(6.0, 0.25 * med_h) and bar.w < 1.2 * bar.h:
                continue

            h_pad = max(0.20 * bar.w, 0.55 * med_h)
            above: list[_Item] = []
            below: list[_Item] = []

            for it in sorted_x:
                if it is bar:
                    continue
                if it.x1 < bar.x0 - h_pad or it.x0 > bar.x1 + h_pad:
                    continue
                if it.cx < bar.x0 - h_pad or it.cx > bar.x1 + h_pad:
                    overlap_x = min(it.x1, bar.x1) - max(it.x0, bar.x0)
                    if overlap_x < 0.35 * it.w:
                        continue

                ext_above = max(0.0, bar.y0 - it.y0)
                ext_below = max(0.0, it.y1 - bar.y1)
                if (
                    it.y0 < bar.y0
                    and it.y1 > bar.y1
                    and ext_above >= 0.22 * it.h
                    and ext_below >= 0.22 * it.h
                ):
                    continue

                is_above = (
                    it.cy < bar.y0 + 0.15 * bar.h
                    and it.y0 < bar.y0
                    and ext_below < 0.25 * it.h
                )
                is_below = (
                    it.cy > bar.y1 - 0.15 * bar.h
                    and it.y1 > bar.y1
                    and ext_above < 0.25 * it.h
                )

                if is_above and not is_below:
                    above.append(it)
                elif is_below and not is_above:
                    below.append(it)

            if not above or not below:
                continue

            above = self._prune_past_baseline_obstacles(bar, above, items, med_h)
            below = self._prune_past_baseline_obstacles(bar, below, items, med_h)
            if not above or not below:
                continue

            num_uids = [it.uid for it in above]
            den_uids = [it.uid for it in below]
            inner_uids = set(num_uids) | set(den_uids)
            owned_uids = inner_uids | {bar.uid}
            candidates.append(
                {
                    "bar": bar,
                    "num_uids": num_uids,
                    "den_uids": den_uids,
                    "inner_uids": inner_uids,
                    "owned_uids": owned_uids,
                }
            )
        return candidates

    def _prune_past_baseline_obstacles(
        self,
        bar: _Item,
        group: list[_Item],
        all_items: list[_Item],
        med_h: float,
    ) -> list[_Item]:
        kept: list[_Item] = []
        obstacles = [
            it
            for it in all_items
            if it is not bar
            and it.y0 <= bar.cy <= it.y1
            and (it.x1 < bar.x0 or it.x0 > bar.x1)
        ]
        for it in group:
            blocked = False
            if it.cx < bar.x0:
                for ob in obstacles:
                    if it.cx <= ob.cx <= bar.x0:
                        blocked = True
                        break
            elif it.cx > bar.x1:
                for ob in obstacles:
                    if bar.x1 <= ob.cx <= it.cx:
                        blocked = True
                        break
            if not blocked:
                kept.append(it)
        return kept

    def _find_sqrt_candidates(
        self, items: list[_Item], med_h: float
    ) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        for sq in items:
            if sq.is_composite or sq.label != r"\sqrt":
                continue

            rad_items: list[_Item] = []
            idx_items: list[_Item] = []

            for it in items:
                if it is sq:
                    continue
                if (
                    not it.is_composite
                    and it.label not in _BINARY_OP_LABELS
                    and it.label not in _OPEN_DELIMS
                    and it.label not in _CLOSE_DELIMS
                    and it.x1 <= sq.x0 + 0.25 * sq.w
                    and it.x1 >= sq.x0 - 0.35 * sq.h
                    and it.x0 >= sq.x0 - 0.65 * sq.h
                    and it.cy < sq.y0 + 0.40 * sq.h
                    and it.y1 < sq.y0 + 0.60 * sq.h
                    and it.h <= 0.52 * sq.h
                    and not any(
                        not b.is_composite
                        and b.label == "-"
                        and b.x0 - 0.2 * b.w <= it.cx <= b.x1 + 0.2 * b.w
                        and b.y0 > it.cy
                        for b in items
                        if b is not it
                    )
                ):
                    idx_items.append(it)
                    continue

                in_x = (
                    (it.x0 >= sq.x0 + 0.05 * sq.w or it.cx >= sq.x0 + 0.12 * sq.w)
                    and it.x0 < sq.x1
                    and it.cx <= sq.x1 + 0.12 * sq.w
                )
                in_y = (
                    it.cy >= sq.y0 - 0.10 * sq.h
                    and it.y0 <= sq.y1 + 0.12 * sq.h
                    and it.cy <= sq.y1 + 0.35 * sq.h
                )
                if in_x and in_y:
                    rad_items.append(it)

            if not rad_items:
                right_cands = sorted(
                    [
                        it
                        for it in items
                        if it is not sq
                        and it.x0 >= sq.x0 + 0.10 * sq.w
                        and it.x0 <= sq.x1 + 0.45 * med_h
                        and it.cy >= sq.y0 - 0.15 * sq.h
                        and it.cy <= sq.y1 + 0.25 * sq.h
                    ],
                    key=lambda it: it.x0,
                )
                if right_cands:
                    rad_items.append(right_cands[0])

            if not rad_items:
                continue

            rad_uids = [it.uid for it in rad_items]
            idx_uids = [it.uid for it in idx_items]
            inner_uids = set(rad_uids) | set(idx_uids)
            owned_uids = inner_uids | {sq.uid}
            candidates.append(
                {
                    "sqrt": sq,
                    "rad_uids": rad_uids,
                    "idx_uids": idx_uids,
                    "inner_uids": inner_uids,
                    "owned_uids": owned_uids,
                }
            )
        return candidates

    def _find_delimiter_candidates(
        self, items: list[_Item], med_h: float
    ) -> list[dict[str, Any]]:
        sorted_x = sorted(items, key=lambda it: (it.x0, it.y0))
        candidates: list[dict[str, Any]] = []

        for open_d, close_d in (("(", ")"), ("[", "]")):
            open_stack: list[_Item] = []
            for it in sorted_x:
                if it.is_composite:
                    continue
                if it.label == open_d:
                    open_stack.append(it)
                elif it.label == close_d and open_stack:
                    match_idx = None
                    for k in range(len(open_stack) - 1, -1, -1):
                        op = open_stack[k]
                        v_ov = min(op.y1, it.y1) - max(op.y0, it.y0)
                        max_h = max(op.h, it.h, med_h)
                        if v_ov > -0.35 * max_h and (
                            0.3 <= (op.h / max(it.h, 1.0)) <= 3.3
                        ):
                            match_idx = k
                            break
                    if match_idx is not None:
                        op = open_stack.pop(match_idx)
                        inner = self._items_inside_delims(op, it, items, med_h)
                        if inner:
                            inner_uids = {x.uid for x in inner}
                            candidates.append(
                                {
                                    "left": op,
                                    "right": it,
                                    "inner_uids": inner_uids,
                                    "owned_uids": inner_uids | {op.uid, it.uid},
                                }
                            )

        bars = [it for it in sorted_x if not it.is_composite and it.label == "|"]
        used_bars: set[int] = set()
        for i in range(len(bars)):
            if bars[i].uid in used_bars:
                continue
            left_b = bars[i]
            for j in range(i + 1, len(bars)):
                if bars[j].uid in used_bars:
                    continue
                right_b = bars[j]
                v_ov = min(left_b.y1, right_b.y1) - max(left_b.y0, right_b.y0)
                max_h = max(left_b.h, right_b.h, med_h)
                if v_ov <= 0.1 * max_h:
                    continue
                if not (0.4 <= (left_b.h / max(right_b.h, 1.0)) <= 2.5):
                    continue
                inner = self._items_inside_delims(left_b, right_b, items, med_h)
                if not inner:
                    continue
                has_rel = any(
                    not x.is_composite
                    and x.label in _RELATION_LABELS
                    and abs(x.cy - 0.5 * (left_b.cy + right_b.cy)) < 0.45 * max_h
                    for x in inner
                )
                if has_rel:
                    continue
                used_bars.add(left_b.uid)
                used_bars.add(right_b.uid)
                inner_uids = {x.uid for x in inner}
                candidates.append(
                    {
                        "left": left_b,
                        "right": right_b,
                        "inner_uids": inner_uids,
                        "owned_uids": inner_uids | {left_b.uid, right_b.uid},
                    }
                )
                break

        return candidates

    def _items_inside_delims(
        self, left: _Item, right: _Item, all_items: list[_Item], med_h: float
    ) -> list[_Item]:
        y_top = min(left.y0, right.y0)
        y_bot = max(left.y1, right.y1)
        dh = max(y_bot - y_top, med_h)
        inside: list[_Item] = []
        for it in all_items:
            if it is left or it is right:
                continue
            if not (left.cx < it.cx < right.cx):
                continue
            if not it.is_composite and it.label == "-" and (
                it.x0 < left.x0 - 2.0 or it.x1 > right.x1 + 2.0
            ):
                continue
            if it.x0 < left.x0 - 0.15 * dh or it.x1 > right.x1 + 0.15 * dh:
                continue
            if it.y0 < y_top - 0.18 * dh and it.cy < y_top:
                continue
            if it.cy < y_top - 0.20 * dh or it.cy > y_bot + 0.20 * dh:
                continue
            inside.append(it)
        return inside

    def _build_group_or_matrix(
        self,
        left_it: _Item,
        right_it: _Item,
        inner_items: list[_Item],
        med_h: float,
    ) -> ExprNode:
        matrix = self._try_parse_matrix(left_it, right_it, inner_items, med_h)
        if matrix is not None:
            return matrix
        inner_node = self._parse_items(inner_items)
        return GroupNode(
            left_delim=left_it.label,
            inner=inner_node,
            right_delim=right_it.label,
        )

    def _try_parse_matrix(
        self,
        left_it: _Item,
        right_it: _Item,
        inner_items: list[_Item],
        med_h: float,
    ) -> MatrixNode | None:
        if len(inner_items) < 2:
            return None
        if any(
            not it.is_composite and it.label in {r"\sum", r"\int", r"\lim"}
            for it in inner_items
        ):
            return None

        inner_med_h = max(median(it.h for it in inner_items), 8.0)
        if self._find_fraction_candidates(inner_items, inner_med_h):
            return None

        sorted_y = sorted(inner_items, key=lambda it: it.cy)
        bands: list[list[_Item]] = []
        for it in sorted_y:
            placed = False
            for band in bands:
                b_y0 = min(x.y0 for x in band)
                b_y1 = max(x.y1 for x in band)
                b_cy = sum(x.cy for x in band) / len(band)
                v_ov = min(b_y1, it.y1) - max(b_y0, it.y0)
                if v_ov > 0.15 * min(b_y1 - b_y0, it.h) or abs(it.cy - b_cy) < 0.55 * inner_med_h:
                    band.append(it)
                    placed = True
                    break
            if not placed:
                bands.append([it])

        if len(bands) < 2:
            return None

        bands.sort(key=lambda b: sum(x.cy for x in b) / len(b))

        if any(max(x.h for x in b) < 0.60 * inner_med_h for b in bands):
            return None

        x_intervals = sorted((it.x0, it.x1) for it in inner_items)
        merged_cols: list[tuple[float, float]] = []
        gap_tol = max(0.35 * inner_med_h, 4.0)
        for xs, xe in x_intervals:
            if not merged_cols or xs > merged_cols[-1][1] + gap_tol:
                merged_cols.append((xs, xe))
            else:
                merged_cols[-1] = (merged_cols[-1][0], max(merged_cols[-1][1], xe))

        n_cols = len(merged_cols)
        delim_h = max(left_it.h, right_it.h)
        avg_band_h = sum(max(x.y1 for x in b) - min(x.y0 for x in b) for b in bands) / len(bands)

        if n_cols < 2:
            if delim_h < 1.8 * avg_band_h:
                return None
            if left_it.label == "(":
                return None
            r0_x0, r0_x1 = min(x.x0 for x in bands[0]), max(x.x1 for x in bands[0])
            for b in bands[1:]:
                rx0, rx1 = min(x.x0 for x in b), max(x.x1 for x in b)
                if min(r0_x1, rx1) <= max(r0_x0, rx0):
                    return None

        if n_cols >= 2:
            rows: list[list[ExprNode]] = []
            for band in bands:
                col_buckets: list[list[_Item]] = [[] for _ in range(n_cols)]
                for it in band:
                    best_c = min(
                        range(n_cols),
                        key=lambda c: abs(
                            it.cx - 0.5 * (merged_cols[c][0] + merged_cols[c][1])
                        ),
                    )
                    col_buckets[best_c].append(it)
                if any(len(bucket) == 0 for bucket in col_buckets):
                    return None
                rows.append([self._parse_items(bucket) for bucket in col_buckets])
        else:
            rows = [[self._parse_items(band)] for band in bands]

        return MatrixNode(
            rows=rows,
            left_delim=left_it.label,
            right_delim=right_it.label,
        )

    def _parse_horizontal_sequence(self, items: list[_Item]) -> ExprNode:
        sorted_items = sorted(items, key=lambda it: (it.x0, it.y0))
        med_h = max(median(it.h for it in sorted_items), 10.0)
        nodes: list[ExprNode] = []
        i = 0

        while i < len(sorted_items):
            cur = sorted_items[i]

            if not cur.is_composite and cur.label in (r"\int", r"\sum", r"\lim"):
                op_node, next_idx = self._parse_big_operator(sorted_items, i, med_h)
                nodes.append(op_node)
                i = next_idx
                continue

            sub_items: list[_Item] = []
            sup_items: list[_Item] = []
            j = i + 1
            while j < len(sorted_items):
                cand = sorted_items[j]
                nxt_after = sorted_items[j + 1] if j + 1 < len(sorted_items) else None
                rel = self._classify_script_relation(cur, cand, med_h, nxt_after=nxt_after)
                if rel == "sup":
                    sup_items.append(cand)
                    j += 1
                    j = self._collect_script_chain(
                        cur, sorted_items, j, sup_items, is_sup=True, med_h=med_h
                    )
                elif rel == "sub":
                    sub_items.append(cand)
                    j += 1
                    j = self._collect_script_chain(
                        cur, sorted_items, j, sub_items, is_sup=False, med_h=med_h
                    )
                else:
                    break

            base_node = cur.to_node()
            if sub_items and sup_items:
                nodes.append(
                    SubSupNode(
                        base=base_node,
                        subscript=self._parse_items(sub_items),
                        superscript=self._parse_items(sup_items),
                    )
                )
            elif sup_items:
                nodes.append(
                    SuperscriptNode(
                        base=base_node,
                        superscript=self._parse_items(sup_items),
                    )
                )
            elif sub_items:
                nodes.append(
                    SubscriptNode(
                        base=base_node,
                        subscript=self._parse_items(sub_items),
                    )
                )
            else:
                nodes.append(base_node)

            i = j

        if len(nodes) == 1:
            return nodes[0]
        return SequenceNode(nodes)

    def _classify_script_relation(
        self,
        base: _Item,
        cand: _Item,
        med_h: float,
        nxt_after: _Item | None = None,
    ) -> str | None:
        if base.label in (_BINARY_OP_LABELS | _OPEN_DELIMS) and not base.is_composite:
            return None
        if not cand.is_composite and cand.label in (
            _RELATION_LABELS | _OPEN_DELIMS | {r"\times", r"\div", ",", ")", "]"}
        ):
            return None
        if not cand.is_composite and cand.label == "|":
            return None

        if cand.x0 - base.x1 > 2.2 * max(base.w, base.h, med_h):
            return None

        if isinstance(cand.node, GroupNode):
            eff_h = (
                0.65 * base.h
                if (not base.is_composite and base.label in (_DESCENDER_LABELS | _ASCENDER_LABELS))
                else max(base.h, 0.65 * med_h)
            )
            eff_cy = base.eff_cy
            if (
                cand.cy < eff_cy - 0.26 * eff_h
                and cand.y1 < eff_cy + 0.15 * eff_h
                and cand.y0 < base.y0 + 0.18 * eff_h
            ):
                return "sup"
            if (
                cand.h < 0.52 * base.h
                and cand.cy > eff_cy + 0.35 * eff_h
                and cand.y1 > base.y1 + 0.15 * eff_h
            ):
                return "sub"
            return None

        if base.is_composite and base.right_anchor is not None:
            ax, ay, aw, ah = base.right_anchor
            a_cy = ay + 0.5 * ah
            a_y1 = ay + ah
            if (
                cand.cy < a_cy - 0.18 * ah
                and cand.y1 < a_y1 - 0.22 * ah
                and cand.h < 0.75 * ah
            ):
                return "sup"
            if (
                cand.cy > a_cy + 0.25 * ah
                and cand.y0 > a_cy + 0.05 * ah
                and cand.y1 > a_y1 + 0.12 * ah
                and cand.h < 0.72 * ah
            ):
                return "sub"
            return None

        is_desc = not base.is_composite and base.label in _DESCENDER_LABELS
        is_asc = not base.is_composite and base.label in _ASCENDER_LABELS
        eff_h = (
            0.65 * base.h
            if (is_desc or is_asc)
            else max(base.h, 0.65 * med_h)
        )
        eff_cy = base.eff_cy
        eff_y1 = (base.y0 + 0.68 * base.h) if is_desc else base.y1
        cand_cy = cand.eff_cy

        if not cand.is_composite and cand.label in {"+", "-"}:
            if (
                cand.y1 <= base.y0 + 0.05 * eff_h
                and cand.cy < eff_cy - 0.40 * eff_h
                and nxt_after is not None
                and nxt_after.cy < eff_cy - 0.25 * eff_h
            ):
                return "sup"
            return None

        if not base.is_composite and base.label in {r"\sin", r"\cos", r"\tan", r"\ln"}:
            if not cand.is_composite and cand.label not in {
                "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "-", "n"
            }:
                return None

        is_sup = (
            cand_cy < eff_cy - 0.26 * eff_h
            and cand.y1 < eff_cy + 0.15 * eff_h
            and cand.y0 < base.y0 + 0.18 * eff_h
        )
        if is_sup:
            return "sup"

        if not base.is_composite and base.label.isdigit():
            return None

        cand_is_desc = not cand.is_composite and cand.label in _DESCENDER_LABELS
        if cand_is_desc and cand.y0 <= base.y0 + 0.22 * eff_h:
            return None

        if not base.is_composite and base.label == "f":
            is_sub = (
                cand.y0 > base.y0 + 0.40 * base.h
                and cand.cy > base.cy
                and cand.h <= 0.48 * base.h
            )
        elif is_desc:
            is_sub = (
                cand_cy > eff_cy + 0.04 * base.h
                and cand.y0 > base.y0 + 0.08 * base.h
                and cand.h <= 0.78 * base.h
                and cand.y1 > eff_y1 + 0.12 * eff_h
            )
        elif is_asc:
            is_sub = (
                cand.h <= 0.45 * base.h
                and cand.y0 > base.y0 + 0.55 * base.h
                and cand_cy > eff_cy + 0.12 * eff_h
            ) or (
                cand.y1 > eff_y1 + 0.18 * eff_h
                and cand.y0 > base.y0 + 0.20 * base.h
                and cand_cy > eff_cy + 0.16 * eff_h
            )
        else:
            drops_below = cand.y1 > eff_y1 + 0.15 * eff_h
            is_sub = (
                drops_below
                and cand.y0 > base.y0 + 0.12 * eff_h
                and cand_cy > eff_cy + 0.14 * eff_h
            )
            if (
                not is_sub
                and not cand.is_composite
                and cand.label.isdigit()
                and not base.is_composite
                and base.label.isalpha()
                and cand.y1 > eff_y1 + 0.08 * eff_h
                and cand_cy > eff_cy + 0.10 * eff_h
                and cand.y0 > base.y0 + 0.15 * eff_h
            ):
                is_sub = True

        if is_sub:
            return "sub"
        return None

    def _collect_script_chain(
        self,
        base: _Item,
        sorted_items: list[_Item],
        start_idx: int,
        collected: list[_Item],
        is_sup: bool,
        med_h: float,
    ) -> int:
        is_desc_or_asc = (
            not base.is_composite
            and base.label in (_DESCENDER_LABELS | _ASCENDER_LABELS)
        )
        eff_cy = base.eff_cy
        eff_h = (
            0.65 * base.h
            if is_desc_or_asc
            else max(base.h, 0.65 * med_h)
        )
        anchor_y = (
            base.right_anchor[1] + 0.5 * base.right_anchor[3]
            if (base.is_composite and base.right_anchor is not None)
            else eff_cy
        )
        anchor_h = (
            base.right_anchor[3]
            if (base.is_composite and base.right_anchor is not None)
            else eff_h
        )
        script_y = collected[0].cy

        k = start_idx
        while k < len(sorted_items):
            nxt = sorted_items[k]
            prev = collected[-1]
            if not nxt.is_composite and nxt.label in _RELATION_LABELS:
                break
            if not is_sup and nxt.cy < anchor_y - 0.25 * anchor_h and nxt.x0 <= prev.x1 + 0.5 * med_h:
                break
            if is_sup and nxt.cy > anchor_y + 0.22 * anchor_h and nxt.x0 <= prev.x1 + 0.5 * med_h:
                break

            if not nxt.is_composite and nxt.label in {"+", "-"}:
                if abs(nxt.cy - anchor_y) < abs(nxt.cy - script_y):
                    break
                if k + 1 < len(sorted_items):
                    after = sorted_items[k + 1]
                    if abs(after.cy - anchor_y) < abs(after.cy - script_y):
                        break

            if abs(nxt.cy - anchor_y) < 0.30 * anchor_h and abs(nxt.cy - anchor_y) < abs(nxt.cy - script_y):
                break

            if is_sup:
                stays_in_zone = (
                    nxt.cy < anchor_y - 0.22 * anchor_h
                    and nxt.y1 < anchor_y + 0.12 * anchor_h
                )
                nested_on_prev = nxt.cy < prev.cy - 0.20 * max(prev.h, 8.0)
                if stays_in_zone or nested_on_prev:
                    collected.append(nxt)
                    k += 1
                    continue
            else:
                stays_in_zone = (
                    nxt.cy > anchor_y + 0.16 * anchor_h
                    and nxt.y0 > base.y0 + 0.10 * anchor_h
                    and abs(nxt.cy - script_y) <= abs(nxt.cy - anchor_y) * 1.15
                )
                nested_on_prev = nxt.cy > prev.cy + 0.20 * max(prev.h, 8.0)
                if stays_in_zone or nested_on_prev:
                    collected.append(nxt)
                    k += 1
                    continue
            break
        return k

    def _parse_big_operator(
        self, sorted_items: list[_Item], op_idx: int, med_h: float
    ) -> tuple[ExprNode, int]:
        op = sorted_items[op_idx]
        h_span = max(op.w, 0.75 * op.h, med_h)
        if op.label == r"\int":
            x_min = op.x0 - 0.30 * op.h
            x_max = op.x1 + 0.90 * op.h
        elif op.label == r"\lim":
            x_min = op.x0 - 0.30 * op.w
            x_max = op.x1 + 0.45 * op.w
        else:
            x_min = op.x0 - 0.35 * h_span
            x_max = op.x1 + 0.65 * h_span

        lower_items: list[_Item] = []
        upper_items: list[_Item] = []
        body_items: list[_Item] = []

        idx = op_idx + 1
        while idx < len(sorted_items):
            cand = sorted_items[idx]
            if (
                not cand.is_composite
                and cand.label in _RELATION_LABELS
                and abs(cand.cy - op.cy) < 0.55 * max(op.h, med_h)
                and cand.x0 > op.x1
            ):
                break

            if (
                not cand.is_composite
                and cand.label in (r"\int", r"\sum", r"\lim")
                and abs(cand.cy - op.cy) < 0.6 * max(op.h, med_h)
            ):
                break

            in_limit_x = x_min <= cand.x0 <= x_max or (
                (lower_items and cand.cy > op.y1 - 0.15 * op.h and cand.x0 <= lower_items[-1].x1 + 0.8 * med_h)
                or (upper_items and cand.cy < op.y0 + 0.15 * op.h and cand.x0 <= upper_items[-1].x1 + 0.8 * med_h)
            )

            if not body_items and in_limit_x:
                is_lower = cand.cy > op.y1 - 0.18 * op.h and cand.y0 >= op.cy + 0.10 * op.h
                is_upper = (
                    op.label != r"\lim"
                    and cand.cy < op.y0 + 0.18 * op.h
                    and cand.y1 <= op.cy - 0.10 * op.h
                )
                if is_lower:
                    lower_items.append(cand)
                    idx += 1
                    continue
                if is_upper:
                    upper_items.append(cand)
                    idx += 1
                    continue

            body_items.append(cand)
            idx += 1

        lower_node = self._parse_items(lower_items) if lower_items else None
        upper_node = self._parse_items(upper_items) if upper_items else None
        body_node = self._parse_items(body_items) if body_items else None

        if op.label == r"\int":
            return (
                IntegralNode(
                    lower=lower_node,
                    upper=upper_node,
                    integrand=body_node,
                    symbol_bbox=op.bbox_xywh,
                ),
                idx,
            )
        if op.label == r"\sum":
            return (
                SummationNode(
                    lower=lower_node,
                    upper=upper_node,
                    body=body_node,
                    symbol_bbox=op.bbox_xywh,
                ),
                idx,
            )
        return (
            LimitNode(
                target=lower_node,
                body=body_node,
                symbol_bbox=op.bbox_xywh,
            ),
            idx,
        )
