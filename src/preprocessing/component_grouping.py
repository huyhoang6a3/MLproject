from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist

from src.preprocessing.image_processor import normalize_symbol_to_32x32
from src.preprocessing.segmentation import ComponentInfo


@dataclass
class SymbolRegion:

    bbox: tuple[int, int, int, int]
    component_ids: list[int]
    mask: np.ndarray
    normalized_32x32: np.ndarray
    group_rule: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _horiz_overlap(b1: tuple[int, int, int, int], b2: tuple[int, int, int, int]) -> int:
    return max(0, min(b1[0] + b1[2], b2[0] + b2[2]) - max(b1[0], b2[0]))


def _vert_overlap(b1: tuple[int, int, int, int], b2: tuple[int, int, int, int]) -> int:
    return max(0, min(b1[1] + b1[3], b2[1] + b2[3]) - max(b1[1], b2[1]))


def _bbox_gap(b1: tuple[int, int, int, int], b2: tuple[int, int, int, int]) -> tuple[int, int]:
    dx = max(0, max(b1[0], b2[0]) - min(b1[0] + b1[2], b2[0] + b2[2]))
    dy = max(0, max(b1[1], b2[1]) - min(b1[1] + b1[3], b2[1] + b2[3]))
    return dx, dy


def _is_horizontal_bar(comp: ComponentInfo, median_h: float) -> bool:
    _, _, w, h = comp.bbox
    if w < 6:
        return False
    aspect = w / max(h, 1)
    return aspect >= 1.6 and h <= max(16.0, 0.58 * median_h)


def _is_small_dot(comp: ComponentInfo, median_h: float, max_ref_w: float | None = None) -> bool:
    _, _, w, h = comp.bbox
    max_dim = max(w, h)
    if max_dim > max(14.0, 0.48 * median_h):
        return False
    if max_ref_w is not None and w > max(10.0, 0.65 * max_ref_w):
        return False
    ratio = max_dim / max(min(w, h), 1)
    return ratio <= 2.8


def _has_intervening_component(
    top_comp: ComponentInfo,
    bot_comp: ComponentInfo,
    components: list[ComponentInfo],
    exclude_ids: set[int],
) -> bool:
    tx, ty, tw, th = top_comp.bbox
    bx, by, bw, bh = bot_comp.bbox
    span_x0 = min(tx, bx)
    span_x1 = max(tx + tw, bx + bw)
    y_low = ty + th * 0.5
    y_high = by + bh * 0.5
    for other in components:
        if other.comp_id in exclude_ids:
            continue
        ox, oy, ow, oh = other.bbox
        ocx, ocy = other.centroid
        if y_low < ocy < y_high:
            overlap = min(span_x1, ox + ow) - max(span_x0, ox)
            if overlap > 0 or (span_x0 <= ocx <= span_x1):
                return True
    return False


def _has_component_closely_below(
    bar: ComponentInfo,
    components: list[ComponentInfo],
    exclude_ids: set[int],
    max_gap: float,
) -> bool:
    bx, by, bw, bh = bar.bbox
    by1 = by + bh
    for other in components:
        if other.comp_id in exclude_ids:
            continue
        ox, oy, ow, oh = other.bbox
        if oy >= by + bh * 0.35:
            v_gap = oy - by1
            if v_gap <= max_gap:
                ov = _horiz_overlap(bar.bbox, other.bbox)
                if ov > 0 or (bx <= other.centroid[0] <= bx + bw):
                    return True
    return False


def _min_pixel_distance(c1: ComponentInfo, c2: ComponentInfo) -> float:
    dx, dy = _bbox_gap(c1.bbox, c2.bbox)
    if dx > 5 or dy > 5:
        return float(np.hypot(dx, dy))
    ys1, xs1 = np.nonzero(c1.mask)
    ys2, xs2 = np.nonzero(c2.mask)
    if ys1.size == 0 or ys2.size == 0:
        return float("inf")
    pts1 = np.column_stack((c1.bbox[0] + xs1, c1.bbox[1] + ys1)).astype(np.float32)
    pts2 = np.column_stack((c2.bbox[0] + xs2, c2.bbox[1] + ys2)).astype(np.float32)
    if len(pts1) > 400:
        pts1 = pts1[:: max(1, len(pts1) // 400)]
    if len(pts2) > 400:
        pts2 = pts2[:: max(1, len(pts2) // 400)]
    return float(cdist(pts1, pts2).min())


def _is_enclosing_container(outer: ComponentInfo, inner: ComponentInfo) -> bool:
    ox, oy, ow, oh = outer.bbox
    ix, iy, iw, ih = inner.bbox
    x_ov = _horiz_overlap(outer.bbox, inner.bbox)
    if iw > 0 and x_ov / iw >= 0.6 and ow >= 2.0 * iw and ox <= ix + 2 and (ox + ow) >= (ix + iw - 2):
        return True
    return False


def group_disconnected_components(
    components: list[ComponentInfo],
    image_shape: tuple[int, int] | None = None,
    config: dict[str, Any] | None = None,
) -> list[SymbolRegion]:
    del image_shape
    if not components:
        return []

    cfg = config or {}
    heights = [c.bbox[3] for c in components if max(c.bbox[2], c.bbox[3]) >= 6]
    if not heights:
        heights = [c.bbox[3] for c in components]
    median_h = float(np.median(heights)) if heights else 20.0
    median_h = max(median_h, 8.0)

    widths = [c.bbox[2] for c in components if max(c.bbox[2], c.bbox[3]) >= 6]
    median_w = float(np.median(widths)) if widths else 15.0

    by_id = {c.comp_id: c for c in components}
    used: set[int] = set()
    groups: list[tuple[list[int], str]] = []

    for bar in components:
        if bar.comp_id in used or not _is_horizontal_bar(bar, median_h):
            continue
        bx, by, bw, bh = bar.bbox
        bcx, _ = bar.centroid
        by1 = by + bh

        top_cands: list[tuple[float, ComponentInfo]] = []
        bot_cands: list[tuple[float, ComponentInfo]] = []
        max_vgap = max(1.2 * bw, 1.0 * median_h, 16.0)
        for c in components:
            if c.comp_id == bar.comp_id or c.comp_id in used:
                continue
            if not _is_small_dot(c, median_h, max_ref_w=bw):
                continue
            cx, cy = c.centroid
            if abs(cx - bcx) > max(0.45 * bw, 8.0):
                continue
            _, cy0, _, ch = c.bbox
            cy1 = cy0 + ch
            if cy < by and -2.0 <= (by - cy1) <= max_vgap:
                top_cands.append((by - cy1, c))
            elif cy > by1 and -2.0 <= (cy0 - by1) <= max_vgap:
                bot_cands.append((cy0 - by1, c))

        if top_cands and bot_cands:
            top_cands.sort(key=lambda t: (t[0], abs(t[1].centroid[0] - bcx)))
            bot_cands.sort(key=lambda t: (t[0], abs(t[1].centroid[0] - bcx)))
            top_dot = top_cands[0][1]
            bot_dot = bot_cands[0][1]
            excl = {bar.comp_id, top_dot.comp_id, bot_dot.comp_id}
            if not _has_intervening_component(top_dot, bar, components, excl) and not _has_intervening_component(
                bar, bot_dot, components, excl
            ):
                groups.append(([top_dot.comp_id, bar.comp_id, bot_dot.comp_id], "div_symbol"))
                used.update(excl)

    eq_pairs: list[tuple[float, ComponentInfo, ComponentInfo]] = []
    bars = [c for c in components if c.comp_id not in used and _is_horizontal_bar(c, median_h)]
    for i, b1 in enumerate(bars):
        for b2 in bars[i + 1 :]:
            top_b, bot_b = (b1, b2) if b1.centroid[1] <= b2.centroid[1] else (b2, b1)
            w_min = min(top_b.bbox[2], bot_b.bbox[2])
            w_max = max(top_b.bbox[2], bot_b.bbox[2])
            if w_min / max(w_max, 1) < float(cfg.get("eq_min_width_ratio", 0.45)):
                continue
            ov = _horiz_overlap(top_b.bbox, bot_b.bbox)
            if ov / max(w_min, 1) < float(cfg.get("eq_min_x_overlap", 0.45)):
                continue
            v_gap = bot_b.bbox[1] - (top_b.bbox[1] + top_b.bbox[3])
            v_dist = bot_b.centroid[1] - top_b.centroid[1]
            max_eq_gap = max(1.25 * w_max, 0.95 * median_h, 16.0)
            if v_gap < -2 or v_gap > max_eq_gap or v_dist > max_eq_gap * 1.3:
                continue
            if _has_intervening_component(top_b, bot_b, components, {top_b.comp_id, bot_b.comp_id}):
                continue
            score = (ov / max(w_max, 1)) - 0.15 * (v_dist / max(max_eq_gap, 1.0))
            eq_pairs.append((score, top_b, bot_b))

    eq_pairs.sort(key=lambda t: t[0], reverse=True)
    for _, top_b, bot_b in eq_pairs:
        if top_b.comp_id in used or bot_b.comp_id in used:
            continue
        pair_ids = [top_b.comp_id, bot_b.comp_id]
        rule = "equal_sign"
        span_x0 = min(top_b.bbox[0], bot_b.bbox[0])
        span_x1 = max(top_b.bbox[0] + top_b.bbox[2], bot_b.bbox[0] + bot_b.bbox[2])
        span_y0 = top_b.bbox[1]
        span_y1 = bot_b.bbox[1] + bot_b.bbox[3]
        for c in components:
            if c.comp_id in used or c.comp_id in pair_ids:
                continue
            cx, cy = c.centroid
            _, sy, sw, sh = c.bbox
            if (
                span_x0 <= cx <= span_x1
                and sy <= top_b.bbox[1] + top_b.bbox[3]
                and (sy + sh) >= bot_b.bbox[1]
                and sh >= 0.7 * (span_y1 - span_y0)
                and sw <= 1.2 * (span_x1 - span_x0)
                and not _is_horizontal_bar(c, median_h)
            ):
                pair_ids.append(c.comp_id)
                rule = "neq_symbol"
                break
        groups.append((pair_ids, rule))
        used.update(pair_ids)

    ineq_cands: list[tuple[float, ComponentInfo, ComponentInfo]] = []
    for bar in components:
        if bar.comp_id in used or not _is_horizontal_bar(bar, median_h):
            continue
        bx, by, bw, bh = bar.bbox
        for wedge in components:
            if wedge.comp_id == bar.comp_id or wedge.comp_id in used:
                continue
            wx, wy, ww, wh = wedge.bbox
            if _is_horizontal_bar(wedge, median_h) or _is_small_dot(wedge, median_h):
                continue
            if wh < max(8.0, 0.35 * median_h) or ww / max(wh, 1) > 1.85:
                continue
            if wedge.centroid[1] >= bar.centroid[1]:
                continue
            v_gap = by - (wy + wh)
            if v_gap < -4 or v_gap > max(0.75 * wh, 0.65 * median_h, 15.0):
                continue
            w_ratio = ww / max(bw, 1)
            if w_ratio < 0.42 or w_ratio > 1.8:
                continue
            ov = _horiz_overlap(wedge.bbox, bar.bbox)
            if ov / max(min(ww, bw), 1) < 0.45:
                continue
            excl = {wedge.comp_id, bar.comp_id}
            if _has_intervening_component(wedge, bar, components, excl):
                continue
            if _has_component_closely_below(bar, components, excl, max_gap=max(1.6 * wh, 1.3 * median_h)):
                continue
            score = ov / max(max(ww, bw), 1) - 0.1 * (max(0, v_gap) / max(median_h, 1.0))
            ineq_cands.append((score, wedge, bar))

    ineq_cands.sort(key=lambda t: t[0], reverse=True)
    for _, wedge, bar in ineq_cands:
        if wedge.comp_id in used or bar.comp_id in used:
            continue
        groups.append(([wedge.comp_id, bar.comp_id], "inequality_bar"))
        used.update((wedge.comp_id, bar.comp_id))

    idot_cands: list[tuple[float, ComponentInfo, ComponentInfo]] = []
    for dot in components:
        if dot.comp_id in used or not _is_small_dot(dot, median_h):
            continue
        dx, dy, dw, dh = dot.bbox
        dcx, dcy = dot.centroid
        dy1 = dy + dh
        for stem in components:
            if stem.comp_id == dot.comp_id or stem.comp_id in used:
                continue
            sx, sy, sw, sh = stem.bbox
            if sh < max(10.0, 1.6 * dh):
                continue
            if sw > max(1.25 * sh, 1.6 * median_w, 24.0) and sh < 1.2 * sw:
                continue
            if _is_horizontal_bar(stem, median_h):
                continue
            if dcy >= sy + 0.15 * sh or dy1 > sy + 0.25 * sh:
                continue
            v_gap = sy - dy1
            if v_gap > max(1.15 * sh, 0.9 * median_h, 18.0):
                continue
            x_ov = _horiz_overlap(dot.bbox, stem.bbox)
            x_dist = abs(dcx - stem.centroid[0])
            if x_ov <= 0 and x_dist > max(0.8 * sw, 0.6 * dw, 0.28 * median_h, 6.0):
                continue
            if _has_intervening_component(dot, stem, components, {dot.comp_id, stem.comp_id}):
                continue
            score = x_dist + max(0.0, float(v_gap)) * 0.5
            idot_cands.append((score, dot, stem))

    idot_cands.sort(key=lambda t: t[0])
    for _, dot, stem in idot_cands:
        if dot.comp_id in used or stem.comp_id in used:
            continue
        groups.append(([dot.comp_id, stem.comp_id], "i_dot"))
        used.update((dot.comp_id, stem.comp_id))

    broken_gap_px = float(cfg.get("broken_gap_px", 3.0))
    remaining = [c for c in components if c.comp_id not in used]
    parent = {c.comp_id: c.comp_id for c in remaining}

    def find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    for i, c1 in enumerate(remaining):
        for c2 in remaining[i + 1 :]:
            dx, dy = _bbox_gap(c1.bbox, c2.bbox)
            if dx > broken_gap_px + 1.0 or dy > broken_gap_px + 1.0:
                continue
            if _is_enclosing_container(c1, c2) or _is_enclosing_container(c2, c1):
                continue
            if _min_pixel_distance(c1, c2) <= broken_gap_px:
                r1, r2 = find(c1.comp_id), find(c2.comp_id)
                if r1 != r2:
                    parent[r2] = r1

    broken_buckets: dict[int, list[int]] = {}
    for c in remaining:
        root = find(c.comp_id)
        broken_buckets.setdefault(root, []).append(c.comp_id)

    for ids in broken_buckets.values():
        rule = "broken_stroke" if len(ids) > 1 else "single"
        groups.append((sorted(ids), rule))

    regions: list[SymbolRegion] = []
    for comp_ids, rule in groups:
        members = [by_id[cid] for cid in sorted(comp_ids)]
        x0 = min(m.bbox[0] for m in members)
        y0 = min(m.bbox[1] for m in members)
        x1 = max(m.bbox[0] + m.bbox[2] for m in members)
        y1 = max(m.bbox[1] + m.bbox[3] for m in members)
        w = x1 - x0
        h = y1 - y0
        combined_mask = np.zeros((h, w), dtype=bool)
        for m in members:
            mx, my, mw, mh = m.bbox
            combined_mask[my - y0 : my - y0 + mh, mx - x0 : mx - x0 + mw] |= m.mask
        norm = normalize_symbol_to_32x32(combined_mask)
        ys_fg, xs_fg = np.nonzero(combined_mask)
        area = int(ys_fg.size)
        if area > 0:
            cx = float(x0 + xs_fg.mean())
            cy = float(y0 + ys_fg.mean())
            tight_w = int(xs_fg.max() - xs_fg.min() + 1)
            tight_h = int(ys_fg.max() - ys_fg.min() + 1)
        else:
            cx = float(x0 + w / 2.0)
            cy = float(y0 + h / 2.0)
            tight_w, tight_h = w, h
        sorted_ids = sorted(comp_ids)
        metadata = {
            "group_rule": rule,
            "num_components": len(sorted_ids),
            "area": area,
            "centroid": (cx, cy),
            "tight_aspect_ratio": float(tight_w / max(tight_h, 1)),
        }
        regions.append(
            SymbolRegion(
                bbox=(x0, y0, w, h),
                component_ids=sorted_ids,
                mask=combined_mask,
                normalized_32x32=norm,
                group_rule=rule,
                metadata=metadata,
            )
        )

    regions.sort(key=lambda r: (r.bbox[0], r.bbox[1]))
    return regions
