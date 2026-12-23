from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

_CONN8 = np.ones((3, 3), dtype=bool)


@dataclass
class ComponentInfo:

    comp_id: int
    bbox: tuple[int, int, int, int]
    area: int
    centroid: tuple[float, float]
    mask: np.ndarray


def extract_connected_components(
    fg_mask: np.ndarray,
    min_area: int = 6,
    border_margin: int = 2,
) -> list[ComponentInfo]:
    mask = np.asarray(fg_mask, dtype=bool)
    if mask.ndim != 2 or mask.size == 0 or not mask.any():
        return []

    h, w = mask.shape
    cleaned = mask.copy()
    if border_margin > 0 and h > 2 * border_margin + 4 and w > 2 * border_margin + 4:
        cleaned[:border_margin, :] = False
        cleaned[-border_margin:, :] = False
        cleaned[:, :border_margin] = False
        cleaned[:, -border_margin:] = False

    if not cleaned.any():
        return []

    labeled, n_labels = ndi.label(cleaned, structure=_CONN8)
    if n_labels == 0:
        return []

    slices = ndi.find_objects(labeled)
    areas = ndi.sum_labels(cleaned, labeled, np.arange(1, n_labels + 1))

    raw_items: list[tuple[tuple[int, int, int, int], int, tuple[float, float], np.ndarray]] = []
    for idx in range(n_labels):
        area = int(areas[idx])
        if area < min_area:
            continue
        slc = slices[idx]
        if slc is None:
            continue
        sy, sx = slc
        y0, y1 = int(sy.start), int(sy.stop)
        x0, x1 = int(sx.start), int(sx.stop)
        comp_mask = labeled[y0:y1, x0:x1] == (idx + 1)
        ys, xs = np.nonzero(comp_mask)
        if ys.size == 0:
            continue
        cx = float(x0 + xs.mean())
        cy = float(y0 + ys.mean())
        bbox = (x0, y0, x1 - x0, y1 - y0)
        raw_items.append((bbox, area, (cx, cy), comp_mask.astype(bool)))

    raw_items.sort(key=lambda item: (item[0][0], item[0][1], -item[1]))

    return [
        ComponentInfo(
            comp_id=comp_id,
            bbox=bbox,
            area=area,
            centroid=centroid,
            mask=comp_mask,
        )
        for comp_id, (bbox, area, centroid, comp_mask) in enumerate(raw_items)
    ]


def get_component_bboxes(
    fg_mask: np.ndarray,
    min_area: int = 6,
    border_margin: int = 2,
) -> list[tuple[int, int, int, int]]:
    return [
        comp.bbox
        for comp in extract_connected_components(
            fg_mask,
            min_area=min_area,
            border_margin=border_margin,
        )
    ]
