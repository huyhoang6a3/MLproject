from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.feature_extractor import SymbolFeatureExtractor
from src.preprocessing.component_grouping import SymbolRegion, group_disconnected_components
from src.preprocessing.image_processor import (
    ensure_symbol_32x32,
    load_image,
    normalize_symbol_to_32x32,
    preprocess_expression_image,
)
from src.preprocessing.segmentation import (
    ComponentInfo,
    extract_connected_components,
    get_component_bboxes,
)


def _blank_white(h: int = 120, w: int = 240, bg: int = 250) -> np.ndarray:
    return np.full((h, w), bg, dtype=np.uint8)


def test_load_image_and_clean_otsu_preprocessing(tmp_path: Path) -> None:
    img = _blank_white(100, 200, bg=252)
    cv2.line(img, (30, 50), (80, 50), 15, thickness=4)
    cv2.line(img, (120, 25), (120, 75), 15, thickness=4)
    p = tmp_path / "clean_expr.png"
    Image.fromarray(img).save(p)

    loaded = load_image(p)
    assert loaded.shape == (100, 200)
    res = preprocess_expression_image(loaded)

    assert set(res.keys()) == {
        "original",
        "grayscale",
        "denoised",
        "fg_mask",
        "binary_uint8",
        "skeleton",
        "method_used",
    }
    assert res["method_used"].startswith("otsu_median")
    assert res["fg_mask"].dtype == bool
    assert res["binary_uint8"].dtype == np.uint8
    assert res["skeleton"].dtype == bool
    assert res["fg_mask"][50, 55]
    assert not res["fg_mask"][10, 10]
    assert res["binary_uint8"][50, 55] == 0
    assert res["binary_uint8"][10, 10] == 255
    assert res["skeleton"].any()


def test_inverted_polarity_white_ink_on_dark_bg() -> None:
    img = np.full((100, 180), 20, dtype=np.uint8)
    cv2.line(img, (40, 30), (40, 70), 235, thickness=4)
    cv2.line(img, (70, 50), (130, 50), 235, thickness=4)

    res = preprocess_expression_image(img)
    assert "inverted" in res["method_used"]
    assert res["fg_mask"][50, 40]
    assert res["fg_mask"][50, 100]
    assert not res["fg_mask"][5, 5]
    assert res["binary_uint8"][50, 40] == 0
    assert res["binary_uint8"][5, 5] == 255


def test_uneven_shadow_lighting_triggers_adaptive_threshold() -> None:
    h, w = 120, 240
    grad = np.linspace(240, 90, w, dtype=np.float32)[None, :]
    bg = np.repeat(grad, h, axis=0)
    img = np.clip(bg, 0, 255).astype(np.uint8)
    cv2.line(img, (30, 40), (30, 80), 40, thickness=4)
    cv2.line(img, (190, 40), (190, 80), 20, thickness=4)

    res = preprocess_expression_image(img)
    assert res["method_used"].startswith("adaptive_gaussian")
    assert res["fg_mask"][60, 30]
    assert res["fg_mask"][60, 190]
    assert res["fg_mask"][10, 220] == False


def test_normalize_symbol_to_32x32_polarity_aspect_centering() -> None:
    horiz = np.zeros((40, 120), dtype=bool)
    horiz[18:22, 10:110] = True
    norm_h = normalize_symbol_to_32x32(horiz)
    assert norm_h.shape == (32, 32)
    assert norm_h.dtype == np.uint8
    assert norm_h.min() == 0
    assert norm_h.max() == 255
    ys_h, xs_h = np.nonzero(norm_h < 128)
    assert (xs_h.max() - xs_h.min() + 1) >= 28
    assert (ys_h.max() - ys_h.min() + 1) <= 8
    assert abs(ys_h.mean() - 15.5) < 2.5

    vert = np.zeros((48, 24), dtype=bool)
    vert[4:44, 10:14] = True
    norm_v = normalize_symbol_to_32x32(vert)
    ys_v, xs_v = np.nonzero(norm_v < 128)
    assert (ys_v.max() - ys_v.min() + 1) >= 28
    assert (xs_v.max() - xs_v.min() + 1) <= 8
    assert abs(xs_v.mean() - 15.5) < 2.5

    inv32 = 255 - norm_v
    restored = ensure_symbol_32x32(inv32)
    assert np.array_equal(restored, norm_v)


def test_segmentation_extracts_bboxes_and_filters_noise_and_borders() -> None:
    fg = np.zeros((100, 160), dtype=bool)
    fg[0, 10:50] = True
    fg[20:21, 20:23] = True
    fg[30:33, 60:63] = True
    fg[40:60, 60:62] = True
    fg[48:50, 100:108] = True

    comps = extract_connected_components(fg, min_area=6, border_margin=2)
    bboxes = get_component_bboxes(fg, min_area=6, border_margin=2)
    assert len(comps) == 3
    assert bboxes == [c.bbox for c in comps]
    for c in comps:
        x, y, w, h = c.bbox
        assert c.mask.shape == (h, w)
        assert c.area >= 6
    assert (60, 30, 3, 3) in bboxes
    assert (60, 40, 2, 20) in bboxes
    assert (100, 48, 8, 2) in bboxes


def _make_comps_from_mask(fg: np.ndarray) -> list[ComponentInfo]:
    return extract_connected_components(fg, min_area=4, border_margin=2)


def test_grouping_equal_and_not_across_middle_stroke() -> None:
    fg = np.zeros((100, 180), dtype=bool)
    fg[38:41, 20:46] = True
    fg[50:53, 20:46] = True
    fg[25:28, 100:130] = True
    fg[42:48, 112:118] = True
    fg[62:65, 100:130] = True

    regions = group_disconnected_components(_make_comps_from_mask(fg))
    rules = [r.group_rule for r in regions]
    assert rules.count("equal_sign") == 1
    eq_region = [r for r in regions if r.group_rule == "equal_sign"][0]
    assert len(eq_region.component_ids) == 2
    assert eq_region.bbox[0] == 20


def test_grouping_i_dot_and_fraction_guard() -> None:
    fg = np.zeros((120, 180), dtype=bool)
    fg[35:39, 30:34] = True
    fg[46:72, 30:34] = True
    fg[25:29, 110:114] = True
    fg[38:41, 100:126] = True
    fg[50:76, 110:114] = True

    regions = group_disconnected_components(_make_comps_from_mask(fg))
    assert [r.group_rule for r in regions].count("i_dot") == 1
    i_region = [r for r in regions if r.group_rule == "i_dot"][0]
    assert len(i_region.component_ids) == 2
    assert i_region.bbox == (30, 35, 4, 37)


def test_grouping_div_and_leq() -> None:
    fg = np.zeros((120, 220), dtype=bool)
    fg[30:34, 43:47] = True
    fg[43:46, 30:60] = True
    fg[55:59, 43:47] = True

    u8 = np.zeros((120, 220), dtype=np.uint8)
    cv2.line(u8, (150, 25), (125, 38), 255, thickness=3)
    cv2.line(u8, (125, 38), (150, 50), 255, thickness=3)
    cv2.line(u8, (125, 58), (152, 58), 255, thickness=3)
    fg |= u8 > 0

    regions = group_disconnected_components(_make_comps_from_mask(fg))
    rules = {r.group_rule for r in regions}
    assert "div_symbol" in rules
    assert "inequality_bar" in rules
    div_r = [r for r in regions if r.group_rule == "div_symbol"][0]
    leq_r = [r for r in regions if r.group_rule == "inequality_bar"][0]
    assert len(div_r.component_ids) == 3
    assert len(leq_r.component_ids) == 2
    assert div_r.metadata["group_rule"] == "div_symbol"
    assert div_r.metadata["num_components"] == 3
    assert div_r.metadata["area"] > 0
    assert len(div_r.metadata["centroid"]) == 2
    assert div_r.metadata["tight_aspect_ratio"] > 0.0


def test_grouping_does_not_merge_sqrt_enclosure_or_adjacent_digits() -> None:
    u8 = np.zeros((120, 240), dtype=np.uint8)
    cv2.line(u8, (20, 60), (30, 85), 255, thickness=3)
    cv2.line(u8, (30, 85), (45, 25), 255, thickness=3)
    cv2.line(u8, (45, 25), (125, 25), 255, thickness=3)
    cv2.line(u8, (65, 45), (95, 78), 255, thickness=3)
    cv2.line(u8, (95, 45), (65, 78), 255, thickness=3)
    cv2.line(u8, (150, 30), (150, 80), 255, thickness=3)
    cv2.line(u8, (165, 35), (190, 35), 255, thickness=3)
    cv2.line(u8, (190, 35), (165, 78), 255, thickness=3)
    cv2.line(u8, (165, 78), (192, 78), 255, thickness=3)

    comps = _make_comps_from_mask(u8 > 0)
    assert len(comps) == 4
    regions = group_disconnected_components(comps)
    assert len(regions) == 4
    assert all(r.group_rule == "single" for r in regions)


def test_grouping_broken_stroke_fragments() -> None:
    fg = np.zeros((80, 80), dtype=bool)
    fg[15:35, 38:42] = True
    fg[37:58, 38:42] = True
    comps = _make_comps_from_mask(fg)
    assert len(comps) == 2
    regions = group_disconnected_components(comps, config={"broken_gap_px": 3.0})
    assert len(regions) == 1
    assert regions[0].group_rule == "broken_stroke"
    assert isinstance(regions[0], SymbolRegion)
    assert regions[0].normalized_32x32.shape == (32, 32)


def test_feature_extractor_dimensions_aspect_euler_and_pipeline() -> None:
    minus = np.full((32, 32), 255, dtype=np.uint8)
    minus[14:18, 2:30] = 0

    one = np.full((32, 32), 255, dtype=np.uint8)
    one[2:30, 14:18] = 0

    zero = np.full((32, 32), 255, dtype=np.uint8)
    cv2.circle(zero, (16, 16), 10, 0, thickness=3)

    eight = np.full((32, 32), 255, dtype=np.uint8)
    cv2.circle(eight, (16, 10), 6, 0, thickness=2)
    cv2.circle(eight, (16, 22), 6, 0, thickness=2)

    blank = np.full((32, 32), 255, dtype=np.uint8)

    batch = np.stack([minus, one, zero, eight, blank], axis=0)
    ext = SymbolFeatureExtractor()
    pipe = Pipeline([("features", ext), ("scaler", StandardScaler())])
    scaled = pipe.fit_transform(batch)
    assert scaled.shape == (5, 390)
    assert np.all(np.isfinite(scaled))

    raw = ext.transform(batch)
    assert raw.shape == (5, 390)
    assert raw.dtype == np.float64
    assert np.all(np.isfinite(raw))

    names = ext.get_feature_names_out()
    assert len(names) == 390
    assert names[-2] == "aspect_ratio"
    assert names[-1] == "euler_number"

    assert raw[0, -2] > 4.0
    assert raw[1, -2] < 0.3

    assert raw[1, -1] == pytest.approx(1.0)
    assert raw[2, -1] == pytest.approx(0.0)
    assert raw[3, -1] == pytest.approx(-1.0)


def test_feature_extractor_real_val_dataset_consistency() -> None:
    root = Path("dataset/dataset_nhom3_v1")
    sample_sym = root / "symbols/00_0/c23_form_007_E49_s00.png"
    if not sample_sym.exists():
        candidates = sorted((root / "symbols/00_0").glob("*.png"))
        if not candidates:
            pytest.skip("Dataset symbols not available")
        sample_sym = candidates[0]

    ds_img = np.asarray(Image.open(sample_sym).convert("L"), dtype=np.uint8)
    assert ds_img.shape == (32, 32)
    ext = SymbolFeatureExtractor()
    f_direct = ext.transform(ds_img[None, :, :])
    f_list = ext.transform([ensure_symbol_32x32(ds_img)])
    assert f_direct.shape == (1, 390)
    assert np.all(np.isfinite(f_direct))
    assert np.allclose(f_direct, f_list, atol=1e-12)


def test_feature_extractor_dynamic_dims_and_extract_with_metadata() -> None:
    sample = np.full((32, 32), 255, dtype=np.uint8)
    sample[10:22, 14:18] = 0
    batch = np.stack([sample, sample], axis=0)

    ext_default = SymbolFeatureExtractor()
    out_def = ext_default.extract_with_metadata(batch)
    assert out_def["feature_dim"] == ext_default.feature_dim == 390
    assert out_def["features"].shape == (2, 390)
    assert out_def["metadata"]["hog_dim"] == 324
    assert out_def["metadata"]["zoning_dim"] == 64
    assert out_def["metadata"]["aspect_ratio_dim"] == 1
    assert out_def["metadata"]["euler_dim"] == 1
    assert out_def["metadata"]["n_samples"] == 2

    ext_custom = SymbolFeatureExtractor(
        orientations=6,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        zoning_grid=(4, 4),
    )
    out_cust = ext_custom.extract_with_metadata(batch)
    assert out_cust["feature_dim"] == ext_custom.feature_dim == 42
    assert out_cust["features"].shape == (2, 42)
    assert out_cust["metadata"]["hog_dim"] == 24
    assert out_cust["metadata"]["zoning_dim"] == 16
    assert len(ext_custom.get_feature_names_out()) == 42
    assert ext_custom.transform([]).shape == (0, 42)
