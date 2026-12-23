from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_loader import DatasetLoader
from src.latex.latex_generator import convert_tree_to_latex, normalize_latex_for_eval
from src.models.predict import SymbolPrediction, SymbolPredictor
from src.preprocessing.component_grouping import SymbolRegion, group_disconnected_components
from src.preprocessing.image_processor import (
    load_image,
    normalize_symbol_to_32x32,
    preprocess_expression_image,
)
from src.preprocessing.segmentation import ComponentInfo, extract_connected_components
from src.structure.spatial_analyzer import SpatialAnalyzer
from src.symbolic.sympy_engine import SymPyEngine, SymPyResult

MANIFEST_PATH = PROJECT_ROOT / "data" / "custom_test" / "manifest.json"
MODEL_COMPARISON_PATH = PROJECT_ROOT / "results" / "model_comparison.json"

MODEL_OPTIONS: dict[str, tuple[str, str]] = {
    "Best Model (RBF SVM)": ("svm_rbf", "models/best_model.joblib"),
    "SVM (RBF + PCA) [svm_rbf]": ("svm_rbf", "models/svm_rbf.joblib"),
    "Logistic Regression [logistic_regression]": (
        "logistic_regression",
        "models/logistic_regression.joblib",
    ),
    "k-NN (PCA) [knn]": ("knn", "models/knn.joblib"),
    "Decision Tree [decision_tree]": ("decision_tree", "models/decision_tree.joblib"),
}

MODE_PREDICTED = "Predicted End-to-End Pipeline"
MODE_ORACLE = "Oracle Structure Mode"

_GROUP_RULE_COLORS: dict[str, tuple[int, int, int]] = {
    "single": (22, 163, 74),
    "equal_sign": (234, 88, 12),
    "neq_symbol": (220, 38, 38),
    "div_symbol": (147, 51, 234),
    "inequality_bar": (217, 119, 6),
    "i_dot": (37, 99, 235),
    "broken_stroke": (13, 148, 136),
    "multiletter_merge": (190, 24, 93),
    "oracle_gt": (37, 99, 235),
}


def decode_uploaded_image_bytes(
    raw_bytes: bytes,
) -> tuple[np.ndarray | None, str | None]:
    if not raw_bytes:
        return None, "Uploaded file is empty (0 bytes)."
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            if img.mode == "RGBA":
                bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
                bg.paste(img, mask=img.split()[3])
                arr = np.asarray(bg.convert("RGB"), dtype=np.uint8)
            elif img.mode in ("L", "1"):
                arr = np.asarray(img.convert("L"), dtype=np.uint8)
            else:
                arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        return None, f"Invalid or corrupt image file: {exc}"

    if arr.ndim < 2 or arr.shape[0] < 4 or arr.shape[1] < 4:
        return None, f"Image dimensions are too small for recognition: {arr.shape}"
    return arr, None


def is_blank_image(image: np.ndarray, prep: dict[str, Any] | None = None) -> bool:
    if image is None or image.size == 0:
        return True
    if prep is not None:
        method = str(prep.get("method_used", ""))
        fg_mask = prep.get("fg_mask")
        if method.startswith("empty_uniform") or fg_mask is None or not np.any(fg_mask):
            return True
        return False
    return float(np.std(image)) < 2.0


def _ensure_rgb_canvas(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        return cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return cv2.cvtColor(arr[:, :, 0].astype(np.uint8), cv2.COLOR_GRAY2RGB)
    return arr[:, :, :3].astype(np.uint8).copy()


def render_component_boxes(
    base_image: np.ndarray,
    components: list[ComponentInfo],
) -> np.ndarray:
    canvas = _ensure_rgb_canvas(base_image)
    for comp in components:
        x, y, w, h = comp.bbox
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (37, 99, 235), 1)
        ty = max(12, y - 3)
        cv2.putText(
            canvas,
            f"c{comp.comp_id}",
            (x, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (37, 99, 235),
            1,
            cv2.LINE_AA,
        )
    return canvas


def render_region_boxes(
    base_image: np.ndarray,
    regions: list[SymbolRegion],
) -> np.ndarray:
    canvas = _ensure_rgb_canvas(base_image)
    for idx, reg in enumerate(regions):
        x, y, w, h = reg.bbox
        color = _GROUP_RULE_COLORS.get(reg.group_rule, (22, 163, 74))
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        tag = f"r{idx}" if reg.group_rule == "single" else f"r{idx}:{reg.group_rule}"
        ty = max(12, y - 4)
        cv2.putText(
            canvas,
            tag,
            (x, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas


def render_prediction_overlay(
    base_image: np.ndarray,
    predictions: list[SymbolPrediction],
) -> np.ndarray:
    rgb = _ensure_rgb_canvas(base_image)
    pad_top = 24
    canvas = cv2.copyMakeBorder(
        rgb, pad_top, 8, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )
    h_img, w_img = canvas.shape[:2]

    for pred in predictions:
        x, y, w, h = [int(round(v)) for v in pred.bbox]
        x0 = max(0, x + 8)
        y0 = max(0, y + pad_top)
        x1 = min(w_img - 1, x0 + max(1, w))
        y1 = min(h_img - 1, y0 + max(1, h))

        if pred.group_rule == "oracle_gt":
            color = (37, 99, 235)
            caption = f"{pred.label} [GT]"
        elif pred.confidence >= 0.70:
            color = (22, 163, 74)
            caption = f"{pred.label} ({pred.confidence:.2f})"
        else:
            color = (217, 119, 6)
            caption = f"{pred.label} ({pred.confidence:.2f})"

        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
        (tw, th), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        tx = min(x0, max(0, w_img - tw - 6))
        ty = max(th + 4, y0 - 4)
        cv2.rectangle(
            canvas,
            (tx, ty - th - 3),
            (min(w_img - 1, tx + tw + 4), ty + 2),
            (255, 255, 255),
            -1,
        )
        cv2.putText(
            canvas,
            caption,
            (tx + 2, ty - 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas


def _build_oracle_predictions(
    annotations: list[dict[str, Any]],
    fg_mask: np.ndarray,
) -> list[SymbolPrediction]:
    h_img, w_img = fg_mask.shape[:2]
    oracle_preds: list[SymbolPrediction] = []
    for ann in annotations:
        bbox = ann.get("bbox_xywh")
        if bbox is None:
            continue
        x, y, w, h = [float(v) for v in bbox]
        if w <= 0 or h <= 0:
            continue
        ix0 = max(0, int(np.floor(x)))
        iy0 = max(0, int(np.floor(y)))
        ix1 = min(w_img, max(ix0 + 1, int(np.ceil(x + w))))
        iy1 = min(h_img, max(iy0 + 1, int(np.ceil(y + h))))
        crop = fg_mask[iy0:iy1, ix0:ix1]
        norm = normalize_symbol_to_32x32(crop) if crop.size > 0 else np.full((32, 32), 255, dtype=np.uint8)
        label = str(ann.get("normalized_label") or ann.get("label") or "")
        cid = ann.get("class_id")
        oracle_preds.append(
            SymbolPrediction(
                bbox=(int(round(x)), int(round(y)), max(1, int(round(w))), max(1, int(round(h)))),
                label=label,
                class_id=int(cid) if cid is not None else -1,
                confidence=1.0,
                class_probabilities={label: 1.0} if label else {},
                top_k=[(label, 1.0)] if label else [],
                model_id="oracle_gt",
                normalized_32x32=norm,
                group_rule="oracle_gt",
                metadata={
                    "sym_id": ann.get("sym_id", ""),
                    "bbox_from": ann.get("bbox_from", ""),
                    "touching": ann.get("touching", 0),
                },
            )
        )
    oracle_preds.sort(key=lambda p: (p.bbox[0], p.bbox[1]))
    return oracle_preds


@st.cache_data(show_spinner=False)
def load_curated_manifest() -> list[dict[str, Any]]:
    if not MANIFEST_PATH.exists():
        return []
    with MANIFEST_PATH.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return list(payload.get("expressions", []))


@st.cache_data(show_spinner=False)
def load_model_comparison_summary() -> dict[str, Any]:
    if not MODEL_COMPARISON_PATH.exists():
        return {}
    with MODEL_COMPARISON_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_resource(show_spinner=False)
def get_predictor(checkpoint_rel_path: str) -> SymbolPredictor:
    return SymbolPredictor(PROJECT_ROOT / checkpoint_rel_path)


@st.cache_resource(show_spinner=False)
def get_dataset_loader() -> DatasetLoader:
    return DatasetLoader(PROJECT_ROOT / "dataset" / "dataset_nhom3_v1")


@st.cache_resource(show_spinner=False)
def get_sympy_engine() -> SymPyEngine:
    return SymPyEngine()


def run_hmer_pipeline(
    image: np.ndarray,
    predictor: SymbolPredictor,
    mode: str = MODE_PREDICTED,
    oracle_annotations: list[dict[str, Any]] | None = None,
    gt_latex: str | None = None,
    sympy_variable: str | None = None,
    sympy_engine: SymPyEngine | None = None,
) -> dict[str, Any]:
    t_total_start = time.perf_counter()
    timings_ms: dict[str, float] = {
        "preprocess_ms": 0.0,
        "segmentation_ms": 0.0,
        "grouping_ms": 0.0,
        "classification_ms": 0.0,
        "spatial_ms": 0.0,
        "latex_ms": 0.0,
        "sympy_ms": 0.0,
        "total_ms": 0.0,
    }
    engine = sympy_engine or SymPyEngine()

    if mode == MODE_ORACLE and oracle_annotations is None:
        return {
            "status": "oracle_unavailable",
            "error_stage": "input",
            "error_message": (
                "Oracle Structure Mode requires ground-truth bounding boxes from a "
                "curated dataset sample. Switch to Predicted End-to-End Pipeline for uploaded images."
            ),
            "mode": mode,
            "model_id": predictor.model_id,
            "timings_ms": timings_ms,
            "preprocessing": None,
            "components": [],
            "regions": [],
            "predictions": [],
            "spatial_analysis": None,
            "latex_result": None,
            "sympy_result": None,
            "ground_truth": {"latex": gt_latex} if gt_latex else None,
        }

    t0 = time.perf_counter()
    prep = preprocess_expression_image(image)
    timings_ms["preprocess_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    if is_blank_image(image, prep):
        timings_ms["total_ms"] = round((time.perf_counter() - t_total_start) * 1000.0, 2)
        return {
            "status": "blank_image",
            "error_stage": "preprocessing",
            "error_message": (
                "No foreground ink detected (image appears blank or uniform). "
                "Please provide an image with clear handwritten math strokes."
            ),
            "mode": mode,
            "model_id": predictor.model_id,
            "timings_ms": timings_ms,
            "preprocessing": prep,
            "components": [],
            "regions": [],
            "predictions": [],
            "spatial_analysis": None,
            "latex_result": None,
            "sympy_result": None,
            "ground_truth": {"latex": gt_latex} if gt_latex else None,
        }

    t0 = time.perf_counter()
    components = extract_connected_components(prep["fg_mask"], min_area=6, border_margin=2)
    timings_ms["segmentation_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    t0 = time.perf_counter()
    regions = group_disconnected_components(components, image_shape=prep["fg_mask"].shape)
    timings_ms["grouping_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    t0 = time.perf_counter()
    if mode == MODE_ORACLE:
        predictions = _build_oracle_predictions(oracle_annotations or [], prep["fg_mask"])
        active_model_id = "oracle_gt"
    else:
        predictions = predictor.predict_regions(regions, fg_mask=prep["fg_mask"])
        active_model_id = predictor.model_id
    timings_ms["classification_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    if not predictions:
        timings_ms["total_ms"] = round((time.perf_counter() - t_total_start) * 1000.0, 2)
        return {
            "status": "no_symbols_detected",
            "error_stage": "segmentation",
            "error_message": "No valid symbol regions remained after noise filtering and grouping.",
            "mode": mode,
            "model_id": active_model_id,
            "timings_ms": timings_ms,
            "preprocessing": prep,
            "components": components,
            "regions": regions,
            "predictions": [],
            "spatial_analysis": None,
            "latex_result": None,
            "sympy_result": None,
            "ground_truth": {"latex": gt_latex} if gt_latex else None,
        }

    t0 = time.perf_counter()
    try:
        spatial_analysis = SpatialAnalyzer().analyze(predictions)
        spatial_err = None
    except Exception as exc:
        spatial_analysis = None
        spatial_err = str(exc)
    timings_ms["spatial_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    if spatial_analysis is None:
        timings_ms["total_ms"] = round((time.perf_counter() - t_total_start) * 1000.0, 2)
        return {
            "status": "structure_error",
            "error_stage": "spatial_reconstruction",
            "error_message": f"Spatial reconstruction failed: {spatial_err}",
            "mode": mode,
            "model_id": active_model_id,
            "timings_ms": timings_ms,
            "preprocessing": prep,
            "components": components,
            "regions": regions,
            "predictions": predictions,
            "spatial_analysis": None,
            "latex_result": None,
            "sympy_result": None,
            "ground_truth": {"latex": gt_latex} if gt_latex else None,
        }

    t0 = time.perf_counter()
    tree = spatial_analysis.get("expression_tree")
    try:
        latex_result = convert_tree_to_latex(tree)
    except Exception as exc:
        latex_result = {
            "latex": "",
            "is_valid": False,
            "validation_error": f"LaTeX generation error: {exc}",
            "normalized_latex": "",
        }
    timings_ms["latex_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    t0 = time.perf_counter()
    pred_latex = str(latex_result.get("latex", ""))
    try:
        sympy_result: SymPyResult = engine.analyze(pred_latex, variable=sympy_variable)
    except Exception as exc:
        sympy_result = SymPyResult(
            latex_input=pred_latex,
            latex_valid=bool(latex_result.get("is_valid", False)),
            parse_success=False,
            error_stage="sympy_engine",
            error_message=f"Unexpected SymPy engine error: {exc}",
        )
    timings_ms["sympy_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    timings_ms["total_ms"] = round((time.perf_counter() - t_total_start) * 1000.0, 2)

    gt_info: dict[str, Any] | None = None
    if gt_latex is not None:
        gt_norm = normalize_latex_for_eval(gt_latex)
        pred_norm = str(latex_result.get("normalized_latex", ""))
        gt_info = {
            "latex": gt_latex,
            "normalized_latex": gt_norm,
            "exact_match": bool(gt_norm and pred_norm == gt_norm),
        }

    return {
        "status": "ok",
        "error_stage": None,
        "error_message": None,
        "mode": mode,
        "model_id": active_model_id,
        "timings_ms": timings_ms,
        "preprocessing": prep,
        "components": components,
        "regions": regions,
        "predictions": predictions,
        "spatial_analysis": spatial_analysis,
        "latex_result": latex_result,
        "sympy_result": sympy_result,
        "ground_truth": gt_info,
    }


def _predictions_to_dataframe(predictions: list[SymbolPrediction]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for idx, p in enumerate(predictions):
        top3 = ", ".join(f"{lbl} ({prob:.2f})" for lbl, prob in p.top_k[:3])
        rows.append(
            {
                "idx": idx,
                "bbox": str(tuple(p.bbox)),
                "label": p.label,
                "confidence": round(float(p.confidence), 4),
                "top_3": top3,
                "group_rule": p.group_rule,
                "model_id": p.model_id,
            }
        )
    return pd.DataFrame(rows)


def _regions_to_dataframe(regions: list[SymbolRegion]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for idx, r in enumerate(regions):
        rows.append(
            {
                "region_id": idx,
                "bbox": str(tuple(r.bbox)),
                "component_ids": str(list(r.component_ids)),
                "group_rule": r.group_rule,
                "metadata": json.dumps(r.metadata, ensure_ascii=False) if r.metadata else "{}",
            }
        )
    return pd.DataFrame(rows)


def _status_badge_text(status: str) -> str:
    mapping = {
        "success": "SUCCESS",
        "unsupported": "UNSUPPORTED",
        "failed": "FAILED",
        "not_run": "NOT RUN",
    }
    return mapping.get(status, status.upper())


def _render_sympy_section(sym_res: SymPyResult) -> None:
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("latex_parse_ok", "Yes" if sym_res.latex_parse_ok else "No")
    c2.metric("expr_conversion_ok", "Yes" if sym_res.expr_conversion_ok else "No")
    c3.metric("Simplification", _status_badge_text(sym_res.simplification_status))
    c4.metric("Differentiation", _status_badge_text(sym_res.differentiation_status))
    c5.metric("Integration", _status_badge_text(sym_res.integration_status))
    c6.metric("Equation Solving", _status_badge_text(sym_res.solving_status))

    if sym_res.sympy_expr_str:
        st.markdown("**Parsed SymPy Expression (`str`)**")
        st.code(sym_res.sympy_expr_str, language="python")

    if sym_res.simplified is not None:
        st.markdown(f"**Simplified:** `{sym_res.simplified}`")
    if sym_res.evaluated is not None:
        st.markdown(f"**Evaluated:** `{sym_res.evaluated}`")
    if sym_res.derivatives:
        st.markdown("**Derivatives**")
        st.json(sym_res.derivatives)
    if sym_res.integrals:
        st.markdown("**Integrals**")
        st.json(sym_res.integrals)
    if sym_res.solutions:
        st.markdown("**Equation Solutions**")
        st.json(sym_res.solutions)
    if sym_res.matrix_info:
        st.markdown("**Matrix / Determinant Info**")
        st.json(sym_res.matrix_info)

    if sym_res.error_message:
        st.warning(f"SymPy [{sym_res.error_stage or 'info'}]: {sym_res.error_message}")


def main() -> None:
    st.set_page_config(
        page_title="Group 3 HMER — Classical ML Demo",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("Handwritten Mathematical Expression Recognition (Classical ML)")
    st.caption(
        "Group 3 Capstone System | OpenCV + HOG/Zoning/Topology Features + Classical ML "
        "(RBF SVM, Logistic Regression, k-NN, Decision Tree) + 2D Spatial Expression Tree + LaTeX + SymPy"
    )
    st.info(
        "**Active Vocabulary:** 51 mathematical symbol classes trained on writer-disjoint "
        "CROHME 2023 + HASYv2 (`38_ln` / `\\ln` is explicitly excluded due to 0 samples in both datasets)."
    )

    manifest = load_curated_manifest()
    comp_summary = load_model_comparison_summary()

    with st.sidebar:
        st.header("Pipeline Configuration")
        input_source = st.radio(
            "Input Source",
            options=["Curated Test Sample", "Upload Image"],
            index=0,
            key="input_source_radio",
        )

        selected_model_label = st.selectbox(
            "Classifier Model",
            options=list(MODEL_OPTIONS.keys()),
            index=0,
            key="classifier_select",
        )
        expected_model_id, ckpt_rel_path = MODEL_OPTIONS[selected_model_label]

        mode = st.radio(
            "Recognition Mode",
            options=[MODE_PREDICTED, MODE_ORACLE],
            index=0,
            key="mode_radio",
            help=(
                "Predicted End-to-End Pipeline runs full preprocessing -> segmentation -> grouping -> ML classification -> 2D reconstruction. "
                "Oracle Structure Mode uses ground-truth symbol bounding boxes & labels on curated dataset samples to isolate 2D structure reconstruction."
            ),
        )

        var_choice = st.selectbox(
            "SymPy Target Variable",
            options=["Auto (detected)", "x", "y", "z", "t", "n", "a", "b", "c"],
            index=0,
            key="sympy_var_select",
        )
        sympy_var = None if var_choice == "Auto (detected)" else var_choice

        st.divider()
        st.subheader("Active Model Info")
        st.write(f"**`model_id`:** `{expected_model_id}`")
        st.write(f"**Checkpoint:** `{ckpt_rel_path}`")
        if comp_summary and "models" in comp_summary:
            for rec in comp_summary["models"]:
                if rec.get("model_id") == expected_model_id:
                    st.write(
                        f"**Isolated Test Acc:** {rec['test_accuracy']:.4f} | "
                        f"**Macro F1:** {rec['test_macro_f1']:.4f}"
                    )
                    break

    input_image: np.ndarray | None = None
    input_error: str | None = None
    sample_meta: dict[str, Any] | None = None
    oracle_annotations: list[dict[str, Any]] | None = None

    if input_source == "Curated Test Sample":
        if not manifest:
            input_error = f"Curated manifest not found at {MANIFEST_PATH}."
        else:
            sample_labels = [
                f"[{item['category']}] {item['expr_id']}  ({item['latex']})"
                for item in manifest
            ]
            selected_idx = st.selectbox(
                "Select Real CROHME Test Expression (data/custom_test/manifest.json)",
                options=list(range(len(manifest))),
                format_func=lambda i: sample_labels[i],
                index=0,
                key="curated_sample_select",
            )
            sample_meta = manifest[selected_idx]
            img_path = PROJECT_ROOT / sample_meta["image_path"]
            try:
                input_image = load_image(img_path)
            except Exception as exc:
                input_error = f"Could not load dataset sample image {img_path}: {exc}"

            if mode == MODE_ORACLE and input_error is None:
                loader = get_dataset_loader()
                oracle_annotations = loader.get_expression_annotations(
                    sample_meta["expr_id"]
                )
    else:
        uploaded = st.file_uploader(
            "Upload handwritten math expression image (PNG, JPG, BMP)",
            type=["png", "jpg", "jpeg", "bmp"],
            key="image_uploader",
        )
        if uploaded is None:
            st.info("Upload a PNG, JPG, or BMP image above, or select **Curated Test Sample** in the sidebar.")
            return
        input_image, input_error = decode_uploaded_image_bytes(uploaded.getvalue())

    if input_error is not None or input_image is None:
        st.error(input_error or "Unable to load input image.")
        return

    try:
        predictor = get_predictor(ckpt_rel_path)
    except Exception as exc:
        st.error(f"Failed to load classifier checkpoint `{ckpt_rel_path}`: {exc}")
        return

    engine = get_sympy_engine()
    gt_latex = str(sample_meta["latex"]) if sample_meta is not None else None
    result = run_hmer_pipeline(
        image=input_image,
        predictor=predictor,
        mode=mode,
        oracle_annotations=oracle_annotations,
        gt_latex=gt_latex,
        sympy_variable=sympy_var,
        sympy_engine=engine,
    )

    timings = result["timings_ms"]
    status = result["status"]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Pipeline Status", status.upper())
    m2.metric("Active `model_id`", result["model_id"])
    m3.metric("Components / Regions", f"{len(result['components'])} / {len(result['regions'])}")
    m4.metric("Symbols Recognized", len(result["predictions"]))
    m5.metric("Total Time", f"{timings['total_ms']:.1f} ms")

    if status != "ok":
        st.warning(
            f"Stopped at stage `{result['error_stage']}`: {result['error_message']}"
        )

    tab_orig, tab_prep, tab_seg, tab_rec, tab_tree, tab_latex, tab_sympy, tab_time = st.tabs(
        [
            "1. Original Image",
            "2. Preprocessing",
            "3. Segmentation & Grouping",
            "4. Symbol Recognition",
            "5. 2D Spatial Tree",
            "6. LaTeX Output",
            "7. SymPy Analysis",
            "8. Stage Timings",
        ]
    )

    with tab_orig:
        st.subheader("Original Input Expression")
        st.image(
            _ensure_rgb_canvas(input_image),
            caption=f"Shape: {input_image.shape}",
            width="stretch",
        )
        if sample_meta is not None:
            st.json(sample_meta)

    with tab_prep:
        st.subheader("Image Preprocessing Stages")
        prep = result["preprocessing"]
        if prep is None:
            st.info("Preprocessing did not run for the current input/mode.")
        else:
            st.write(f"**Thresholding & Polarity Path (`method_used`):** `{prep['method_used']}`")
            col_g, col_b, col_s = st.columns(3)
            with col_g:
                st.image(prep["grayscale"], caption="Grayscale (polarity-normalized)", width="stretch")
            with col_b:
                st.image(prep["binary_uint8"], caption="Binary (0=ink, 255=bg)", width="stretch")
            with col_s:
                skel_u8 = np.where(prep["skeleton"], 0, 255).astype(np.uint8)
                st.image(skel_u8, caption="Morphological Skeleton", width="stretch")

    with tab_seg:
        st.subheader("Connected Components vs Grouped Symbol Regions")
        prep = result["preprocessing"]
        if prep is None:
            st.info("Segmentation did not run.")
        else:
            c_left, c_right = st.columns(2)
            with c_left:
                comp_vis = render_component_boxes(prep["grayscale"], result["components"])
                st.image(
                    comp_vis,
                    caption=f"8-Connected Components ({len(result['components'])})",
                    width="stretch",
                )
            with c_right:
                reg_vis = render_region_boxes(prep["grayscale"], result["regions"])
                st.image(
                    reg_vis,
                    caption=f"Grouped SymbolRegions ({len(result['regions'])})",
                    width="stretch",
                )
            if result["regions"]:
                st.markdown("**Grouped `SymbolRegion` Metadata**")
                st.dataframe(_regions_to_dataframe(result["regions"]), width="stretch")

    with tab_rec:
        st.subheader("Bounding-Box Overlay & Symbol Predictions")
        prep = result["preprocessing"]
        preds: list[SymbolPrediction] = result["predictions"]
        if prep is None or not preds:
            st.info("No recognized symbol predictions to display.")
        else:
            overlay_img = render_prediction_overlay(prep["grayscale"], preds)
            st.image(
                overlay_img,
                caption=f"Symbol Predictions Overlay (`model_id={result['model_id']}`)",
                width="stretch",
            )
            st.dataframe(_predictions_to_dataframe(preds), width="stretch")

            with st.expander("Normalized 32x32 Symbol Crops"):
                n_cols = min(8, max(1, len(preds)))
                cols = st.columns(n_cols)
                for i, p in enumerate(preds):
                    if p.normalized_32x32 is not None:
                        cols[i % n_cols].image(
                            p.normalized_32x32,
                            caption=f"#{i}: {p.label} ({p.confidence:.2f})",
                            width="content",
                        )

    with tab_tree:
        st.subheader("2D Spatial Reconstruction (`ExpressionTree`)")
        sa_out = result["spatial_analysis"]
        if sa_out is None:
            st.info("No ExpressionTree available.")
        else:
            tree = sa_out["expression_tree"]
            st.markdown("**Hierarchical `ExpressionTree` (`pretty_tree()`)**")
            st.code(tree.pretty_tree() if tree is not None else "<empty>", language="text")

            col_meta, col_amb = st.columns(2)
            with col_meta:
                st.markdown("**`spatial_metadata`**")
                st.json(sa_out.get("spatial_metadata", {}))
            with col_amb:
                st.markdown("**`unresolved_or_ambiguous` Resolution Log**")
                amb_log = sa_out.get("unresolved_or_ambiguous", [])
                if amb_log:
                    st.json(amb_log)
                else:
                    st.success("No contextual overrides or low-confidence ambiguities triggered.")

    with tab_latex:
        st.subheader("Generated LaTeX & Rendered Expression")
        lr = result["latex_result"]
        if lr is None:
            st.info("No LaTeX generated.")
        else:
            valid_badge = "VALID SYNTAX" if lr["is_valid"] else f"INVALID: {lr['validation_error']}"
            if lr["is_valid"]:
                st.success(f"Syntax Validation: {valid_badge}")
            else:
                st.error(f"Syntax Validation: {valid_badge}")

            st.markdown("**Generated LaTeX Source**")
            st.code(lr["latex"], language="latex")
            st.markdown("**Canonical Normalized LaTeX**")
            st.code(lr["normalized_latex"], language="latex")

            if lr["latex"]:
                st.markdown("**Rendered Expression (`st.latex`)**")
                st.latex(lr["latex"])

            gt_info = result["ground_truth"]
            if gt_info is not None:
                st.divider()
                st.markdown("**Ground-Truth Comparison (Curated Test Sample)**")
                g1, g2, g3 = st.columns(3)
                g1.markdown(f"**GT LaTeX:** `{gt_info['latex']}`")
                g2.markdown(f"**GT Normalized:** `{gt_info['normalized_latex']}`")
                g3.metric(
                    "Exact Normalized Match",
                    "MATCH" if gt_info["exact_match"] else "MISMATCH",
                )
                st.latex(gt_info["latex"])

    with tab_sympy:
        st.subheader("SymPy Symbolic Analysis")
        sym_res: SymPyResult | None = result["sympy_result"]
        default_latex = (
            result["latex_result"]["latex"]
            if result["latex_result"] is not None
            else ""
        )
        if st.session_state.get("_last_pred_latex") != default_latex:
            st.session_state["_last_pred_latex"] = default_latex
            st.session_state["sympy_custom_latex"] = default_latex
        custom_latex = st.text_input(
            "Optional: Test Custom LaTeX in SymPy (leave unchanged to analyze predicted LaTeX)",
            key="sympy_custom_latex",
        )
        if custom_latex.strip() != default_latex.strip() or sym_res is None:
            sym_res = engine.analyze(custom_latex, variable=sympy_var)
        _render_sympy_section(sym_res)

    with tab_time:
        st.subheader("Stage-by-Stage Processing Times")
        timing_rows = [
            {"stage": k, "duration_ms": v} for k, v in timings.items()
        ]
        st.dataframe(pd.DataFrame(timing_rows), width="stretch")


if __name__ == "__main__":
    main()
