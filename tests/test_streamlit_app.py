from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from app.streamlit_app import (
    MODE_ORACLE,
    MODE_PREDICTED,
    decode_uploaded_image_bytes,
    get_predictor,
    is_blank_image,
    run_hmer_pipeline,
)

APP_PATH = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_streamlit_apptest_initial_render_and_sympy() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert not at.exception
    assert len(at.title) >= 1
    assert "Handwritten Mathematical Expression Recognition" in at.title[0].value

    metric_map = {m.label: m.value for m in at.metric}
    assert metric_map.get("Pipeline Status") == "OK"
    assert metric_map.get("Active `model_id`") == "svm_rbf"
    assert int(metric_map.get("Symbols Recognized", "0")) >= 1
    assert metric_map.get("latex_parse_ok") == "Yes"
    assert metric_map.get("expr_conversion_ok") == "Yes"
    assert metric_map.get("Simplification") == "SUCCESS"
    assert metric_map.get("Differentiation") == "SUCCESS"
    assert metric_map.get("Integration") == "SUCCESS"

    code_blocks = "\n".join(c.value for c in at.code)
    assert "sqrt" in code_blocks


def test_streamlit_apptest_switch_classifier_and_oracle_mode() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    at.selectbox(key="classifier_select").set_value(
        "Logistic Regression [logistic_regression]"
    )
    at.selectbox(key="curated_sample_select").set_value(2)
    at.run()
    assert not at.exception

    metric_map = {m.label: m.value for m in at.metric}
    assert metric_map.get("Pipeline Status") == "OK"
    assert metric_map.get("Active `model_id`") == "logistic_regression"

    at.radio(key="mode_radio").set_value(MODE_ORACLE)
    at.run()
    assert not at.exception

    metric_map = {m.label: m.value for m in at.metric}
    assert metric_map.get("Pipeline Status") == "OK"
    assert metric_map.get("Active `model_id`") == "oracle_gt"
    assert metric_map.get("Exact Normalized Match") == "MATCH"
    assert metric_map.get("latex_parse_ok") == "Yes"
    assert metric_map.get("expr_conversion_ok") == "Yes"

    at.text_input(key="sympy_custom_latex").set_value(r"\frac{1}{")
    at.run()
    assert not at.exception
    metric_map = {m.label: m.value for m in at.metric}
    assert metric_map.get("latex_parse_ok") == "No"
    assert metric_map.get("expr_conversion_ok") == "No"
    assert len(at.warning) >= 1


def test_helper_decode_invalid_corrupt_and_valid_bytes() -> None:
    arr, err = decode_uploaded_image_bytes(b"")
    assert arr is None and err is not None and "empty" in err.lower()

    arr, err = decode_uploaded_image_bytes(b"not-a-valid-png-or-jpg-stream")
    assert arr is None and err is not None and "invalid" in err.lower()

    buf_tiny = io.BytesIO()
    Image.new("L", (2, 2), color=255).save(buf_tiny, format="PNG")
    arr, err = decode_uploaded_image_bytes(buf_tiny.getvalue())
    assert arr is None and err is not None and "too small" in err.lower()

    buf_valid = io.BytesIO()
    Image.new("RGBA", (64, 48), color=(0, 0, 0, 0)).save(buf_valid, format="PNG")
    arr, err = decode_uploaded_image_bytes(buf_valid.getvalue())
    assert err is None and arr is not None
    assert arr.shape == (48, 64, 3)
    assert arr.dtype == np.uint8
    assert np.all(arr == 255)


def test_pipeline_graceful_handling_blank_and_oracle_upload() -> None:
    predictor = get_predictor("models/best_model.joblib")
    blank = np.full((80, 160), 255, dtype=np.uint8)
    assert is_blank_image(blank)

    res_blank = run_hmer_pipeline(blank, predictor=predictor, mode=MODE_PREDICTED)
    assert res_blank["status"] == "blank_image"
    assert res_blank["error_stage"] == "preprocessing"
    assert res_blank["predictions"] == []

    res_oracle_missing = run_hmer_pipeline(
        blank, predictor=predictor, mode=MODE_ORACLE, oracle_annotations=None
    )
    assert res_oracle_missing["status"] == "oracle_unavailable"
    assert res_oracle_missing["error_stage"] == "input"
