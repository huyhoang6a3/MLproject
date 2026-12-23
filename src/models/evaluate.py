from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.models.train import (
    DEFAULT_CACHE_PATH,
    DEFAULT_MODELS_DIR,
    DEFAULT_RESULTS_DIR,
    MODEL_IDS,
    build_or_load_feature_cache,
)
from src.utils import ensure_dir, get_logger, get_project_root, load_json, save_json

LOGGER = get_logger("src.models.evaluate")

HARD_CONFUSION_PAIRS: tuple[tuple[str, str], ...] = (
    (r"\partial", "2"),
    (r"\sum", "E"),
    (r"\times", "x"),
    (r"\int", "f"),
)

DISPLAY_NAMES: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "knn": "k-NN (PCA)",
    "decision_tree": "Decision Tree",
    "svm_rbf": "SVM (RBF + PCA)",
}


def _resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else get_project_root() / p


def _format_symbol_tick(label: str) -> str:
    return label


def _measure_inference_times(
    pipeline: Any,
    X_test: np.ndarray,
    single_n: int = 200,
) -> dict[str, float]:
    n_single = min(single_n, len(X_test))
    _ = pipeline.predict_proba(X_test[:1])

    t0 = time.perf_counter()
    for i in range(n_single):
        _ = pipeline.predict_proba(X_test[i : i + 1])
    single_total_s = time.perf_counter() - t0
    single_ms = (single_total_s / max(n_single, 1)) * 1000.0

    t1 = time.perf_counter()
    y_prob = pipeline.predict_proba(X_test)
    batch_total_s = time.perf_counter() - t1
    batch_ms_total = batch_total_s * 1000.0
    batch_ms_per_sample = batch_ms_total / max(len(X_test), 1)

    return {
        "single_sample_ms": round(single_ms, 4),
        "batch_total_ms": round(batch_ms_total, 2),
        "batch_ms_per_sample": round(batch_ms_per_sample, 4),
        "y_prob": y_prob,
    }


def _compute_hard_pair_confusion(
    cm: np.ndarray,
    class_ids: list[int],
    id_to_latex: dict[int, str],
) -> list[dict[str, Any]]:
    latex_to_idx = {id_to_latex[cid]: idx for idx, cid in enumerate(class_ids)}
    rows: list[dict[str, Any]] = []
    for sym_a, sym_b in HARD_CONFUSION_PAIRS:
        idx_a = latex_to_idx.get(sym_a)
        idx_b = latex_to_idx.get(sym_b)
        if idx_a is None or idx_b is None:
            continue
        tot_a = int(cm[idx_a].sum())
        tot_b = int(cm[idx_b].sum())
        aa = int(cm[idx_a, idx_a])
        ab = int(cm[idx_a, idx_b])
        bb = int(cm[idx_b, idx_b])
        ba = int(cm[idx_b, idx_a])
        rows.append(
            {
                "pair": f"{sym_a} vs {sym_b}",
                "sym_a": sym_a,
                "sym_b": sym_b,
                "true_a_total": tot_a,
                "a_correct": aa,
                "a_pred_as_b": ab,
                "a_to_b_rate": round(ab / tot_a, 6) if tot_a > 0 else 0.0,
                "true_b_total": tot_b,
                "b_correct": bb,
                "b_pred_as_a": ba,
                "b_to_a_rate": round(ba / tot_b, 6) if tot_b > 0 else 0.0,
                "mutual_confusions": ab + ba,
                "mutual_confusion_rate": round((ab + ba) / max(tot_a + tot_b, 1), 6),
            }
        )
    return rows


def _plot_model_comparison_bar(
    records: list[dict[str, Any]],
    best_model_id: str,
    out_path: Path,
) -> None:
    plt.rcParams["axes.unicode_minus"] = False
    names = [
        f"{DISPLAY_NAMES.get(r['model_id'], r['model_id'])}"
        + ("\n(Selected)" if r["model_id"] == best_model_id else "")
        for r in records
    ]
    cv_f1 = [r["cv_macro_f1_mean"] for r in records]
    val_f1 = [r["val_macro_f1"] for r in records]
    test_acc = [r["test_accuracy"] for r in records]
    test_f1 = [r["test_macro_f1"] for r in records]

    x = np.arange(len(records))
    width = 0.19

    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=180)
    b1 = ax.bar(x - 1.5 * width, cv_f1, width, label="CV Macro F1 (5-fold)", color="#4C72B0")
    b2 = ax.bar(x - 0.5 * width, val_f1, width, label="Val Macro F1", color="#55A868")
    b3 = ax.bar(x + 0.5 * width, test_acc, width, label="Test Accuracy", color="#C44E52")
    b4 = ax.bar(x + 1.5 * width, test_f1, width, label="Test Macro F1", color="#8172B3")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_ylabel("Score")
    ax.set_title("Classical ML Model Comparison (5-Fold Writer-Disjoint CV, Val, Untouched Test)")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0.0, 1.08)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _normalize_cm_rows(cm: np.ndarray) -> np.ndarray:
    row_sums = cm.sum(axis=1, keepdims=True).astype(np.float64)
    return np.divide(cm.astype(np.float64), np.where(row_sums == 0, 1.0, row_sums))


def _plot_confusion_matrix_best(
    cm: np.ndarray,
    labels: list[str],
    model_id: str,
    test_acc: float,
    test_f1: float,
    out_path: Path,
) -> None:
    cm_norm = _normalize_cm_rows(cm)
    ticks = [_format_symbol_tick(lbl) for lbl in labels]
    fig, ax = plt.subplots(figsize=(16, 14), dpi=180)
    sns.heatmap(
        cm_norm,
        ax=ax,
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        xticklabels=ticks,
        yticklabels=ticks,
        cbar_kws={"label": "Row-Normalized Recall"},
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(
        f"Best Model Confusion Matrix: {DISPLAY_NAMES.get(model_id, model_id)} "
        f"(Test Acc={test_acc:.4f}, Macro F1={test_f1:.4f})"
    )
    ax.tick_params(axis="x", labelsize=7, rotation=90)
    ax.tick_params(axis="y", labelsize=7, rotation=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_confusion_matrices_all4(
    cms: dict[str, np.ndarray],
    records_by_id: dict[str, dict[str, Any]],
    labels: list[str],
    out_path: Path,
) -> None:
    ticks = [_format_symbol_tick(lbl) for lbl in labels]
    fig, axes = plt.subplots(2, 2, figsize=(18, 16), dpi=160)
    for ax, model_id in zip(axes.ravel(), MODEL_IDS):
        cm_norm = _normalize_cm_rows(cms[model_id])
        rec = records_by_id[model_id]
        sns.heatmap(
            cm_norm,
            ax=ax,
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            xticklabels=ticks,
            yticklabels=ticks,
            cbar=False,
        )
        ax.set_title(
            f"{DISPLAY_NAMES.get(model_id, model_id)} | "
            f"Acc={rec['test_accuracy']:.4f}, Macro F1={rec['test_macro_f1']:.4f}",
            fontsize=11,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.tick_params(axis="x", labelsize=5.5, rotation=90)
        ax.tick_params(axis="y", labelsize=5.5, rotation=0)

    fig.suptitle("51-Class Test Confusion Matrices Across All 4 Classical ML Models", fontsize=14, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_hard_pairs_confusion(
    hard_pairs_by_model: dict[str, list[dict[str, Any]]],
    out_path: Path,
) -> None:
    pair_names = [row["pair"] for row in hard_pairs_by_model[MODEL_IDS[0]]]
    n_pairs = len(pair_names)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=180)
    x = np.arange(len(MODEL_IDS))
    width = 0.34
    model_labels = [DISPLAY_NAMES.get(mid, mid) for mid in MODEL_IDS]

    for idx, (ax, pair_label) in enumerate(zip(axes.ravel(), pair_names)):
        a_to_b = [hard_pairs_by_model[mid][idx]["a_to_b_rate"] * 100.0 for mid in MODEL_IDS]
        b_to_a = [hard_pairs_by_model[mid][idx]["b_to_a_rate"] * 100.0 for mid in MODEL_IDS]
        sym_a = hard_pairs_by_model[MODEL_IDS[0]][idx]["sym_a"]
        sym_b = hard_pairs_by_model[MODEL_IDS[0]][idx]["sym_b"]

        bars1 = ax.bar(x - width / 2, a_to_b, width, label=f"{sym_a} -> {sym_b}", color="#DD8452")
        bars2 = ax.bar(x + width / 2, b_to_a, width, label=f"{sym_b} -> {sym_a}", color="#4C72B0")

        for bar in list(bars1) + list(bars2):
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

        ax.set_title(f"Hard Pair: {pair_label}")
        ax.set_ylabel("Confusion Rate (%)")
        ax.set_xticks(x)
        ax.set_xticklabels(model_labels, rotation=15, ha="right", fontsize=8.5)
        max_rate = max(a_to_b + b_to_a + [5.0])
        ax.set_ylim(0.0, max_rate * 1.25 + 1.0)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("Targeted Hard-Pair Confusion Rates on Untouched Test Set (4,449 Symbols)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def evaluate_all_models(
    cache_path: str | Path = DEFAULT_CACHE_PATH,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    cache = build_or_load_feature_cache(cache_path=cache_path, force_rebuild=False)
    X_test_feat = cache["X_test_feat"]
    y_test = cache["y_test"]

    resolved_models_dir = _resolve_path(models_dir)
    resolved_results_dir = ensure_dir(results_dir)
    reports_dir = ensure_dir(resolved_results_dir / "classification_reports")
    figures_dir = ensure_dir(resolved_results_dir / "figures")

    cv_json_path = resolved_results_dir / "cv_gridsearch_results.json"
    cv_summary = load_json(cv_json_path) if cv_json_path.exists() else {}
    selected_best_id = cv_summary.get("selected_best_model")

    if not selected_best_id and (resolved_models_dir / "best_model.joblib").exists():
        selected_best_id = joblib.load(resolved_models_dir / "best_model.joblib").get("model_id")

    comparison_records: list[dict[str, Any]] = []
    records_by_id: dict[str, dict[str, Any]] = {}
    cms: dict[str, np.ndarray] = {}
    hard_pairs_by_model: dict[str, list[dict[str, Any]]] = {}
    class_ids_ref: list[int] | None = None
    labels_ref: list[str] | None = None

    for model_id in MODEL_IDS:
        ckpt_path = resolved_models_dir / f"{model_id}.joblib"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing trained model checkpoint: {ckpt_path}")

        artifact = joblib.load(ckpt_path)
        pipeline = artifact["pipeline"]
        active_class_ids = [int(c) for c in artifact["active_class_ids"]]
        id_to_latex = {int(k): str(v) for k, v in artifact["id_to_latex"].items()}
        class_labels = [id_to_latex[cid] for cid in active_class_ids]
        if class_ids_ref is None:
            class_ids_ref = active_class_ids
            labels_ref = class_labels

        timing = _measure_inference_times(pipeline, X_test_feat, single_n=200)
        y_prob = timing.pop("y_prob")
        classes_order = np.asarray(pipeline.classes_, dtype=np.int64)
        y_pred = classes_order[np.argmax(y_prob, axis=1)]

        test_acc = float(accuracy_score(y_test, y_pred))
        test_macro_p = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        test_macro_r = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        test_macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        test_weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

        cm = confusion_matrix(y_test, y_pred, labels=active_class_ids)
        cms[model_id] = cm
        hard_pairs = _compute_hard_pair_confusion(cm, active_class_ids, id_to_latex)
        hard_pairs_by_model[model_id] = hard_pairs

        report_dict = classification_report(
            y_test,
            y_pred,
            labels=active_class_ids,
            target_names=class_labels,
            output_dict=True,
            zero_division=0,
        )
        report_txt = classification_report(
            y_test,
            y_pred,
            labels=active_class_ids,
            target_names=class_labels,
            digits=4,
            zero_division=0,
        )
        save_json(
            {
                "model_id": model_id,
                "test_samples": int(len(y_test)),
                "report": report_dict,
                "hard_pairs": hard_pairs,
            },
            reports_dir / f"{model_id}_report.json",
        )
        with (reports_dir / f"{model_id}_report.txt").open("w", encoding="utf-8") as fh:
            fh.write(f"Model: {model_id}\nTest samples: {len(y_test)}\n\n")
            fh.write(report_txt)

        val_metrics = artifact.get("val_metrics", {})
        rec = {
            "model_id": model_id,
            "display_name": DISPLAY_NAMES.get(model_id, model_id),
            "is_best_model": bool(model_id == selected_best_id),
            "best_params": artifact.get("best_params", {}),
            "cv_macro_f1_mean": round(float(artifact.get("cv_macro_f1_mean", 0.0)), 6),
            "cv_macro_f1_std": round(float(artifact.get("cv_macro_f1_std", 0.0)), 6),
            "val_accuracy": round(float(val_metrics.get("accuracy", 0.0)), 6),
            "val_macro_f1": round(float(val_metrics.get("macro_f1", 0.0)), 6),
            "test_accuracy": round(test_acc, 6),
            "test_macro_precision": round(test_macro_p, 6),
            "test_macro_recall": round(test_macro_r, 6),
            "test_macro_f1": round(test_macro_f1, 6),
            "test_weighted_f1": round(test_weighted_f1, 6),
            "train_total_seconds": round(float(artifact.get("total_train_seconds", 0.0)), 3),
            "single_sample_ms": timing["single_sample_ms"],
            "batch_total_ms": timing["batch_total_ms"],
            "batch_ms_per_sample": timing["batch_ms_per_sample"],
            "hard_pairs": hard_pairs,
        }
        comparison_records.append(rec)
        records_by_id[model_id] = rec

        LOGGER.info(
            "[TEST %s] Acc=%.4f | Macro P=%.4f | Macro R=%.4f | Macro F1=%.4f | "
            "Single=%.3f ms | Batch=%.1f ms",
            model_id,
            test_acc,
            test_macro_p,
            test_macro_r,
            test_macro_f1,
            timing["single_sample_ms"],
            timing["batch_total_ms"],
        )

    assert class_ids_ref is not None and labels_ref is not None
    if not selected_best_id:
        selected_best_id = max(comparison_records, key=lambda r: r["val_macro_f1"])["model_id"]

    csv_path = resolved_results_dir / "model_comparison.csv"
    csv_fields = [
        "model_id",
        "display_name",
        "is_best_model",
        "cv_macro_f1_mean",
        "cv_macro_f1_std",
        "val_accuracy",
        "val_macro_f1",
        "test_accuracy",
        "test_macro_precision",
        "test_macro_recall",
        "test_macro_f1",
        "test_weighted_f1",
        "train_total_seconds",
        "single_sample_ms",
        "batch_total_ms",
        "batch_ms_per_sample",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        for rec in comparison_records:
            writer.writerow({k: rec[k] for k in csv_fields})

    _plot_model_comparison_bar(
        comparison_records,
        best_model_id=str(selected_best_id),
        out_path=figures_dir / "model_comparison_bar.png",
    )
    best_rec = records_by_id[str(selected_best_id)]
    _plot_confusion_matrix_best(
        cm=cms[str(selected_best_id)],
        labels=labels_ref,
        model_id=str(selected_best_id),
        test_acc=best_rec["test_accuracy"],
        test_f1=best_rec["test_macro_f1"],
        out_path=figures_dir / "confusion_matrix_best.png",
    )
    _plot_confusion_matrices_all4(
        cms=cms,
        records_by_id=records_by_id,
        labels=labels_ref,
        out_path=figures_dir / "confusion_matrices_all4.png",
    )
    _plot_hard_pairs_confusion(
        hard_pairs_by_model=hard_pairs_by_model,
        out_path=figures_dir / "hard_pairs_confusion.png",
    )

    payload = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "test_samples": int(len(y_test)),
        "num_active_classes": len(class_ids_ref),
        "selected_best_model": str(selected_best_id),
        "selection_policy": "Selected strictly by CV + Val Macro F1 prior to test evaluation",
        "models": comparison_records,
        "artifacts": {
            "csv": str(csv_path),
            "classification_reports_dir": str(reports_dir),
            "figures": [
                str(figures_dir / "model_comparison_bar.png"),
                str(figures_dir / "confusion_matrix_best.png"),
                str(figures_dir / "confusion_matrices_all4.png"),
                str(figures_dir / "hard_pairs_confusion.png"),
            ],
        },
    }
    save_json(payload, resolved_results_dir / "model_comparison.json")
    LOGGER.info("Saved evaluation JSON/CSV, classification reports, and 4 figures.")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all 4 classical ML models on untouched test split.")
    parser.add_argument("--cache-path", default=str(DEFAULT_CACHE_PATH))
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    args = parser.parse_args()

    evaluate_all_models(
        cache_path=args.cache_path,
        models_dir=args.models_dir,
        results_dir=args.results_dir,
    )


if __name__ == "__main__":
    main()
