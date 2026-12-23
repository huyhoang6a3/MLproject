from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.data.dataset_loader import DatasetLoader
from src.utils import ensure_dir, get_logger, get_project_root, save_json, set_global_seed

logger = get_logger(__name__)


def _check_one_image(args: tuple[Path, str]) -> str | None:
    full_path, rel = args
    if not full_path.exists():
        return rel
    try:
        with Image.open(full_path) as im:
            _ = im.size
    except Exception:
        return rel
    return None


def _verify_images_readable(
    loader: DatasetLoader, rel_paths: list[str]
) -> tuple[int, list[str]]:
    tasks = [(loader.resolve_path(rel), str(rel)) for rel in rel_paths]
    bad_paths: list[str] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(_check_one_image, tasks, chunksize=256):
            if res is not None:
                bad_paths.append(res)
    return len(tasks), bad_paths


def _compute_writer_overlaps(df: pd.DataFrame) -> dict[str, int]:
    writers_by_split: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        sub = df[df["split"] == split]
        writers_by_split[split] = set(sub["writer"].dropna().astype(str).tolist())

    return {
        "train_val": len(writers_by_split["train"] & writers_by_split["val"]),
        "train_test": len(writers_by_split["train"] & writers_by_split["test"]),
        "val_test": len(writers_by_split["val"] & writers_by_split["test"]),
    }


def build_splits_manifest(
    loader: DatasetLoader, verify_images: bool = True
) -> dict[str, Any]:
    sym_df = loader.load_symbols_df(only_valid_images=True, only_in_label_set=True)
    expr_df = loader.load_expressions_df(only_all_in_label_set=False)

    sym_overlaps = _compute_writer_overlaps(sym_df)
    expr_overlaps = _compute_writer_overlaps(expr_df)

    if any(v != 0 for v in sym_overlaps.values()):
        raise RuntimeError(f"Symbol writer overlap detected across splits: {sym_overlaps}")
    if any(v != 0 for v in expr_overlaps.values()):
        raise RuntimeError(f"Expression writer overlap detected across splits: {expr_overlaps}")

    sym_checked, sym_bad = (0, [])
    expr_checked, expr_bad = (0, [])
    if verify_images:
        sym_checked, sym_bad = _verify_images_readable(
            loader, sym_df["image"].astype(str).tolist()
        )
        expr_checked, expr_bad = _verify_images_readable(
            loader, expr_df["image"].astype(str).tolist()
        )

    sym_splits_summary: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        sub = sym_df[sym_df["split"] == split]
        sym_splits_summary[split] = {
            "count": int(len(sub)),
            "crohme_count": int((sub["source"] == "CROHME2023").sum()),
            "hasy_count": int((sub["source"] == "HASYv2").sum()),
            "num_writers": int(sub["writer"].nunique()),
            "num_active_classes_present": int(sub["class_id"].nunique()),
        }

    expr_splits_summary: dict[str, Any] = {}
    expr_ids_by_split: dict[str, list[str]] = {}
    for split in ("train", "val", "test"):
        sub = expr_df[expr_df["split"] == split]
        expr_splits_summary[split] = {
            "count": int(len(sub)),
            "all_in_label_set_count": int((sub["all_in_label_set"] == 1).sum()),
            "non_touching_all_in_label_set_count": int(
                ((sub["all_in_label_set"] == 1) & (sub["n_touching"] == 0)).sum()
            ),
            "num_writers": int(sub["writer"].nunique()),
        }
        expr_ids_by_split[split] = sub["expr_id"].astype(str).tolist()

    return {
        "dataset_root": str(loader.dataset_root),
        "writer_overlap_checks": {
            "symbols": sym_overlaps,
            "expressions": expr_overlaps,
            "zero_leakage_verified": True,
        },
        "image_readability_checks": {
            "verified": bool(verify_images),
            "checked_symbol_images": sym_checked,
            "unreadable_symbol_images": sym_bad,
            "checked_expression_images": expr_checked,
            "unreadable_expression_images": expr_bad,
            "all_images_readable": (len(sym_bad) == 0 and len(expr_bad) == 0),
        },
        "symbols_by_split": sym_splits_summary,
        "expressions_by_split": expr_splits_summary,
        "expression_ids_by_split": expr_ids_by_split,
    }


def build_custom_test_manifest(loader: DatasetLoader) -> dict[str, Any]:
    expr_df = loader.load_expressions_df(only_all_in_label_set=True)
    test_df = expr_df[expr_df["split"] == "test"].copy()
    test_df = test_df.sort_values(
        by=["n_touching", "n_symbols", "expr_id"], ascending=[True, True, True]
    ).reset_index(drop=True)

    proj_root = get_project_root()

    def _pick(mask: pd.Series, category: str, limit: int, used: set[str]) -> list[dict[str, Any]]:
        picks: list[dict[str, Any]] = []
        sub = test_df[mask]
        for _, row in sub.iterrows():
            eid = str(row["expr_id"])
            if eid in used:
                continue
            abs_img = loader.resolve_path(str(row["image"])).resolve()
            try:
                rel_from_proj = abs_img.relative_to(proj_root.resolve()).as_posix()
            except ValueError:
                rel_from_proj = abs_img.as_posix()
            used.add(eid)
            picks.append(
                {
                    "expr_id": eid,
                    "category": category,
                    "split": "test",
                    "image_path": rel_from_proj,
                    "latex": str(row["latex"]),
                    "n_symbols": int(row["n_symbols"]),
                    "n_touching": int(row["n_touching"]),
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                    "writer": str(row["writer"]),
                }
            )
            if len(picks) >= limit:
                break
        return picks

    ltx = test_df["latex"].astype(str)
    has_frac = ltx.str.contains(r"\\frac", regex=True, na=False)
    has_sqrt = ltx.str.contains(r"\\sqrt", regex=True, na=False)
    has_int = ltx.str.contains(r"\\int", regex=True, na=False)
    has_sum = ltx.str.contains(r"\\sum", regex=True, na=False)
    has_pow = ltx.str.contains(r"\^", regex=True, na=False)
    has_eq_or_op = ltx.str.contains(r"[=+\-]", regex=True, na=False)

    used_ids: set[str] = set()
    items: list[dict[str, Any]] = []

    nested_mask = (has_frac & has_sqrt) | (
        ltx.str.count(r"\\frac") >= 2
    ) | (has_frac & has_pow) | (has_sqrt & has_pow)
    items.extend(_pick(nested_mask, "nested_structures", 4, used_ids))
    items.extend(_pick(has_sum, "summations", 3, used_ids))
    items.extend(_pick(has_int, "integrals", 4, used_ids))
    items.extend(_pick(has_sqrt & ~has_frac, "roots", 4, used_ids))
    items.extend(_pick(has_frac & ~has_sqrt, "fractions", 4, used_ids))
    items.extend(
        _pick(has_pow & ~has_frac & ~has_sqrt & ~has_int & ~has_sum, "powers", 4, used_ids)
    )
    items.extend(
        _pick(
            has_eq_or_op & ~has_frac & ~has_sqrt & ~has_int & ~has_sum & ~has_pow,
            "simple_equations",
            4,
            used_ids,
        )
    )

    categories_present = sorted({item["category"] for item in items})
    return {
        "description": (
            "Curated diverse real CROHME test-split expressions (all_in_label_set == 1) "
            "referencing dataset files in-place without duplication."
        ),
        "split": "test",
        "total_curated_expressions": len(items),
        "categories": categories_present,
        "expressions": items,
    }


def build_class_counts_df(loader: DatasetLoader) -> pd.DataFrame:
    classes_df = loader.load_classes_df()
    sym_df = loader.load_symbols_df(only_valid_images=True, only_in_label_set=True)
    active_set = set(loader.label_mapper.active_class_ids)

    rows: list[dict[str, Any]] = []
    for _, crow in classes_df.iterrows():
        cid = int(crow["class_id"])
        sub = sym_df[sym_df["class_id"].astype(int) == cid]

        c_tr = int(((sub["source"] == "CROHME2023") & (sub["split"] == "train")).sum())
        c_va = int(((sub["source"] == "CROHME2023") & (sub["split"] == "val")).sum())
        c_te = int(((sub["source"] == "CROHME2023") & (sub["split"] == "test")).sum())
        h_tr = int(((sub["source"] == "HASYv2") & (sub["split"] == "train")).sum())
        h_va = int(((sub["source"] == "HASYv2") & (sub["split"] == "val")).sum())
        h_te = int(((sub["source"] == "HASYv2") & (sub["split"] == "test")).sum())

        tot_tr = c_tr + h_tr
        tot_va = c_va + h_va
        tot_te = c_te + h_te
        tot = tot_tr + tot_va + tot_te

        rows.append(
            {
                "class_id": cid,
                "latex": str(crow["latex"]).strip(),
                "class_name": str(crow["class_name"]).strip(),
                "active": cid in active_set,
                "crohme_train": c_tr,
                "crohme_val": c_va,
                "crohme_test": c_te,
                "hasy_train": h_tr,
                "hasy_val": h_va,
                "hasy_test": h_te,
                "total_train": tot_tr,
                "total_val": tot_va,
                "total_test": tot_te,
                "total": tot,
                "reason": str(crow["ly_do"]).strip(),
            }
        )
    return pd.DataFrame(rows)


def plot_class_distribution(
    counts_df: pd.DataFrame, out_path: str | Path, target_min_train: int = 140
) -> Path:
    df_sorted = counts_df.sort_values(by="total", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_sorted))

    colors = []
    for _, r in df_sorted.iterrows():
        if not bool(r["active"]):
            colors.append("#d62728")
        elif int(r["total_train"]) < target_min_train:
            colors.append("#ff7f0e")
        else:
            colors.append("#1f77b4")

    fig, ax = plt.subplots(figsize=(12, 13), dpi=150)
    bars = ax.barh(y_pos, df_sorted["total"].to_numpy(), color=colors, edgecolor="none")

    labels = [
        f"{int(r['class_id']):02d}: {r['class_name']}" for _, r in df_sorted.iterrows()
    ]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Total 32x32 Symbol Samples (Train + Val + Test)", fontsize=10)
    ax.set_title(
        "Group 3 HMER Symbol Class Distribution (51 Active Classes + 1 Excluded 38_ln)",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for bar, (_, r) in zip(bars, df_sorted.iterrows()):
        val = int(r["total"])
        tr_val = int(r["total_train"])
        suffix = " [EXCLUDED: 0 samples]" if not bool(r["active"]) else f" (train={tr_val})"
        ax.text(
            val + 25,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val}{suffix}",
            va="center",
            ha="left",
            fontsize=7,
        )

    ax.set_xlim(0, int(df_sorted["total"].max()) + 650)
    plt.tight_layout()

    out = Path(out_path)
    if not out.is_absolute():
        out = get_project_root() / out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_symbol_samples_grid(
    loader: DatasetLoader, counts_df: pd.DataFrame, out_path: str | Path
) -> Path:
    sym_df = loader.load_symbols_df(only_valid_images=True, only_in_label_set=True)
    sym_df = sym_df.sort_values(
        by=["split"], key=lambda s: s.map({"train": 0, "val": 1, "test": 2}).fillna(3)
    )

    first_by_cid: dict[int, str] = {}
    for _, r in sym_df.iterrows():
        cid = int(r["class_id"])
        if cid not in first_by_cid:
            first_by_cid[cid] = str(r["image"])

    n_cols = 8
    n_rows = 7
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 14), dpi=150)
    axes_flat = axes.ravel()

    for idx, ax in enumerate(axes_flat):
        if idx >= len(counts_df):
            ax.axis("off")
            continue
        row = counts_df.iloc[idx]
        cid = int(row["class_id"])
        cname = str(row["class_name"])
        if cid in first_by_cid:
            img_path = loader.resolve_path(first_by_cid[cid])
            with Image.open(img_path) as im:
                arr = np.asarray(im.convert("L"), dtype=np.uint8)
            ax.imshow(arr, cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{cname}\n(n={int(row['total'])})", fontsize=8)
        else:
            ax.imshow(np.full((32, 32), 240, dtype=np.uint8), cmap="gray", vmin=0, vmax=255)
            ax.text(
                16,
                16,
                "EXCLUDED\n0 samples",
                ha="center",
                va="center",
                fontsize=7,
                color="red",
                fontweight="bold",
            )
            ax.set_title(f"{cname}\n(n=0)", fontsize=8, color="red")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "Group 3 HMER Vocabulary: Representative 32x32 Samples (0=ink, 255=bg)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    out = Path(out_path)
    if not out.is_absolute():
        out = get_project_root() / out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def run_data_analysis(
    dataset_root: str | Path = "dataset/dataset_nhom3_v1",
    verify_images: bool = True,
) -> dict[str, Any]:
    set_global_seed(42)
    loader = DatasetLoader(dataset_root=dataset_root)

    ensure_dir("data/processed")
    ensure_dir("data/custom_test")
    ensure_dir("results")
    ensure_dir("results/figures")

    label_map = loader.label_mapper.export_json("data/processed/label_mapping.json")

    splits_manifest = build_splits_manifest(loader, verify_images=verify_images)
    save_json(splits_manifest, "data/processed/splits_manifest.json")

    custom_test = build_custom_test_manifest(loader)
    save_json(custom_test, "data/custom_test/manifest.json")

    counts_df = build_class_counts_df(loader)
    counts_csv_path = get_project_root() / "results/phase1_class_counts.csv"
    counts_df.to_csv(counts_csv_path, index=False, encoding="utf-8-sig")

    raw_sym = pd.read_csv(loader.symbols_csv_path, encoding="utf-8-sig", low_memory=False)
    raw_expr = loader.load_expressions_df(only_all_in_label_set=False)
    active_counts = counts_df[counts_df["active"]]

    stats_payload: dict[str, Any] = {
        "dataset_root": str(loader.dataset_root),
        "classes": {
            "total_defined": int(len(counts_df)),
            "active_count": int(len(active_counts)),
            "excluded": label_map["excluded_classes"],
        },
        "symbols": {
            "total_rows_in_csv": int(len(raw_sym)),
            "in_label_set_rows": int((raw_sym["in_label_set"] == 1).sum()),
            "valid_32x32_images": int(active_counts["total"].sum()),
            "touching_symbols_without_32x32_image": int(
                ((raw_sym["in_label_set"] == 1) & raw_sym["image"].isna()).sum()
            ),
            "by_split": splits_manifest["symbols_by_split"],
        },
        "expressions": {
            "total_expressions": int(len(raw_expr)),
            "all_in_label_set_total": int((raw_expr["all_in_label_set"] == 1).sum()),
            "by_split": splits_manifest["expressions_by_split"],
        },
        "class_imbalance": {
            "min_total_class": active_counts.sort_values("total").iloc[0][
                ["class_id", "class_name", "total"]
            ].to_dict(),
            "max_total_class": active_counts.sort_values("total", ascending=False).iloc[0][
                ["class_id", "class_name", "total"]
            ].to_dict(),
            "median_total_per_class": float(active_counts["total"].median()),
            "mean_total_per_class": float(active_counts["total"].mean()),
            "imbalance_ratio_total": float(
                active_counts["total"].max() / max(1, active_counts["total"].min())
            ),
            "min_train_samples_active": int(active_counts["total_train"].min()),
            "classes_below_100_total": active_counts[active_counts["total"] < 100][
                "class_name"
            ].tolist(),
            "classes_below_140_train": active_counts[active_counts["total_train"] < 140][
                "class_name"
            ].tolist(),
        },
        "integrity_checks": {
            "writer_overlap": splits_manifest["writer_overlap_checks"],
            "image_readability": splits_manifest["image_readability_checks"],
        },
        "custom_test_curated_count": custom_test["total_curated_expressions"],
    }
    save_json(stats_payload, "results/phase1_dataset_stats.json")

    plot_class_distribution(counts_df, "results/figures/class_distribution.png")
    plot_symbol_samples_grid(loader, counts_df, "results/figures/symbol_samples_grid.png")

    logger.info(
        "Phase 1 data analysis complete: %d active classes, %d symbol images, %d expressions.",
        stats_payload["classes"]["active_count"],
        stats_payload["symbols"]["valid_32x32_images"],
        stats_payload["expressions"]["total_expressions"],
    )
    return stats_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 dataset analysis and exports.")
    parser.add_argument(
        "--dataset-root",
        default="dataset/dataset_nhom3_v1",
        help="Path to dataset_nhom3_v1 root directory.",
    )
    parser.add_argument(
        "--skip-image-check",
        action="store_true",
        help="Skip full PIL readability scan across all image files.",
    )
    args = parser.parse_args()
    run_data_analysis(
        dataset_root=args.dataset_root,
        verify_images=not args.skip_image_check,
    )


if __name__ == "__main__":
    main()
