# Handwritten Mathematical Expression Recognition Using Classical Machine Learning

**Team:** Group 3  
**Framework Stack:** OpenCV, NumPy, Pandas, Scikit-learn, Scikit-image, SciPy, Matplotlib, SymPy (`antlr4`), Streamlit  
**Constraint:** Classical Machine Learning & geometric 2D structural parsing only (no Deep Learning / neural network models).

---

## 1. Project Overview

This repository implements a modular, reproducible, end-to-end **Handwritten Mathematical Expression Recognition (HMER)** system that transforms scanned or uploaded images of handwritten mathematical expressions into:

1. Preprocessed grayscale, binarized, and skeletonized images (`otsu_median` / `adaptive_gaussian`, automatic dark-background polarity normalization).
2. 8-connected components (`extract_connected_components`) and geometrically grouped multi-part `SymbolRegion` candidates (`=`, `\neq`, `\div`, `\leq`, `\geq`, `i`, broken strokes, and `\sqrt` non-merging guards).
3. 390-dimensional classical handcrafted feature vectors (**HOG `324`** + **8x8 Zoning `64`** + **Aspect Ratio `1`** + **Euler Number `1`**) classified by four classical ML pipelines (`svm_rbf`, `logistic_regression`, `knn`, `decision_tree`).
4. Hierarchical 2D `ExpressionTree` reconstruction via recursive spatial analysis (`SpatialAnalyzer`) with contextual ambiguity resolution (`\partial/2`, `\sum/E`, `\times/x`, `\int/f`).
5. Validated, canonicalized LaTeX output (`generate_latex`, `validate_latex_syntax`, `normalize_latex_for_eval`).
6. Safe symbolic computation via SymPy's `antlr4` LaTeX parser (`SymPyEngine`, with no `eval()` fallback and separated parse/conversion/computation statuses).
7. An interactive local **Streamlit demonstration app** ([app/streamlit_app.py](app/streamlit_app.py)) supporting both **Predicted End-to-End Pipeline** and **Oracle Structure Mode**.

---

## 2. Active Symbol Vocabulary (51 Classes) & `38_ln` Exclusion

The project configuration (`configs/config.yaml` and `dataset/dataset_nhom3_v1/classes.csv`) defines 52 target symbol slots covering digits (`0–9`), Latin variables (`x, y, z, t, a, b, c, f, n, d, u, i, E`), Greek symbols (`\alpha, \beta, \theta, \lambda, \omega, \pi, \Delta`), operators (`+, -, \times, \div, =, \neq, \leq, \geq, \rightarrow`), calculus/roots (`\int, \sum, \partial, \nabla, \lim, \infty, \sqrt`), functions (`\sin, \cos`), and delimiters (`(, ), [, ], |`).

- **Active classifier classes:** **51** (`class_id` `0–37, 39–51`).
- **Excluded class:** **`38_ln` (`\ln`)** has **0 samples** in both CROHME 2023 and HASYv2 and is explicitly excluded from training and label mappings rather than fabricating synthetic data.

---

## 3. Dataset Provenance & Anti-Leakage Design

The dataset in `dataset/dataset_nhom3_v1/` combines two source datasets (kept read-only and never modified):

- **CROHME 2023 (`source = CROHME2023`):** Scanned handwritten expression images, InkML-aligned symbol bounding boxes, ground-truth LaTeX strings, and normalized 32x32 isolated symbol crops (`0 = black ink, 255 = white background`).
- **HASYv2 (`source = HASYv2`):** Isolated 32x32 symbol images (up to 20 samples per class per writer) supplementing rare classes (`\omega`, `\partial`, `\nabla`, `\div`, etc.).

### Verified Dataset Inventory (`results/phase1_dataset_stats.json`)

| Artifact / Split | `train` | `val` | `test` | Total |
|---|---:|---:|---:|---:|
| **Valid 32x32 Symbols (51 active classes)** | 24,078 | 5,425 | 4,449 | **33,952** |
| — From CROHME 2023 | 21,307 | 5,189 | 3,793 | 30,289 |
| — From HASYv2 | 2,771 | 236 | 656 | 3,663 |
| **CROHME Expressions (PNG)** | 2,640 | 600 | 487 | **3,727** |
| — Eligible (`all_in_label_set == 1`) | 934 | 193 | **171** | **1,298** |
| — Eligible & `n_touching == 0` | 874 | 178 | **155** | 1,207 |
| **Unique Writers (Symbols)** | 395 | 50 | 84 | 529 |

### Anti-Leakage & Split Guarantees

1. **Zero Writer Overlap:** Both symbols and expressions are partitioned strictly by writer (`train/val/test` overlap = `0` across all pairs).
2. **Fold-Local Augmentation:** Training-only lightweight minority-class augmentation (`target_min_per_class = 140`, rotation `±6°`, translation `±2 px`, scale `[0.92, 1.08]`, morphological thickness variation) is tracked by `parent_train_idx`. `AugmentedStratifiedGroupKFold` validates strictly on unaugmented `train` samples and excludes any augmented descendants of validation-fold writers from the training fold.
3. **Leakage-Free Preprocessing & Selection:** `StandardScaler` and `PCA` live inside each `sklearn.pipeline.Pipeline` and are fit exclusively inside training folds. Hyperparameters and `best_model` (`svm_rbf`) were selected strictly by 5-fold CV + `val` Macro F1 before evaluating the untouched `test` split.
4. **Curated Test Gallery:** `data/custom_test/manifest.json` references `25` diverse real CROHME `test` expressions (`all_in_label_set == 1`) across 7 categories (`fractions`, `integrals`, `nested_structures`, `powers`, `roots`, `simple_equations`, `summations`) in-place without file duplication.

---

## 4. System Architecture

```text
Input Image (PNG/JPG/BMP or CROHME Test Sample)
   │
   ▼  [src/preprocessing/image_processor.py]
Polarity Normalization + Denoising + Otsu/Adaptive Binarization + Skeleton
   │
   ▼  [src/preprocessing/segmentation.py]
8-Connected Component Extraction (min_area=6, border_margin=2)
   │
   ▼  [src/preprocessing/component_grouping.py]
Geometric Component Grouping (=, \neq, \div, \leq, \geq, i, broken_stroke; \sqrt guard)
   │
   ▼  [src/features/feature_extractor.py]
32x32 Symbol Normalization ──► 390-d Vector (HOG 324 + Zoning 64 + Aspect 1 + Euler 1)
   │
   ▼  [src/models/predict.py]
Classical ML Pipeline (StandardScaler [+ PCA] + Classifier) + Multi-Letter Merge (\sin, \cos, \lim)
   │
   ▼  [src/structure/spatial_analyzer.py & expression_tree.py]
2D Spatial Reconstruction (Fractions, Roots, Sup/Sub, Integrals, Sums, Limits, Groups, Matrices)
   │  + Contextual Ambiguity Resolution (\partial/2, \sum/E, \times/x, \int/f)
   ▼  [src/latex/latex_generator.py]
Braced LaTeX Generation + Syntax Validation + Canonical Normalization
   │
   ▼  [src/symbolic/sympy_engine.py]
SymPy antlr4 LaTeX Parsing + Simplify / Differentiate / Integrate / Solve
```

### Repository Structure

- `configs/config.yaml` — Centralized paths, 51-class config, preprocessing/feature/model/structure/SymPy parameters.
- `src/data/` — `dataset_loader.py`, `label_mapping.py`, `data_analysis.py`.
- `src/preprocessing/` — `image_processor.py`, `segmentation.py`, `component_grouping.py`.
- `src/features/` — `feature_extractor.py`, `phase2_validation.py`.
- `src/models/` — `train.py`, `evaluate.py`, `predict.py`.
- `src/structure/` — `expression_tree.py`, `spatial_analyzer.py`, `dev_validation.py`.
- `src/latex/` — `latex_generator.py`.
- `src/symbolic/` — `sympy_engine.py`.
- `src/evaluation/` — `pipeline_eval.py` (Level 2 Segmentation, Level 2 Oracle Structure, Level 3 End-to-End, OOV diagnostic, visual galleries).
- `app/streamlit_app.py` — Local interactive Streamlit demo application.
- `tests/` — Unit, anti-leakage, integration, end-to-end, and headless Streamlit `AppTest` suites.
- `docs/` — Plain-text Vietnamese technical documentation & academic reports: [docs/ACADEMIC_REPORT_GROUP3_HMER.docx](docs/ACADEMIC_REPORT_GROUP3_HMER.docx) (DOCX academic report), [docs/latex_report/main.tex](docs/latex_report/main.tex) & [docs/latex_report/references.bib](docs/latex_report/references.bib) (Overleaf/pdfLaTeX academic report with verified IEEE citations `[1]`–`[14]`), [docs/CODE_EXPLANATION.txt](docs/CODE_EXPLANATION.txt) (with 6 module guides in [docs/code_explanation/](docs/code_explanation/)), [docs/BUGFIX_LOG.txt](docs/BUGFIX_LOG.txt), and [docs/GITHUB_PACKAGING_GUIDE.txt](docs/GITHUB_PACKAGING_GUIDE.txt).
- `models/` — Saved `.joblib` checkpoints (excluded from Git via `.gitignore`; `models/.gitkeep` preserves the directory).
- `results/` — JSON/CSV evaluation artifacts, per-class classification reports, [results/error_analysis_report.md](results/error_analysis_report.md), and figures.
- Root packaging & CI files — [pyproject.toml](pyproject.toml), [requirements.txt](requirements.txt), [LICENSE](LICENSE), [.gitignore](.gitignore), [.gitattributes](.gitattributes), and [.github/workflows/ci.yml](.github/workflows/ci.yml).

---

## 5. Setup & Reproducible CLI Commands

> **Environment Note:** On Windows PowerShell, use `;` instead of `&&` to chain commands, set `$env:PYTHONIOENCODING = "utf-8"`, and run with the virtual environment interpreter `.venv\Scripts\python.exe` (or `.venv/bin/python` on Linux/macOS).

### Environment Installation

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### Reproducible Pipeline Commands

```bash
# Windows PowerShell: $env:PYTHONIOENCODING = "utf-8"
# Linux / macOS: export PYTHONIOENCODING=utf-8

# 1. Phase 1: Dataset inventory, writer-leakage verification, class charts, sample grids
python -m src.data.data_analysis

# 2. Phase 2: Preprocessing, segmentation/grouping (val=100), and 390-d feature validation
python -m src.features.phase2_validation

# 3. Phase 3: 5-fold writer-grouped CV GridSearch & best model selection (val Macro F1)
python -m src.models.train

# 4. Phase 3: Evaluate all 4 trained models on the untouched 4,449-symbol test split
python -m src.models.evaluate

# 5. Phase 4: Oracle structural validation on CROHME val split (193 expressions)
python -m src.structure.dev_validation

# 6. Phase 5: Level 2 (Segmentation + Oracle Structure) & Level 3 (End-to-End) CROHME test evaluation
python -m src.evaluation.pipeline_eval

# 7. Run complete automated test suite (unit, anti-leakage, integration, E2E, Streamlit AppTest)
python -m pytest tests/ -v

# 8. Launch the local Streamlit demo application
streamlit run app/streamlit_app.py
```

---

## 6. Verified Experimental Results

All metrics below are reported separately by stage and dataset subset directly from `results/` artifacts.

### 6.1 Level 1 — Isolated 32x32 Symbol Classification (`results/model_comparison.json`, `4,449` Test Symbols)

| Model (`model_id`) | Best Hyperparameters | 5-Fold CV Macro F1 | Val Acc | Val Macro F1 | **Test Acc** | **Test Macro P** | **Test Macro R** | **Test Macro F1** | Train Time | Inference (single / batch) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`svm_rbf`** *(Selected Best)* | `C=5.0, gamma=0.005, pca=180` | **0.8900** (±0.0168) | **0.9336** | **0.9283** | **0.9263** | **0.9114** | 0.8968 | **0.9019** | 481.63s | 2.358 ms / 8,034.76 ms |
| `logistic_regression` | `C=0.1` | 0.8257 (±0.0140) | 0.8994 | 0.8519 | 0.8797 | 0.8269 | 0.8945 | 0.8520 | 321.80s | 0.210 ms / 10.29 ms |
| `knn` | `cosine, k=3, distance, pca=200` | 0.8283 (±0.0131) | 0.9060 | 0.8713 | 0.8842 | 0.8652 | 0.8439 | 0.8495 | 188.11s | 24.220 ms / 1,465.51 ms |
| `decision_tree` | `entropy, max_depth=18` | 0.5896 (±0.0186) | 0.7537 | 0.6329 | 0.7298 | 0.6324 | 0.6295 | 0.6252 | 251.69s | 0.206 ms / 9.96 ms |

**Hard Visual Pair Analysis (`svm_rbf` on 4,449 Test Symbols):**
- `\partial` vs `2`: `0` mutual confusions (`22/23` `\partial`, `348/363` `2`).
- `\sum` vs `E`: `1` mutual confusion (`31/32` `\sum`, `7/9` `E`, `E -> \sum` `11.11%`).
- `\int` vs `f`: `1` mutual confusion (`39/40` `\int`, `43/54` `f`, `f -> \int` `1.85%`).
- `\times` vs `x`: `24` mutual confusions (`\times -> x` `20.41%`, `x -> \times` `5.32%`) — primary isolated-crop ambiguity targeted by Phase 4 contextual resolution.

### 6.2 Level 2 Path 1 — Segmentation & Disconnected-Component Grouping (`results/level2_segmentation_eval.json`)

| Test Subset | Expressions | GT Symbols | Predicted Regions | P@0.50 | R@0.50 | F1@0.50 | F1@0.70 | Mean IoU | Median IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All CROHME `test`** | 487 | 4,665 | 4,970 | 0.8652 | 0.9218 | **0.8926** | 0.8635 | 0.8774 | 0.9514 |
| `n_touching == 0` | 426 | 3,826 | 4,148 | 0.8725 | 0.9459 | **0.9077** | 0.8809 | 0.8985 | 0.9525 |
| `n_touching > 0` | 61 | 839 | 822 | 0.8285 | 0.8117 | 0.8200 | 0.7803 | 0.7813 | 0.9432 |
| **Eligible (`all_in_label_set == 1`)** | **171** | 1,189 | 1,271 | 0.8765 | 0.9369 | **0.9057** | 0.8837 | 0.8959 | 0.9557 |
| Eligible `n_touching == 0` | 155 | 1,035 | 1,115 | 0.8843 | 0.9527 | **0.9172** | 0.9005 | 0.9117 | 0.9574 |
| Eligible `n_touching > 0` | 16 | 154 | 156 | 0.8205 | 0.8312 | 0.8258 | 0.7677 | 0.7898 | 0.9346 |

- **Disconnected-symbol grouping (`487` test):** `261/287` (**90.94%**) matched at `IoU >= 0.50` (`249/269 = 92.57%` for multi-component instances: `=` `95.39%`, `i` `69.39%`, `\div` `100.0%`, `\leq` `87.50%`, `\geq` `100.0%`, `\neq` `100.0%`).
- **`\sqrt` inner non-merging guard:** `190/207` (**91.79%**) inner radicand symbols kept separate across `487` test expressions (`38/39 = 97.44%` on the `171` eligible subset).

### 6.3 Level 2 Path 2 vs. Level 3 Path 3 — Oracle Structure vs. End-to-End (`results/level2_oracle_structure_eval.json`, `results/level3_end_to_end_eval.json`)

Evaluated on the **`171` eligible CROHME `test` expressions** (`all_in_label_set == 1`; `316` OOV expressions excluded from the eligible benchmark).

| Metric | Path 2: Oracle (GT Boxes + GT Labels) | Path 3: End-to-End (`svm_rbf`) | Path 3 (`n_touching == 0`, 155) | Path 3 (`n_touching > 0`, 16) |
|---|---:|---:|---:|---:|
| **Symbol Recognition Rate** | *100.0%* | **84.19%** (`1,001/1,189`) | **87.54%** (`906/1,035`) | 61.69% (`95/154`) |
| Matched Recall (`IoU >= 0.50`) | *100.0%* | **93.69%** (`1,114/1,189`) | **95.75%** (`991/1,035`) | 79.87% (`123/154`) |
| Conditional Symbol Accuracy | *100.0%* | **89.86%** (`1,001/1,114`) | **91.42%** (`906/991`) | 77.24% (`95/123`) |
| **ExpRate (Normalized Exact LaTeX)** | **85.96%** (`147/171`) | **38.01%** (`65/171`) | **41.94%** (`65/155`) | 0.00% (`0/16`) |
| **Strict Raw LaTeX Match** | 43.86% (`75/171`) | 21.05% (`36/171`) | 23.23% (`36/155`) | 0.00% (`0/16`) |
| **LaTeX Valid (`latex_parse_ok`)** | **100.0%** (`171/171`) | **96.49%** (`165/171`) | **96.77%** (`150/155`) | 93.75% (`15/16`) |
| **SymPy Conversion (`expr_conversion_ok`)** | **99.42%** (`170/171`) | **89.47%** (`153/171`) | **89.68%** (`139/155`) | 87.50% (`14/16`) |
| **SymPy Computation Success** | **90.64%** (`155/171`) | **84.21%** (`144/171`) | **83.87%** (`130/155`) | 87.50% (`14/16`) |
| **Avg Latency / Expression** | — | **45.62 ms** (med `30.97 ms`) | 44.19 ms | 59.48 ms |

- **Separate 50-Expression OOV Diagnostic (`all_in_label_set == 0`):** In-vocabulary GT symbols achieve `84.28%` symbol recognition rate (`98.0%` valid LaTeX, `82.0%` SymPy parse), while `ExpRate` is `0.0%` because OOV characters (`a`, `b`, `k`, `p`, `\gamma`, etc.) do not exist in the 51-class vocabulary.
- **Full Failure Analysis:** See [results/error_analysis_report.md](results/error_analysis_report.md), [results/figures/e2e_success_examples.png](results/figures/e2e_success_examples.png), and [results/figures/e2e_error_analysis.png](results/figures/e2e_error_analysis.png).

---

## 7. Known Limitations

- **Excluded Class (`38_ln`):** `\ln` has `0` samples in both CROHME 2023 and HASYv2 and cannot be recognized without collecting new training data.
- **Touching / Overlapping Strokes:** 8-connected component labeling merges symbols that share pixels (`0/16` `ExpRate` on `n_touching > 0` test expressions vs `41.94%` on non-touching).
- **Class Imbalance & Single-Source Classes:** `74.95x` total imbalance (`35_lim`: 44 total / 27 train vs `24_minus`: 3,298 total); several symbols appear only in CROHME (`t`, `=`, `\lim`, `\sin`, `\cos`, `(`, `)`) or only in HASYv2 (`\omega`, `\partial`, `\nabla`).
- **Isolated-Crop Visual Confusions:** Thin vertical strokes (`1`, `(`, `|`), cursive `z`/`2`, and `\times`/`x` remain visually ambiguous in 32x32 crops without stronger structural/aspect context.
- **Subscript / Descender Edge Cases & Unsupported SymPy Forms:** Descenders (`y`, `f`, `i`) and ascenders (`d`) can trigger subscript mis-attachment in tight spacing, and SymPy legitimately reports `unsupported` or `failed` on undefined functions (`f(x)`), chained equalities (`a = b = c`), or boolean equations.

---

## 8. Dataset Licenses & Citations

This project's source code is licensed under the MIT License ([LICENSE](LICENSE)). The combined `dataset_nhom3_v1` dataset (excluded from Git via `.gitignore`, with local source attribution in `dataset/dataset_nhom3_v1/LICENSE.txt`) integrates two constituent datasets that retain their original licenses:

1. **CROHME 2023 (`source = CROHME2023`)**
   - **License:** Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported (**CC BY-NC-SA 3.0**) — non-commercial use, attribution, and share-alike required.
   - **Source:** https://zenodo.org/records/8428035
   - **Citation:** Xie et al., *"ICDAR 2023 CROHME: Competition on Recognition of Handwritten Mathematical Expressions"*, ICDAR 2023, `doi:10.1007/978-3-031-41679-8_33`.
2. **HASYv2 (`source = HASYv2`)**
   - **License:** Open Data Commons Open Database License (**ODbL v1.0**).
   - **Source:** https://zenodo.org/records/259444
   - **Citation:** Martin Thoma, *"The HASYv2 dataset"*, arXiv:1701.08380, 2017.
