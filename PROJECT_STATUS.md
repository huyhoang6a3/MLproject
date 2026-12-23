# Project Status

## Current Phase
COMPLETED — All Phases 0–6 Implemented, Evaluated, Tested, and Documented

## Overall Progress
- Phase 0 (Workspace Inspection & Environment): COMPLETED
- Phase 1 (Data Collection & Preparation): COMPLETED
- Phase 2 (Image Preprocessing & Feature Extraction): COMPLETED
- Phase 3 (Classical ML Models): COMPLETED
- Phase 4 (2D Structure Reconstruction, LaTeX Generation & SymPy Engine): COMPLETED
- Phase 5 (Testing, Level 2 & Level 3 Evaluation, Error Analysis): COMPLETED
- Phase 6 (Local Streamlit Demonstration Application & Final Documentation): COMPLETED

## Completed Tasks
- [x] Workspace inspection
- [x] Dataset discovery
- [x] Dataset preparation
- [x] Image preprocessing
- [x] Feature extraction
- [x] Model training
- [x] Expression reconstruction
- [x] LaTeX generation
- [x] SymPy integration
- [x] Testing
- [x] Demo application
- [x] Documentation

## Current Issues
None.

## Latest Test Results
- Full Wave 1 + Wave 2 + Wave 3 verification (`.venv\Scripts\python.exe -m pytest tests/ -v`, portable `python -m pytest tests/ -v`): **58 passed in 15.32s**
- Wave 4 post-comment/docstring-stripping verification (`.venv\Scripts\python.exe -m pytest tests/ -v` after stripping 233 `#` comments & 201 docstrings across all 34 `.py` files): **58 passed in 311.92s**
  - `tests/test_data.py`: **8 passed** (51 active classes with `38_ln` excluded, 0 writer overlap across `train`/`val`/`test`, all 33,952 symbol + 3,727 expression PNGs readable, Directive 3 metadata contract, fold-safe `generate_augmented_minority_pool`).
  - `tests/test_preprocessing_features.py`: **13 passed** (polarity inversion, uneven lighting, `norm32` polarity/centering, segmentation & geometric grouping for `=`/`i`/`\div`/`\leq`/`\geq` with `\sqrt` non-merging, `SymbolRegion.metadata`, dynamic 390-d `SymbolFeatureExtractor` + `.extract_with_metadata`).
  - `tests/test_structure_latex_sympy.py`: **17 passed** (`SpatialAnalyzer` recursive tree + `.analyze`, `latex_generator` + `convert_tree_to_latex`, `SymPyEngine` antlr4 parsing & separate status fields without `eval()`).
  - `tests/test_models.py`: **6 passed** (pipeline leakage guard, fold-local augmentation isolation, all 4 saved models load & predict with valid `model_id` and probability sums ~= 1.0, `SymbolPredictor.predict_from_image` integration).
  - `tests/test_end_to_end.py`: **10 passed** (controlled matrix/determinant/nested-radical integration, 5 real CROHME `test` expressions E2E exact match + SymPy, blank image graceful failure, evaluation helpers & Level 2/3 saved report verification).
  - `tests/test_streamlit_app.py`: **4 passed** (`AppTest.from_file("app/streamlit_app.py")` initial render + SymPy verification, classifier switching + Oracle Structure Mode + invalid LaTeX graceful SymPy handling, corrupt/empty/RGBA image byte decoding, blank image & upload-in-Oracle graceful pipeline status).

### Verified Validation & Untouched Test Metrics
- **Phase 1 (`results/phase1_dataset_stats.json`)**:
  - Active classes: `51` (`38_ln` excluded due to 0 samples).
  - Valid 32x32 symbols: `33,952` (`train=24,078`, `val=5,425`, `test=4,449`); `0` writer overlap across splits.
  - Expressions: `3,727` total (`train=2,640`, `val=600`, `test=487`), `1,298` with `all_in_label_set == 1` (`934` train, `193` val, `171` test); `25` curated `test` expressions referenced in `data/custom_test/manifest.json`.
- **Phase 2 (`results/phase2_feature_validation.json`, `val` split only)**:
  - Segmentation + geometric grouping on `100` CROHME `val` expressions (`985` GT symbols): `mean_iou=0.9168`, `median_iou=0.95`, `recall@0.50=0.9675`, `recall@0.70=0.9563`.
  - Feature extraction on `1,000` `val` symbols: shape `(1000, 390)` `float64` (`HOG=324`, `Zoning=64`, `AspectRatio=1`, `Euler=1`), `0` NaNs/Infs, `dataset_vs_segmented_crop_cosine_mean=0.9517` (`141` pairs).
- **Phase 3 — Level 1 Isolated Symbol Classification (`results/model_comparison.json`, 5-fold `AugmentedStratifiedGroupKFold` by writer, `StandardScaler`/`PCA` inside `Pipeline`, selected strictly by CV + `val` Macro F1 prior to evaluating untouched `test` `4,449` symbols)**:
  - **`svm_rbf`** (*selected `best_model`*, `C=5.0, gamma=0.005, pca__n_components=180`, refit w/ `probability=True`): CV Macro F1 `0.8900 (+/-0.0168)` | Val Acc `0.9336`, Val Macro F1 `0.9283` | Test Acc `0.9263`, Test Macro P `0.9114`, Test Macro R `0.8968`, Test Macro F1 `0.9019` | Train `481.63s` | Inference `2.358 ms/sample`, `8034.76 ms` batch.
  - `logistic_regression` (`C=0.1`): CV Macro F1 `0.8257 (+/-0.0140)` | Val Acc `0.8994`, Val Macro F1 `0.8519` | Test Acc `0.8797`, Test Macro P `0.8269`, Test Macro R `0.8945`, Test Macro F1 `0.8520` | Train `321.80s` | Inference `0.210 ms/sample`, `10.29 ms` batch.
  - `knn` (`cosine, k=3, distance, pca=200`): CV Macro F1 `0.8283 (+/-0.0131)` | Val Acc `0.9060`, Val Macro F1 `0.8713` | Test Acc `0.8842`, Test Macro P `0.8652`, Test Macro R `0.8439`, Test Macro F1 `0.8495` | Train `188.11s` | Inference `24.220 ms/sample`, `1465.51 ms` batch.
  - `decision_tree` (`entropy, max_depth=18`): CV Macro F1 `0.5896 (+/-0.0186)` | Val Acc `0.7537`, Val Macro F1 `0.6329` | Test Acc `0.7298`, Test Macro P `0.6324`, Test Macro R `0.6295`, Test Macro F1 `0.6252` | Train `251.69s` | Inference `0.206 ms/sample`, `9.96 ms` batch.
- **Phase 4 (`results/phase4_dev_validation.json`, `val` split only)**:
  - Oracle ground-truth labels + bboxes on `193` CROHME `val` (`all_in_label_set == 1`) expressions: `oracle_exact_match_rate=0.9067` (`175/193`), `latex_valid_rate=1.0` (`193/193`), `sympy_parse_rate=0.9482` (`183/193`), `sympy_computation_success_rate=0.8808` (`170/193`).
- **Phase 5 — Level 2 Path 1 Segmentation & Grouping (`results/level2_segmentation_eval.json`, CROHME `test` split)**:
  - All `487` CROHME `test` expressions (`4,665` GT symbols): `P@0.50=0.8652`, `R@0.50=0.9218`, `F1@0.50=0.8926`, `F1@0.70=0.8635`, `mean_iou=0.8774`, `median_iou=0.9514`.
  - Non-touching `426` expressions: `F1@0.50=0.9077`, `mean_iou=0.8985`. Eligible `171` expressions: `P@0.50=0.8765`, `R@0.50=0.9369`, `F1@0.50=0.9057`, `F1@0.70=0.8837`, `mean_iou=0.8959`.
  - Disconnected-symbol grouping (`487` test): `261/287` (`90.94%`) at `IoU >= 0.50` (`249/269 = 92.57%` multi-component); `\sqrt` inner non-merging: `190/207` (`91.79%`) across `487` test (`38/39 = 97.44%` on `171` eligible).
- **Phase 5 — Level 2 Path 2 Oracle Structure (`results/level2_oracle_structure_eval.json`, `171` eligible CROHME `test` expressions)**:
  - `oracle_expr_rate=0.8596` (`147/171`; non-touching `135/155=0.8710`, touching `12/16=0.7500`), `strict_raw_match_rate=0.4386` (`75/171`), `latex_valid_rate=1.0` (`171/171`), `sympy_latex_parse_ok_rate=1.0`, `sympy_parse_rate=0.9942` (`170/171`), `sympy_computation_success_rate=0.9064` (`155/171`).
- **Phase 5 — Level 3 Path 3 End-to-End Predicted (`results/level3_end_to_end_eval.json`, `svm_rbf` on `171` eligible CROHME `test` expressions)**:
  - `symbol_recognition_rate=0.8419` (`1001/1189`, matched recall `0.9369`, conditional accuracy `0.8986`).
  - `expr_rate_normalized=0.3801` (`65/171`; `n_touching == 0`: `65/155 = 0.4194`, `n_touching > 0`: `0/16 = 0.0`), `expr_rate_strict_raw=0.2105` (`36/171`).
  - `latex_valid_rate=0.9649` (`165/171`), SymPy `latex_parse_ok=0.9649` (`165/171`), `expr_conversion_ok=0.8947` (`153/171`), `computation_success=0.8421` (`144/171`).
  - Latency: `avg_total_ms=45.62` (median `30.97`, p95 `116.40`).
  - Separate `50`-expression OOV diagnostic (`all_in_label_set == 0`): `in_vocab_symbol_recognition_rate=0.8428`, `latex_valid_rate=0.9800`, `sympy_parse_rate=0.8200`, `expr_rate_normalized=0.0`.
- **Phase 6 — Local Streamlit Application (`app/streamlit_app.py`)**:
  - Supports curated CROHME `test` samples (`data/custom_test/manifest.json`), PNG/JPG/BMP image uploads, classifier selection (`Best Model (RBF SVM)` or any of the 4 classical models), Predicted End-to-End vs Oracle Structure mode toggle, 8 inspection tabs (Original, Preprocessing, Segmentation & Grouping, Symbol Overlay & Table, 2D ExpressionTree & Ambiguity Log, LaTeX & GT Comparison, SymPy Symbolic Analysis with interactive variable selection, Stage Timings), and `@st.cache_resource` model caching.
- **Wave 4 — Code Documentation, Bugfix Log & GitHub Packaging**:
  - Plain-text Vietnamese technical documentation in `docs/CODE_EXPLANATION.txt` and `docs/code_explanation/` (`01`–`06`), with all `#` comments and docstrings cleanly stripped from all 34 `.py` files under `src/`, `app/`, and `tests/`.
  - Comprehensive Vietnamese academic reports in `docs/ACADEMIC_REPORT_GROUP3_HMER.docx` (DOCX) and `docs/latex_report/main.tex` + `docs/latex_report/references.bib` (LaTeX/BibTeX) grounded in verified Level 1/2/3 metrics, 9 figures, and verified IEEE citations (`[1]`–`[14]`, including Alpaydin 2010, Murphy 2012, and Goodfellow et al. 2016).
  - Real-issue engineering log in `docs/BUGFIX_LOG.txt` and packaging/push guide in `docs/GITHUB_PACKAGING_GUIDE.txt`.
  - GitHub-ready packaging & CI: cleaned `requirements.txt`, `pyproject.toml`, `.gitignore`, `.gitattributes`, `LICENSE` (MIT + CROHME 2023 CC BY-NC-SA 3.0 / HASYv2 ODbL v1.0 attributions), `models/.gitkeep`, `.github/workflows/ci.yml`, and 100% repo-relative Markdown links across `README.md`, `PROJECT_STATUS.md`, and `results/error_analysis_report.md`.

## Next Tasks
None — ready for final read-only audit (`@verifier-2`) and GitHub push.

## Known Limitations
- Class `38_ln` (`\ln`) has 0 samples in both CROHME 2023 and HASYv2 and is explicitly excluded from the 51 active classifier classes rather than fabricated.
- Touching/overlapping symbols (`n_touching > 0`) merge under 8-connected component labeling (`0/16` E2E `ExpRate` on touching test expressions vs `41.94%` on non-touching; 839 in-label-set CROHME symbols have `touching = 1` and `bbox_from = net` on 930 symbols).
- Strong class imbalance across the 51 active classes (`74.95x`: `35_lim` has 44 total / 27 train samples vs `24_minus` with 3,298 total samples; 4 classes have `< 100` total samples and 14 classes have `< 140` train samples), plus single-source classes (CROHME-only: `t`, `=`, `\lim`, `\sin`, `\cos`, `(`, `)`; HASYv2-only: `\omega`, `\partial`, `\nabla`).
- Visual ambiguity in isolated 32x32 crops remains highest for `\times` vs `x` (`svm_rbf` isolated test: 24 mutual confusions; E2E matched: 8 mutual confusions) and thin vertical strokes (`1` / `(` / `|`).
- Subscript placement near descenders (`y`, `f`, `i`) or ascenders (`d`) and SymPy computation on undefined functions (`f(x)`), chained equalities, or tautologies remain bounded by classical geometric heuristics and SymPy's `antlr4` parser scope (documented in `results/error_analysis_report.md`).
