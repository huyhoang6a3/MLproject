# End-to-End Evaluation & Error Analysis Report (CROHME `test` Split)

**Project:** Handwritten Mathematical Expression Recognition Using Classical Machine Learning (Group 3)  
**Model Evaluated:** `svm_rbf` (`models/best_model.joblib`, selected strictly by 5-fold writer-grouped CV + `val` Macro F1 prior to test evaluation)  
**Evaluation Artifacts:**
- Segmentation & Grouping (Path 1): [level2_segmentation_eval.json](level2_segmentation_eval.json)
- Oracle Structural Reconstruction (Path 2): [level2_oracle_structure_eval.json](level2_oracle_structure_eval.json)
- End-to-End Predicted Pipeline (Path 3): [level3_end_to_end_eval.json](level3_end_to_end_eval.json) and [level3_predictions.csv](level3_predictions.csv)
- Visual Galleries: [e2e_success_examples.png](figures/e2e_success_examples.png) and [e2e_error_analysis.png](figures/e2e_error_analysis.png)

---

## 1. Test Split Eligibility Criteria

Out of **`487` total CROHME `test` expressions** (`4,665` GT symbols):
- **`171` expressions (`all_in_label_set == 1`, `1,189` GT symbols)** contain only symbols within the active **51-class vocabulary** (`38_ln` excluded due to 0 samples in both CROHME2023 and HASYv2).
  - **`155` expressions** have `n_touching == 0` (`1,035` GT symbols).
  - **`16` expressions** have `n_touching > 0` (`154` GT symbols).
- **`316` expressions (`all_in_label_set == 0`)** contain one or more out-of-vocabulary symbols (e.g., `a`, `b`, `k`, `A`, `p`, `\gamma`) and are **excluded** from the main eligible benchmark. A separate `50`-expression OOV diagnostic sample is reported in Section 6 without mixing into the `171`-expression benchmark.

All metrics below are reported separately by stage and subset—never combining segmentation, classification, structural parsing, LaTeX validity, or SymPy computation into a single misleading score.

---

## 2. Quantitative Summary Across All Three Evaluation Paths

### 2.1 Path 1 — Segmentation & Disconnected-Component Grouping (`487` Test Expressions)

| Subset | Expressions | GT Symbols | Predicted Regions | P@0.50 | R@0.50 | F1@0.50 | P@0.70 | R@0.70 | F1@0.70 | Mean IoU | Median IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All CROHME `test`** | 487 | 4,665 | 4,970 | 0.8652 | 0.9218 | 0.8926 | 0.8370 | 0.8917 | 0.8635 | 0.8774 | 0.9514 |
| `n_touching == 0` | 426 | 3,826 | 4,148 | 0.8725 | 0.9459 | 0.9077 | 0.8467 | 0.9179 | 0.8809 | 0.8985 | 0.9525 |
| `n_touching > 0` | 61 | 839 | 822 | 0.8285 | 0.8117 | 0.8200 | 0.7883 | 0.7723 | 0.7803 | 0.7813 | 0.9432 |
| **Eligible (`all_in_label_set == 1`)** | **171** | **1,189** | **1,271** | **0.8765** | **0.9369** | **0.9057** | **0.8552** | **0.9142** | **0.8837** | **0.8959** | **0.9557** |
| Eligible `n_touching == 0` | 155 | 1,035 | 1,115 | 0.8843 | 0.9527 | 0.9172 | 0.8682 | 0.9353 | 0.9005 | 0.9117 | 0.9574 |
| Eligible `n_touching > 0` | 16 | 154 | 156 | 0.8205 | 0.8312 | 0.8258 | 0.7628 | 0.7727 | 0.7677 | 0.7898 | 0.9346 |

**Disconnected-Symbol Grouping & `\sqrt` Non-Merging (`487` Test / `171` Eligible):**
- Across all `287` disconnected-class GT symbols (`=`, `i`, `\div`, `\leq`, `\geq`, `\neq`) in the `487` test expressions, `261/287` (**`90.94%`**) matched a single grouped region at `IoU >= 0.50` (`252/287 = 87.80%` at `IoU >= 0.70`), and **`249/269` (`92.57%`)** among symbols genuinely split into `>= 2` connected components:
  - `=`: `207/217` (`95.39%` overall; `206/214 = 96.26%` multi-component; `45/46 = 97.83%` on `171` eligible).
  - `i`: `34/49` (`69.39%` overall; `31/42 = 73.81%` multi-component; `7/13 = 53.85%` on `171` eligible).
  - `\div`: `1/1` (`100.0%`, `div_symbol` rule).
  - `\leq`: `7/8` (`87.50%`, `inequality_bar` rule; `2/2 = 100.0%` on `171` eligible).
  - `\geq`: `5/5` (`100.0%` at `IoU >= 0.50`, `1/5 = 20.0%` at `IoU >= 0.70`; `2/2` at `IoU >= 0.50` on `171` eligible).
  - `\neq`: `7/7` (`100.0%`, mostly single connected stroke; `3/3 = 100.0%` on `171` eligible).
- **`\sqrt` non-merging behavior:** Across all `487` test expressions, `56/66` (`84.85%`) `\sqrt` symbols matched at `IoU >= 0.50`. Among `65` `\sqrt` instances enclosing `207` inner radicand GT symbols, **`190/207` (`91.79%`)** inner radicand symbols remained separate predicted regions (`48/65 = 73.85%` fully non-merged). On the `171` eligible subset, **`38/39` (`97.44%`)** inner radicand symbols remained separate (`13/16 = 81.25%` fully non-merged).

### 2.2 Path 2 vs. Path 3 — Oracle Structure vs. End-to-End Predicted (`171` Eligible Expressions)

| Metric | Path 2: Oracle (GT Boxes + GT Labels) | Path 3: End-to-End (`svm_rbf`) | Path 3 (`n_touching == 0`, `155`) | Path 3 (`n_touching > 0`, `16`) |
|---|---:|---:|---:|---:|
| **Symbol Recognition Rate (IoU>=0.50 & exact label)** | *100.0% (oracle)* | **84.19%** (`1,001/1,189`) | **87.54%** (`906/1,035`) | **61.69%** (`95/154`) |
| Matched Recall (IoU>=0.50) | *100.0% (oracle)* | **93.69%** (`1,114/1,189`) | **95.75%** (`991/1,035`) | **79.87%** (`123/154`) |
| Conditional Symbol Accuracy (given matched) | *100.0% (oracle)* | **89.86%** (`1,001/1,114`) | **91.42%** (`906/991`) | **77.24%** (`95/123`) |
| **ExpRate (Normalized Exact LaTeX)** | **85.96%** (`147/171`) | **38.01%** (`65/171`) | **41.94%** (`65/155`) | **0.00%** (`0/16`) |
| **Strict Raw LaTeX Match** | **43.86%** (`75/171`) | **21.05%** (`36/171`) | **23.23%** (`36/155`) | **0.00%** (`0/16`) |
| **LaTeX Syntax Valid (`latex_parse_ok`)** | **100.0%** (`171/171`) | **96.49%** (`165/171`) | **96.77%** (`150/155`) | **93.75%** (`15/16`) |
| **SymPy Expression Conversion (`expr_conversion_ok`)** | **99.42%** (`170/171`) | **89.47%** (`153/171`) | **89.68%** (`139/155`) | **87.50%** (`14/16`) |
| **SymPy Computation Success** | **90.64%** (`155/171`) | **84.21%** (`144/171`) | **83.87%** (`130/155`) | **87.50%** (`14/16`) |
| **Avg Latency / Expression** | — | **45.62 ms** (`med 30.97 ms`) | **44.19 ms** | **59.48 ms** |

**SymPy Per-Operation Breakdown (`171` Eligible Expressions):**
- **Path 2 (Oracle):** `simplification = 158/170 parsed (92.94%)`, `differentiation = 70/70 applicable (100.0%)`, `integration = 66/66 applicable (100.0%)`, `solving = 31/34 applicable (91.18%)`.
- **Path 3 (End-to-End):** `simplification = 147/153 parsed (96.08%)`, `differentiation = 78/78 applicable (100.0%)`, `integration = 77/77 applicable (100.0%)`, `solving = 25/28 applicable (89.29%)`.

**Per-Construct Breakdown (`171` Eligible Expressions):**

| Construct | Count | Oracle ExpRate | E2E ExpRate | E2E LaTeX Valid | E2E SymPy Parse |
|---|---:|---:|---:|---:|---:|
| Fractions (`\frac`) | 52 | 84.62% (`44/52`) | 42.31% (`22/52`) | 98.08% (`51/52`) | 92.31% (`48/52`) |
| Nested Fractions* | 0 | *N/A in test* | *N/A in test* | — | — |
| Superscripts (`^`) | 49 | 79.59% (`39/49`) | 30.61% (`15/49`) | 93.88% (`46/49`) | 83.67% (`41/49`) |
| Subscripts (`_`) | 18 | 44.44% (`8/18`) | 16.67% (`3/18`) | 100.0% (`18/18`) | 100.0% (`18/18`) |
| Sup/Sub combined | 61 | 72.13% (`44/61`) | 29.51% (`18/61`) | 95.08% (`58/61`) | 86.89% (`53/61`) |
| Radicals (`\sqrt`) | 16 | 87.50% (`14/16`) | 37.50% (`6/16`) | 100.0% (`16/16`) | 87.50% (`14/16`) |
| Integrals (`\int`) | 6 | 83.33% (`5/6`) | 16.67% (`1/6`) | 100.0% (`6/6`) | 100.0% (`6/6`) |
| Summations (`\sum`) | 1 | 0.00% (`0/1`) | 0.00% (`0/1`) | 100.0% (`1/1`) | 100.0% (`1/1`) |
| Groups (`()`, `[]`, `\| \|`) | 38 | 84.21% (`32/38`) | 23.68% (`9/38`) | 97.37% (`37/38`) | 84.21% (`32/38`) |

*\*Note: While `0` eligible CROHME `test` expressions contain nested fractions or `\lim` (and `0` contain matrices), controlled constructed-bbox integration tests in `tests/test_end_to_end.py` independently verify nested fractions, matrices/determinants (`bmatrix`, `vmatrix`), and `\lim` reconstruction.*

---

## 3. Primary End-to-End Failure Breakdown (`106` Failed Expressions of `171`)

Among the `106` expressions that missed exact normalized LaTeX match in Path 3:
1. **`segmentation_or_grouping_mismatch`: `48` expressions (`45.3%` of failures)** — non-touching expressions where connected-component segmentation or geometric grouping produced fewer or more regions than GT (`matched_iou50 < n_gt` or `n_predictions != n_gt`).
2. **`symbol_classification_error`: `35` expressions (`33.0%` of failures)** — all symbols were segmented and matched 1-to-1 (`matched_iou50 == n_gt == n_predictions`), but at least one 32x32 crop was misclassified by `svm_rbf`.
3. **`touching_segmentation_failure`: `15` expressions (`14.2%` of failures)** — expressions with `n_touching > 0` where overlapping strokes merged into single connected components.
4. **`spatial_or_normalization_mismatch`: `8` expressions (`7.5%` of failures)** — all GT symbols were matched and correctly labeled, yet 2D spatial parsing or LaTeX normalization diverged from GT.

Crucially, of the `90` non-touching failures, **`70` (`77.78%`) succeeded under Oracle GT inputs (`oracle_exact_norm == 1`)**, confirming that upstream segmentation/grouping and isolated-crop symbol classification—not the 2D `SpatialAnalyzer`—account for the vast majority of the `85.96% -> 38.01%` Oracle-to-E2E `ExpRate` drop.

---

## 4. Qualitative & Quantitative Investigation of Specific Error Modes

### 4.1 Touching & Overlapping Symbols
- **Impact:** `ExpRate` drops from **`41.94%` (`65/155`)** on non-touching expressions to **`0.00%` (`0/16`)** on touching expressions; symbol `matched_recall@0.50` drops from `95.75%` to `79.87%`, and symbol recognition rate drops from `87.54%` to `61.69%`.
- **Root Cause:** Classical 8-connected component labeling (`ndi.label`) merges any two symbols sharing even a single foreground pixel after Otsu binarization.
- **Observed Examples (see [e2e_error_analysis.png](figures/e2e_error_analysis.png)):**
  - `c23_form_075_E598` (`3^5 c^3 + 81 c^2 - 135 c - 21`): `8` and `1` plus adjacent strokes touch into a single wide blob misclassified as `\sin (0.76)`; `3`, `5`, `c` touch near the end (`135c -> 1 ( x c`).
  - `c23_form_5_227_E1132` (`-\frac{4}{3}`): the `4` touches the horizontal fraction bar, collapsing numerator + bar into one component misclassified as `x`, producing `-x_{3}`.
  - `c23_form_357_E2856` (`\frac{-4}{\sqrt{60}}`): fraction bar touches adjacent strokes, collapsing the fraction into `\sqrt{60}^{-4}`.

### 4.2 Stroke Thickness, Broken Strokes & Binarization Artifacts
- **Binarization Mode:** All `487` CROHME `test` images are clean gray/white-background scans (`otsu_median` selected for `487/487` expressions). Uneven illumination / inverted-polarity robustness is verified separately via controlled preprocessing tests in `tests/test_preprocessing_features.py`.
- **Broken-Stroke Over-Segmentation:** Faint or anti-aliased thin strokes occasionally break into two components farther apart than the `broken_stroke` merge threshold.
  - Example (`c23_form_064_E506`, `4500 \div 450`): the initial handwritten `4` splits into two disconnected components classified as `c (0.18)` and `1 (0.87)`, yielding `c_{1}500t450`.
- **Multi-Letter Function Fragmentation (`\sin`, `\cos`):** When writers leave a clear gap between `c`, `o`, `s` (e.g., `c23_form_5_f_173_E861`, `\cos(nz)` -> `(05(nz)`), the first letter `c` (`(`) or `s` (`5`) can receive high isolated-crop confidence, bypassing `SymbolPredictor._apply_multiletter_merge` (`mean_frag_conf >= 0.88` guard) and producing individual letters/digits instead of `\cos`.

### 4.3 Disconnected Components (`=`, `i`, `\div`, `\leq`, `\geq`, `\neq`) & `\sqrt` Non-Merging
- **Strengths:** `=` achieves **`95.39%`** grouping accuracy across `487` test expressions (`97.83%` on `171` eligible), `\neq` **`100.0%`**, `\div` **`100.0%`**, `\geq` **`100.0%` @0.50**, and `\leq` **`87.50%`**. Notice in `c23_form_064_E506` that `\div` was geometrically grouped cleanly (`div_symbol`), though its low-resolution crop was misclassified as `t (0.14)`.
- **Weakness on `i` (`69.39%` on `487` test; `53.85%` on `171` eligible):** Small/faint dots above `i` can fall below `min_area=6`, sit horizontally offset on slanted handwriting beyond the `i_dot` alignment window, or get mis-assigned when `i` sits near a subscript/superscript or fraction bar. Additionally, on `3` of `5` `\geq` instances, the `>` and horizontal bar actually touch into `single` components—resulting in `1.00` recall at `IoU >= 0.50` but `0.20` at `IoU >= 0.70` when tight GT trace bounds differ from binarized stroke bounds.
- **`\sqrt` Non-Merging:** Geometry-guarded grouping preserves `97.44%` (`38/39`) of inner radicand symbols on the `171` eligible set (`91.79%` across `487` test). Only `1` inner symbol in the `171` set failed separation when a stroke physically touched the radical bar.

### 4.4 Visual Ambiguity Pairs & Top E2E Symbol Confusions
In isolated 32x32 crops (`matched_iou50` on `171` eligible expressions, `1,114` matched symbols):
- **Top E2E confusion pairs:**
  1. `1` -> `(` (`7` times) and `1` -> `|` (`3` times), plus `(` -> `1` (`2` times): thin vertical/slightly curved strokes look nearly identical after aspect-preserving 32x32 padding (`c23_form_028_E219` `\left| xy \right|` -> `1x_{9})`, `c23_form_051_E408` `(9-4-2)\times 9` -> `19-4-2)\alpha 9`).
  2. `z` -> `2` (`5` times) and `2` -> `z` (`3` times): cursive `2` without loop vs uncrossed `z`.
  3. `x` -> `\times` (`4` times) and `\times` -> `x` (`4` times): **8 mutual confusions**, even after `SpatialAnalyzer` resolved `11` contextual ambiguities (`total_resolved_overrides = 11`, leaving `55` low-confidence ambiguous candidates unadjusted where geometric context was neutral or confidence exceeded `0.78`).
  4. `y` -> `9` (`c23_form_028_E219`), `f` -> `8` (`2` times), `(` -> `c` (`2` times).
- **Domain Shift Note:** Segmented crops from expression images can differ slightly in aspect padding or stroke thickness from HASYv2/CROHME isolated training crops (which had `92.63%` isolated test accuracy vs `89.86%` conditional accuracy on segmented matched regions here).

### 4.5 Spatial Relationship, Script & LaTeX Normalization Errors
Even with **Oracle** GT labels and bboxes (`24` mismatches out of `171`, `85.96%` Oracle `ExpRate`), `SpatialAnalyzer` + normalization exhibits clear structural boundaries:
- **Subscripts (`8/18 = 44.44%` Oracle; `3/18 = 16.67%` E2E):** Descenders (`y`, `f`, `i`) and small baseline dips cause false subscript attachment or missed subscripts:
  - `c23_form_065_E519` (`x=iy` -> `x=i_{y}`): `y`'s descender lowers its center below `i`'s center.
  - `c23_form_064_E511` (`xy=x_ix_i` -> `xy=x_{ix_{i}}`): adjacent subscripted terms get absorbed into a single nested subscript when spacing is tight.
  - `c23_form_370_E2957` (`d^2x=dx^3dx^4` -> `d_{x}^{2}=d_{x}3d_{x}4`): tall ascender `d` causes adjacent baseline `x` to look lower than `d`'s midpoint (`eff_cy` offset).
- **Superscripts & Fractions (`79.59%` & `84.62%` Oracle):**
  - `c23_form_207_E1655` (`\frac{1}{\sqrt{60}}` -> `\sqrt{-60}^{1}`): a short fraction bar above a large `\sqrt` box was paired into `\sqrt` or treated as `-` inside a superscript rather than dominating the `\sqrt` as denominator.
  - `c23_form_5_692_E3459` (`f(y)=y^{\frac{1}{2}}` -> `f(y)=y-12`): fractional exponents written compactly inside the superscript region can fail nested fraction bar detection.
  - `c23_form_5_f_279_E1395` (`-\frac{5}{12}` -> `\frac{-5}{12}`): leading minus horizontally close to the fraction bar gets pulled into the numerator.
- **CROHME GT Raw String Quirks:** Two GT strings in `expressions.csv` lack spaces after commands (`c23_form_5_f_225_E1123`: `\siny_0`; `c23_form_5_f_294_E1467`: `y\rightarrowy+2\pi`), and `c23_form_051_E408` contains literal tab characters `(9-4-2) \times\t\t9`, which slightly penalize exact string comparisons even when predicted spacing (`y \rightarrow y+2\pi`) is valid LaTeX.

### 4.6 LaTeX Validation & SymPy Boundaries
- **LaTeX Validation (`165/171 = 96.49%` valid):** The `6` invalid E2E LaTeX outputs all originated from upstream misclassifications creating unmatched parentheses/trailing operators (e.g., `(y-x)^{-2}` -> `1y-x)^{-}\geq`, `\cos^2\alpha` -> `\cos^{2}-`, `2\times 5` -> `2\times(-`).
- **SymPy Parsing (`153/171 = 89.47%` parsed; `12` valid-LaTeX parse failures):** Valid LaTeX can still fail SymPy's `parse_latex` when symbol misclassifications produce malformed semantics such as `c\neq|` (`c23_form_062_E494`), mismatched delimiters like `y-2^{2})(y+2)` (`c23_form_383_E3058`), or juxtaposition with `\div` / `\times` (`)(3-x\div)`, `)\times 313...`).
- **SymPy Computation (`144/171 = 84.21%` success; `9` parsed-but-failed computation):** Even when SymPy parses cleanly, `solve()` / `simplify()` legitimately fail or report `unsupported` on:
  - Applied undefined functions (`f(x)=x`, `f(x)=-x^{2}`),
  - Chained equalities (`\sin f(0)=\sin f(\pi)=0`, `x=x_{0}=2+\sqrt{3}`),
  - Boolean tautologies/contradictions (`c-(c-3)=3` -> `True`, `70=42+27+1` -> `False`), or infinite expressions (`x^{0}=+\infty`).

---

## 5. Visual Galleries

- **Success Gallery ([e2e_success_examples.png](figures/e2e_success_examples.png)):** Shows 6 real CROHME `test` expressions (`c23_form_029_E228`, `c23_form_063_E502`, `c23_form_028_E217`, `c23_form_5_f_293_E1465`, `c23_form_029_E225`, `c23_form_305_E2437`) spanning fractions, radicals, chained powers, integrals, parentheses equations, and multi-term trig equations—all achieving 100% symbol accuracy and exact normalized LaTeX match at `19–63 ms` latency.
- **Error Analysis Gallery ([e2e_error_analysis.png](figures/e2e_error_analysis.png)):** Contrasts predicted boxes/labels (blue) against GT boxes (dashed red) across touching symbols (`c23_form_075_E598`), broken-stroke segmentation (`c23_form_064_E506`), vertical-bar/`1`/`(` and `y`/`9` and `\times`/`\alpha` confusions (`c23_form_028_E219`, `c23_form_051_E408`, `c23_form_062_E494`), and descender subscript errors (`c23_form_065_E519`).

---

## 6. Out-of-Vocabulary (OOV) Diagnostic Note (Strictly Separate)

On a deterministic `50`-expression sample from the `316` excluded OOV `test` expressions (`all_in_label_set == 0`, `499` GT symbols = `388` in-vocab + `111` OOV):
- In-vocab GT symbols still achieved **`84.28%`** symbol recognition rate (matching the `84.19%` eligible benchmark).
- LaTeX syntax remained **`98.0%`** valid and SymPy parsed **`82.0%`** of outputs, while expression-level `ExpRate` is **`0.0%`** because the 51-class classifier must map unseen OOV characters (`a`, `b`, `k`, `A`, `p`, `\gamma`, etc.) to their nearest in-vocabulary visual neighbors.

---

## 7. Prioritized Future Improvements

1. **Touching-Symbol Splitting:** Add vertical projection / valley / watershed splitting for abnormally wide connected components (`w / median_h > 1.8`) when `SpatialAnalyzer` or classifier confidence indicates merged digits/letters.
2. **Vertical-Bar vs. `1` / `(` / `|` Context & Aspect Features:** Incorporate relative height, curvature/concavity, and delimiter-pairing priors (e.g., matching `|` or `(` pairs) into `SpatialAnalyzer` ambiguity resolution.
3. **Descender-Aware Subscript Thresholds:** Refine `eff_cy` and subscript attachment margins for `y`, `f`, `i`, and tall ascenders (`d`) and prevent greedy chained subscript nesting (`x_{ix_i}` -> `x_i x_i`).
4. **Robust `i` Dot & Multi-Letter Function Merging:** Expand `i_dot` horizontal tolerance for slanted handwriting and relax the `mean_frag_conf >= 0.88` cutoff when `c-o-s` / `s-i-n` / `l-i-m` triples match trig/limit geometry.
