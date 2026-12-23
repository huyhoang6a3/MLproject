
# PROJECT IMPLEMENTATION PLAN
## Handwritten Mathematical Expression Recognition Using Classical Machine Learning

**Team:** Group 3

**Project Type:** Machine Learning / Computer Vision

**Primary Language:** Python

**Main Libraries:** OpenCV, NumPy, Pandas, Scikit-learn, Matplotlib, SymPy, Streamlit

---

# 1. PROJECT OVERVIEW

## 1.1. Problem Definition

Develop a handwritten mathematical expression recognition system capable of recognizing two-dimensional mathematical expressions from images.

The system must use classical Machine Learning algorithms rather than Deep Learning architectures.

It must recognize individual mathematical symbols, determine their spatial relationships, reconstruct mathematical expressions, generate LaTeX, and perform supported mathematical operations through SymPy.

## 1.2. Input

- Images containing handwritten mathematical expressions.
- Existing CROHME and HASYv2 datasets in the project workspace.
- Additional handwritten expression images, if available.

## 1.3. Output

- Symbol labels.
- Symbol confidence scores.
- Bounding boxes.
- Reconstructed 2D expression structure.
- LaTeX source.
- Rendered mathematical expression.
- SymPy parsing and computation results.

## 1.4. Target Symbol Vocabulary

Target approximately 45–60 classes, subject to the actual available datasets.

| Category | Target symbols |
|---|---|
| Digits | 0–9 |
| Latin variables | x, y, z, t, a, b, c, f |
| Greek symbols | alpha, beta, theta, lambda, omega, pi |
| Mathematical operators | +, -, ×, ÷, =, ≠, ≤, ≥ |
| Calculus | ∫, ∑, ∂, ∇, lim, ∞ |
| Functions | sin, cos, ln |
| Other | √, parentheses, brackets, comma |

Important:
- Treat multi-character functions such as sin, cos, and lim consistently.
- Do not assume every target class exists in both datasets.
- Maintain a documented mapping between original dataset labels and target labels.
- Exclude unsupported classes from training rather than fabricating samples.

---

# 2. PHASE 0 — WORKSPACE INSPECTION

**Objective:** Understand the existing project before modifying anything.

## Tasks

### 2.1. Inspect project files

Identify:
- Existing Python scripts.
- Jupyter notebooks.
- Dataset directories.
- Image files.
- CSV, JSON, XML, InkML, and other annotations.
- Existing trained models.
- Configuration files.
- Requirements and environment information.

### 2.2. Dataset discovery

Search the entire project workspace for existing CROHME and HASYv2 resources.

Inspect:
- Directory structure.
- File counts.
- File formats.
- Annotation formats.
- Label definitions.
- Existing train/test splits.
- Image dimensions.
- Available classes.

Potential formats include:
- PNG, JPG, BMP.
- CSV.
- XML.
- InkML.
- TXT.
- Serialized annotation files.

Build dataset-specific loaders instead of assuming both datasets have identical formats.

### 2.3. Environment inspection

Check:
- Python version.
- Installed packages.
- OpenCV availability.
- Scikit-learn version.
- SymPy availability.
- Streamlit availability.

### 2.4. Initial documentation

Create:
- `PROJECT_STATUS.md`
- `requirements.txt` if necessary.
- Initial project architecture documentation.

## Deliverables

- Dataset inventory.
- Workspace structure report.
- Environment report.
- Implementation roadmap.
- Identified technical limitations.

**Completion criteria:** The agent understands the actual project resources and has a working plan based on the available data.

---

# 3. PHASE 1 — DATA COLLECTION AND PREPARATION

**Objective:** Build a clean and reproducible dataset.

## 3.1. Dataset loading

Implement:

`src/data/dataset_loader.py`

Responsibilities:
- Load HASYv2 symbol images and annotations.
- Load available CROHME expression images and annotations.
- Support the actual formats discovered in Phase 0.
- Preserve original labels and metadata.
- Report corrupted or unreadable files.

Do not assume CROHME provides the same type of isolated symbol samples as HASYv2.

If CROHME annotations contain expression-level structures, use them as expression-level resources for evaluation and structural reconstruction where appropriate.

## 3.2. Label mapping

Implement:

`src/data/label_mapping.py`

Create a unified symbol vocabulary.

Requirements:
- Map original dataset labels to normalized labels.
- Identify equivalent symbols.
- Handle unsupported symbols.
- Detect conflicting mappings.
- Export the final mapping to a JSON file.

Suggested output:

`data/processed/label_mapping.json`

## 3.3. Dataset analysis

Implement:

`src/data/data_analysis.py`

Generate:
- Total number of samples.
- Number of unique classes.
- Samples per class.
- Class distribution chart.
- Example image grid.
- Missing or corrupted data report.

Analyze class imbalance, especially for less common symbols such as ∇, ∂, and λ.

## 3.4. Data splitting

Use:
- 80% training.
- 20% testing.

Requirements:
- Stratified splitting for isolated symbol classification.
- Group-based separation by writer or original expression whenever metadata permits.
- Avoid putting augmented versions of the same original sample in both training and testing.
- Preserve the final test set for final evaluation.

If a class has insufficient samples for stratification, document the limitation and use a valid alternative.

## 3.5. Data augmentation

Apply lightweight augmentation to training samples only:

- Small rotations.
- Small translations.
- Slight scaling.
- Moderate stroke thickness variation.
- Limited noise injection.

Avoid aggressive transformations that change mathematical symbol identity.

## Deliverables

- Dataset loaders.
- Unified label mapping.
- Dataset statistics.
- Class distribution charts.
- Reproducible training/testing split.
- Augmentation pipeline.

**Completion criteria:** All training samples have valid images and mapped labels, and the final split is reproducible without data leakage.

---

# 4. PHASE 2 — IMAGE PREPROCESSING AND FEATURE EXTRACTION

**Objective:** Convert handwritten symbols into reliable numerical feature vectors.

## 4.1. Image preprocessing

Implement:

`src/preprocessing/image_processor.py`

Pipeline:

1. Load image.
2. Convert to grayscale.
3. Reduce noise.
4. Apply Otsu thresholding.
5. Apply adaptive thresholding when necessary.
6. Normalize foreground/background polarity.
7. Skeletonize when appropriate.
8. Preserve the original image for comparison.

Test preprocessing under:
- Different lighting conditions.
- Shadows.
- Uneven backgrounds.
- Different stroke thicknesses.

## 4.2. Connected component analysis

Implement:

`src/preprocessing/segmentation.py`

Requirements:
- Detect connected components.
- Calculate component bounding boxes.
- Calculate component areas.
- Remove small noise components.
- Preserve relevant mathematical strokes.

Output each component as:

`(x, y, width, height)`

## 4.3. Disconnected-component grouping

Implement:

`src/preprocessing/component_grouping.py`

Some symbols contain multiple disconnected components.

Examples:
- `=`
- `≠`
- `÷`
- `i`
- Dotted or multi-part symbols.

Develop geometric grouping using:
- Relative distances.
- Vertical alignment.
- Horizontal alignment.
- Component size ratios.
- Overlapping or nearby bounding boxes.

Do not use simple distance-only grouping because it may incorrectly merge neighboring mathematical symbols.

The grouping algorithm must be configurable and independently testable.

## 4.4. Symbol normalization

Normalize isolated symbols to:

`32 × 32 pixels`

Requirements:
- Preserve aspect ratio.
- Maintain stroke visibility.
- Center the symbol.
- Apply consistent padding.
- Avoid unnecessary distortion.

## 4.5. Feature extraction

Implement:

`src/features/feature_extractor.py`

Extract four feature groups.

### A. HOG

Histogram of Oriented Gradients.

Purpose:
- Capture line orientation.
- Represent curves.
- Distinguish different stroke patterns.

### B. Zoning

Divide the normalized image into spatial regions.

Calculate foreground pixel density in each region.

Purpose:
- Preserve coarse spatial information.
- Distinguish symbols with similar overall shapes.

### C. Aspect Ratio

Calculate:

`width / height`

Purpose:
- Distinguish narrow, wide, and approximately square symbols.

### D. Euler Number

Calculate the topological Euler characteristic:

`Euler Number = Number of connected components - Number of holes`

Purpose:
- Capture structural differences between symbols with enclosed regions and open strokes.

Ensure that foreground connectivity and hole-counting conventions are consistent.

## 4.6. Feature integration

Combine all feature groups into one numerical vector.

Apply:
- StandardScaler.
- PCA where appropriate.

Important:
- Use sklearn Pipeline.
- Fit scaling and PCA only on the training data within each cross-validation fold.
- Avoid fitting transformations on the complete dataset.

## Deliverables

- Image preprocessing module.
- Segmentation module.
- Component grouping module.
- Symbol normalization module.
- Feature extraction module.
- Feature validation results.

**Completion criteria:** A valid symbol image can be transformed into a consistent numerical feature vector.

---

# 5. PHASE 3 — CLASSICAL MACHINE LEARNING

**Objective:** Train and compare four classical classification algorithms.

Implement:

`src/models/train.py`

`src/models/evaluate.py`

`src/models/predict.py`

## 5.1. Experimental framework

Use:
- Stratified 5-Fold Cross-Validation where sample counts permit.
- GridSearchCV.
- Reproducible random seeds.
- Consistent preprocessing.
- Identical evaluation data.

Keep the test set untouched during hyperparameter tuning.

## 5.2. Model 1 — Logistic Regression

Configuration:
- Multiclass Softmax classification.
- L2 regularization.
- Hyperparameter optimization for C.
- Maximum iteration configuration.

Purpose:

Establish a baseline model.

## 5.3. Model 2 — k-Nearest Neighbors

Configuration:
- k-NN classification.
- Euclidean and Cosine distance comparisons where supported.
- Distance-based weighting.
- PCA experiments.

Tune:
- Number of neighbors.
- Distance metric.
- Weighting strategy.

Purpose:

Evaluate similarity-based recognition.

## 5.4. Model 3 — Decision Tree

Configuration:
- Gini or Entropy criterion.
- Maximum tree depth.
- Minimum samples per split.
- Minimum samples per leaf.
- Cost-complexity pruning.

Purpose:

Evaluate nonlinear classification and interpretable feature decisions.

## 5.5. Model 4 — SVM with RBF Kernel

Configuration:
- RBF kernel.
- GridSearchCV.
- C optimization.
- Gamma optimization.
- One-vs-One multiclass strategy when required.

Purpose:

Evaluate nonlinear classification boundaries and difficult symbol pairs.

## 5.6. Model evaluation

Evaluate all four models using:

- Accuracy.
- Macro Precision.
- Macro Recall.
- Macro F1-Score.
- Classification Report.
- Confusion Matrix.
- Training time.
- Prediction time.

Pay special attention to:
- ∂ versus 2.
- ∑ versus E.
- × versus x.
- ∫ versus f.

## 5.7. Model selection

Select the final classifier based on measured results.

Save:
- Trained model.
- Scaler and PCA configuration as part of the fitted pipeline.
- Label mapping.
- Best hyperparameters.
- Evaluation metrics.

Suggested directory:

`models/`

## Deliverables

- Four trained models.
- Cross-validation results.
- Hyperparameter search results.
- Model comparison table.
- Confusion Matrix.
- Performance charts.
- Best model checkpoint.

**Completion criteria:** All four models have been trained and evaluated using a consistent experimental procedure.

---

# 6. PHASE 4 — 2D EXPRESSION RECONSTRUCTION

**Objective:** Convert individual recognized symbols into complete mathematical expressions.

This phase is essential because mathematical expressions are spatial structures rather than ordinary left-to-right text.

## 6.1. Spatial analysis

Implement:

`src/structure/spatial_analyzer.py`

Input:

- Predicted symbol labels.
- Symbol bounding boxes.
- Symbol confidence scores.

Analyze:
- Relative horizontal positions.
- Relative vertical positions.
- Symbol sizes.
- Baseline alignment.
- Vertical displacement.
- Bounding box containment.
- Distances between symbols.

## 6.2. Mathematical relationship detection

Implement rules for:

### Fractions

Identify:
- Horizontal fraction bars.
- Numerator regions.
- Denominator regions.

Generate a fraction relationship between the upper and lower expressions.

### Superscripts

Detect symbols located above and to the right of a base symbol.

Example:

`x² → x^{2}`

### Subscripts

Detect symbols located below and to the right of a base symbol.

Example:

`x_i → x_{i}`

### Square roots

Detect:
- Radical symbol.
- Horizontal radical bar.
- Expression region inside the radical.

Example:

`√(x + 1) → \sqrt{x+1}`

### Integrals

Identify:
- Integral symbol.
- Upper limit.
- Lower limit.
- Main integrand.
- Differential component when recognizable.

### Summations

Identify:
- Summation symbol.
- Upper limit.
- Lower limit.
- Main summation expression.

### Matrices and determinants

Support row/column grouping and enclosing brackets when the available labels and structural evidence permit.

## 6.3. Expression Tree

Implement:

`src/structure/expression_tree.py`

Build a hierarchical expression representation.

Possible node types:
- Symbol.
- Sequence.
- Fraction.
- Superscript.
- Subscript.
- SquareRoot.
- Integral.
- Summation.
- Matrix.
- Group.

Use recursive processing to support nested expressions.

## 6.4. Ambiguity resolution

Use mathematical context and geometric features to reduce ambiguity.

Target pairs:
- ∂ / 2.
- ∑ / E.
- × / x.
- ∫ / f.

The system must not arbitrarily replace a classifier prediction.

Use confidence scores, structural evidence, and grammar rules.

## 6.5. LaTeX generation

Implement:

`src/latex/latex_generator.py`

Convert the expression tree to LaTeX.

Requirements:
- Correct braces.
- Correct operator syntax.
- Correct nested expressions.
- Consistent spacing.
- Graceful handling of incomplete structures.

## 6.6. SymPy integration

Implement:

`src/symbolic/sympy_engine.py`

Features:
- Parse supported LaTeX.
- Check parsing validity.
- Simplify expressions.
- Differentiate.
- Integrate.
- Solve supported equations.

Use SymPy's supported parsing interface and handle optional LaTeX parser dependencies.

Keep parsing and computation errors separate from recognition errors.

Do not assume that every generated expression is mathematically evaluable.

## Deliverables

- Spatial analysis module.
- Expression Tree.
- Relationship detection algorithms.
- LaTeX generator.
- SymPy integration.
- Structural reconstruction tests.

**Completion criteria:** The system can transform a collection of symbol predictions and bounding boxes into a structured expression and corresponding LaTeX for supported cases.

---

# 7. PHASE 5 — TESTING AND ERROR ANALYSIS

**Objective:** Verify individual modules and the complete recognition pipeline.

## 7.1. Symbol classification testing

Use the untouched test set.

Metrics:
- Accuracy.
- Macro F1-Score.
- Precision.
- Recall.
- Confusion Matrix.
- Inference time.

## 7.2. Segmentation testing

Evaluate:
- Connected component detection.
- Noise removal.
- Disconnected-component grouping.
- Bounding box extraction.

Use manually annotated examples where available.

## 7.3. Structural reconstruction testing

Test:
- Fractions.
- Superscripts.
- Subscripts.
- Square roots.
- Integrals.
- Summations.
- Nested expressions.

Where CROHME ground-truth expression annotations are available, compare reconstructed structures against them.

Also test using manually constructed bounding-box examples to isolate structural errors from classification errors.

## 7.4. End-to-End testing

Use 50–100 real handwritten mathematical expression images if available.

The test set should contain a variety of:
- Simple equations.
- Fractions.
- Powers.
- Roots.
- Integrals.
- Summations.
- Nested structures.

Measure:

### Symbol Recognition Rate

Percentage of correctly recognized symbols against annotated ground truth.

### Expression Recognition Rate (ExpRate)

Percentage of complete expressions that match the reference expression exactly after consistent normalization.

### LaTeX validation

Measure the percentage of generated expressions that can be successfully parsed.

### SymPy evaluation

Measure successful mathematical operations among expressions that are supported by the computation module.

Do not combine these metrics into one misleading accuracy score.

## 7.5. Error analysis

Investigate:
- Poor lighting.
- Shadows.
- Thick or thin strokes.
- Overlapping symbols.
- Disconnected components.
- Ambiguous symbols.
- Incorrect spatial relationships.
- Incorrect LaTeX nesting.

Generate examples of successful and failed predictions.

## Deliverables

- Unit test results.
- Integration test results.
- Classification evaluation.
- Segmentation evaluation.
- Structural reconstruction evaluation.
- End-to-end evaluation.
- Error analysis report.

**Completion criteria:** All core modules have test coverage and the end-to-end pipeline has been evaluated using actual input images.

---

# 8. PHASE 6 — DEMONSTRATION APPLICATION

**Objective:** Deliver a usable local application.

Recommended framework: Streamlit.

Implement:

`app/streamlit_app.py`

## 8.1. Main interface

The application should contain:

1. Project title and description.
2. Image upload.
3. Original image display.
4. Preprocessed image display.
5. Segmentation results.
6. Bounding box visualization.
7. Predicted symbol labels.
8. Recognition confidence.
9. Generated LaTeX source.
10. Rendered mathematical expression.
11. SymPy computation interface.
12. Processing time and status.

## 8.2. Processing workflow

```text
Upload Image
     |
     v
Image Preprocessing
     |
     v
Symbol Segmentation
     |
     v
Component Grouping
     |
     v
Feature Extraction
     |
     v
ML Classification
     |
     v
Bounding Box + Symbol Labels
     |
     v
2D Spatial Reconstruction
     |
     v
Expression Tree
     |
     v
LaTeX Generation
     |
     v
SymPy Parsing
     |
     v
Mathematical Computation
```

## 8.3. Application requirements

- Run locally.
- Handle invalid image formats.
- Display meaningful errors.
- Avoid application crashes when an expression cannot be reconstructed.
- Allow users to inspect intermediate results.
- Keep recognition, LaTeX generation, and computation as separate processing stages.

## Deliverables

- Streamlit application.
- Complete pipeline integration.
- Demo instructions.
- Tested example images.

**Completion criteria:** A user can upload an image and inspect the recognition results through a working local application.

---

# 9. FINAL PROJECT DELIVERABLES

The completed workspace must include:

| Deliverable | Description |
|---|---|
| Dataset pipeline | Dataset loading, label mapping and splitting |
| Preprocessing | Image processing and segmentation |
| Feature extraction | HOG, Zoning, Aspect Ratio, Euler Number |
| ML models | Logistic Regression, k-NN, Decision Tree, SVM |
| Evaluation | Metrics, charts and confusion matrices |
| Structure reconstruction | 2D spatial relationship analysis |
| Expression Tree | Hierarchical mathematical representation |
| LaTeX | Expression-to-LaTeX conversion |
| SymPy | Mathematical parsing and computation |
| Demo | Local Streamlit application |
| Tests | Unit, integration and end-to-end tests |
| Documentation | README and project status |

---

# 10. PROJECT MANAGEMENT AND PROGRESS TRACKING

Create and maintain:

`PROJECT_STATUS.md`

Suggested format:

```markdown
# Project Status

## Current Phase
Phase 0

## Overall Progress
Not started

## Completed Tasks
- [ ] Workspace inspection
- [ ] Dataset discovery
- [ ] Dataset preparation
- [ ] Image preprocessing
- [ ] Feature extraction
- [ ] Model training
- [ ] Expression reconstruction
- [ ] LaTeX generation
- [ ] SymPy integration
- [ ] Testing
- [ ] Demo application
- [ ] Documentation

## Current Issues

## Latest Test Results

## Next Tasks

## Known Limitations
```

Update the document after each completed task.

Use the following status labels:

- NOT STARTED
- IN PROGRESS
- BLOCKED
- COMPLETED

Never mark a task COMPLETED without implementation and verification.

---

# 11. TECHNICAL CONSTRAINTS AND RISK MANAGEMENT

## 11.1. Dataset compatibility

HASYv2 and CROHME may have different annotation structures and learning objectives.

Do not merge their raw files without a proper data adapter and label mapping.

In particular:
- Isolated symbol classification data can train the symbol classifier.
- Expression-level data can support segmentation, spatial reconstruction, and end-to-end evaluation when suitable annotations are available.
- Do not assume that expression-level images automatically provide isolated symbol crops.

## 11.2. Data leakage

- Keep original samples identifiable.
- Split by writer or source expression where possible.
- Augment only training samples.
- Fit preprocessing inside training folds.
- Do not tune hyperparameters using the final test set.

## 11.3. Classical ML limitations

Classical ML models classify individual feature vectors.

They do not inherently understand the full spatial structure of mathematical expressions.

Therefore, spatial reconstruction must be implemented separately using geometric analysis, hierarchical rules, and expression trees.

## 11.4. Segmentation limitations

Connected components alone cannot reliably identify every mathematical symbol.

The implementation must handle disconnected strokes, overlapping symbols, fraction bars, and nearby operators.

## 11.5. Computation limitations

SymPy does not guarantee successful parsing or computation for every handwritten expression.

The application must distinguish unsupported operations from recognition failures.

## 11.6. Scope control

Prioritize a working pipeline for the supported symbol vocabulary and structural patterns.

Do not claim complete support for arbitrary handwritten mathematics.

Document unsupported cases and potential improvements.

---

# 12. FINAL ACCEPTANCE CRITERIA

The project is considered complete only when:

- [ ] Existing datasets have been inspected and documented.
- [ ] Data loading and label mapping work.
- [ ] Data splitting prevents leakage.
- [ ] Image preprocessing works.
- [ ] Symbol segmentation works on supported examples.
- [ ] Four classical ML algorithms have been trained.
- [ ] Models have been evaluated consistently.
- [ ] The best model has been saved.
- [ ] Bounding boxes and labels are produced.
- [ ] 2D structural reconstruction works for supported patterns.
- [ ] LaTeX generation works.
- [ ] SymPy integration works for supported expressions.
- [ ] Unit and integration tests pass.
- [ ] End-to-end testing has been conducted.
- [ ] Streamlit demo runs locally.
- [ ] README contains setup and execution instructions.
- [ ] PROJECT_STATUS.md reflects actual project progress.
- [ ] Known limitations are documented.

**Final objective: Deliver a reproducible, testable, modular, and demonstrable handwritten mathematical expression recognition system based on classical Machine Learning.**