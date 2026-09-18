# Breast Cancer Classification with Explainable Machine Learning

A biomedical data-science project using the **Breast Cancer Wisconsin (Diagnostic)** dataset to classify samples as malignant or benign.

The repository focuses on a transparent machine-learning workflow: train/test separation, cross-validated model comparison, hyperparameter tuning, hold-out evaluation, and SHAP-based model interpretation.

> This is an educational machine-learning project. It is not a clinical diagnostic system.

## Dataset

The project uses the dataset included in scikit-learn:

https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html

It contains:

- **569 samples**
- **30 numerical features**
- two classes:
  - `0` — malignant
  - `1` — benign

The input variables describe quantitative properties of cell nuclei derived from digitized fine-needle aspirate images, including measurements related to radius, texture, perimeter, area, smoothness, concavity, and symmetry.

## Methodology

The current workflow is designed to keep the hold-out test set isolated from model development:

1. Load the Breast Cancer Wisconsin dataset from scikit-learn.
2. Create a stratified **80/20 train-test split**.
3. Compare three classifiers using **5-fold stratified cross-validation** on the training set:
   - Logistic Regression
   - Support Vector Machine (SVM)
   - Random Forest
4. Use `StandardScaler` inside scikit-learn `Pipeline` objects for Logistic Regression and SVM so scaling is fitted only within the training folds.
5. Compare models using **Macro F1**.
6. Tune Logistic Regression with `GridSearchCV`.
7. Evaluate the selected model once on the untouched hold-out test set.
8. Use SHAP to inspect how the fitted linear model uses the input features.

This revision intentionally avoids fitting scaling, feature-selection, or outlier-processing steps on the full dataset before the train/test split.

## Reproducible Result

Using `random_state=42` and the current workflow, the tuned Logistic Regression model produced approximately:

- **5-fold CV Macro F1:** 0.981
- **Hold-out accuracy:** 98.25%
- **Hold-out Macro F1:** 0.981
- **Confusion matrix:** 41 malignant and 71 benign samples correctly classified, with one error in each class

These values describe one reproducible split of this public dataset and are not evidence of clinical performance or external validation.

## Explainability with SHAP

The project uses `shap.LinearExplainer` on the final Logistic Regression model.

Because the scikit-learn target encoding is `0 = malignant` and `1 = benign`, the sign of a SHAP value must be interpreted relative to the modeled class direction. SHAP magnitude indicates how strongly a feature contributes to the model output for a sample; it does **not** establish biological or clinical causality.

An example summary plot from the project is included in the repository:

![SHAP summary plot](shap_summary_plot.png)

## Repository Structure

```text
.
├── breast_cancer_classification.py
├── requirements.txt
├── shap_summary_plot.png
├── README.md
└── LICENSE
```

## Installation

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

## Run

```bash
python breast_cancer_classification.py
```

The script prints the cross-validation results, best hyperparameters, classification report, and confusion matrix. It also generates a SHAP summary plot.

## Scope and Limitations

Important limitations include:

- only one public dataset is used
- the sample size is relatively small
- there is no external or prospective validation
- the model operates on precomputed numerical features rather than raw histopathology images
- the workflow is intended for education and portfolio demonstration
- SHAP describes model behavior, not medical causality
- reported metrics should not be generalized to real clinical populations without appropriate validation

The project is best interpreted as a demonstration of reproducible biomedical classification and explainable machine-learning methodology.
