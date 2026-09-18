# Breast Cancer Classification with Machine Learning

This is a small biomedical data-science project using the Breast Cancer Wisconsin (Diagnostic) dataset from scikit-learn.

I used it to practice model comparison, cross-validation, hyperparameter tuning, and SHAP-based model interpretation.

## Dataset

The dataset contains:

- 569 samples
- 30 numerical features
- malignant and benign classes

The features are measurements extracted from digitized fine-needle aspirate images.

Dataset documentation:
https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html

## What I did

- created a stratified 80/20 train-test split
- compared Logistic Regression, SVM, and Random Forest
- used 5-fold cross-validation with Macro F1
- kept scaling inside scikit-learn pipelines
- tuned Logistic Regression with GridSearchCV
- evaluated the final model on the hold-out set
- used SHAP to inspect the model's feature contributions

## Results from my run

Using `random_state=42`:

- CV Macro F1: about **0.981**
- Hold-out accuracy: about **98.25%**
- Hold-out Macro F1: about **0.981**

These values are from one public dataset and one train-test split, so they should not be interpreted as clinical performance.

## SHAP output

![SHAP summary plot](shap_summary_plot.png)

## Run

```bash
python -m venv .venv
pip install -r requirements.txt
python breast_cancer_classification.py
```

This project is mainly a learning exercise in reproducible biomedical machine learning rather than a diagnostic application.
