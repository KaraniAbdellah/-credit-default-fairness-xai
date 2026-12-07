# Fairness and Explainability in Credit Default Prediction

## Overview
This project audits gender bias (`X2`) in credit card default predictions using the **UCI Default of Credit Card Clients** dataset (30,000 rows, 23 features). It compares **Random Forest** and **Logistic Regression**, applies bias mitigation methods, and explains model decisions.

## Repository Structure
- `Audit/scores.ipynb`: Computes performance and fairness metrics for each model (Random Forest and Logistic Regression).
- `Audit/over_sam_re_wei_expli.ipynb`: Applies oversampling and reweighting techniques, then analyzes model explainability using SHAP and LIME.
- `data/processed/`: Processed train/test datasets, scaler, and encoder.
- `models/`: Saved trained models (`.joblib`).

## How to Run
1. Make sure you have Python (such as Anaconda) with `scikit-learn`, `pandas`, `numpy`, `joblib`, `imbalanced-learn`, `shap`, and `lime` installed.
2. Open and run `Audit/scores.ipynb` first to check baseline and fairness scores.
3. Run `Audit/over_sam_re_wei_expli.ipynb` to apply mitigation on the training set, evaluate on the test set, and inspect SHAP and LIME explanations.