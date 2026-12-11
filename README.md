# Fairness and Explainability in Credit Default Prediction

This project predicts if a client will **fail to pay** their credit card bill (a "default"). It also checks if the model is **fair** to men and women, and it explains **why** the model makes its choices.

- Data: *Default of Credit Card Clients* (UCI), 30,000 clients, 23 features.
- Models: **Random Forest** and **Logistic Regression**.
- Sensitive feature: **gender** (column `X2`).
- Source code: https://github.com/KaraniAbdellah/-credit-default-fairness-xai

---

## 1. What the project does

1. **Prepare the data**: download it, split it, encode it, scale it.
2. **Train two models**: Logistic Regression and Random Forest.
3. **Evaluate them**: check accuracy and other scores on the test set.
4. **Audit for bias**: compare results between men and women.
5. **Reduce bias**: use *oversampling* (Random Forest) and *reweighting* (Logistic Regression).
6. **Explain the models**: use feature importance, coefficients, SHAP and LIME.

---

## 2. Project architecture (simple view)

The project has four main parts. You can think of it as a pipeline:

```
 Data  ->  Preparation  ->  Models  ->  Audit and Explanation
```

| Part | Folder | What it is for |
|------|--------|----------------|
| Data | `data/` | Raw data and prepared files (train, validation, test, scaler, encoder). Prepared files are in `data/processed/` and `data/processed/model_ready/`. |
| Code | `src/` | Small Python scripts: load and split the data, prepare it, train the models. |
| Models | `models/` | Saved trained models (`.joblib` files). |
| Notebooks | `notebooks/` | Step by step work: exploration, preprocessing, evaluation, visualisation. |
| Audit | `Audit/` | Fairness scores, bias reduction, and explanations (SHAP and LIME). |

### Main files

- `src/load_split.py`: downloads the data and makes the train / validation / test sets (70% / 15% / 15%, stratified).
- `src/data/`: helper functions to load, split and prepare data.
- `src/models/`: scripts that train the two models.
- `notebooks/01_exploration.ipynb`: look at the data.
- `notebooks/02_preprocessing.ipynb`: encode categories and scale numbers.
- `notebooks/03_evaluation.ipynb`: compare the models on test data.
- `notebooks/04_visualisation_modeles.ipynb`: show coefficients and feature importance.
- `Audit/scores.ipynb`: performance and fairness scores for each model.
- `Audit/over_sam_re_wei_expli.ipynb`: oversampling, reweighting, SHAP and LIME.

---

## 3. How to run

### Install

From the root of the project:

```
python -m venv .venv
source .venv/bin/activate
pip install pandas numpy scikit-learn matplotlib joblib ucimlrepo jupyter imbalanced-learn shap lime
```

On Windows, activate with `.venv\Scripts\activate`.

### Steps

1. Create the datasets:
   ```
   python src/load_split.py
   ```
   Files go to `data/processed/`.
2. Run `notebooks/02_preprocessing.ipynb`. It saves ready-to-use data in `data/processed/model_ready/`.
3. Train the models:
   ```
   python src/models/logistic_regression.py
   python src/models/random_forest.py
   ```
   Models go to `models/`.
4. Run `notebooks/03_evaluation.ipynb` to compare the models.
5. Run `notebooks/04_visualisation_modeles.ipynb` to see the main variables.
6. Run `Audit/scores.ipynb` to see the baseline and fairness scores.
7. Run `Audit/over_sam_re_wei_expli.ipynb` to reduce bias and see SHAP and LIME explanations.

You can run `notebooks/01_exploration.ipynb` at any time.

---

## 4. Bias reduction methods

| Model | Method | Simple idea |
|-------|--------|-------------|
| Random Forest | **Oversampling** | Add more examples of the under-represented group in the training data. |
| Logistic Regression | **Reweighting** | Give each training example a weight so groups count more equally. Weights here are between **0.92 and 1.06**, so the change is small. |

Mitigation is applied only on the **training set**. Results are checked on the **test set**.

---

## 5. Results: what is the model based on?

### 5.1 Variable importance

**Random Forest**
- `X6` is the most important variable, both before and after oversampling.
- Other important variables: `X5`, `X1`, `X12`, `X13`, `X18`, `X14`, `X15`, `X17`, `X16`.
- Oversampling changes the order and size a little, but not the big picture.

**Logistic Regression**
- Large coefficients appear for `X4_0`, `X3_5` and `X3_4`.
- But these variables carry **little weight in SHAP**, so a big coefficient does not always mean a big real effect.
- `X6` has a clear positive effect.
- Coefficients are almost the same before and after reweighting.

### 5.2 SHAP for Random Forest

- The top variables are the same before and after oversampling: `X6`, `X7`, `X1`, `X8`.
- High values of `X6` push the prediction strongly up.
- **No gender column appears in the top 10.**

### 5.3 SHAP for Logistic Regression

- Results are almost identical before and after reweighting.
- `X2_1` and `X2_2` are the two columns for **sex**. Their effects are **opposite** (one pushes the score up, the other down).
- Unlike Random Forest, these gender columns do appear among the top variables for this model, so Logistic Regression deserves a closer fairness check.

---

## 6. Screenshots

Save the images in the folder `docs/images/` with the names below, and they will show up here.

### 6.1 Importance of variables

Left: Random Forest feature importance (original vs oversampling). Right: Logistic Regression coefficients (original vs reweighting).

<img src="./images/importance_of_variables.png" />

**What to see:** `X6` dominates in Random Forest. In Logistic Regression, `X4_0`, `X3_5` and `X3_4` have large coefficients, but little weight in SHAP.

### 6.2 SHAP, Random Forest

Before and after oversampling.

<img src="./images/shap_random_forest.png" />


**What to see:** the same top variables (`X6`, `X7`, `X1`, `X8`). No gender column in the top 10.

### 6.3 SHAP, Logistic Regression

Before and after reweighting.

<img src="./images/shap_logistic_regression.png" />


**What to see:** the two plots are almost identical. `X2_1` and `X2_2` are the two sex columns, and their effects are opposite.

> How to read a SHAP plot: each dot is one client. Red means a high value of the feature, blue means a low value. Dots on the right push the prediction up (more risk of default). Dots on the left push it down.

---

## 7. Main conclusions

- Both models rely mostly on the same kind of information, led by `X6`.
- In Random Forest, gender is **not** among the 10 most important variables.
- In Logistic Regression, gender columns have a visible effect.
- Oversampling and reweighting change the explanations only a little.

---

## 8. Scores (fill in with your numbers)

| Model | Accuracy | Recall | AUC | Gender gap (fairness) |
|-------|----------|--------|-----|-----------------------|
| Random Forest (original) | | | | |
| Random Forest (oversampling) | | | | |
| Logistic Regression (original) | | | | |
| Logistic Regression (reweighting) | | | | |

---

## 9. Notes

- Data comes from the UCI repository, loaded with `ucimlrepo`.
- The audit looks at one sensitive feature only: gender.
- Fairness depends on the metric you choose, so always read scores together with the explanations.