# CytoScreen

CytoScreen is a recall-oriented machine learning project for screening breast tumor malignancy risk from Fine-Needle Aspirate (FNA) cell-nucleus measurements using the UCI Breast Cancer Wisconsin (Diagnostic) dataset. It compares baseline and ensemble classifiers inside a leakage-free pipeline, prioritizing Recall and ROC-AUC because missing a malignant case (false negative) is far riskier than a false alarm.

## About the Project

Cytology-based screening relies on quantitative morphological features—such as radius, texture, smoothness, and concavity—extracted from cell nuclei rather than raw imaging alone. CytoScreen provides a clean, reproducible workflow for loading the dataset, enforcing stratified train/test splits, preventing preprocessing leakage, and evaluating models with risk-aware metrics.

To align metrics with clinical triage intuition, target labels are mapped so `1` represents **Malignant** (the positive class) and `0` represents **Benign**, ensuring Recall directly measures how effectively potential malignancies are captured.

## Project Objectives

- Build a leakage-free binary classification pipeline on FNA cell-nucleus measurements.
- Compare a linear baseline (**Logistic Regression** with feature scaling) against a tree ensemble (**Random Forest**).
- Prioritize **Recall (Malignant)**, **ROC-AUC**, and **Confusion Matrix** analysis over raw accuracy alone.
- Surface model interpretability (e.g., top feature importances and correlation summaries) to support clear technical reporting.
- Document assumptions, limitations, and reproducible setup steps for academic review.

## Key Modules

- `train.py` — End-to-end training and evaluation script (stratified split, `Pipeline` scaling, model comparison, classification reports, confusion matrices, and ROC-AUC).
- `requirements.txt` — Pinned/minimum Python dependencies for reproducible execution.
- `README.md` — Project overview, architecture notes, setup instructions, and academic disclaimer.
- *(Optional)* `notebooks/` — Exploratory data analysis (EDA) and visualization notebook (class balance, feature correlation heatmap, and feature importance charts).

## Technology Stack

- **Language:** Python 3.x
- **Data & Numerical Computing:** `numpy`, `pandas`
- **Machine Learning:** `scikit-learn` (`Pipeline`, `StandardScaler`, `LogisticRegression`, `RandomForestClassifier`, metrics)
- **Visualization (optional/reporting):** `matplotlib`, `seaborn`
- **Version Control:** Git & GitHub

## Data Sources

- **UCI Machine Learning Repository — Breast Cancer Wisconsin (Diagnostic) Dataset** (accessible directly via `sklearn.datasets.load_breast_cancer()`):
  - **Samples:** 569 instances (357 Benign, 212 Malignant in the source distribution)
  - **Features:** 30 numeric FNA cell-nucleus measurements (mean, standard error, and worst/largest values)

## Project Architecture

```text
CytoScreen/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── app.py
├── notebooks/cytoscreen_eda_and_modeling.ipynb
└── train.py
```

## Expected Outcomes
- Two trained classifiers (Logistic Regression and Random Forest) evaluated on the same stratified hold-out split without data leakage.
- Console/report outputs covering ROC-AUC, Confusion Matrices, and Precision / Recall / F1-score for both Benign (0) and Malignant (1) classes.
- A clear side-by-side comparison showing trade-offs between sensitivity (catching malignant cases) and specificity/precision (reducing false alarms), plus ranked feature signals for discussion.


## Live Link

https://cytoscreen-fzh2urmsxnjq7efpwipfgu.streamlit.app/

## Disclaimer
This is an academic and research-oriented project created for educational demonstration, coursework, and methodological experimentation. It is not a medical device, clinical diagnostic system, or substitute for professional medical advice, pathology review, or regulated healthcare decision-making.
