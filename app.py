import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    recall_score,
    precision_score,
    f1_score,
)

st.set_page_config(page_title="CytoScreen — Interactive Screening Demo", layout="wide")

st.title("CytoScreen: Interactive Threshold Explorer")
st.caption(
    "Educational ML demo using the UCI Breast Cancer Wisconsin (Diagnostic) dataset (ID: 17). "
    "Not intended for clinical diagnosis."
)


@st.cache_data(show_spinner="Fetching dataset from UCI ML Repository...")
def load_data():
    dataset = fetch_ucirepo(id=17)
    X = dataset.data.features
    y = (dataset.data.targets.iloc[:, 0] == "M").astype(int)  # Malignant=1, Benign=0
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


@st.cache_resource(show_spinner="Training pipelines...")
def train_models(X_train, y_train):
    models = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
            ]
        ),
    }
    for model in models.values():
        model.fit(X_train, y_train)
    return models


X_train, X_test, y_train, y_test = load_data()
models = train_models(X_train, y_train)

# --- Sidebar controls ---
st.sidebar.header("Controls")
model_name = st.sidebar.selectbox("Select Model", list(models.keys()))
threshold = st.sidebar.slider(
    "Malignant Probability Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05,
    help="Lower thresholds catch more malignant cases (higher recall) but may increase false alarms.",
)

model = models[model_name]
probs = model.predict_proba(X_test)[:, 1]
preds = (probs >= threshold).astype(int)

cm = confusion_matrix(y_test, preds)
tn, fp, fn, tp = cm.ravel()

# --- Metrics row ---
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("ROC-AUC", f"{roc_auc_score(y_test, probs):.4f}")
col2.metric("Malignant Recall", f"{recall_score(y_test, preds):.4f}")
col3.metric("Precision", f"{precision_score(y_test, preds, zero_division=0):.4f}")
col4.metric("F1 Score", f"{f1_score(y_test, preds, zero_division=0):.4f}")
col5.metric("False Negatives (Missed)", int(fn))

# --- Visuals ---
left, right = st.columns(2)

with left:
    st.subheader(f"Confusion Matrix (Threshold = {threshold:.2f})")
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Benign (0)", "Malignant (1)"],
    ).plot(cmap="Blues", colorbar=False, ax=ax)
    st.pyplot(fig)

with right:
    st.subheader("Recall vs. Precision Across Thresholds")
    grid = np.linspace(0.10, 0.90, 41)
    recalls = [recall_score(y_test, (probs >= t).astype(int)) for t in grid]
    precisions = [precision_score(y_test, (probs >= t).astype(int), zero_division=0) for t in grid]

    fig2, ax2 = plt.subplots(figsize=(5.5, 4))
    ax2.plot(grid, recalls, label="Recall (Malignant)")
    ax2.plot(grid, precisions, label="Precision")
    ax2.axvline(threshold, color="red", linestyle="--", label=f"Selected ({threshold:.2f})")
    ax2.set_xlabel("Probability Threshold")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0, 1.05)
    ax2.legend(loc="lower left")
    st.pyplot(fig2)

st.info(
    f"At threshold **{threshold:.2f}**, **{model_name}** catches **{tp}** of **{tp + fn}** malignant cases "
    f"(missing **{fn}**) and triggers **{fp}** false alarm(s) out of **{tn + fp}** benign cases."
)