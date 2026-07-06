"""
Dataset loaders for the three classic UCI disease-prediction datasets:
Breast Cancer, Diabetes (Pima Indians), and Heart Disease.

Breast Cancer loads directly from scikit-learn (no download / internet
needed). Diabetes and Heart Disease expect a local CSV since they
aren't bundled with sklearn — see data/README.md for exact download
links and expected column layout. Point --data-path at the CSV, or
drop it into data/ using the default filenames below.
"""

import os

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DEFAULT_PATHS = {
    "diabetes": "../data/diabetes.csv",
    "heart": "../data/heart.csv",
}


def load_breast_cancer_data(test_size=0.2, random_state=42):
    """Loads Breast Cancer Wisconsin dataset straight from sklearn."""
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="target")  # 0 = malignant, 1 = benign
    return _split_and_scale(X, y, test_size, random_state)


def load_diabetes_data(path=None, test_size=0.2, random_state=42):
    """
    Loads the Pima Indians Diabetes dataset (768 rows, 8 features).
    Expected columns: Pregnancies, Glucose, BloodPressure, SkinThickness,
    Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome
    """
    path = path or DEFAULT_PATHS["diabetes"]
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"'{path}' not found. Download the Pima Indians Diabetes CSV "
            f"(see data/README.md) and place it at this path, or pass --data-path."
        )
    df = pd.read_csv(path)

    # A number of columns use 0 as a placeholder for "missing" in this
    # dataset (a blood pressure or BMI of 0 isn't physiologically real).
    zero_as_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in zero_as_missing:
        if col in df.columns:
            df[col] = df[col].replace(0, np.nan)
            df[col] = df[col].fillna(df[col].median())

    X = df.drop(columns=["Outcome"])
    y = df["Outcome"]
    return _split_and_scale(X, y, test_size, random_state)


def load_heart_data(path=None, test_size=0.2, random_state=42):
    """
    Loads the Heart Disease (Cleveland) dataset.
    Expected columns include: age, sex, cp, trestbps, chol, fbs, restecg,
    thalach, exang, oldpeak, slope, ca, thal, target
    """
    path = path or DEFAULT_PATHS["heart"]
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"'{path}' not found. Download the Heart Disease CSV "
            f"(see data/README.md) and place it at this path, or pass --data-path."
        )
    df = pd.read_csv(path)
    df = df.dropna()

    target_col = "target" if "target" in df.columns else df.columns[-1]
    X = df.drop(columns=[target_col])
    y = df[target_col]
    # Some versions encode target as 0-4 (severity); binarize to 0/1.
    y = (y > 0).astype(int)

    return _split_and_scale(X, y, test_size, random_state)


def _split_and_scale(X, y, test_size, random_state):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return {
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train.values,
        "y_test": y_test.values,
        "feature_names": list(X.columns),
        "scaler": scaler,
    }


LOADERS = {
    "breast_cancer": load_breast_cancer_data,
    "diabetes": load_diabetes_data,
    "heart": load_heart_data,
}
