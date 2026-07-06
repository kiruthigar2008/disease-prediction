"""
Load a saved model and predict on new patient data.

Usage:
    python predict.py --model ../models/breast_cancer_xgboost.joblib --input ../data/sample_patient.json
"""

import argparse
import json

import joblib
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Path to saved .joblib model")
    p.add_argument("--input", required=True, help="Path to JSON file with feature values")
    return p.parse_args()


def main():
    args = parse_args()

    bundle = joblib.load(args.model)
    model, scaler, feature_names = bundle["model"], bundle["scaler"], bundle["feature_names"]

    with open(args.input) as f:
        patient = json.load(f)

    missing = set(feature_names) - set(patient.keys())
    if missing:
        raise ValueError(f"Input JSON is missing required features: {missing}")

    x = np.array([[patient[name] for name in feature_names]])
    x_scaled = scaler.transform(x)

    pred = model.predict(x_scaled)[0]
    proba = model.predict_proba(x_scaled)[0] if hasattr(model, "predict_proba") else None

    print(f"Prediction: {'Positive / At-risk (1)' if pred == 1 else 'Negative / Low-risk (0)'}")
    if proba is not None:
        print(f"Confidence: {proba[pred]:.2%}")
        print(f"Class probabilities: {dict(zip(['0', '1'], [f'{p:.2%}' for p in proba]))}")


if __name__ == "__main__":
    main()
