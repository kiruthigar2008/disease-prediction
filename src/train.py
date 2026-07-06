"""
Train and compare classifiers (Logistic Regression, SVM, Random Forest,
XGBoost) on a chosen disease dataset.

Usage:
    python train.py --dataset breast_cancer
    python train.py --dataset diabetes --data-path ../data/diabetes.csv
    python train.py --dataset heart --data-path ../data/heart.csv
"""

import argparse
import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.svm import SVC
from xgboost import XGBClassifier

from data_loader import LOADERS

os.makedirs("../models", exist_ok=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(LOADERS.keys()), required=True)
    p.add_argument("--data-path", default=None, help="CSV path (for diabetes/heart)")
    p.add_argument("--test-size", type=float, default=0.2)
    return p.parse_args()


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=None, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            eval_metric="logloss", random_state=42, n_jobs=-1,
        ),
    }


def main():
    args = parse_args()

    print(f"Loading '{args.dataset}' dataset...")
    if args.dataset == "breast_cancer":
        data = LOADERS[args.dataset](test_size=args.test_size)
    else:
        data = LOADERS[args.dataset](path=args.data_path, test_size=args.test_size)

    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    models = get_models()
    results = {}
    roc_data = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_proba)

        results[name] = {
            "accuracy": acc, "precision": prec, "recall": rec,
            "f1": f1, "roc_auc": auc,
        }

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_data[name] = (fpr, tpr, auc)

        print(f"  Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")
        print(classification_report(y_test, y_pred, zero_division=0))

        _plot_confusion_matrix(y_test, y_pred, name, args.dataset)

    best_name = max(results, key=lambda n: results[n]["f1"])
    best_model = models[best_name]
    print(f"\nBest model by F1 score: {best_name}")

    model_path = f"../models/{args.dataset}_{best_name.lower().replace(' ', '_').replace('(', '').replace(')', '')}.joblib"
    joblib.dump({"model": best_model, "scaler": data["scaler"], "feature_names": data["feature_names"]}, model_path)
    print(f"Saved best model to {model_path}")

    with open(f"../models/{args.dataset}_results.json", "w") as f:
        json.dump(results, f, indent=2)

    _plot_roc_curves(roc_data, args.dataset)
    _plot_comparison_bar(results, args.dataset)


def _plot_confusion_matrix(y_test, y_pred, name, dataset):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(f"{name} — Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    fname = f"../models/{dataset}_{name.lower().replace(' ', '_').replace('(', '').replace(')', '')}_cm.png"
    plt.savefig(fname)
    plt.close()


def _plot_roc_curves(roc_data, dataset):
    plt.figure(figsize=(6, 6))
    for name, (fpr, tpr, auc) in roc_data.items():
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curves — {dataset}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"../models/{dataset}_roc_curves.png")
    plt.close()


def _plot_comparison_bar(results, dataset):
    names = list(results.keys())
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    x = np.arange(len(names))
    width = 0.15

    plt.figure(figsize=(10, 5))
    for i, metric in enumerate(metrics):
        values = [results[n][metric] for n in names]
        plt.bar(x + i * width, values, width, label=metric)

    plt.xticks(x + width * 2, names, rotation=15)
    plt.ylabel("Score")
    plt.title(f"Model Comparison — {dataset}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"../models/{dataset}_model_comparison.png")
    plt.close()


if __name__ == "__main__":
    main()
