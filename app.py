"""
Streamlit dashboard: pick a dataset, enter patient values, get a prediction.

Run with:
    streamlit run app.py
"""

import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title="Disease Prediction", page_icon="🩺")
st.title("🩺 Disease Prediction from Medical Data")

dataset = st.selectbox("Choose a trained model", ["breast_cancer", "diabetes", "heart"])

model_path_hint = st.text_input(
    "Path to trained model (.joblib)",
    value=f"models/{dataset}_random_forest.joblib",
    help="Run train.py first — it prints the exact filename it saved.",
)

try:
    bundle = joblib.load(model_path_hint)
    model, scaler, feature_names = bundle["model"], bundle["scaler"], bundle["feature_names"]

    st.subheader("Enter patient data")
    values = {}
    cols = st.columns(2)
    for i, name in enumerate(feature_names):
        with cols[i % 2]:
            values[name] = st.number_input(name, value=0.0, format="%.3f")

    if st.button("Predict"):
        x = np.array([[values[name] for name in feature_names]])
        x_scaled = scaler.transform(x)
        pred = model.predict(x_scaled)[0]
        proba = model.predict_proba(x_scaled)[0] if hasattr(model, "predict_proba") else None

        if pred == 1:
            st.error(f"⚠️ Positive / at-risk prediction")
        else:
            st.success(f"✅ Negative / low-risk prediction")

        if proba is not None:
            st.write(f"Confidence: {proba[pred]:.1%}")
            st.bar_chart({"Negative": proba[0], "Positive": proba[1]})

except FileNotFoundError:
    st.warning("Model file not found. Train a model first with `python src/train.py --dataset <name>`.")
