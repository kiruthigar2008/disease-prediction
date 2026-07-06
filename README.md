# 🩺 Disease Prediction from Medical Data

Predicts disease risk from structured patient data using classical ML classifiers — Logistic Regression, SVM, Random Forest, and XGBoost — trained and compared on three classic clinical datasets: **Breast Cancer**, **Diabetes**, and **Heart Disease**.

## 📁 Project Structure

```
disease-prediction/
├── src/
│   ├── data_loader.py   # Loading, cleaning & scaling for all 3 datasets
│   ├── train.py         # Trains & compares 4 algorithms, saves best model
│   └── predict.py       # Predict on a new patient from a JSON file
├── data/
│   ├── README.md                          # Where to download diabetes.csv / heart.csv
│   └── sample_patient_breast_cancer.json  # Example input for predict.py
├── models/               # Saved models, metrics, and plots land here
├── app.py                # Streamlit dashboard
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### 1. Setup

```bash
git clone <your-repo-url>
cd disease-prediction
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train

**Breast Cancer** (works immediately, no download needed — bundled in scikit-learn):
```bash
cd src
python train.py --dataset breast_cancer
```

**Diabetes** / **Heart Disease** (download the CSV first — see `data/README.md`):
```bash
python train.py --dataset diabetes --data-path ../data/diabetes.csv
python train.py --dataset heart --data-path ../data/heart.csv
```

Each run:
- Trains Logistic Regression, SVM (RBF), Random Forest, and XGBoost
- Prints accuracy / precision / recall / F1 / ROC-AUC for every model
- Saves the best model (by F1) to `models/<dataset>_<model>.joblib`
- Saves confusion matrices, ROC curves, and a metric comparison chart as PNGs in `models/`
- Saves all metrics to `models/<dataset>_results.json`

### 3. Predict on a new patient

```bash
cd src
python predict.py --model ../models/breast_cancer_random_forest.joblib --input ../data/sample_patient_breast_cancer.json
```

### 4. Interactive dashboard

```bash
streamlit run app.py
```
Pick a dataset, point it at the trained model file, fill in patient values, get an instant prediction with confidence.

## 📊 Datasets

| Dataset | Features | Task |
|---|---|---|
| Breast Cancer Wisconsin | 30 numeric tumor measurements | Malignant vs. benign |
| Pima Indians Diabetes | Glucose, BMI, age, etc. | Diabetic vs. not |
| Heart Disease (Cleveland) | Age, cholesterol, chest pain type, etc. | Heart disease vs. not |

See `data/README.md` for exact download links (breast cancer needs no download at all).

## 🧠 Why these 4 algorithms

- **Logistic Regression** — fast, interpretable baseline
- **SVM (RBF kernel)** — handles non-linear decision boundaries well on smaller feature sets
- **Random Forest** — robust to outliers/missing patterns, gives feature importances
- **XGBoost** — typically the strongest performer on structured/tabular clinical data

`train.py` trains all four and picks the best by F1 score (chosen over raw accuracy since medical datasets are often class-imbalanced, and F1 balances false positives against false negatives).

## 🛠️ Tech Stack

scikit-learn · XGBoost · pandas · NumPy · Streamlit · Matplotlib · Seaborn

## 📄 License

MIT — free to use for learning, internship submissions, or your own projects.
