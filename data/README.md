# Datasets

| Dataset | Source | Setup needed |
|---|---|---|
| Breast Cancer | Built into scikit-learn (`sklearn.datasets.load_breast_cancer`) | None — works out of the box |
| Diabetes (Pima Indians) | [Kaggle: Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) | Download `diabetes.csv`, place it here |
| Heart Disease (Cleveland) | [Kaggle: Heart Disease UCI](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data) or [UCI ML Repository](https://archive.ics.uci.edu/dataset/45/heart+disease) | Download as `heart.csv`, place it here |

Expected filenames (used by `src/data_loader.py` defaults):
- `data/diabetes.csv`
- `data/heart.csv`

You can also point to a different location with `--data-path` when running `train.py`.

### Expected columns

**diabetes.csv**: `Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome`

**heart.csv**: `age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, target` (column names vary slightly by source — the loader auto-detects the target column if it isn't named `target`)
