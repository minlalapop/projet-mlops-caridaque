from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data/raw/processed.cleveland.data"
SOURCE = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
DATA_SHA256 = "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8"
FEATURES = (
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
    "exang", "oldpeak", "slope", "ca", "thal",
)
CATEGORIES = {
    "sex": (0, 1), "cp": (1, 2, 3, 4), "fbs": (0, 1), "restecg": (0, 1, 2),
    "exang": (0, 1), "slope": (1, 2, 3), "ca": (0, 1, 2, 3), "thal": (3, 6, 7),
}
RANGES = {
    "age": (18, 120), "trestbps": (50, 300), "chol": (50, 800),
    "thalach": (30, 260), "oldpeak": (0, 10),
}
SEED = 42
TEST_SIZE = 0.2
THRESHOLD = 0.5
XGB_PARAMS = {
    "n_estimators": 120, "max_depth": 2, "learning_rate": 0.05,
    "subsample": 0.85, "colsample_bytree": 0.85, "min_child_weight": 4,
    "reg_lambda": 2, "objective": "binary:logistic", "eval_metric": "logloss",
    "tree_method": "hist", "random_state": SEED, "n_jobs": 1,
}
SHAP_CONFIG = {"feature_perturbation": "tree_path_dependent", "model_output": "raw"}
IMPUTATION = {"categorical": "most_frequent", "continuous": "median"}
ATOL = 1e-6
RTOL = 1e-5
RANK_ATOL = 1e-6
