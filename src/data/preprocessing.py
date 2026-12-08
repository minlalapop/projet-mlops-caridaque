import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

from src.data.load_data import validate_features
from src.utils.config import CATEGORIES, FEATURES, IMPUTATION, SEED, TEST_SIZE


def split_data(features, target):
    return train_test_split(features, target, stratify=target, test_size=TEST_SIZE, random_state=SEED)


def fit_imputation(train):
    fill = {}
    for strategy, names in (
        (IMPUTATION["categorical"], list(CATEGORIES)),
        (IMPUTATION["continuous"], [name for name in FEATURES if name not in CATEGORIES]),
    ):
        imputer = SimpleImputer(strategy=strategy)
        imputer.fit(train[names])
        fill.update(zip(names, imputer.statistics_.astype(float), strict=True))
    if not pd.Series(fill).notna().all():
        raise ValueError("Imputation impossible pour une colonne entièrement manquante.")
    return fill


def transform(frame, fill):
    result = validate_features(frame).fillna(fill)
    if result.isna().any().any():
        raise ValueError("Imputation incomplète.")
    return result
