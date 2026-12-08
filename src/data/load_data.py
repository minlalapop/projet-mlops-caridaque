from hashlib import sha256
from io import BytesIO

import numpy as np
import pandas as pd

from src.utils.config import CATEGORIES, DATA_SHA256, DATASET, FEATURES, RANGES, SOURCE


def validate_features(frame):
    if set(frame.columns) != set(FEATURES) or len(frame.columns) != len(FEATURES):
        raise ValueError("Les 13 colonnes Cleveland sont requises.")
    if frame.empty:
        raise ValueError("Aucune observation.")
    frame = frame.loc[:, list(FEATURES)]
    for name, column in frame.items():
        if not pd.api.types.is_numeric_dtype(column) or pd.api.types.is_bool_dtype(column):
            raise ValueError(f"{name} doit être numérique.")
        values = column.dropna()
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contient une valeur non finie.")
        valid = values.isin(CATEGORIES[name]) if name in CATEGORIES else values.between(*RANGES[name])
        if not valid.all() or (name not in ("ca", "thal") and column.isna().any()):
            raise ValueError(f"Valeur manquante ou hors domaine pour {name}.")
    return frame.astype("float64")


def load_cleveland(path=DATASET):
    content = path.read_bytes()
    digest = sha256(content).hexdigest()
    if digest != DATA_SHA256:
        raise ValueError("Empreinte SHA-256 inattendue pour la copie officielle Cleveland.")
    frame = pd.read_csv(BytesIO(content), header=None, na_values="?")
    if frame.shape != (303, 14):
        raise ValueError(f"Dimensions Cleveland invalides : {frame.shape}")
    frame.columns = [*FEATURES, "num"]
    features = validate_features(frame.drop(columns="num"))
    if not frame["num"].isin(range(5)).all():
        raise ValueError("Codes de diagnostic invalides.")
    duplicates = int(frame.duplicated().sum())
    feature_duplicates = int(features.duplicated().sum())
    if duplicates or feature_duplicates:
        raise ValueError("Doublons détectés. Vérifier leur provenance avant de séparer les jeux.")
    target = frame["num"].gt(0).astype(int).rename("target")
    counts = target.value_counts().sort_index()
    if len(counts) != 2 or counts.min() < 2:
        raise ValueError("Distribution des classes insuffisante.")
    audit = {
        "source": SOURCE, "sha256": digest, "shape": list(frame.shape),
        "columns": list(frame.columns), "dtypes": frame.dtypes.astype(str).to_dict(),
        "missing": frame.isna().sum().to_dict(), "duplicate_rows": duplicates,
        "duplicate_features": feature_duplicates, "original_counts": frame["num"].value_counts().to_dict(),
        "binary_counts": counts.to_dict(),
    }
    return features, target, audit
