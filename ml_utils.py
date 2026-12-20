from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "price"
ID_COLUMNS = ("id", "listing_id")


def read_s3_csv(s3_client, bucket: str, key: str) -> pd.DataFrame:
    response = s3_client.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response["Body"], dtype={"id": str})


def prepare_data(
    df: pd.DataFrame,
    target: str = TARGET,
    id_columns=ID_COLUMNS,
) -> Tuple[pd.DataFrame, pd.Series]:
    df = df.dropna(subset=[target]).copy()
    ids = [c for c in id_columns if c in df.columns]
    X = df.drop(columns=[target] + ids).copy()
    y = df[target].copy()
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_columns = X.select_dtypes(include="number").columns.tolist()
    category_columns = [c for c in X.columns if c not in numeric_columns]

    numeric_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("numbers", numeric_pipeline, numeric_columns),
        ("category", categorical_pipeline, category_columns),
    ], remainder="drop")


def build_ridge_pipeline(preprocessor: ColumnTransformer, alpha: float = 1.0) -> Pipeline:
    return Pipeline([
        ("prepare", clone(preprocessor)),
        ("model", Ridge(alpha=alpha)),
    ])


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }
