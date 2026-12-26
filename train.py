"""California housing OLS. Split before learning any preprocessing."""
from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = os.path.join("data", "raw", "housing.csv")
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "ols_v2.pkl")

TARGET_COL = "median_house_value"
CATEGORICAL_COL = "ocean_proximity"
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_data(path=DATA_PATH):
    return pd.read_csv(path)


def fit_schema(train):
    # The reference category is sorted first. Unseen levels get that same
    # encoding and are counted in the evaluation report.
    categories = sorted(train[CATEGORICAL_COL].dropna().unique().tolist())
    median = float(train["total_bedrooms"].median())
    if not categories or not np.isfinite(median):
        raise ValueError("Training data cannot determine the preprocessing schema")
    return {"bedroom_median": median, "ocean_categories": categories,
            "numeric": [c for c in train.columns if c not in (CATEGORICAL_COL, TARGET_COL)]}


def transform(frame, schema):
    numeric = frame[schema["numeric"]].astype(float).copy()
    numeric["total_bedrooms"] = numeric["total_bedrooms"].fillna(schema["bedroom_median"])
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Missing or nonfinite numeric feature")
    for category in schema["ocean_categories"][1:]:
        numeric[f"{CATEGORICAL_COL}_{category}"] = (frame[CATEGORICAL_COL] == category).astype(float)
    return numeric


def add_bias(X: np.ndarray) -> np.ndarray:
    """Prepend a column of ones so the intercept is fit as part of beta."""
    return np.c_[np.ones((X.shape[0], 1)), X]


def fit_ols(X_b: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares without squaring the condition number via X.T @ X."""
    return np.linalg.lstsq(X_b, y, rcond=None)[0]


def predict(frame, model):
    values = transform(frame, model).to_numpy()
    return add_bias((values-model["scaler_mean"])/model["scaler_scale"]) @ model["beta"]


def train_model(data_path=DATA_PATH, *, diagnostics=False):
    train, test = train_test_split(load_data(data_path), test_size=TEST_SIZE,
                                   random_state=RANDOM_STATE)
    schema = fit_schema(train)
    X_train, X_test = (transform(df, schema) for df in (train, test))
    y_train, y_test = train[TARGET_COL], test[TARGET_COL]
    feature_names = X_train.columns.tolist()
    ocean_categories = schema["ocean_categories"]
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    X_train_b = add_bias(X_train_scaled)
    X_test_b = add_bias(X_test_scaled)

    beta = fit_ols(X_train_b, y_train.to_numpy())

    y_train_pred = X_train_b.dot(beta)
    y_test_pred = X_test_b.dot(beta)

    model = {
        **schema,
        "train_count": len(train),
        "test_count": len(test),
        "test_unknown_categories": int((~test[CATEGORICAL_COL].isin(ocean_categories)).sum()),
        "beta": beta,
        "feature_names": feature_names,
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
        "categorical_col": CATEGORICAL_COL,
        "ocean_categories": ocean_categories,
        "metrics": {
            "train_rmse": float(np.sqrt(mean_squared_error(y_train, y_train_pred))),
            "train_r2": float(r2_score(y_train, y_train_pred)),
            "test_rmse": float(np.sqrt(mean_squared_error(y_test, y_test_pred))),
            "test_r2": float(r2_score(y_test, y_test_pred)),
        },
    }

    if diagnostics:
        return model, y_test.to_numpy(), y_test_pred
    return model


def main() -> None:
    model = train_model()
    metrics = model["metrics"]

    print(f"Train RMSE: {metrics['train_rmse']:,.2f}")
    print(f"Train R2:   {metrics['train_r2']:.4f}")
    print(f"Test RMSE:  {metrics['test_rmse']:,.2f}")
    print(f"Test R2:    {metrics['test_r2']:.4f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved fitted model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
