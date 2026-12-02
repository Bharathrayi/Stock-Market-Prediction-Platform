import os
from typing import Any, Dict, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline

from config import MODEL_DIR, RANDOM_STATE
from .pipeline import create_preprocessing_pipeline, prepare_training_matrices

SUPPORTED_MODELS = {
    "random_forest": lambda: RandomForestRegressor(
        n_estimators=180, max_depth=10, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1
    ),
    "gradient_boosting": lambda: GradientBoostingRegressor(
        n_estimators=160, learning_rate=0.05, max_depth=4, random_state=RANDOM_STATE
    ),
    "ridge": lambda: Ridge(alpha=1.0, random_state=RANDOM_STATE),
}


def _model_artifact_path(ticker: str, model_name: str, model_dir: str = MODEL_DIR) -> str:
    os.makedirs(model_dir, exist_ok=True)
    safe_ticker = ticker.upper().replace("/", "_").replace(".", "_")
    return os.path.join(model_dir, f"{safe_ticker}__{model_name}.joblib")


def train_and_evaluate(
    ticker: str,
    df: pd.DataFrame,
    model_name: str = "random_forest",
    model_dir: str = MODEL_DIR,
) -> Dict[str, Any]:
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model '{model_name}'. Choose from {list(SUPPORTED_MODELS.keys())}")

    X, y, clean_df = prepare_training_matrices(df)
    if len(X) < 40:
        raise ValueError(f"Insufficient historical rows ({len(X)}) after feature engineering for {ticker}.")

    # Time-series cross-validation (no future leakage)
    tscv = TimeSeriesSplit(n_splits=4)
    cv_maes, cv_rmses, cv_r2s = [], [], []
    last_val_dates, last_actuals, last_preds = [], [], []

    for train_idx, val_idx in tscv.split(X):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        pipe = Pipeline(
            steps=[
                ("preprocessor", create_preprocessing_pipeline()),
                ("regressor", SUPPORTED_MODELS[model_name]()),
            ]
        )
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_val)

        cv_maes.append(mean_absolute_error(y_val, preds))
        cv_rmses.append(float(np.sqrt(mean_squared_error(y_val, preds))))
        cv_r2s.append(r2_score(y_val, preds))

        last_val_dates = clean_df.iloc[val_idx]["trade_date"].dt.strftime("%Y-%m-%d").tolist()
        last_actuals = [round(float(v), 2) for v in y_val.tolist()]
        last_preds = [round(float(v), 2) for v in preds.tolist()]

    # Fit final pipeline on full dataset
    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", create_preprocessing_pipeline()),
            ("regressor", SUPPORTED_MODELS[model_name]()),
        ]
    )
    final_pipeline.fit(X, y)

    metrics = {
        "mae": round(float(np.mean(cv_maes)), 4),
        "rmse": round(float(np.mean(cv_rmses)), 4),
        "r2_score": round(float(np.mean(cv_r2s)), 4),
        "training_samples": int(len(X)),
    }

    artifact = {
        "ticker": ticker.upper(),
        "model_name": model_name,
        "pipeline": final_pipeline,
        "metrics": metrics,
        "backtest": [
            {"date": d, "actual": a, "predicted": p}
            for d, a, p in zip(last_val_dates[-30:], last_actuals[-30:], last_preds[-30:])
        ],
    }

    artifact_path = _model_artifact_path(ticker, model_name, model_dir)
    joblib.dump(artifact, artifact_path)
    return artifact


def load_or_train_model(
    ticker: str,
    df: pd.DataFrame,
    model_name: str = "random_forest",
    model_dir: str = MODEL_DIR,
    force_retrain: bool = False,
) -> Dict[str, Any]:
    artifact_path = _model_artifact_path(ticker, model_name, model_dir)
    if not force_retrain and os.path.exists(artifact_path):
        return joblib.load(artifact_path)
    return train_and_evaluate(ticker, df, model_name=model_name, model_dir=model_dir)
