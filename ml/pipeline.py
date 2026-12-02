from typing import List, Tuple
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS: List[str] = [
    "return_1d",
    "return_5d",
    "return_10d",
    "sma_5",
    "sma_10",
    "sma_20",
    "ema_12",
    "ema_26",
    "macd",
    "macd_signal",
    "rsi_14",
    "bb_width",
    "volatility_10",
    "hl_spread_pct",
    "volume_ratio",
    "lag_close_1",
    "lag_close_2",
    "lag_close_3",
    "lag_close_5",
]


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean OHLCV data and engineer technical & lag time-series features using Pandas."""
    data = df.copy()
    data["trade_date"] = pd.to_datetime(data["trade_date"])
    data = data.sort_values("trade_date").drop_duplicates(subset=["trade_date"]).reset_index(drop=True)

    numeric_cols = ["open", "high", "low", "close", "volume"]
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data[numeric_cols] = data[numeric_cols].ffill().bfill()

    close = data["close"]
    data["return_1d"] = close.pct_change(1)
    data["return_5d"] = close.pct_change(5)
    data["return_10d"] = close.pct_change(10)

    data["sma_5"] = close.rolling(window=5).mean()
    data["sma_10"] = close.rolling(window=10).mean()
    data["sma_20"] = close.rolling(window=20).mean()

    data["ema_12"] = close.ewm(span=12, adjust=False).mean()
    data["ema_26"] = close.ewm(span=26, adjust=False).mean()
    data["macd"] = data["ema_12"] - data["ema_26"]
    data["macd_signal"] = data["macd"].ewm(span=9, adjust=False).mean()

    data["rsi_14"] = compute_rsi(close, period=14)

    rolling_std_20 = close.rolling(window=20).std()
    data["bb_width"] = (2.0 * rolling_std_20) / data["sma_20"].replace(0.0, np.nan)
    data["volatility_10"] = data["return_1d"].rolling(window=10).std()
    data["hl_spread_pct"] = (data["high"] - data["low"]) / close.replace(0.0, np.nan)

    vol_ma_10 = data["volume"].rolling(window=10).mean().replace(0.0, np.nan)
    data["volume_ratio"] = data["volume"] / vol_ma_10

    data["lag_close_1"] = close.shift(1)
    data["lag_close_2"] = close.shift(2)
    data["lag_close_3"] = close.shift(3)
    data["lag_close_5"] = close.shift(5)

    # Target: next trading day's closing price
    data["target_next_close"] = close.shift(-1)
    return data


def prepare_training_matrices(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    featured = build_features(df)
    clean = featured.dropna(subset=FEATURE_COLUMNS + ["target_next_close"]).reset_index(drop=True)
    X = clean[FEATURE_COLUMNS]
    y = clean["target_next_close"]
    return X, y, clean


def create_preprocessing_pipeline() -> Pipeline:
    """Scikit-learn preprocessing pipeline for missing-value imputation and feature scaling."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
