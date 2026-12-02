from datetime import timedelta
from typing import Any, Dict, List
import pandas as pd
from .pipeline import FEATURE_COLUMNS, build_features


def _next_business_day(dt: pd.Timestamp) -> pd.Timestamp:
    nxt = dt + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt


def forecast_future_prices(
    df: pd.DataFrame,
    artifact: Dict[str, Any],
    horizon_days: int = 14,
) -> List[Dict[str, Any]]:
    """Iteratively forecast future closing prices using the trained Scikit-learn pipeline."""
    pipeline = artifact["pipeline"]
    rmse = float(artifact["metrics"].get("rmse", 0.0))

    working = df.copy()
    working["trade_date"] = pd.to_datetime(working["trade_date"])
    working = working.sort_values("trade_date").reset_index(drop=True)

    avg_vol = int(working["volume"].tail(20).mean())
    forecasts: List[Dict[str, Any]] = []

    for step in range(1, horizon_days + 1):
        featured = build_features(working)
        latest_row = featured.iloc[[-1]][FEATURE_COLUMNS]
        pred_close = float(pipeline.predict(latest_row)[0])
        pred_close = max(0.5, pred_close)

        band = rmse * (1.0 + 0.12 * (step - 1) ** 0.5)
        next_dt = _next_business_day(working["trade_date"].iloc[-1])

        forecasts.append(
            {
                "forecast_date": next_dt.strftime("%Y-%m-%d"),
                "predicted_close": round(pred_close, 2),
                "lower_bound": round(max(0.5, pred_close - 1.28 * band), 2),
                "upper_bound": round(pred_close + 1.28 * band, 2),
            }
        )

        # Append synthetic predicted candle to feed iterative lag/rolling features
        prev_close = float(working["close"].iloc[-1])
        spread = abs(pred_close - prev_close) * 0.5 + prev_close * 0.005
        new_row = pd.DataFrame(
            [
                {
                    "trade_date": next_dt,
                    "open": round(prev_close, 2),
                    "high": round(max(prev_close, pred_close) + spread, 2),
                    "low": round(max(0.5, min(prev_close, pred_close) - spread), 2),
                    "close": round(pred_close, 2),
                    "volume": avg_vol,
                }
            ]
        )
        working = pd.concat([working, new_row], ignore_index=True)

    return forecasts
