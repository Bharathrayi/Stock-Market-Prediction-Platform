import io
import pandas as pd
from flask import Blueprint, jsonify, request
from config import DEFAULT_FORECAST_DAYS, MAX_FORECAST_DAYS
from database import (
    get_price_history,
    get_recent_predictions,
    get_stocks,
    insert_prices,
    save_prediction,
    upsert_stock,
)
from ml import SUPPORTED_MODELS, build_features, forecast_future_prices, load_or_train_model

api_bp = Blueprint("api", __name__, url_prefix="/api")


@api_bp.get("/health")
def health_check():
    return jsonify({"status": "ok", "models": list(SUPPORTED_MODELS.keys())})


@api_bp.get("/stocks")
def list_stocks():
    return jsonify({"stocks": get_stocks()})


@api_bp.get("/stocks/<ticker>/history")
def stock_history(ticker: str):
    limit = request.args.get("limit", default=120, type=int)
    df = get_price_history(ticker, limit=limit)
    if df.empty:
        return jsonify({"error": f"No historical data found for ticker '{ticker.upper()}'"}), 404

    featured = build_features(df)
    records = []
    for _, row in featured.iterrows():
        records.append(
            {
                "trade_date": row["trade_date"].strftime("%Y-%m-%d"),
                "open": round(float(row["open"]), 2),
                "high": round(float(row["high"]), 2),
                "low": round(float(row["low"]), 2),
                "close": round(float(row["close"]), 2),
                "volume": int(row["volume"]),
                "sma_20": round(float(row["sma_20"]), 2) if pd.notna(row["sma_20"]) else None,
                "ema_12": round(float(row["ema_12"]), 2) if pd.notna(row["ema_12"]) else None,
                "rsi_14": round(float(row["rsi_14"]), 2) if pd.notna(row["rsi_14"]) else None,
            }
        )
    return jsonify({"ticker": ticker.upper(), "count": len(records), "history": records})


@api_bp.post("/stocks/<ticker>/predict")
def predict_stock(ticker: str):
    payload = request.get_json(silent=True) or {}
    model_name = payload.get("model", "random_forest")
    horizon = int(payload.get("horizon_days", DEFAULT_FORECAST_DAYS))
    horizon = max(1, min(horizon, MAX_FORECAST_DAYS))
    retrain = bool(payload.get("retrain", False))

    if model_name not in SUPPORTED_MODELS:
        return jsonify({"error": f"Unsupported model '{model_name}'"}), 400

    df = get_price_history(ticker)
    if df.empty:
        return jsonify({"error": f"Ticker '{ticker.upper()}' not found"}), 404

    artifact = load_or_train_model(ticker, df, model_name=model_name, force_retrain=retrain)
    forecasts = forecast_future_prices(df, artifact, horizon_days=horizon)
    save_prediction(ticker, model_name, forecasts, artifact["metrics"])

    return jsonify(
        {
            "ticker": ticker.upper(),
            "model": model_name,
            "horizon_days": horizon,
            "metrics": artifact["metrics"],
            "backtest": artifact.get("backtest", []),
            "forecasts": forecasts,
        }
    )


@api_bp.post("/stocks/upload")
def upload_stock_csv():
    ticker = (request.form.get("ticker") or "").strip().upper()
    name = (request.form.get("name") or ticker).strip()
    sector = (request.form.get("sector") or "Custom").strip()
    file = request.files.get("file")

    if not ticker or not file:
        return jsonify({"error": "Both 'ticker' and a CSV 'file' are required."}), 400

    raw = file.read().decode("utf-8")
    df = pd.read_csv(io.StringIO(raw))
    df.columns = [c.strip().lower() for c in df.columns]
    if "date" in df.columns and "trade_date" not in df.columns:
        df = df.rename(columns={"date": "trade_date"})

    required = {"trade_date", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        return jsonify({"error": f"Missing required CSV columns: {sorted(missing)}"}), 400

    upsert_stock(ticker, name, sector)
    inserted = insert_prices(ticker, df)
    return jsonify({"status": "uploaded", "ticker": ticker, "rows_inserted": inserted}), 201


@api_bp.get("/predictions")
def list_predictions():
    ticker = request.args.get("ticker")
    limit = request.args.get("limit", default=30, type=int)
    return jsonify({"predictions": get_recent_predictions(ticker=ticker, limit=limit)})
