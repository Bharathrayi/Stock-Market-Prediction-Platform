from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from config import DB_PATH, DEFAULT_TICKERS
from .db import get_stocks, init_db, insert_prices, upsert_stock


def generate_ohlcv_series(
    base_price: float,
    days: int = 420,
    seed: int = 42,
    drift: float = 0.00045,
    volatility: float = 0.016,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    end_date = datetime.now().date()
    dates = []
    cur = end_date - timedelta(days=int(days * 1.45))
    while len(dates) < days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += timedelta(days=1)

    prices = [base_price]
    for i in range(1, days):
        cycle = 0.002 * np.sin(2 * np.pi * i / 45.0)
        shock = rng.normal(drift + cycle, volatility)
        next_p = max(1.0, prices[-1] * (1.0 + shock))
        prices.append(next_p)

    rows = []
    for dt, close_p in zip(dates, prices):
        open_p = close_p * (1.0 + rng.normal(0, 0.005))
        spread = abs(rng.normal(0.008, 0.004)) * close_p
        high_p = max(open_p, close_p) + spread
        low_p = max(0.5, min(open_p, close_p) - spread)
        volume = int(rng.integers(1_200_000, 18_500_000))
        rows.append(
            {
                "trade_date": dt.isoformat(),
                "open": round(open_p, 2),
                "high": round(high_p, 2),
                "low": round(low_p, 2),
                "close": round(close_p, 2),
                "volume": volume,
            }
        )
    return pd.DataFrame(rows)


def seed_database(db_path: str = DB_PATH, force: bool = False) -> None:
    init_db(db_path)
    existing = {s["ticker"]: s for s in get_stocks(db_path)}
    for idx, item in enumerate(DEFAULT_TICKERS):
        ticker = item["ticker"]
        if not force and ticker in existing and existing[ticker]["data_points"] > 0:
            continue
        upsert_stock(ticker, item["name"], item["sector"], db_path)
        df = generate_ohlcv_series(
            base_price=item["base_price"],
            days=420,
            seed=100 + idx * 17,
        )
        insert_prices(ticker, df, db_path)
