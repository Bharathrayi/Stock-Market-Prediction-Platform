import sqlite3
from typing import Any, Dict, List, Optional
import pandas as pd
from config import DB_PATH


def get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str = DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS stocks (
                ticker TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                sector TEXT DEFAULT 'General',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS historical_prices (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                trade_date TEXT NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume INTEGER NOT NULL,
                UNIQUE(ticker, trade_date),
                FOREIGN KEY (ticker) REFERENCES stocks(ticker) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_prices_ticker_date
            ON historical_prices(ticker, trade_date);

            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                model_name TEXT NOT NULL,
                forecast_date TEXT NOT NULL,
                predicted_close REAL NOT NULL,
                lower_bound REAL,
                upper_bound REAL,
                mae REAL,
                rmse REAL,
                r2_score REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (ticker) REFERENCES stocks(ticker) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_predictions_ticker_created
            ON predictions(ticker, created_at DESC);
            """
        )


def upsert_stock(ticker: str, name: str, sector: str = "General", db_path: str = DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO stocks (ticker, name, sector)
            VALUES (?, ?, ?)
            ON CONFLICT(ticker) DO UPDATE SET
                name = excluded.name,
                sector = excluded.sector;
            """,
            (ticker.upper(), name, sector),
        )


def insert_prices(ticker: str, df: pd.DataFrame, db_path: str = DB_PATH) -> int:
    records = []
    ticker_u = ticker.upper()
    for _, row in df.iterrows():
        records.append(
            (
                ticker_u,
                str(row["trade_date"])[:10],
                float(row["open"]),
                float(row["high"]),
                float(row["low"]),
                float(row["close"]),
                int(row["volume"]),
            )
        )
    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO historical_prices (ticker, trade_date, open, high, low, close, volume)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(ticker, trade_date) DO UPDATE SET
                open = excluded.open,
                high = excluded.high,
                low = excluded.low,
                close = excluded.close,
                volume = excluded.volume;
            """,
            records,
        )
    return len(records)


def get_stocks(db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT s.ticker, s.name, s.sector,
                   COUNT(h.id) AS data_points,
                   MIN(h.trade_date) AS start_date,
                   MAX(h.trade_date) AS end_date,
                   (SELECT close FROM historical_prices hp
                    WHERE hp.ticker = s.ticker
                    ORDER BY hp.trade_date DESC LIMIT 1) AS latest_close
            FROM stocks s
            LEFT JOIN historical_prices h ON s.ticker = h.ticker
            GROUP BY s.ticker
            ORDER BY s.ticker ASC;
            """
        ).fetchall()
    return [dict(r) for r in rows]


def get_price_history(
    ticker: str,
    limit: Optional[int] = None,
    db_path: str = DB_PATH,
) -> pd.DataFrame:
    query = """
        SELECT trade_date, open, high, low, close, volume
        FROM historical_prices
        WHERE ticker = ?
        ORDER BY trade_date ASC
    """
    params: List[Any] = [ticker.upper()]
    if limit is not None and limit > 0:
        query = f"""
            SELECT * FROM (
                SELECT trade_date, open, high, low, close, volume
                FROM historical_prices
                WHERE ticker = ?
                ORDER BY trade_date DESC
                LIMIT ?
            ) sub ORDER BY trade_date ASC
        """
        params.append(int(limit))

    with get_connection(db_path) as conn:
        df = pd.read_sql_query(query, conn, params=params)
    return df


def save_prediction(
    ticker: str,
    model_name: str,
    forecasts: List[Dict[str, Any]],
    metrics: Dict[str, float],
    db_path: str = DB_PATH,
) -> None:
    ticker_u = ticker.upper()
    rows = [
        (
            ticker_u,
            model_name,
            item["forecast_date"],
            float(item["predicted_close"]),
            float(item.get("lower_bound", item["predicted_close"])),
            float(item.get("upper_bound", item["predicted_close"])),
            float(metrics.get("mae", 0.0)),
            float(metrics.get("rmse", 0.0)),
            float(metrics.get("r2_score", 0.0)),
        )
        for item in forecasts
    ]
    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO predictions (
                ticker, model_name, forecast_date, predicted_close,
                lower_bound, upper_bound, mae, rmse, r2_score
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            rows,
        )


def get_recent_predictions(
    ticker: Optional[str] = None,
    limit: int = 30,
    db_path: str = DB_PATH,
) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        if ticker:
            rows = conn.execute(
                """
                SELECT id, ticker, model_name, forecast_date, predicted_close,
                       lower_bound, upper_bound, mae, rmse, r2_score, created_at
                FROM predictions
                WHERE ticker = ?
                ORDER BY created_at DESC, forecast_date ASC
                LIMIT ?;
                """,
                (ticker.upper(), int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, ticker, model_name, forecast_date, predicted_close,
                       lower_bound, upper_bound, mae, rmse, r2_score, created_at
                FROM predictions
                ORDER BY created_at DESC, forecast_date ASC
                LIMIT ?;
                """,
                (int(limit),),
            ).fetchall()
    return [dict(r) for r in rows]
