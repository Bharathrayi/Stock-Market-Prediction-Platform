import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DB_PATH = os.environ.get("STOCK_DB_PATH", os.path.join(BASE_DIR, "stock_market.db"))
MODEL_DIR = os.environ.get("STOCK_MODEL_DIR", os.path.join(BASE_DIR, "saved_models"))

DEFAULT_TICKERS = [
    {"ticker": "AAPL", "name": "Apple Inc.", "sector": "Technology", "base_price": 175.0},
    {"ticker": "MSFT", "name": "Microsoft Corp.", "sector": "Technology", "base_price": 410.0},
    {"ticker": "GOOGL", "name": "Alphabet Inc.", "sector": "Communication Services", "base_price": 165.0},
    {"ticker": "NVDA", "name": "NVIDIA Corp.", "sector": "Semiconductors", "base_price": 120.0},
    {"ticker": "TSLA", "name": "Tesla Inc.", "sector": "Automotive / Clean Energy", "base_price": 245.0},
    {"ticker": "RELIANCE.NS", "name": "Reliance Industries Ltd.", "sector": "Energy & Telecom", "base_price": 2950.0},
]

DEFAULT_FORECAST_DAYS = 14
MAX_FORECAST_DAYS = 60
RANDOM_STATE = 42
