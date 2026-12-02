import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from database.db import get_price_history, get_stocks, init_db, insert_prices, save_prediction, get_recent_predictions, upsert_stock
from database.seed_data import generate_ohlcv_series, seed_database


class TestStockPlatformOffline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        self.db_path = self.tmp.name

    def tearDown(self):
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_sqlite_schema_seed_and_queries(self):
        seed_database(self.db_path)
        stocks = get_stocks(self.db_path)
        self.assertGreaterEqual(len(stocks), 6)
        hist = get_price_history("AAPL", limit=60, db_path=self.db_path)
        self.assertEqual(len(hist), 60)
        self.assertListEqual(list(hist.columns), ["trade_date", "open", "high", "low", "close", "volume"])

    def test_prediction_storage(self):
        init_db(self.db_path)
        upsert_stock("TEST", "Test Corp", "Tech", self.db_path)
        df = generate_ohlcv_series(100.0, days=80, seed=7)
        insert_prices("TEST", df, self.db_path)
        save_prediction(
            "TEST",
            "ridge",
            [{"forecast_date": "2026-12-03", "predicted_close": 102.5, "lower_bound": 99.0, "upper_bound": 106.0}],
            {"mae": 1.2, "rmse": 1.8, "r2_score": 0.91},
            self.db_path,
        )
        preds = get_recent_predictions("TEST", db_path=self.db_path)
        self.assertEqual(len(preds), 1)
        self.assertEqual(preds[0]["predicted_close"], 102.5)


if __name__ == "__main__":
    unittest.main()
