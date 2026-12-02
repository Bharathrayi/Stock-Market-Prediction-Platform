# AI Stock Market Prediction Platform

**Stack:** Python, Scikit-learn, Flask, SQLite, Pandas  
**Author:** Bharath Rayi (`github.com/Bharathrayi`)

## Overview
An end-to-end web application integrating machine learning forecasting models with a modular Flask backend and SQLite storage to analyze historical market trends and serve multi-day price predictions to a responsive web interface.

## Architecture
- `app.py` — Flask application factory and entry point
- `config.py` — Database, model directory, and default ticker configuration
- `database/db.py` — SQLite schema (`stocks`, `historical_prices`, `predictions`) and CRUD helpers
- `database/seed_data.py` — OHLCV time-series generator and database seeder
- `ml/pipeline.py` — Automated Pandas preprocessing, technical feature engineering (SMA, EMA, MACD, RSI-14, Bollinger width, volatility, lag closes), and Scikit-learn `Pipeline` (`SimpleImputer` + `StandardScaler`)
- `ml/trainer.py` — `RandomForestRegressor`, `GradientBoostingRegressor`, and `Ridge` training with `TimeSeriesSplit` cross-validation and `joblib` model persistence
- `ml/predictor.py` — Iterative multi-day forecasting with RMSE-based confidence intervals
- `routes/api.py` — RESTful API Blueprint (`/api/health`, `/api/stocks`, `/api/stocks/<ticker>/history`, `/api/stocks/<ticker>/predict`, `/api/stocks/upload`, `/api/predictions`)
- `templates/index.html` — Responsive Tailwind + Chart.js dashboard

## Quickstart
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```
Open `http://127.0.0.1:5000` in your browser.

## Run Tests
```bash
pytest -v
```
