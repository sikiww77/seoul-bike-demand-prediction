from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
WEATHER_DATA_PATH = PROJECT_DIR / "data" / "processed" / "seoul_bike_daily_with_weather.csv"
MODEL_PATH = PROJECT_DIR / "models" / "seoul_bike_model.joblib"
DATA_START = pd.Timestamp("2023-01-01")
TEST_START = pd.Timestamp("2026-01-01")
TEST_END = pd.Timestamp("2026-06-30")

CALENDAR_FEATURES = ["month", "weekday"]
WEATHER_FEATURES = CALENDAR_FEATURES + ["temperature_c", "precipitation_mm", "public_holiday"]
MODEL_FEATURES = WEATHER_FEATURES + ["non_workday", "rainy", "days_since_start"]


def add_features(data):
    features = data.copy()
    features["month"] = features["date"].dt.month
    features["weekday"] = features["date"].dt.dayofweek
    features["non_workday"] = (features["weekday"] >= 5) | (features["public_holiday"] == 1)
    features["rainy"] = features["precipitation_mm"] >= 1
    features["days_since_start"] = features["date"].map(lambda date: (date.date() - DATA_START.date()).days)
    return features
