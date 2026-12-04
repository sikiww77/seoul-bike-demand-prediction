from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

folder = Path(__file__).resolve().parent
data = pd.read_csv(folder / "data" / "processed" / "seoul_bike_daily.csv")
data["date"] = pd.to_datetime(data["date"])
data["month"] = data["date"].dt.month
# Monday is 0 and Sunday is 6.
data["weekday"] = data["date"].dt.dayofweek

# Train on 2023–2025 and evaluate on the later dates in the dataset.
cutoff = pd.Timestamp("2026-01-01")
train = data[data["date"] < cutoff]
test = data[data["date"] >= cutoff]

features = ["month", "weekday"]
X_train = train[features]
y_train = train["rental_count"]
X_test = test[features]
y_test = test["rental_count"]

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

print(f"Training days: {len(train)}")
print(f"Test days: {len(test)}")
print(f"Test RMSE: {mean_squared_error(y_test, predictions) ** 0.5:,.0f} rentals")
print(f"Test R2: {r2_score(y_test, predictions):.3f}")

model_path = folder / "models" / "seoul_bike_model.joblib"
model_path.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, model_path)
print(f"Saved model: {model_path}")
