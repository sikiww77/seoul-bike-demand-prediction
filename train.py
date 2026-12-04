import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

from bike_features import (
    CALENDAR_FEATURES,
    MODEL_FEATURES,
    MODEL_PATH,
    TEST_END,
    TEST_START,
    WEATHER_DATA_PATH,
    WEATHER_FEATURES,
    add_features,
)


VALIDATION_START = pd.Timestamp("2025-01-01")
TREE_COUNTS = (80, 120, 160)
TREE_DEPTHS = (2, 3)


def tune_gradient_boosting(development_data):
    fit_data = development_data[development_data["date"] < VALIDATION_START]
    validation = development_data[development_data["date"] >= VALIDATION_START]
    x_fit = fit_data[MODEL_FEATURES]
    y_fit = fit_data["rental_count"]
    x_validation = validation[MODEL_FEATURES]
    y_validation = validation["rental_count"]

    print(f"Tuning: {len(fit_data)} training days, {len(validation)} validation days")
    results = []
    for tree_count in TREE_COUNTS:
        for depth in TREE_DEPTHS:
            candidate = GradientBoostingRegressor(
                n_estimators=tree_count, max_depth=depth, random_state=42
            )
            candidate.fit(x_fit, y_fit)
            predictions = candidate.predict(x_validation)
            r2 = r2_score(y_validation, predictions)
            rmse = mean_squared_error(y_validation, predictions) ** 0.5
            print(f"Trees={tree_count}, depth={depth}: validation R2={r2:.4f}, RMSE={rmse:,.0f} rentals")
            results.append((r2, tree_count, depth))

    # Break exact ties by preferring shallower trees, then fewer trees.
    best_r2, best_count, best_depth = max(results, key=lambda result: (result[0], -result[2], -result[1]))
    print(f"Selected: trees={best_count}, depth={best_depth}, validation R2={best_r2:.4f}\n")
    return GradientBoostingRegressor(n_estimators=best_count, max_depth=best_depth, random_state=42)


def main():
    if not WEATHER_DATA_PATH.is_file():
        raise SystemExit("Run python prepare_data.py before training.")

    data = add_features(pd.read_csv(WEATHER_DATA_PATH, parse_dates=["date"]))
    train = data[data["date"] < TEST_START]
    final_model = tune_gradient_boosting(train)
    test = data[data["date"].between(TEST_START, TEST_END)]
    y_train = train["rental_count"]
    y_test = test["rental_count"]

    print(f"Training days: {len(train)}")
    print(f"Test days: {len(test)}")
    models = [
        ("Linear regression / calendar only", LinearRegression(), CALENDAR_FEATURES),
        ("Linear regression / weather and holidays", LinearRegression(), WEATHER_FEATURES),
        ("Random forest / weather and holidays", RandomForestRegressor(n_estimators=100, random_state=42), WEATHER_FEATURES),
        ("Gradient boosting / weather and holidays", GradientBoostingRegressor(n_estimators=120, max_depth=2, random_state=42), WEATHER_FEATURES),
    ]
    models.append(("Final gradient boosting / all features", final_model, MODEL_FEATURES))

    for name, model, features in models:
        model.fit(train[features], y_train)
        predictions = model.predict(test[features])
        r2 = r2_score(y_test, predictions)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        print(f"{name}: R2={r2:.3f}, RMSE={rmse:,.0f} rentals")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)
    print(f"Saved model: {MODEL_PATH}")


if __name__ == "__main__":
    main()
