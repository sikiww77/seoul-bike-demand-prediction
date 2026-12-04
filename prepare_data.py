from pathlib import Path

import pandas as pd

folder = Path(__file__).resolve().parent
raw_dir = folder / "data" / "raw"
processed_dir = folder / "data" / "processed"

# Use a CSV copy of the original workbook so every input is read as CSV.
first_half = pd.read_csv(raw_dir / "bike-2023-first-half.csv", encoding="utf-8-sig")
first_half = first_half[["대여일시", "대여건수"]]
first_half.columns = ["date", "rental_count"]

periods = ["23.7-12", "24.1-6", "24.7-12", "25.1-6", "25.7-12", "26.1-6"]
frames = [first_half]

# The city publishes one file per half-year. Read them in date order.
for period in periods:
    filename = f"서울특별시 공공자전거 일별 대여건수_{period}.csv"
    table = pd.read_csv(raw_dir / filename, encoding="cp949")
    table = table[["대여일자", "대여건수"]]
    table.columns = ["date", "rental_count"]
    frames.append(table)

rentals = pd.concat(frames, axis=0)
rentals["date"] = pd.to_datetime(rentals["date"])

missing = rentals.isnull().sum()
unique_dates = rentals[["date"]].drop_duplicates().shape[0]
if missing.sum() > 0 or unique_dates != rentals.shape[0]:
    raise ValueError("Check the input files for missing values or repeated dates.")

processed_dir.mkdir(parents=True, exist_ok=True)
output_path = processed_dir / "seoul_bike_daily.csv"
rentals.to_csv(output_path, index=False)

print("Rows and columns:", rentals.shape)
print("Date range:", rentals["date"].min().date(), "to", rentals["date"].max().date())
print("Saved:", output_path)

weather = pd.read_csv(raw_dir / "open-meteo-seoul-daily.csv", skiprows=3)
weather.columns = ["date", "temperature_c", "precipitation_mm"]
weather["date"] = pd.to_datetime(weather["date"])

holidays = pd.read_csv(raw_dir / "south-korea-public-holidays.csv", parse_dates=["date"])
combined = rentals.merge(weather, on="date", how="left", validate="one_to_one")
if combined.isnull().any().any():
    raise ValueError("Check the historical weather file for missing dates or values.")

combined["public_holiday"] = combined["date"].isin(holidays["date"]).astype(int)
combined_path = processed_dir / "seoul_bike_daily_with_weather.csv"
combined.to_csv(combined_path, index=False)
print("Saved:", combined_path)
