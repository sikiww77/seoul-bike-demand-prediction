from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

folder = Path(__file__).resolve().parent
charts_dir = folder / "charts"
data = pd.read_csv(folder / "data" / "processed" / "seoul_bike_daily.csv")
data["date"] = pd.to_datetime(data["date"])

# Compare complete calendar years because the 2026 data ends in June.
full_years = data[data["date"].dt.year <= 2025].copy()
full_years["month"] = full_years["date"].dt.month
full_years["weekday"] = full_years["date"].dt.dayofweek
monthly_average = full_years.groupby("month")["rental_count"].mean()
weekday_average = full_years.groupby("weekday")["rental_count"].mean()

charts_dir.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(10, 4.5))
plt.plot(data["date"], data["rental_count"] / 1000, color="#225788", linewidth=0.9)
plt.title("Seoul bike rentals per day (Jan 2023 to Jun 2026)")
plt.xlabel("Date")
plt.ylabel("Rentals (thousands)")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(charts_dir / "daily_rentals_trend.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 4.5))
plt.bar(monthly_average.index, monthly_average / 1000, color="#287779")
plt.title("Average daily Seoul bike rentals by month (2023–2025)")
plt.xlabel("Month")
plt.ylabel("Average daily rentals (thousands)")
plt.xticks(monthly_average.index)
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(charts_dir / "average_rentals_by_month.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 4.5))
plt.bar(weekday_average.index, weekday_average / 1000, color="#3269A0")
plt.title("Average daily Seoul bike rentals by day of week (2023–2025)")
plt.xlabel("Day of week")
plt.ylabel("Average daily rentals (thousands)")
plt.xticks(weekday_average.index, ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(charts_dir / "average_rentals_by_weekday.png", dpi=150)
plt.close()

print("Saved three charts in:", charts_dir)
