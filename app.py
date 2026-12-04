from pathlib import Path

import joblib
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "seoul_bike_model.joblib"
DATA_PATH = PROJECT_DIR / "data" / "processed" / "seoul_bike_daily.csv"
TEST_START = pd.Timestamp("2026-01-01")
TEST_END = pd.Timestamp("2026-06-30")


def read_date(prompt):
    while True:
        text = input(prompt).strip()
        date = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
        if pd.notna(date) and date.date().isoformat() == text:
            return date
        print("유효한 날짜를 YYYY-MM-DD 형식으로 입력해 주세요.")


def predict_rentals(model, date):
    features = pd.DataFrame([{"month": date.month, "weekday": date.dayofweek}])
    return model.predict(features)[0]


def show_weekly_comparison(model, start_date, first_prediction):
    print("\n<7일 대여 수요 비교>")
    try:
        dates = pd.date_range(start=start_date, periods=7, freq="D")
    except (pd.errors.OutOfBoundsDatetime, OverflowError):
        print("이 날짜부터 연속 7일을 계산할 수 없습니다.")
        return

    counts = [round(first_prediction)]
    for date in dates[1:]:
        counts.append(round(predict_rentals(model, date)))

    for date, count in zip(dates, counts):
        print(f"{date:%Y-%m-%d}: {count:,}건")

    highest = max(counts)
    lowest = min(counts)
    highest_dates = [f"{date:%Y-%m-%d}" for date, count in zip(dates, counts) if count == highest]
    lowest_dates = [f"{date:%Y-%m-%d}" for date, count in zip(dates, counts) if count == lowest]
    print(f"예상 수요가 가장 높은 날 ({highest:,}건): {', '.join(highest_dates)}")
    print(f"예상 수요가 가장 낮은 날 ({lowest:,}건): {', '.join(lowest_dates)}")


def show_historical_comparison(date, prediction):
    print("\n<과거 예측값과 실제 대여량 비교>")
    if not TEST_START <= date <= TEST_END:
        print("비교 가능한 테스트 데이터는 2026-01-01부터 2026-06-30까지입니다.")
        return

    if not DATA_PATH.is_file():
        print("비교용 데이터가 없습니다. 먼저 prepare_data.py를 실행해 주세요.")
        return

    data = pd.read_csv(DATA_PATH)
    data["date"] = pd.to_datetime(data["date"])
    matches = data[data["date"] == date]["rental_count"]
    if matches.empty:
        print("해당 날짜의 실제 대여량 기록이 없습니다.")
        return

    actual = int(matches.iloc[0])
    predicted = round(prediction)
    difference = predicted - actual

    print(f"예측 대여량: {predicted:,}건")
    print(f"실제 대여량: {actual:,}건")
    if difference > 0:
        print(f"예측값이 실제보다 {difference:,}건 많습니다.")
    elif difference < 0:
        print(f"예측값이 실제보다 {-difference:,}건 적습니다.")
    else:
        print("예측값과 실제 대여량이 같습니다. (차이 0건)")


def main():
    if not MODEL_PATH.is_file():
        raise SystemExit("모델 파일이 없습니다. 먼저 train.py를 실행해 주세요.")

    model = joblib.load(MODEL_PATH)
    print("<서울 따릉이 일일 대여량 예측>")
    date = read_date("예측할 날짜 (YYYY-MM-DD): ")
    prediction = predict_rentals(model, date)
    print(f"{date:%Y-%m-%d} 서울시 전체 예상 대여량: {prediction:,.0f}건")
    print("월과 요일을 기준으로 계산한 예측값입니다.")
    show_weekly_comparison(model, date, prediction)
    show_historical_comparison(date, prediction)


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\n입력이 취소되었습니다.")
