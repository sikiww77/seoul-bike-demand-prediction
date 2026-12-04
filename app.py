from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path(__file__).resolve().parent / "models" / "seoul_bike_model.joblib"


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


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\n입력이 취소되었습니다.")
