from math import isfinite

import joblib
import pandas as pd

from bike_features import MODEL_FEATURES, MODEL_PATH, TEST_END, TEST_START, WEATHER_DATA_PATH, add_features


def read_date(prompt):
    while True:
        text = input(prompt).strip()
        date = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
        if pd.notna(date) and date.date().isoformat() == text:
            return date
        print("유효한 날짜를 YYYY-MM-DD 형식으로 입력해 주세요.")


def read_weather(date):
    print("이 날짜의 저장된 날씨 자료가 없습니다. 예보 또는 가정한 값을 입력해 주세요.")
    while True:
        text = input(f"{date:%Y-%m-%d} 일평균 기온(°C), 일강수량(mm), 공휴일 여부(0/1): ")
        try:
            temperature, precipitation, holiday = text.split(",")
            temperature = float(temperature)
            precipitation = float(precipitation)
            holiday = int(holiday)
        except ValueError:
            print("예시와 같은 형식으로 입력해 주세요: 12.5,0,0")
            continue

        if isfinite(temperature) and isfinite(precipitation) and precipitation >= 0 and holiday in (0, 1):
            return temperature, precipitation, holiday
        print("기온은 숫자, 강수량은 0 이상, 공휴일 여부는 0 또는 1이어야 합니다.")


def predict_rentals(model, date, historical_data):
    if date in historical_data.index:
        recorded = historical_data.loc[date]
        temperature = recorded["temperature_c"]
        precipitation = recorded["precipitation_mm"]
        holiday = recorded["public_holiday"]
    else:
        temperature, precipitation, holiday = read_weather(date)

    row = pd.DataFrame([{
        "date": date,
        "temperature_c": temperature,
        "precipitation_mm": precipitation,
        "public_holiday": holiday,
    }])
    features = add_features(row)
    return model.predict(features[MODEL_FEATURES])[0]


def show_weekly_comparison(model, start_date, first_prediction, historical_data):
    print("\n<7일 대여 수요 비교>")
    try:
        dates = pd.date_range(start=start_date, periods=7, freq="D")
    except (pd.errors.OutOfBoundsDatetime, OverflowError):
        print("이 날짜부터 연속 7일을 계산할 수 없습니다.")
        return

    counts = [round(first_prediction)]
    for date in dates[1:]:
        counts.append(round(predict_rentals(model, date, historical_data)))

    for date, count in zip(dates, counts):
        print(f"{date:%Y-%m-%d}: {count:,}건")

    highest = max(counts)
    lowest = min(counts)
    highest_dates = [f"{date:%Y-%m-%d}" for date, count in zip(dates, counts) if count == highest]
    lowest_dates = [f"{date:%Y-%m-%d}" for date, count in zip(dates, counts) if count == lowest]
    print(f"예상 수요가 가장 높은 날 ({highest:,}건): {', '.join(highest_dates)}")
    print(f"예상 수요가 가장 낮은 날 ({lowest:,}건): {', '.join(lowest_dates)}")


def show_historical_comparison(date, prediction, historical_data):
    print("\n<과거 예측값과 실제 대여량 비교>")
    if not TEST_START <= date <= TEST_END:
        print("비교 가능한 테스트 데이터는 2026-01-01부터 2026-06-30까지입니다.")
        return

    if date not in historical_data.index:
        print("해당 날짜의 실제 대여량 기록이 없습니다.")
        return

    actual = int(historical_data.loc[date, "rental_count"])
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
    if not WEATHER_DATA_PATH.is_file():
        raise SystemExit("비교 자료가 없습니다. 먼저 prepare_data.py를 실행해 주세요.")
    if not MODEL_PATH.is_file():
        raise SystemExit("모델 파일이 없습니다. 먼저 train.py를 실행해 주세요.")

    historical_data = pd.read_csv(WEATHER_DATA_PATH, parse_dates=["date"]).set_index("date")
    model = joblib.load(MODEL_PATH)
    print("<서울 따릉이 일일 대여량 예측>")
    date = read_date("예측할 날짜 (YYYY-MM-DD): ")
    prediction = predict_rentals(model, date, historical_data)
    print(f"{date:%Y-%m-%d} 서울시 전체 예상 대여량: {prediction:,.0f}건")
    if date in historical_data.index:
        print("저장된 과거 날씨를 사용한 예측값입니다.")
    else:
        print("입력한 날씨와 공휴일 정보를 사용한 예측값입니다.")
    show_weekly_comparison(model, date, prediction, historical_data)
    show_historical_comparison(date, prediction, historical_data)


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\n입력이 취소되었습니다.")
