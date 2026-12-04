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


def main():
    if not MODEL_PATH.is_file():
        raise SystemExit("모델 파일이 없습니다. 먼저 train.py를 실행해 주세요.")

    model = joblib.load(MODEL_PATH)
    print("<서울 따릉이 일일 대여량 예측>")
    date = read_date("예측할 날짜 (YYYY-MM-DD): ")
    prediction = predict_rentals(model, date)
    print(f"{date:%Y-%m-%d} 서울시 전체 예상 대여량: {prediction:,.0f}건")
    print("월과 요일을 기준으로 계산한 예측값입니다.")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\n입력이 취소되었습니다.")
