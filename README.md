# 서울 따릉이 대여량 예측

고려대학교 데이터과학과인공지능 개인과제입니다. 월과 요일을 입력으로 사용해 서울시 전체 따릉이 일별 대여 건수를 예측합니다.

## 데이터 출처

[서울 열린데이터광장 OA-14994](https://data.seoul.go.kr/dataList/OA-14994/A/1/datasetView.do)에서 제공하는 서울특별시 공공자전거 일별 대여건수를 사용했습니다. 2023년 1월 1일부터 2026년 6월 30일까지 총 1,277일입니다. `data/raw/`에는 원본과 2023년 상반기 엑셀의 CSV 변환본이 있으며, `data/processed/`에는 통합한 CSV가 있습니다.

## 실행 방법

Python 3.14.2 환경에서 다음 명령을 확인했습니다.

```text
python -m pip install -r requirements.txt
python prepare_data.py
python explore_data.py
python train.py
```

`charts/`에 탐색적 분석 그래프가 저장되고, `models/`에 학습된 모델이 저장됩니다. 2023–2025년 데이터로 학습하고 2026년 상반기 데이터로 평가했습니다. 테스트 RMSE는 29,939건, R²는 0.477입니다.
