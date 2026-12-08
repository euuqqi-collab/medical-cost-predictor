# 의료비 예측 서비스 (Medical Cost Predictor)

공개 데이터셋(Medical Cost Personal Dataset)에 머신러닝 회귀 모델을 적용해
개인의 연간 의료비를 예측하고, 생활습관 개선 효과와 나이별 전망을 보여주는 CLI 프로그램입니다.

## 파일 구성

| 파일 | 설명 |
|---|---|
| `insurance.csv` | 데이터셋 (1,338명, 7개 열) |
| `insurance_model.py` | 모델 생성 코드: EDA → 전처리 → 알고리즘 비교 → 튜닝 → 평가 → `joblib` 저장 |
| `insurance_app.py` | 응용 SW: 저장된 모델을 불러와 3가지 기능 제공 |
| `figures/` | 모델 생성 시 저장되는 그래프 |

## 실행 방법

```bash
pip install -r requirements.txt
python insurance_model.py   # 모델 학습 후 insurance_model.joblib 생성
python insurance_app.py     # 서비스 실행
```

## 기능

1. **예상 의료비 계산**: 나이·성별·키·몸무게·자녀 수·흡연 여부·지역을 입력하면 연간/월 의료비 예측
2. **생활습관 개선 시뮬레이션**: 금연하거나 목표 몸무게에 도달했을 때 절약되는 의료비 계산
3. **나이별 의료비 전망**: 5·10·20년 뒤 예상 의료비, 10년 누적 합계, 같은 나이대 평균과 비교

## 모델 성능

- 최종 모델: Gradient Boosting Regressor (GridSearchCV 튜닝)
- 테스트 데이터 R² = 0.900, MAE = $2,497, RMSE = $4,287

## 데이터 출처

- Medical Cost Personal Datasets (Kaggle, Miri Choi): https://www.kaggle.com/datasets/mirichoi0218/insurance
- 원본: Brett Lantz, *Machine Learning with R* 예제 데이터 (https://github.com/stedy/Machine-Learning-with-R-datasets)
