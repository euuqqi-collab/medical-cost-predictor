"""
의료비 예측 모델 생성 코드 (insurance_model.py)

- 데이터: Medical Cost Personal Dataset (insurance.csv, 1,338행)
- 문제 유형: 회귀 (연간 의료비 charges 예측)
- 순서: 데이터 불러오기 → 탐색적 분석(EDA) → 전처리 → 여러 알고리즘 비교
        → 하이퍼파라미터 튜닝 → 테스트 평가 → joblib으로 모델 저장
실행: python insurance_model.py
"""

import os

import joblib
import matplotlib

matplotlib.use("Agg")  # 창을 띄우지 않고 그림 파일로만 저장
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

DATA_PATH = "insurance.csv"
MODEL_PATH = "insurance_model.joblib"
FIG_DIR = "figures"
RANDOM_STATE = 42

# 그래프 한글 폰트 (Windows: 맑은 고딕, Mac: AppleGothic)
plt.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------
# 1. 데이터 불러오기
# ---------------------------------------------------------------
def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    print("=" * 60)
    print("[1] 데이터 불러오기")
    print(f"  - 크기: {df.shape[0]}행 x {df.shape[1]}열")
    print(f"  - 결측치 개수: {df.isna().sum().sum()}")
    dup = df.duplicated().sum()
    print(f"  - 중복 행: {dup}개 → 제거")
    df = df.drop_duplicates().reset_index(drop=True)
    return df


# ---------------------------------------------------------------
# 2. 탐색적 분석 (EDA)
# ---------------------------------------------------------------
def explore(df):
    print("=" * 60)
    print("[2] 탐색적 분석")
    print(df.describe().round(2).to_string())
    print("\n  흡연 여부별 평균 의료비($):")
    print(df.groupby("smoker")["charges"].mean().round(0).to_string())
    df_tmp = df.assign(obese=np.where(df["bmi"] >= 30, "BMI≥30", "BMI<30"))
    print("\n  흡연 x 비만 평균 의료비($):")
    print(df_tmp.groupby(["smoker", "obese"])["charges"].mean().round(0).to_string())
    print("\n  수치형 변수와 의료비의 상관계수:")
    print(df[["age", "bmi", "children", "charges"]].corr()["charges"].round(3).to_string())

    os.makedirs(FIG_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].hist(df["charges"], bins=40, color="#4C72B0")
    axes[0].set_title("의료비 분포")
    axes[0].set_xlabel("연간 의료비($)")
    axes[0].set_ylabel("인원 수")

    for s, color in [("no", "#4C72B0"), ("yes", "#DD8452")]:
        part = df[df["smoker"] == s]
        axes[1].scatter(part["age"], part["charges"], s=8, alpha=0.6, color=color,
                        label="흡연" if s == "yes" else "비흡연")
    axes[1].set_title("나이와 의료비 (흡연 여부별)")
    axes[1].set_xlabel("나이")
    axes[1].set_ylabel("연간 의료비($)")
    axes[1].legend()

    for s, color in [("no", "#4C72B0"), ("yes", "#DD8452")]:
        part = df[df["smoker"] == s]
        axes[2].scatter(part["bmi"], part["charges"], s=8, alpha=0.6, color=color,
                        label="흡연" if s == "yes" else "비흡연")
    axes[2].axvline(30, color="gray", linestyle="--", linewidth=1)
    axes[2].set_title("BMI와 의료비 (흡연 여부별)")
    axes[2].set_xlabel("BMI")
    axes[2].set_ylabel("연간 의료비($)")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/eda.png", dpi=150)
    plt.close()
    print(f"\n  → 그래프 저장: {FIG_DIR}/eda.png")


# ---------------------------------------------------------------
# 3. 전처리 (특성 공학 + 인코딩)
# ---------------------------------------------------------------
def add_features(df):
    """EDA에서 찾은 패턴을 새 특성으로 추가한다.
    - obese: BMI 30 이상이면 1
    - smoker_obese: 흡연자이면서 비만이면 1 (의료비가 크게 뛰는 집단)
    """
    out = df.copy()
    out["obese"] = (out["bmi"] >= 30).astype(int)
    out["smoker_obese"] = ((out["smoker"] == "yes") & (out["bmi"] >= 30)).astype(int)
    return out


NUM_COLS = ["age", "bmi", "children", "obese", "smoker_obese"]
CAT_COLS = ["sex", "smoker", "region"]


def make_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(drop="first"), CAT_COLS),
    ])


# ---------------------------------------------------------------
# 4. 여러 알고리즘 비교 (5-겹 교차검증)
# ---------------------------------------------------------------
def compare_models(X_train, y_train):
    print("=" * 60)
    print("[4] 알고리즘 비교 (학습 데이터 5-겹 교차검증, R²)")
    candidates = {
        "선형 회귀": LinearRegression(),
        "결정 트리": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "랜덤 포레스트": RandomForestRegressor(random_state=RANDOM_STATE),
        "그래디언트 부스팅": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    for name, model in candidates.items():
        pipe = Pipeline([("prep", make_preprocessor()), ("model", model)])
        scores = cross_val_score(pipe, X_train, y_train, cv=kf, scoring="r2")
        results[name] = scores.mean()
        print(f"  - {name:<10}: 평균 R² = {scores.mean():.4f} (±{scores.std():.4f})")
    return results


# ---------------------------------------------------------------
# 5. 하이퍼파라미터 튜닝 (그래디언트 부스팅)
# ---------------------------------------------------------------
def tune(X_train, y_train):
    print("=" * 60)
    print("[5] 하이퍼파라미터 튜닝 (GridSearchCV, 그래디언트 부스팅)")
    pipe = Pipeline([
        ("prep", make_preprocessor()),
        ("model", GradientBoostingRegressor(random_state=RANDOM_STATE)),
    ])
    grid = {
        "model__n_estimators": [100, 200, 300],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__max_depth": [2, 3, 4],
        "model__min_samples_leaf": [1, 5, 10],
    }
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(pipe, grid, cv=kf, scoring="r2", n_jobs=-1)
    search.fit(X_train, y_train)
    print(f"  - 최적 파라미터: {search.best_params_}")
    print(f"  - 교차검증 R²: {search.best_score_:.4f}")
    return search.best_estimator_, search.best_params_, search.best_score_


# ---------------------------------------------------------------
# 6. 테스트 데이터로 최종 평가
# ---------------------------------------------------------------
def evaluate(model, X_test, y_test, cv_results, tuned_cv):
    print("=" * 60)
    print("[6] 테스트 데이터 평가")
    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    print(f"  - R² (결정계수) : {r2:.4f}  → 정확도 {r2 * 100:.1f}%")
    print(f"  - MAE           : ${mae:,.0f}")
    print(f"  - RMSE          : ${rmse:,.0f}")
    print("  - 목표(80% 이상) 달성!" if r2 >= 0.8 else "  - 목표 미달")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    names = list(cv_results.keys()) + ["부스팅(튜닝)"]
    vals = list(cv_results.values()) + [tuned_cv]
    colors = ["#9AA5B1"] * len(cv_results) + ["#DD8452"]
    bars = axes[0].bar(names, vals, color=colors)
    axes[0].axhline(0.8, color="red", linestyle="--", linewidth=1, label="목표 0.8")
    axes[0].set_ylim(0.6, 0.95)
    axes[0].set_title("알고리즘별 교차검증 R² 비교")
    axes[0].legend()
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", fontsize=9)

    lim = [0, max(y_test.max(), pred.max()) * 1.05]
    axes[1].scatter(y_test, pred, s=10, alpha=0.6, color="#4C72B0")
    axes[1].plot(lim, lim, color="red", linestyle="--", linewidth=1)
    axes[1].set_xlim(lim)
    axes[1].set_ylim(lim)
    axes[1].set_title("실제값 vs 예측값 (테스트 데이터)")
    axes[1].set_xlabel("실제 의료비($)")
    axes[1].set_ylabel("예측 의료비($)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/evaluation.png", dpi=150)
    plt.close()
    print(f"  → 그래프 저장: {FIG_DIR}/evaluation.png")
    return {"r2": r2, "mae": mae, "rmse": rmse}


# ---------------------------------------------------------------
# 7. 모델 저장 (joblib)
# ---------------------------------------------------------------
def save(model, df, metrics, best_params):
    bundle = {
        "model": model,                 # 전처리 + 모델이 하나로 묶인 파이프라인
        "add_features": "obese, smoker_obese",
        "metrics": metrics,
        "best_params": best_params,
        # 응용 SW의 '비교' 기능에서 쓰는 통계 (나이대 x 흡연 여부별 평균 의료비)
        "group_mean": (
            df.assign(age_group=(df["age"] // 10) * 10)
            .groupby(["age_group", "smoker"])["charges"].mean().round(2).to_dict()
        ),
    }
    joblib.dump(bundle, MODEL_PATH)
    print("=" * 60)
    print(f"[7] 모델 저장 완료 → {MODEL_PATH}")


def main():
    df = load_data()
    explore(df)

    print("=" * 60)
    print("[3] 전처리: 특성 추가(obese, smoker_obese), 표준화, 원-핫 인코딩")
    data = add_features(df)
    X = data[NUM_COLS + CAT_COLS]
    y = data["charges"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"  - 학습 {len(X_train)}개 / 테스트 {len(X_test)}개 (8:2 분할)")

    cv_results = compare_models(X_train, y_train)
    best_model, best_params, tuned_cv = tune(X_train, y_train)
    metrics = evaluate(best_model, X_test, y_test, cv_results, tuned_cv)
    metrics["tuned_cv_r2"] = tuned_cv
    metrics["cv_results"] = cv_results
    save(best_model, df, metrics, best_params)


if __name__ == "__main__":
    main()
