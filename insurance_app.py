"""
의료비 예측 응용 SW (insurance_app.py)

insurance_model.py로 만든 모델 파일(insurance_model.joblib)을 불러와서
아래 3가지 기능을 제공하는 CLI 프로그램이다.

  [1] 예상 의료비 계산      : 내 정보로 연간·월 의료비를 예측
  [2] 생활습관 개선 시뮬레이션 : 금연·체중 감량 시 의료비가 얼마나 줄어드는지 계산
  [3] 나이별 의료비 전망     : 앞으로 나이가 들면 의료비가 어떻게 변하는지, 또래 평균과 비교

실행: python insurance_app.py   (먼저 python insurance_model.py 로 모델을 만들어야 함)
"""

import os
import sys

import joblib
import pandas as pd

MODEL_PATH = "insurance_model.joblib"
USD_TO_KRW = 1400  # 원화 환산용 환율 (가정값, 필요하면 바꿔서 사용)
MIN_AGE, MAX_AGE = 18, 64  # 학습 데이터의 나이 범위

REGIONS = {
    "1": ("northeast", "북동부"),
    "2": ("northwest", "북서부"),
    "3": ("southeast", "남동부"),
    "4": ("southwest", "남서부"),
}


# ---------------------------------------------------------------
# 공통: 모델 불러오기, 입력 받기, 예측하기
# ---------------------------------------------------------------
def load_bundle():
    if not os.path.exists(MODEL_PATH):
        print(f"모델 파일({MODEL_PATH})이 없습니다. 먼저 'python insurance_model.py'를 실행하세요.")
        sys.exit(1)
    return joblib.load(MODEL_PATH)


def ask_number(msg, low, high, cast=float):
    while True:
        text = input(msg).strip()
        try:
            value = cast(text)
        except ValueError:
            print(f"  숫자를 입력하세요.")
            continue
        if low <= value <= high:
            return value
        print(f"  {low} ~ {high} 사이로 입력하세요.")


def ask_choice(msg, choices):
    while True:
        text = input(msg).strip().lower()
        if text in choices:
            return text
        print(f"  {', '.join(choices)} 중에서 입력하세요.")


def ask_profile():
    """사용자 정보를 입력받는다. BMI는 키와 몸무게로 자동 계산한다."""
    print("\n--- 내 정보 입력 ---")
    age = ask_number(f"나이 ({MIN_AGE}~{MAX_AGE}): ", MIN_AGE, MAX_AGE, int)
    sex = "male" if ask_choice("성별 (m: 남 / f: 여): ", ["m", "f"]) == "m" else "female"
    height = ask_number("키 (cm): ", 120, 220)
    weight = ask_number("몸무게 (kg): ", 30, 200)
    bmi = round(weight / (height / 100) ** 2, 2)
    print(f"  → 계산된 BMI: {bmi}")
    children = ask_number("부양 자녀 수 (0~5): ", 0, 5, int)
    smoker = "yes" if ask_choice("흡연 여부 (y/n): ", ["y", "n"]) == "y" else "no"
    print("거주 지역 (데이터가 미국 기준이라 미국 지역으로 선택)")
    for k, (_, kor) in REGIONS.items():
        print(f"  {k}. {kor}")
    region = REGIONS[ask_choice("번호: ", list(REGIONS))][0]
    return {"age": age, "sex": sex, "bmi": bmi, "height": height, "weight": weight,
            "children": children, "smoker": smoker, "region": region}


def predict(bundle, profile):
    """입력 정보 1건의 연간 의료비($)를 예측한다.
    모델 생성 때와 같은 방식으로 obese, smoker_obese 특성을 만들어 넣는다."""
    row = pd.DataFrame([{
        "age": profile["age"],
        "bmi": profile["bmi"],
        "children": profile["children"],
        "obese": int(profile["bmi"] >= 30),
        "smoker_obese": int(profile["smoker"] == "yes" and profile["bmi"] >= 30),
        "sex": profile["sex"],
        "smoker": profile["smoker"],
        "region": profile["region"],
    }])
    return max(float(bundle["model"].predict(row)[0]), 0.0)


def money(usd):
    man = usd * USD_TO_KRW / 10000  # 만 원 단위
    krw = f"{man / 10000:,.1f}억 원" if man >= 10000 else f"{man:,.0f}만 원"
    return f"${usd:,.0f} (약 {krw})"


def bmi_label(bmi):
    if bmi < 18.5:
        return "저체중"
    if bmi < 25:
        return "정상"
    if bmi < 30:
        return "과체중"
    return "비만(BMI 30 이상)"


# ---------------------------------------------------------------
# 기능 1. 예상 의료비 계산
# ---------------------------------------------------------------
def feature_estimate(bundle, profile):
    yearly = predict(bundle, profile)
    mae = bundle["metrics"]["mae"]
    print("\n========== [1] 예상 의료비 ==========")
    print(f"BMI {profile['bmi']} ({bmi_label(profile['bmi'])}), "
          f"{'흡연' if profile['smoker'] == 'yes' else '비흡연'}, {profile['age']}세")
    print(f"예상 연간 의료비 : {money(yearly)}")
    print(f"예상 월 의료비   : {money(yearly / 12)}")
    low, high = max(yearly - mae, 0), yearly + mae
    print(f"참고 범위        : ${low:,.0f} ~ ${high:,.0f} (모델 평균 오차 ±${mae:,.0f})")
    print(f"※ 원화는 1달러 = {USD_TO_KRW:,}원으로 가정해 환산한 값입니다.")


# ---------------------------------------------------------------
# 기능 2. 생활습관 개선 시뮬레이션
# ---------------------------------------------------------------
def feature_lifestyle(bundle, profile):
    base = predict(bundle, profile)
    print("\n========== [2] 생활습관 개선 시뮬레이션 ==========")
    print(f"현재 예상 연간 의료비: {money(base)}")

    scenarios = []
    if profile["smoker"] == "yes":
        scenarios.append(("금연하면", {**profile, "smoker": "no"}))

    goal = ask_number(f"목표 몸무게 (kg, 현재 {profile['weight']:g}kg): ", 30, 200)
    goal_bmi = round(goal / (profile["height"] / 100) ** 2, 2)
    scenarios.append((f"{goal:g}kg(BMI {goal_bmi})이 되면", {**profile, "bmi": goal_bmi}))
    if profile["smoker"] == "yes":
        scenarios.append(("금연 + 목표 몸무게 달성", {**profile, "smoker": "no", "bmi": goal_bmi}))

    print()
    for title, new_profile in scenarios:
        cost = predict(bundle, new_profile)
        diff = base - cost
        if diff > 0:
            print(f"- {title}: {money(cost)} → 1년에 {money(diff)} 절약 ({diff / base * 100:.0f}%↓)")
        elif diff > -1:
            print(f"- {title}: {money(cost)} → 의료비 변화가 거의 없습니다")
        else:
            print(f"- {title}: {money(cost)} → 오히려 ${-diff:,.0f} 늘어납니다")

    if profile["smoker"] == "yes" and profile["bmi"] >= 30:
        print("\n※ 데이터 분석 결과 '흡연 + 비만(BMI 30 이상)' 집단의 의료비가 가장 높았습니다.")


# ---------------------------------------------------------------
# 기능 3. 나이별 의료비 전망 + 또래 비교
# ---------------------------------------------------------------
def feature_future(bundle, profile):
    print("\n========== [3] 나이별 의료비 전망 ==========")
    ages = sorted({profile["age"]} | {a for a in (profile["age"] + 5, profile["age"] + 10,
                                                  profile["age"] + 20) if a <= MAX_AGE})
    costs = [predict(bundle, {**profile, "age": a}) for a in ages]
    top = max(costs)
    for a, c in zip(ages, costs):
        bar = "■" * max(int(c / top * 30), 1)
        mark = "  ← 현재" if a == profile["age"] else ""
        print(f"{a:>3}세 {bar} ${c:,.0f}{mark}")
    if len(ages) < 4:
        print(f"※ 학습 데이터가 {MAX_AGE}세까지라 그 이후는 예측하지 않습니다.")

    total = sum(predict(bundle, {**profile, "age": a}) for a in range(profile["age"], min(profile["age"] + 10, MAX_AGE + 1)))
    years = min(10, MAX_AGE - profile["age"] + 1)
    print(f"\n앞으로 {years}년 동안 예상 의료비 합계: {money(total)}")

    group = (profile["age"] // 10) * 10
    peer = bundle["group_mean"].get((group, profile["smoker"]))
    if peer:
        mine = costs[0]
        smoke = "흡연자" if profile["smoker"] == "yes" else "비흡연자"
        word = "높습니다" if mine > peer else "낮습니다"
        print(f"\n같은 {group}대 {smoke} 평균: ${peer:,.0f}")
        print(f"내 예상 의료비는 평균보다 ${abs(mine - peer):,.0f} {word}.")


# ---------------------------------------------------------------
# 메인 메뉴
# ---------------------------------------------------------------
def main():
    bundle = load_bundle()
    print("=" * 50)
    print("  의료비 예측 서비스 (Medical Cost Predictor)")
    print(f"  모델 정확도(R²): {bundle['metrics']['r2'] * 100:.1f}%")
    print("=" * 50)
    profile = None
    while True:
        print("\n[메뉴] 1. 예상 의료비 계산  2. 생활습관 개선 시뮬레이션  3. 나이별 의료비 전망  0. 종료")
        menu = ask_choice("선택: ", ["1", "2", "3", "0"])
        if menu == "0":
            print("프로그램을 종료합니다.")
            break
        if profile is None or ask_choice("이전에 입력한 정보를 그대로 쓸까요? (y/n): ", ["y", "n"]) == "n":
            profile = ask_profile()
        if menu == "1":
            feature_estimate(bundle, profile)
        elif menu == "2":
            feature_lifestyle(bundle, profile)
        else:
            feature_future(bundle, profile)


if __name__ == "__main__":
    main()
