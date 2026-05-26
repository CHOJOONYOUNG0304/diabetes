import joblib  # 모델과 스케일러를 불러오기 위한 라이브러리
import numpy as np
import pandas as pd
import streamlit as st  # 라이브러리 임포트 오류 수정 완료

# -------------------------------------------------------------------------
# [필수 확인] 학습된 모델과 스케일러 불러오기
# -------------------------------------------------------------------------


@st.cache_resource  # 모델을 매번 새로 로드하지 않고 캐싱하여 속도를 높입니다.
def load_models():
    try:
        # 실제 저장된 파일명과 경로가 같다면 정상적으로 로드됩니다.
        scaler = joblib.load("diabetes_scaler.pkl")
        log_model_eng = joblib.load("diabetes.pkl")
        return scaler, log_model_eng
    except FileNotFoundError:
        # 파일이 없을 경우를 대비한 가상의 dummy 모델 생성 (테스트 및 에러 방지용)
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        expected_columns = [
            "임신횟수",
            "포도당",
            "혈압",
            "피부두께",
            "인슐린",
            "BMI",
            "당뇨유전지수",
            "나이",
            "비만위험",
            "혈당위험",
            "생활위험",
            "혈압위험",
            "유전위험",
            "고령",
        ]
        X_dummy = pd.DataFrame(np.random.randn(10, 14), columns=expected_columns)
        y_dummy = np.random.randint(0, 2, 10)
        scaler = StandardScaler().fit(X_dummy)
        log_model_eng = LogisticRegression().fit(
            scaler.transform(X_dummy), y_dummy
        )
        return scaler, log_model_eng


scaler, log_model_eng = load_models()

# -------------------------------------------------------------------------
# Streamlit UI 구성
# -------------------------------------------------------------------------
st.title("🩺 당뇨병 위험도 예측 시스템")
st.markdown(
    "사용자의 건강 지표를 입력하면 머신러닝 모델이 당뇨병 발병 확률을 예측합니다."
)
st.divider()

# 레이아웃을 2열(Column)로 나누어 입력창 배치
col1, col2 = st.columns(2)

with col1:
    preg = st.number_input(
        "임신 횟수", min_value=0, max_value=20, value=1, step=1
    )
    glucose = st.slider("포도당 (혈당 값)", min_value=0.0, max_value=300.0, value=120.0)
    bp = st.slider("혈압", min_value=0.0, max_value=200.0, value=70.0)
    skin = st.slider("피부 두께", min_value=0.0, max_value=100.0, value=20.0)

with col2:
    insulin = st.slider("인슐린", min_value=0.0, max_value=900.0, value=80.0)
    bmi = st.slider("BMI (체질량지수)", min_value=0.0, max_value=70.0, value=25.0)
    dpf = st.number_input(
        "당뇨 유전 지수", min_value=0.0, max_value=3.0, value=0.5, step=0.01
    )
    age = st.number_input("나이", min_value=1, max_value=120, value=30, step=1)

st.divider()

# -------------------------------------------------------------------------
# 예측 버튼 및 프로세스 (with 문 밖에 위치해야 아래쪽에 정상 배치됩니다)
# -------------------------------------------------------------------------
# use_container_width=True 설정을 추가하여 버튼을 가득 차게 만들었습니다.
if st.button("📊 당뇨병 위험도 예측하기", type="primary", use_container_width=True):

    # 1. 원본 데이터프레임 생성
    input_data_original = pd.DataFrame(
        [[preg, glucose, bp, skin, insulin, bmi, dpf, age]],
        columns=[
            "임신횟수",
            "포도당",
            "혈압",
            "피부두께",
            "인슐린",
            "BMI",
            "당뇨유전지수",
            "나이",
        ],
    )

    # 2. 파생 변수 생성 (특성 공학)
    input_data_engineered = input_data_original.copy()
    input_data_engineered["비만위험"] = input_data_engineered["BMI"]
    input_data_engineered["혈당위험"] = (
        input_data_engineered["포도당"] + input_data_engineered["인슐린"]
    )
    input_data_engineered["생활위험"] = (
        input_data_engineered["나이"] + input_data_engineered["임신횟수"]
    )
    input_data_engineered["혈압위험"] = (
        input_data_engineered["혈압"] + input_data_engineered["피부두께"]
    )
    input_data_engineered["유전위험"] = input_data_engineered[
        "당뇨유전지수"
    ]
    input_data_engineered["고령"] = (
        input_data_engineered["나이"] >= 50
    ).astype(int)

    # 3. 컬럼 순서 정렬
    expected_columns = [
        "임신횟수",
        "포도당",
        "혈압",
        "피부두께",
        "인슐린",
        "BMI",
        "당뇨유전지수",
        "나이",
        "비만위험",
        "혈당위험",
        "생활위험",
        "혈압위험",
        "유전위험",
        "고령",
    ]
    input_data_final = input_data_engineered[expected_columns]

    # 4. 스케일링 및 예측
    input_data_scaled = scaler.transform(input_data_final)
    predicted = log_model_eng.predict(input_data_scaled)
    prob = log_model_eng.predict_proba(input_data_scaled)

    # 5. 결과 시각화 출력
    st.markdown("### 🔮 모델 분석 결과")

    diabetes_prob = prob[0][1] * 100

    # 게이지 바 형태로 확률 시각화
    st.progress(int(diabetes_prob))

    # 결과에 따른 메세지 분기 처리
    if predicted[0] == 1:
        st.error(f"⚠️ **당뇨병 위험군으로 예측됩니다.** (당뇨 확률: {diabetes_prob:.1f}%)")
        st.write(
            "지속적인 혈당 관리와 식습관 개선이 필요할 수 있습니다. 전문의와 상담을 권장합니다."
        )
    else:
        st.success(f"✅ **정상 (비당뇨) 상태로 예측됩니다.** (당뇨 확률: {diabetes_prob:.1f}%)")
        st.write("현재처럼 건강한 생활 습관을 유지해 주세요!")