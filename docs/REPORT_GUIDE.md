# 대학교 AI 리터러시 학기말 프로젝트 보고서 작성 지원 자료

> **프로젝트명:** 머신러닝을 활용한 기상 및 환경 요인 기반 서울 공공자전거 대여량 예측 시스템 (`SEOUL BIKE AI`)  
> **대상 독자:** 대학교 컴퓨터교육과 1학년 학기말 프로젝트 보고서 작성자  
> **중요 안내:** 본 문서는 실제 데이터셋과 실제 실행 결과를 기반으로 정리되었으며, AI 지원으로 생성된 코드와 기존 외부 참고 자료·라이브러리를 투명하게 구분하여 기록합니다.

---

## 1. 데이터셋 출처 및 전체 변수 설명

### 1-1. 데이터셋 출처
- **이름:** Seoul Bike Sharing Demand Dataset
- **출처:** UCI Machine Learning Repository
- **URL:** https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand
- **수집 기간:** 2017년 12월 1일 ~ 2018년 11월 30일 (365일 × 24시간 = **8,760건**)
- **프로젝트 포함 파일:** `data/SeoulBikeData.csv` (약 604KB, 인코딩 `cp1252` / `latin1`)

### 1-2. 전체 변수 설명 (원본 14개 + 파생 1개)

| 구분 | 원본 변수명 | 내부 변수명 | 한국어 의미 | 자료형 | 단위 / 범주 | 실제 범위(또는 분포) |
|---|---|---|---|---|---|---|
| 기준 시간 | `Date` | `date` | 날짜 | datetime | YYYY-MM-DD | 2017-12-01 ~ 2018-11-30 |
| **예측 대상(y)** | `Rented Bike Count` | `rented_bike_count` | 시간당 자전거 대여량 | int | 대/시간 | 0 ~ 3,556 (평균 704.6) |
| 입력(수치형) | `Hour` | `hour` | 시간대 | int | 시 | 0 ~ 23 |
| 입력(수치형) | `Temperature(°C)` | `temperature` | 기온 | float | °C | -17.8 ~ 39.4 (평균 12.88) |
| 입력(수치형) | `Humidity(%)` | `humidity` | 습도 | float | % | 0 ~ 98 (평균 58.23) |
| 입력(수치형) | `Wind speed (m/s)` | `wind_speed` | 풍속 | float | m/s | 0.0 ~ 7.4 (평균 1.72) |
| 입력(수치형) | `Visibility (10m)` | `visibility` | 가시거리 | float | 10m | 27 ~ 2,000 (평균 1,436.83) |
| 입력(수치형) | `Dew point temperature(°C)` | `dew_point_temperature` | 이슬점 온도 | float | °C | -30.6 ~ 27.2 (평균 4.07) |
| 입력(수치형) | `Solar Radiation (MJ/m2)` | `solar_radiation` | 일사량 | float | MJ/m² | 0.0 ~ 3.52 (평균 0.57) |
| 입력(수치형) | `Rainfall(mm)` | `rainfall` | 강수량 | float | mm | 0.0 ~ 35.0 (평균 0.15) |
| 입력(수치형) | `Snowfall (cm)` | `snowfall` | 적설량 | float | cm | 0.0 ~ 8.8 (평균 0.08) |
| 입력(범주형) | `Seasons` | `seasons` | 계절 | str | Spring / Summer / Autumn / Winter | 각 2,160~2,208건 |
| 입력(범주형) | `Holiday` | `holiday` | 공휴일 여부 | str | No Holiday / Holiday | 일반 8,328 / 공휴일 432 |
| 규칙 입력 | `Functioning Day` | `functioning_day` | 서비스 운영 여부 | str | Yes / No | 운영 8,465 / 미운영 295 |
| **파생 변수** | *(Date에서 추출)* | `day_of_week` | 요일 | str | Monday ~ Sunday | 월~일 7개 범주 |

---

## 2. 데이터 전처리 과정

1. **데이터 구조 및 품질 점검**
   - 총 8,760행, 14열 확인.
   - 결측값 **0건**, 완전 중복 행 **0건** 확인.
2. **컬럼명 정리 및 자료형 변환**
   - `Temperature(°C)`처럼 특수문자와 공백이 섞인 원본 컬럼명을 안전한 영문 표준명으로 통일.
   - `Date` 문자열(`DD/MM/YYYY`)을 `pd.to_datetime(..., format="%d/%m/%Y")`로 날짜형 변환.
   - 수치형 변수는 `int`/`float`, 범주형 변수는 공백 제거된 `str`로 명시적 변환.
3. **날짜에서 요일 추출**
   - `df["date"].dt.dayofweek`를 이용해 월요일(`Monday`) ~ 일요일(`Sunday`) 파생 변수 생성.
4. **시간 순서에 따른 80% 학습 / 20% 테스트 분리 (데이터 유출 방지)**
   - 전체 데이터를 `(date, hour)` 기준으로 오름차순 정렬한 뒤 앞에서 80%를 학습, 뒤에서 20%를 테스트로 분리.
   - **학습 데이터 (80%):** `2017-12-01 ~ 2018-09-18` (총 7,008건 = 운영 6,936건 + 미운영 72건)
   - **테스트 데이터 (20%):** `2018-09-19 ~ 2018-11-30` (총 1,752건 = 운영 1,529건 + 미운영 223건)
   - **데이터 유출(Data Leakage) 차단:** `StandardScaler`와 `OneHotEncoder`를 `scikit-learn`의 `Pipeline` + `ColumnTransformer` 내부에 포함시켜 **오직 학습 데이터(운영일 6,936건)** 에서만 평균·표준편차·범주 목록을 학습하고, 테스트 데이터에는 `transform`만 적용. 수요 수준(낮음/보통/높음) 삼분위수 기준 역시 학습 데이터에서만 계산.
5. **서비스 미운영 데이터 처리**
   - 원본 데이터에서 `Functioning Day == 'No'`인 295건은 예외 없이 `Rented Bike Count == 0`임을 확인.
   - 서비스 미운영 시간은 기상 조건 때문이 아니라 시스템 점검/중단으로 인해 0대가 발생한 것이므로, 회귀 모델 학습 시 미운영 데이터를 제외하여 기상-수요 관계 왜곡을 방지하고, 추론/평가 단계에서는 `Functioning Day == 'No'`일 때 규칙적으로 `0`을 출력하도록 구현.
6. **음수 예측값 후처리**
   - 선형회귀 모델은 기온이 매우 낮거나 강수량이 많은 조건에서 음수 대여량을 출력할 수 있으므로 `np.clip(y_pred, 0, None)`을 적용하여 0대 미만 값을 0으로 보정하고 보정 건수를 별도로 집계.

---

## 3. 머신러닝 모델 학습 방법

두 모델을 **동일한 학습 데이터(운영일 6,936건)** 로 학습하고 **동일한 테스트 데이터(1,752건)** 로 평가했습니다.

1. **다중 선형회귀 (`LinearRegression`)**
   - 수치형 변수 9개: `StandardScaler`로 표준화
   - 범주형 변수 3개(`seasons`, `holiday`, `day_of_week`): `OneHotEncoder(drop="first", handle_unknown="ignore")`
   - 기준 모델(Baseline)로서 변수와 대여량의 선형적 관계를 학습
2. **랜덤 포레스트 회귀 (`RandomForestRegressor`)**
   - 수치형 변수 9개: 스케일 불변 특성이므로 그대로 전달(`passthrough`)
   - 범주형 변수 3개: `OneHotEncoder(handle_unknown="ignore")`
   - 주요 하이퍼파라미터: `n_estimators=200`, `max_depth=20`, `min_samples_leaf=2`, `random_state=42`
   - 다수의 의사결정나무 예측을 평균내어 비선형 시간대 패턴과 기상 상호작용을 학습

---

## 4. 실제 모델 성능 평가 수치

### 4-1. 전체 테스트 데이터 기준 (`1,752건`, 서비스 미운영=0 및 음수→0 보정 적용)

| 모델명 | MAE (평균 절대 오차) | RMSE (평균 제곱근 오차) | R² (결정계수) | 음수 예측 보정 건수 |
|---|---:|---:|---:|---:|
| 다중 선형회귀 (Linear Regression) | 272.77대 | 390.62대 | 0.5944 | 1건 |
| **랜덤 포레스트 회귀 (Random Forest)** | **238.90대** | **348.07대** | **0.6779** | **0건** |

### 4-2. [투명성 참고] 서비스 운영일 단독 테스트 기준 (`1,529건`, 순수 기상·시간 회귀 성능)

서비스 미운영 223건은 규칙으로 정확히 0을 맞추기 때문에, 모델 성능을 과장하지 않고 순수 기상·시간 예측 능력만 따로 확인한 결과도 함께 제시합니다.

| 모델명 | MAE (운영일) | RMSE (운영일) | R² (운영일) |
|---|---:|---:|---:|
| 다중 선형회귀 (Linear Regression) | 312.56대 | 418.14대 | 0.4785 |
| **랜덤 포레스트 회귀 (Random Forest)** | **273.74대** | **372.59대** | **0.5859** |

- **기본 예측 모델 선정:** 랜덤 포레스트 회귀가 전체 테스트셋과 운영일 단독 평가 모두에서 MAE·RMSE가 더 낮고 R²가 더 높아 기본 예측 모델로 선정되었습니다.

### 4-3. 수요 수준 분류 기준 (학습 데이터 운영일 6,936건 삼분위수)
- **낮음:** 0대 초과 ~ 261.0대 미만 (하위 33.3%)
- **보통:** 261.0대 이상 ~ 818.6대 미만 (중위 33.3%)
- **높음:** 818.6대 이상 (상위 33.3%)
- **미운영 / 수요 없음:** 0대 (서비스 미운영 또는 예측값 0대)

---

## 5. 실제 실행 결과 및 분석 그래프 목록 (`charts/`)

보고서에 바로 삽입할 수 있도록 고해상도 PNG(150 DPI, 한글 폰트 `Malgun Gothic` 적용) 9종이 `charts/` 폴더에 저장되어 있습니다.

1. `01_hourly_avg_rentals.png` — **시간대별 평균 대여량**: 새벽 4시 최저(132.6대), 오전 8시 출근 피크(1,015.7대), 오후 18시 최고 퇴근 피크(1,502.9대).
2. `02_seasonal_avg_rentals.png` — **계절별 평균 대여량**: 여름(1,034.1대) > 가을(819.6대) > 봄(730.0대) > 겨울(225.5대).
3. `03_temperature_vs_rentals.png` — **기온과 대여량의 관계**: 기온이 오를수록 대여량이 증가(r=0.54)하지만 33°C 이상 폭염에서는 증가세가 꺾이는 비선형성 확인.
4. `04_rainfall_vs_rentals.png` — **강수량과 대여량의 관계**: 운영일 기준 비 없음 평균 765.6대 vs 비 옴 평균 167.3대로 강수 시 약 78% 급감.
5. `05_holiday_vs_nonholiday.png` — **공휴일 vs 일반일 비교**: 일반일 평균 715.2대, 공휴일 평균 499.8대이며, 공휴일은 출근 피크 없이 오후 여가 시간대에 집중.
6. `06_correlation_heatmap.png` — **상관관계 히트맵**: 대여량과 양의 상관은 기온(0.54)·시간대(0.41)·이슬점(0.38)·일사량(0.26), 음의 상관은 습도(-0.20)·적설량(-0.14)·강수량(-0.12). 기온-이슬점 간 강한 다중공선성(r=0.91) 확인.
7. `07_model_comparison.png` — **모델 성능 비교**: MAE, RMSE, R² 3개 지표에서 랜덤 포레스트가 일관되게 우수.
8. `08_actual_vs_predicted.png` — **실제값 vs 예측값 비교**: 산점도 및 테스트 초반 7일(2018-09-19 ~ 2018-09-25) 시계열 추세에서 랜덤 포레스트가 미운영일(0대)과 출퇴근 급등락을 선형회귀보다 정밀하게 추종.
9. `09_feature_importance.png` — **랜덤 포레스트 특성 중요도**: 기온(40.18%), 시간대(29.07%), 일사량(9.16%), 습도(6.78%), 강수량(4.96%), 요일(3.67%) 순.
   - **주의:** 특성 중요도는 모델이 예측 오차를 줄이는 데 활용한 **예측 기여도**이며, 원인과 결과의 **인과관계**를 의미하지 않음.

---

## 6. 주요 소스코드와 기능별 설명

| 파일명 | 주요 역할 | 핵심 함수 / 기능 |
|---|---|---|
| `preprocessing.py` | 데이터 전처리, 입력 검증, 후처리 규칙 공통 모듈 | `load_raw_dataset()`, `preprocess_dataframe()`, `chronological_train_test_split()`, `validate_prediction_input()`, `predict_with_rules()`, `classify_demand_level()` |
| `train_model.py` | EDA 그래프 생성 및 두 회귀 모델 학습·평가 | `generate_eda_charts_and_summary()`, `build_linear_regression_pipeline()`, `build_random_forest_pipeline()`, `compute_grouped_feature_importance()`, `generate_model_charts()` |
| `analysis.ipynb` | 단계별 데이터 탐색과 모델 검증 확인용 노트북 | 코드와 실제 실행 결과·그래프를 순서대로 확인할 수 있는 주피터 노트북 |
| `app.py` | `SEOUL BIKE AI` Streamlit 웹 서비스 | 5개 메뉴(대시보드, AI 대여량 예측, 데이터 분석, AI 모델 성능 비교, 프로젝트 소개) 및 실시간 24시간 예측 곡선 |
| `tests/test_system.py` | 자동화 검증 테스트 스위트 | 전처리·시계열 분할·미운영 0 처리·음수 클리핑·예외 입력·Streamlit 5개 메뉴 UI 동작 검증 |

---

## 7. 프로젝트 구현 과정

1. **요구사항 분석 및 설계:** UCI 공개 데이터셋 확보, 데이터 유출 없는 시계열 분할 전략, 5개 메뉴 웹 UI 구조 설계.
2. **데이터 수집 및 탐색:** `SeoulBikeData.csv` 다운로드 후 인코딩(`cp1252`), 결측치(0건), 미운영일(295건, 대여량 0) 구조 확인.
3. **전처리 및 EDA 파이프라인 구축:** `preprocessing.py`와 `train_model.py`를 작성하여 6종 EDA 그래프 및 3종 모델 평가 그래프 자동 생성.
4. **모델 학습 및 평가:** 다중 선형회귀와 랜덤 포레스트를 동일 조건으로 학습·비교하고 `joblib`으로 직렬화 저장.
5. **웹 서비스(`SEOUL BIKE AI`) 제작:** 따릉이 초록색/흰색 테마의 반응형 Streamlit 대시보드 및 13개 조건 실시간 AI 예측 기능 구현.
6. **노트북 실행 및 자동화 테스트:** `analysis.ipynb` 전 셀 실행 및 `pytest` + Streamlit `AppTest`로 전체 기능 검증.

---

## 8. 테스트 결과

*(자동화 테스트 `pytest tests/test_system.py -v` 및 실제 서버 응답 점검 결과를 기반으로 기록합니다.)*

| 테스트 항목 | 검증 내용 | 결과 |
|---|---|---|
| 데이터 로드 및 전처리 | 8,760행 로드, 결측 0건, 중복 0건, 시간순 오름차순 정렬 확인 | 통과 |
| 시계열 분할 무결성 | 학습 7,008건의 최대 날짜가 테스트 1,752건의 최소 날짜보다 이전인지 확인 | 통과 |
| 산출물 생성 확인 | 모델 2종, JSON/CSV 결과 파일, PNG 그래프 9종 모두 생성 및 비어 있지 않음 확인 | 통과 |
| 서비스 미운영 규칙 | `functioning_day == 'No'` 입력 시 두 모델 모두 `0.0` 출력 확인 | 통과 |
| 음수 예측값 보정 | 극한 겨울 폭우 조건에서 선형회귀 원본 음수 예측이 최종 `0.0`으로 보정되는지 확인 | 통과 |
| 비정상 입력 예외 처리 | 습도 150%, 잘못된 계절 문자열에 `ValueError` 발생 및 이슬점>기온 조합 경고 확인 | 통과 |
| 수요 수준 분류 | 삼분위수(261.0 / 818.6) 기준 미운영/낮음/보통/높음 분류 일치 확인 | 통과 |
| Streamlit 웹 앱 UI | 5개 메뉴 전환 및 'AI 대여량 예측하기' 버튼 클릭 시 예외 없음 확인 | 통과 |
| Jupyter Notebook 실행 | `analysis.ipynb` 전체 셀 오류 없이 실행 완료 확인 | 통과 |

---

## 9. 프로젝트의 한계점과 개선 방향

### 한계점
1. **과거 데이터 기반:** 2017~2018년 데이터로 학습되어 현재의 따릉이 보유 대수 증가, 코로나19 이후 생활 패턴 변화가 반영되지 않았습니다.
2. **시계열 분할에 따른 계절 분포 편중:** 마지막 20% 테스트 기간이 가을(9월 중순~11월 말)에 집중되어 있고 학습 데이터에는 가을 초반 18일만 포함되어 있어 늦가을 구간의 일반화 오차가 일부 존재합니다.
3. **공간 정보 및 외부 요인 부재:** 서울시 전체 합계 대여량만 예측하며 개별 대여소/자치구별 수요, 미세먼지(PM2.5), 지역 축제·행사 등의 변수가 포함되지 않았습니다.
4. **시계열 자기상관 미활용:** 직전 1시간 또는 24시간 전 대여량(Lag feature)을 입력으로 쓰지 않아 단기 추세 반영에는 한계가 있습니다.

### 개선 방향
1. 서울 열린데이터광장의 **최신 다년도 따릉이 대여 이력**과 기상청 공공 API를 연동하여 2년 이상 데이터로 연도 단위 검증(예: 2023년 학습 → 2024년 테스트) 수행.
2. **Gradient Boosting 계열(XGBoost, LightGBM)** 및 시간의 주기성을 반영한 삼각함수 인코딩($\sin/\cos$ 시간 변환)을 도입해 성능 비교 확장.
3. 자치구·대여소별 공간 데이터를 추가하여 실제 재배치 우선순위를 제안하는 지도 기반 대시보드로 발전.

---

## 10. 참고한 외부 자료, 라이브러리 및 코드 작성 구분표

학문적 정직성을 지키기 위해 **외부 참고 자료·오픈소스 라이브러리 활용 영역**과 **AI 지원을 통해 새롭게 생성한 코드**를 명확히 구분합니다. (AI가 생성한 코드를 학생 본인이 단독 작성한 코드로 표기하지 않습니다.)

### 10-1. 코드 출처 및 작성 구분표

| 파일 / 구성요소 | 작성 구분 | 참고한 외부 자료 / 표준 API |
|---|---|---|
| `data/SeoulBikeData.csv` | **외부 공개 데이터셋 (원본 그대로 사용)** | UCI Machine Learning Repository (Dataset ID 560, Sathishkumar V E, Jangwoo Park, Yongyun Cho) |
| `preprocessing.py` | **AI 지원 신규 생성 코드** | pandas `read_csv`/`to_datetime`, NumPy `clip`/`where` 공식 문서 패턴 참고 |
| `train_model.py` | **AI 지원 신규 생성 코드** | scikit-learn `ColumnTransformer`/`Pipeline`/`LinearRegression`/`RandomForestRegressor`, Matplotlib/Seaborn 공식 문서 패턴 참고 |
| `app.py` | **AI 지원 신규 생성 코드** | Streamlit 위젯·폼·캐싱(`st.cache_resource`, `st.cache_data`) 공식 문서 API 참고 |
| `analysis.ipynb` | **AI 지원 신규 생성 노트북** | 본 프로젝트의 `preprocessing.py`, `train_model.py` 모듈 및 Jupyter 표준 셀 구조 활용 |
| `tests/test_system.py` | **AI 지원 신규 생성 테스트 코드** | pytest 및 Streamlit `AppTest` 공식 테스트 API 참고 |
| `docs/REPORT_GUIDE.md`, `README.md` | **AI 지원 신규 생성 문서** | 실제 실행 산출물(`results/*.json`, `models/model_metadata.json`, `charts/*.png`) 수치 기반 작성 |

### 10-2. 참고 문헌 및 오픈소스 라이브러리
- **UCI Machine Learning Repository:** *Seoul Bike Sharing Demand* (https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand)
- **관련 논문:** Sathishkumar, V. E., Park, J., & Cho, Y. (2020). Using data mining techniques for bike sharing demand prediction in metropolitan city. *Computer Communications*, 153, 353–366.
- **Python 라이브러리:** Python 3.10, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit, joblib, nbformat, nbclient, pytest.
