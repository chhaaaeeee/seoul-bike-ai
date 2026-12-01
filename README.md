# 🚲 SEOUL BIKE AI — 머신러닝 기반 서울 공공자전거 대여량 예측 시스템

> **대학교 AI 리터러시 학기말 프로젝트**  
> 실제 UCI 서울 공공자전거 대여량 데이터셋(8,760시간)을 바탕으로 기상·환경 요인과 시간당 자전거 대여량의 관계를 분석하고, scikit-learn 머신러닝 회귀 모델(다중 선형회귀 · 랜덤 포레스트 회귀)로 대여량을 예측하는 한국어 웹 서비스입니다.

> **안내 (학습용 예측 시스템):** 본 프로그램은 2017년 12월 ~ 2018년 11월 과거 공개 데이터를 학습한 학기말 프로젝트 학습용 예측 시스템이며, 현재 시점의 실시간 따릉이 운영 시스템과는 연동되어 있지 않습니다.

---

## 1. 주요 기능

1. **대시보드**: 프로젝트 소개, 전체 데이터 개수(8,760건), 평균 대여량(704.6대), 최고 수요 시간대(18시), 수집 기간, 핵심 통계 그래프 및 수요 수준 기준 표시
2. **AI 대여량 예측**: 13개 기상·환경 조건(기온, 습도, 풍속, 강수량, 적설량, 가시거리, 이슬점 온도, 일사량, 시간대, 계절, 요일, 공휴일 여부, 서비스 운영 여부) 입력 → 실제 학습된 두 모델의 예측값, 기본 모델 예상 대여량, 예상 수요 수준(낮음/보통/높음), 동일 기상 조건 0~23시 예상 대여량 곡선 출력
   - 서비스 미운영(`No`) 선택 시 0대 처리
   - 음수 예측값 발생 시 `0`으로 보정 및 안내 표시
   - 비정상 입력 범위 차단 및 기상학적 비일관 조합(예: 이슬점 온도 > 기온) 경고 안내
3. **데이터 분석 (EDA)**: 시간대, 계절, 기온, 강수량, 공휴일, 상관관계 히트맵 6종 그래프 및 한국어 해석
4. **AI 모델 성능 비교**: 다중 선형회귀 vs 랜덤 포레스트 특징 비교, MAE·RMSE·R² 비교표, 실제값 vs 예측값 그래프, 특성 중요도 그래프(인과관계가 아닌 예측 기여도 명시)
5. **프로젝트 소개**: 목적, 데이터셋 출처, 알고리즘, 기술 스택, 작동 원리, 활용 가능성 및 한계점

---

## 2. 데이터셋 출처

- **데이터셋명**: Seoul Bike Sharing Demand Dataset
- **제공처**: UCI Machine Learning Repository
- **URL**: https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand
- **저장 위치**: `data/SeoulBikeData.csv` (총 8,760행 × 14열, 2017-12-01 ~ 2018-11-30)

---

## 3. 실제 모델 성능 평가 결과 (시간순 80% 학습 / 20% 테스트)

미래 정보 유출을 방지하기 위해 시간 순서대로 **학습 80%(`2017-12-01 ~ 2018-09-18`, 7,008건 중 운영 6,936건)**와 **테스트 20%(`2018-09-19 ~ 2018-11-30`, 1,752건)**를 분리해 평가했습니다.

| 모델 | 전체 테스트 MAE (대) | 전체 테스트 RMSE (대) | 전체 테스트 R² | 운영일만 MAE (대) | 운영일만 RMSE (대) | 운영일만 R² | 음수 보정(건) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 다중 선형회귀 (Linear Regression) | 272.77 | 390.62 | 0.5944 | 312.56 | 418.14 | 0.4785 | 1 |
| **랜덤 포레스트 회귀 (Random Forest, 기본 모델)** | **238.90** | **348.07** | **0.6779** | **273.74** | **372.59** | **0.5859** | **0** |

---

## 4. 프로젝트 폴더 구조

```text
seoul-bike-ai/
├── .streamlit/
│   └── config.toml                # 따릉이 초록색/흰색 Streamlit 테마 설정
├── data/
│   └── SeoulBikeData.csv          # UCI 원본 공개 데이터셋
├── models/
│   ├── linear_regression.joblib   # 학습된 다중 선형회귀 파이프라인 (약 2KB)
│   ├── random_forest.joblib       # 학습된 랜덤 포레스트 회귀 파이프라인 (약 12.7MB)
│   └── model_metadata.json        # 기본 모델, 수요 수준 기준, 데이터 요약
├── charts/
│   ├── 01_hourly_avg_rentals.png      # 시간대별 평균 대여량
│   ├── 02_seasonal_avg_rentals.png    # 계절별 평균 대여량
│   ├── 03_temperature_vs_rentals.png  # 기온 vs 대여량
│   ├── 04_rainfall_vs_rentals.png     # 강수량 vs 대여량
│   ├── 05_holiday_vs_nonholiday.png   # 공휴일 vs 일반일 비교
│   ├── 06_correlation_heatmap.png     # 수치형 변수 상관관계 히트맵
│   ├── 07_model_comparison.png        # 선형회귀 vs 랜덤 포레스트 성능 비교
│   ├── 08_actual_vs_predicted.png     # 실제값 vs 예측값 비교
│   └── 09_feature_importance.png      # 랜덤 포레스트 특성 중요도
├── results/
│   ├── eda_summary.json           # EDA 실제 집계 수치
│   ├── metrics_summary.json       # 모델 평가 지표 및 특성 중요도 JSON
│   ├── model_comparison.csv       # 모델 성능 비교표 CSV
│   └── test_predictions.csv       # 테스트셋 실제값/예측값 상세 CSV
├── docs/
│   └── REPORT_GUIDE.md            # 대학교 학기말 프로젝트 보고서 작성 지원 자료
├── tests/
│   └── test_system.py             # 전처리·모델·예외처리·웹 앱 자동화 테스트
├── preprocessing.py               # 데이터 로드, 전처리, 검증, 예측 후처리 공통 모듈
├── train_model.py                 # 전처리, EDA 그래프 생성, 모델 학습/평가 실행 스크립트
├── analysis.ipynb                 # 데이터 분석 및 모델 학습 과정 확인용 Jupyter Notebook
├── app.py                         # SEOUL BIKE AI Streamlit 웹 서비스
├── packages.txt                   # Streamlit Community Cloud(Linux) 한글 폰트 패키지
├── requirements.txt               # 웹 서비스 배포용 필수 Python 라이브러리 목록
├── requirements-dev.txt           # 로컬 개발·노트북·테스트용 선택 패키지 목록
├── .gitignore                     # 가상환경·캐시·시크릿 제외 규칙
├── run_app.bat                    # Windows 원클릭 실행 배치 파일
└── README.md                      # 프로젝트 설명 및 실행·배포 방법
```

---

## 5. 설치 및 실행 방법

### 가장 쉬운 실행 방법 (Windows)
- 프로젝트 폴더 안의 `run_app.bat` 파일을 더블클릭하거나,
- PowerShell에서 프로젝트 폴더(`seoul-bike-ai`)로 이동한 뒤 가상환경 활성화(`Activate.ps1`) 없이 바로 실행합니다:
```powershell
cd seoul-bike-ai
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### 단계별 수동 설치 및 실행 (다른 PC에서 처음 설치할 때)

#### 1단계: 프로젝트 폴더로 이동
```powershell
cd seoul-bike-ai
```

#### 2단계: 가상환경 생성 및 패키지 설치
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
*(테스트·노트북까지 실행하려면 `requirements-dev.txt` 설치. Windows PowerShell은 기본 실행 정책 때문에 `Activate.ps1`이 차단될 수 있으므로 `.\.venv\Scripts\python.exe`를 직접 호출하는 것이 안전합니다. macOS/Linux는 `source .venv/bin/activate` 후 `pip install -r requirements.txt` 사용)*

#### 3단계: 데이터 전처리, EDA 그래프 생성 및 모델 학습 실행
```powershell
.\.venv\Scripts\python.exe train_model.py
```
- `charts/`에 9종의 PNG 그래프, `models/`에 2종의 학습 모델과 메타데이터, `results/`에 성능 평가 파일이 생성됩니다.

#### 4단계: 웹 서비스 (`SEOUL BIKE AI`) 실행
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
- 실행 후 터미널에 표시되는 주소(기본: `http://localhost:8501`)를 브라우저에서 열면 서비스를 사용할 수 있습니다.

### Streamlit Community Cloud 배포
1. 이 폴더(`seoul-bike-ai`)의 파일들을 GitHub 새 저장소(Public)에 업로드합니다. (`.venv/` 등 불필요한 파일은 `.gitignore`가 자동 제외)
2. [Streamlit Community Cloud](https://share.streamlit.io/)에서 GitHub 계정으로 로그인 후 **Create app** 클릭
3. Repository(저장소), Branch(`main`), Main file path(`app.py`) 선택
4. **Advanced settings**에서 Python 버전을 **3.10**으로 선택한 뒤 **Deploy** 클릭
   - `packages.txt`(`fonts-nanum`, `fontconfig`)가 Linux 환경에 한글 폰트를 자동 설치하며, `requirements.txt`의 고정 버전이 모델 호환성을 보장합니다.

### (선택) 자동화 테스트 실행
```powershell
pytest tests/test_system.py -v
```

### (선택) Jupyter Notebook 확인
- VS Code 또는 Jupyter Lab/Notebook에서 `analysis.ipynb`를 열어 단계별 분석 과정과 실행 결과를 확인할 수 있습니다.

---

## 6. 코드 작성 및 참고 자료 구분 안내

학문적 정직성을 위해 코드의 출처와 작성 주체를 투명하게 명시합니다.
- **새롭게 작성된(AI 지원 생성) 프로젝트 코드**: `preprocessing.py`, `train_model.py`, `app.py`, `analysis.ipynb`, `tests/test_system.py`, `docs/REPORT_GUIDE.md`
- **외부 참고 자료 및 오픈소스 라이브러리**:
  - UCI Machine Learning Repository — Seoul Bike Sharing Demand Dataset (데이터셋 원천)
  - pandas, NumPy, scikit-learn(`ColumnTransformer`, `Pipeline`, `LinearRegression`, `RandomForestRegressor`), Matplotlib, Seaborn, Streamlit, joblib 공식 문서의 표준 API 사용법
- 세부적인 코드별 구분표는 `docs/REPORT_GUIDE.md`에 정리되어 있습니다.
