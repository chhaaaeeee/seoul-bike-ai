"""
SEOUL BIKE AI - 머신러닝 기반 서울 공공자전거 대여량 예측 웹 서비스
====================================================================
[코드 출처 및 작성 구분 안내]
- 이 파일은 대학교 AI 리터러시 학기말 프로젝트를 위해 새롭게 작성된(AI 지원 생성)
  Streamlit 웹 애플리케이션 코드입니다.
- Streamlit 공식 문서의 위젯/레이아웃 API와 scikit-learn/joblib의 모델 로드 패턴을
  참고하여 제작하였습니다.
- 모든 예측 결과는 임의의 공식이 아니라 `train_model.py`로 실제 학습되어 `models/`에
  저장된 머신러닝 모델(다중 선형회귀, 랜덤 포레스트 회귀)을 통해 계산됩니다.

[실행 방법]
    streamlit run app.py
"""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from preprocessing import (  # noqa: E402
    DAY_OF_WEEK_KO,
    FUNCTIONING_KO,
    HOLIDAY_KO,
    SEASON_KO,
    classify_demand_level,
    predict_with_rules,
    validate_prediction_input,
)

# -----------------------------------------------------------------------------
# 경로 및 브랜드 색상 상수
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
CHARTS_DIR = BASE_DIR / "charts"
RESULTS_DIR = BASE_DIR / "results"

DDAREUNGI_GREEN = "#00A862"
DDAREUNGI_DARK = "#006B3E"

# 역방향 매핑 (한국어 선택 -> 모델 입력용 영문 범주)
SEASON_KO_TO_EN = {v: k for k, v in SEASON_KO.items()}
DAY_KO_TO_EN = {v: k for k, v in DAY_OF_WEEK_KO.items()}
HOLIDAY_KO_TO_EN = {v: k for k, v in HOLIDAY_KO.items()}
FUNCTIONING_KO_TO_EN = {v: k for k, v in FUNCTIONING_KO.items()}

# 페이지 기본 설정 (가장 먼저 호출되어야 함)
st.set_page_config(
    page_title="SEOUL BIKE AI | 서울 공공자전거 대여량 예측",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def configure_korean_font() -> str:
    """
    Windows / macOS / Linux(Streamlit Community Cloud) 모든 환경에서
    실시간 시간대별 예측 그래프의 한글과 마이너스 기호(-)가 깨지지 않도록 폰트를 등록합니다.
    """
    # Streamlit Community Cloud(Debian Linux)에서 packages.txt로 설치되는 나눔/노토 한글 폰트 직접 등록
    linux_font_paths = [
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        "/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansKR-Regular.ttf",
    ]
    for font_path_str in linux_font_paths:
        font_path = Path(font_path_str)
        if font_path.exists():
            try:
                font_manager.fontManager.addfont(str(font_path))
            except Exception:
                pass

    candidates_by_os = {
        "Windows": ["Malgun Gothic", "NanumGothic", "Gulim"],
        "Darwin": ["AppleGothic", "NanumGothic"],
        "Linux": ["NanumGothic", "NanumBarunGothic", "Noto Sans CJK KR", "Noto Sans KR", "DejaVu Sans"],
    }
    candidates = candidates_by_os.get(
        platform.system(),
        ["NanumGothic", "Malgun Gothic", "AppleGothic", "DejaVu Sans"],
    )
    installed = {f.name for f in font_manager.fontManager.ttflist}
    selected = "DejaVu Sans"
    for font_name in candidates:
        if font_name in installed:
            selected = font_name
            break

    plt.rcParams["font.family"] = selected
    plt.rcParams["axes.unicode_minus"] = False
    return selected


def inject_custom_css() -> None:
    """따릉이(초록색+흰색) 테마의 깔끔하고 반응형인 대시보드 CSS를 적용합니다."""
    st.markdown(
        """
        <style>
        /* 전체 배경 및 기본 타이포그래피 (Windows/macOS/Linux 한글 폰트 호환) */
        .stApp {
            background-color: #FFFFFF;
            color: #0F172A;
            font-family: "Malgun Gothic", "Apple SD Gothic Neo", "NanumGothic", "Noto Sans KR", sans-serif;
        }
        /* 상단 헤더 배너 */
        .hero-banner {
            background: linear-gradient(135deg, #00A862 0%, #007A47 100%);
            color: #FFFFFF;
            padding: 1.5rem 1.8rem;
            border-radius: 14px;
            margin-bottom: 1.4rem;
            box-shadow: 0 4px 14px rgba(0, 168, 98, 0.14);
        }
        .hero-banner h1 {
            margin: 0;
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }
        .hero-banner p {
            margin: 0.45rem 0 0 0;
            font-size: 0.96rem;
            color: #E6F9F0;
            line-height: 1.55;
        }
        /* KPI 통계 카드 */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #D9EFE4;
            border-top: 4px solid #00A862;
            border-radius: 12px;
            padding: 1.1rem 1.2rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .kpi-label {
            font-size: 0.85rem;
            color: #475569;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.8rem;
            color: #007A47;
            margin-top: 0.35rem;
        }
        /* 정보/설명 카드 */
        .info-card {
            background: #F8FCFA;
            border: 1px solid #DCEFE5;
            border-radius: 12px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 1rem;
        }
        .info-card h4 {
            margin: 0 0 0.45rem 0;
            color: #006B3E;
            font-size: 1.03rem;
            font-weight: 700;
        }
        .info-card p, .info-card li {
            color: #334155;
            font-size: 0.92rem;
            line-height: 1.6;
        }
        /* 예측 결과 강조 카드 */
        .predict-main-card {
            background: linear-gradient(135deg, #F0FDF6 0%, #FFFFFF 100%);
            border: 2px solid #00A862;
            border-radius: 14px;
            padding: 1.4rem 1.6rem;
            text-align: center;
            margin-bottom: 1rem;
        }
        .predict-number {
            font-size: 2.5rem;
            font-weight: 800;
            color: #006B3E;
            margin: 0.25rem 0;
        }
        .demand-badge {
            display: inline-block;
            padding: 0.3rem 0.85rem;
            border-radius: 999px;
            color: #FFFFFF;
            font-weight: 700;
            font-size: 0.9rem;
            margin-top: 0.35rem;
        }
        /* 주의 안내 박스 */
        .notice-box {
            background: #FFFBEB;
            border-left: 4px solid #D97706;
            padding: 0.85rem 1.1rem;
            border-radius: 0 10px 10px 0;
            font-size: 0.88rem;
            color: #78350F;
            margin: 0.8rem 0;
        }
        /* 사이드바 브랜드 영역 */
        .sidebar-brand {
            background: #00A862;
            color: #FFFFFF;
            padding: 1rem 1.1rem;
            border-radius: 12px;
            margin-bottom: 1rem;
        }
        .sidebar-brand h2 {
            margin: 0;
            font-size: 1.25rem;
            font-weight: 800;
            color: #FFFFFF;
        }
        .sidebar-brand p {
            margin: 0.25rem 0 0 0;
            font-size: 0.8rem;
            color: #E6F9F0;
        }
        /* 모바일 대응 여백 조정 */
        @media (max-width: 768px) {
            .hero-banner {
                padding: 1.1rem 1.2rem;
            }
            .hero-banner h1 {
                font-size: 1.35rem;
            }
            .kpi-value {
                font-size: 1.35rem;
            }
            .predict-number {
                font-size: 2rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _retrain_models_in_memory() -> tuple[Any, Any]:
    """
    클라우드 배포 환경의 Python/scikit-learn 버전이 로컬과 달라 joblib 역직렬화가
    실패하는 경우, 원본 UCI 데이터셋으로 동일한 파이프라인(random_state=42)을
    즉시 재학습하여 호환성을 보장합니다.
    """
    from preprocessing import (
        MODEL_FEATURES,
        TARGET_COLUMN,
        chronological_train_test_split,
        load_raw_dataset,
        preprocess_dataframe,
    )
    from train_model import build_linear_regression_pipeline, build_random_forest_pipeline

    raw_df = load_raw_dataset(BASE_DIR / "data" / "SeoulBikeData.csv")
    df, _ = preprocess_dataframe(raw_df)
    train_df, _ = chronological_train_test_split(df, train_ratio=0.8)
    train_op = train_df[train_df["functioning_day"] == "Yes"]
    X_train = train_op[MODEL_FEATURES]
    y_train = train_op[TARGET_COLUMN].to_numpy()

    lr_model = build_linear_regression_pipeline()
    lr_model.fit(X_train, y_train)

    rf_model = build_random_forest_pipeline()
    rf_model.named_steps["regressor"].n_jobs = 1
    rf_model.fit(X_train, y_train)
    return lr_model, rf_model


@st.cache_resource(show_spinner="학습된 머신러닝 모델을 불러오는 중...")
def load_trained_models() -> tuple[Any, Any]:
    """
    models/ 폴더에 저장된 실제 학습 완료 모델 2종을 로드하여 캐싱합니다.
    클라우드 배포 환경(제한된 RAM/CPU)에서 추론 시 불필요한 워커 스레드 생성과
    메모리 급증을 막기 위해 랜덤 포레스트 추론 스레드 수를 1로 고정합니다.
    Python/scikit-learn 버전 차이로 joblib 로드에 실패하면 원본 데이터로 자동 재학습합니다.
    """
    lr_path = MODELS_DIR / "linear_regression.joblib"
    rf_path = MODELS_DIR / "random_forest.joblib"
    if lr_path.exists() and rf_path.exists():
        try:
            lr_model = joblib.load(lr_path)
            rf_model = joblib.load(rf_path)
            if hasattr(rf_model, "named_steps") and "regressor" in rf_model.named_steps:
                rf_model.named_steps["regressor"].n_jobs = 1
            return lr_model, rf_model
        except Exception:
            pass

    return _retrain_models_in_memory()


@st.cache_data(show_spinner=False)
def load_json_artifact(path: Path) -> dict[str, Any]:
    """결과 및 메타데이터 JSON 파일을 불러옵니다."""
    if not path.exists():
        raise FileNotFoundError(f"필수 결과 파일이 없습니다: {path}. `python train_model.py`를 먼저 실행해 주세요.")
    return json.loads(path.read_text(encoding="utf-8"))


def plot_hourly_prediction_curve(
    base_input: dict[str, Any],
    lr_model: Any,
    rf_model: Any,
    best_model_key: str,
) -> plt.Figure:
    """
    사용자가 입력한 동일한 기상/요일/계절 조건에서 0시~23시까지 시간대별 예상 대여량을
    실제 학습된 모델로 계산하여 그래프로 그립니다.
    """
    selected_font = configure_korean_font()
    plt.rcParams["font.family"] = selected_font
    plt.rcParams["axes.unicode_minus"] = False
    hours = list(range(24))
    rows = []
    for h in hours:
        row = dict(base_input)
        row["hour"] = h
        rows.append(row)

    df_24h = pd.DataFrame(rows)
    func_series = df_24h["functioning_day"]

    lr_24h, _, _ = predict_with_rules(lr_model, df_24h, func_series)
    rf_24h, _, _ = predict_with_rules(rf_model, df_24h, func_series)
    best_24h = rf_24h if best_model_key == "random_forest" else lr_24h
    selected_hour = int(base_input["hour"])

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.plot(
        hours,
        rf_24h,
        marker="o",
        linewidth=2.4,
        color=DDAREUNGI_GREEN,
        label="랜덤 포레스트 예측 (기본 모델)" if best_model_key == "random_forest" else "랜덤 포레스트 예측",
    )
    ax.plot(
        hours,
        lr_24h,
        marker="s",
        linewidth=1.7,
        linestyle="--",
        color="#64748B",
        alpha=0.85,
        label="다중 선형회귀 예측",
    )
    ax.fill_between(hours, best_24h, color=DDAREUNGI_GREEN, alpha=0.1)

    # 사용자가 현재 선택한 시간대 강조 표시
    selected_val = float(best_24h[selected_hour])
    ax.axvline(selected_hour, color="#D97706", linestyle=":", linewidth=1.6, alpha=0.9)
    ax.scatter([selected_hour], [selected_val], color="#D97706", s=95, zorder=5, label=f"선택 시간대 ({selected_hour}시)")
    ax.annotate(
        f"{selected_hour}시: {selected_val:,.0f}대",
        xy=(selected_hour, selected_val),
        xytext=(min(selected_hour + 1.0, 18.5), selected_val + max(float(best_24h.max()) * 0.08, 25)),
        fontsize=10,
        fontweight="bold",
        color="#B45309",
    )

    ax.set_title("동일 기상 조건에서의 시간대별 예상 대여량 비교 (0시 ~ 23시 · 가상 조건)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("시간대 (시)", fontsize=10.5)
    ax.set_ylabel("예상 대여량 (대/시간)", fontsize=10.5)
    ax.set_xticks(hours)
    ymax = max(float(rf_24h.max()), float(lr_24h.max()), 100.0)
    ax.set_ylim(0, ymax * 1.22)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    return fig


# =============================================================================
# 메뉴 1. 대시보드
# =============================================================================
def render_dashboard(metadata: dict[str, Any], eda: dict[str, Any], metrics: dict[str, Any]) -> None:
    audit = metadata["audit_info"]
    best_m = metrics["metrics_full_test"][metadata["best_model_key"]]

    st.markdown(
        """
        <div class="hero-banner">
            <h1>🚲 SEOUL BIKE AI — 서울 공공자전거 대여량 예측 대시보드</h1>
            <p>
                UCI Machine Learning Repository의 실제 서울 공공자전거(따릉이) 시간별 대여량 데이터를 학습한
                머신러닝 회귀 모델(다중 선형회귀 · 랜덤 포레스트)을 통해 기상 및 환경 요인에 따른 시간당 대여량을 분석·예측합니다.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="notice-box">
            <strong>학습용 시스템 안내:</strong> 본 서비스는 2017년 12월 ~ 2018년 11월 과거 공개 데이터를 기반으로 학습된
            대학교 AI 리터러시 학기말 프로젝트용 예측 시스템이며, 현재 시점의 실시간 따릉이 운영 시스템과는 연동되어 있지 않습니다.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 주요 KPI 카드 4개
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">전체 데이터 개수</div>
                <div class="kpi-value">{audit['total_rows']:,}건</div>
                <div class="kpi-sub">운영 {audit['functioning_yes_count']:,}건 · 미운영 {audit['functioning_no_count']:,}건</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">평균 시간당 대여량</div>
                <div class="kpi-value">{eda['overall_mean_rentals']:,.1f}대</div>
                <div class="kpi-sub">최대 {eda['overall_max_rentals']:,}대 · 운영일 평균 {eda['operating_mean_rentals']:,.1f}대</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">최고 수요 시간대</div>
                <div class="kpi-value">{eda['peak_hour']}시</div>
                <div class="kpi-sub">평균 {eda['peak_hour_avg']:,.1f}대/시간 (오후 최고 피크)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">데이터 수집 기간</div>
                <div class="kpi-value" style="font-size:1.25rem; padding-top:0.2rem;">{audit['date_min']}<br>~ {audit['date_max']}</div>
                <div class="kpi-sub">365일 × 24시간 (결측치 {audit['missing_values_total']}건)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # 주요 통계 그래프 2종
    st.subheader("📊 핵심 통계 요약 그래프")
    col_left, col_right = st.columns(2)
    with col_left:
        st.image(
            str(CHARTS_DIR / "01_hourly_avg_rentals.png"),
            caption="시간대별 평균 자전거 대여량 — 오전 8시와 오후 18시 무렵에 뚜렷한 쌍봉 패턴이 관찰됩니다.",
            width="stretch",
        )
    with col_right:
        st.image(
            str(CHARTS_DIR / "02_seasonal_avg_rentals.png"),
            caption="계절별 평균 자전거 대여량 — 여름과 가을의 이용량이 가장 높고, 추운 겨울에 급감합니다.",
            width="stretch",
        )

    # 프로젝트 핵심 요약 카드
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            f"""
            <div class="info-card">
                <h4>🤖 기본 예측 모델 성능 요약 ({metadata['best_model_label_ko']})</h4>
                <ul>
                    <li><strong>평가 방식:</strong> 시간 순서 기준 학습 80% ({metrics['split_info']['train_total_rows']:,}건) / 테스트 20% ({metrics['split_info']['test_total_rows']:,}건)</li>
                    <li><strong>MAE (평균 절대 오차):</strong> {best_m['mae']:,.2f}대</li>
                    <li><strong>RMSE (평균 제곱근 오차):</strong> {best_m['rmse']:,.2f}대</li>
                    <li><strong>R² (결정계수):</strong> {best_m['r2']:.4f}</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_b:
        th = metadata["demand_thresholds"]
        st.markdown(
            f"""
            <div class="info-card">
                <h4>🧭 수요 수준 판정 기준 (실제 데이터 분포 기반)</h4>
                <ul>
                    <li><strong>산출 근거:</strong> {th['basis']}</li>
                    <li><strong>낮음:</strong> 0대 초과 ~ {th['low_max']:,.1f}대 미만</li>
                    <li><strong>보통:</strong> {th['low_max']:,.1f}대 이상 ~ {th['high_min']:,.1f}대 미만</li>
                    <li><strong>높음:</strong> {th['high_min']:,.1f}대 이상</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =============================================================================
# 메뉴 2. AI 대여량 예측
# =============================================================================
def render_prediction(
    lr_model: Any,
    rf_model: Any,
    metadata: dict[str, Any],
) -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>🤖 AI 시간당 자전거 대여량 예측</h1>
            <p>
                기상 조건과 시간·환경 조건을 입력하고 <strong>'AI 대여량 예측하기'</strong> 버튼을 누르면,
                실제 학습된 머신러닝 모델(다중 선형회귀 · 랜덤 포레스트)이 예상 대여량과 시간대별 추세를 계산합니다.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 빠른 시나리오 예시 버튼 (사용자가 원하면 클릭 한 번으로 현실적인 기상 조합 테스트 가능)
    st.markdown("##### ⚡ 빠른 조건 예시 불러오기 (선택 사항)")
    p1, p2, p3, p4 = st.columns(4)
    presets: dict[str, dict[str, Any]] = {
        "spring_commute": {
            "temperature": 18.5,
            "humidity": 48.0,
            "wind_speed": 1.8,
            "rainfall": 0.0,
            "snowfall": 0.0,
            "visibility": 1850.0,
            "dew_point_temperature": 7.2,
            "solar_radiation": 0.85,
            "hour": 18,
            "seasons_ko": "봄",
            "day_ko": "수요일",
            "holiday_ko": "평일/일반일 (비공휴일)",
            "functioning_ko": "운영함",
        },
        "rainy_summer": {
            "temperature": 25.0,
            "humidity": 88.0,
            "wind_speed": 2.6,
            "rainfall": 8.5,
            "snowfall": 0.0,
            "visibility": 650.0,
            "dew_point_temperature": 22.8,
            "solar_radiation": 0.12,
            "hour": 15,
            "seasons_ko": "여름",
            "day_ko": "토요일",
            "holiday_ko": "평일/일반일 (비공휴일)",
            "functioning_ko": "운영함",
        },
        "cold_winter": {
            "temperature": -6.5,
            "humidity": 42.0,
            "wind_speed": 2.9,
            "rainfall": 0.0,
            "snowfall": 1.5,
            "visibility": 1600.0,
            "dew_point_temperature": -17.0,
            "solar_radiation": 0.0,
            "hour": 7,
            "seasons_ko": "겨울",
            "day_ko": "월요일",
            "holiday_ko": "평일/일반일 (비공휴일)",
            "functioning_ko": "운영함",
        },
        "non_functioning": {
            "temperature": 16.0,
            "humidity": 52.0,
            "wind_speed": 1.5,
            "rainfall": 0.0,
            "snowfall": 0.0,
            "visibility": 1900.0,
            "dew_point_temperature": 6.0,
            "solar_radiation": 1.1,
            "hour": 14,
            "seasons_ko": "가을",
            "day_ko": "목요일",
            "holiday_ko": "평일/일반일 (비공휴일)",
            "functioning_ko": "미운영 (점검/중단)",
        },
    }

    if "pred_defaults" not in st.session_state:
        st.session_state["pred_defaults"] = presets["spring_commute"]

    if p1.button("🌸 맑은 봄 퇴근길", width="stretch"):
        st.session_state["pred_defaults"] = presets["spring_commute"]
    if p2.button("🌧️ 비 오는 여름 오후", width="stretch"):
        st.session_state["pred_defaults"] = presets["rainy_summer"]
    if p3.button("❄️ 추운 겨울 아침", width="stretch"):
        st.session_state["pred_defaults"] = presets["cold_winter"]
    if p4.button("🚫 서비스 미운영일", width="stretch"):
        st.session_state["pred_defaults"] = presets["non_functioning"]

    defaults = st.session_state["pred_defaults"]

    # 입력 폼
    with st.form("bike_prediction_form"):
        st.markdown("#### 1️⃣ 기상 조건 입력")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            temperature = st.slider(
                "기온 (°C)",
                min_value=-20.0,
                max_value=40.0,
                value=float(defaults["temperature"]),
                step=0.5,
                help="데이터셋 관측 범위: -17.8°C ~ 39.4°C",
            )
            dew_point_temperature = st.number_input(
                "이슬점 온도 (°C)",
                min_value=-35.0,
                max_value=30.0,
                value=float(defaults["dew_point_temperature"]),
                step=0.5,
                help="일반적으로 기온 이하의 값을 가집니다.",
            )
        with col2:
            humidity = st.slider(
                "습도 (%)",
                min_value=0,
                max_value=100,
                value=int(defaults["humidity"]),
                step=1,
            )
            solar_radiation = st.number_input(
                "일사량 (MJ/m²)",
                min_value=0.0,
                max_value=4.0,
                value=float(defaults["solar_radiation"]),
                step=0.05,
                format="%.2f",
                help="야간에는 0.0, 맑은 낮에는 1.0~3.5 수준입니다.",
            )
        with col3:
            wind_speed = st.slider(
                "풍속 (m/s)",
                min_value=0.0,
                max_value=15.0,
                value=float(defaults["wind_speed"]),
                step=0.1,
            )
            visibility = st.slider(
                "가시거리 (10m 단위)",
                min_value=0,
                max_value=2000,
                value=int(defaults["visibility"]),
                step=50,
                help="2000은 약 20km(매우 맑음)를 의미합니다.",
            )
        with col4:
            rainfall = st.number_input(
                "강수량 (mm/시간)",
                min_value=0.0,
                max_value=50.0,
                value=float(defaults["rainfall"]),
                step=0.5,
                format="%.1f",
            )
            snowfall = st.number_input(
                "적설량 (cm)",
                min_value=0.0,
                max_value=20.0,
                value=float(defaults["snowfall"]),
                step=0.1,
                format="%.1f",
            )

        st.markdown("#### 2️⃣ 시간 및 운영 환경 입력")
        e1, e2, e3, e4, e5 = st.columns(5)
        with e1:
            hour = st.slider("시간대 (0~23시)", min_value=0, max_value=23, value=int(defaults["hour"]), step=1)
        with e2:
            season_options = list(SEASON_KO.values())
            season_ko = st.selectbox(
                "계절",
                options=season_options,
                index=season_options.index(defaults["seasons_ko"]),
            )
        with e3:
            day_options = list(DAY_OF_WEEK_KO.values())
            day_ko = st.selectbox(
                "요일",
                options=day_options,
                index=day_options.index(defaults["day_ko"]),
            )
        with e4:
            holiday_options = list(HOLIDAY_KO.values())
            holiday_ko = st.selectbox(
                "공휴일 여부",
                options=holiday_options,
                index=holiday_options.index(defaults["holiday_ko"]),
            )
        with e5:
            func_options = list(FUNCTIONING_KO.values())
            functioning_ko = st.selectbox(
                "서비스 운영 여부",
                options=func_options,
                index=func_options.index(defaults["functioning_ko"]),
            )

        submitted = st.form_submit_button("🚲 AI 대여량 예측하기", type="primary", width="stretch")

    # 버튼 클릭 시 (또는 초기 1회 결과 미표시 상태 안내)
    if not submitted:
        st.info("위 조건을 설정한 뒤 **'🚲 AI 대여량 예측하기'** 버튼을 클릭하면 실제 학습된 모델의 예측 결과가 표시됩니다.")
        return

    raw_input = {
        "hour": hour,
        "temperature": temperature,
        "humidity": humidity,
        "wind_speed": wind_speed,
        "visibility": visibility,
        "dew_point_temperature": dew_point_temperature,
        "solar_radiation": solar_radiation,
        "rainfall": rainfall,
        "snowfall": snowfall,
        "seasons": SEASON_KO_TO_EN[season_ko],
        "holiday": HOLIDAY_KO_TO_EN[holiday_ko],
        "day_of_week": DAY_KO_TO_EN[day_ko],
        "functioning_day": FUNCTIONING_KO_TO_EN[functioning_ko],
    }

    # 입력값 검증 및 예외 처리
    try:
        cleaned_input, input_warnings = validate_prediction_input(raw_input)
    except ValueError as err:
        st.error(f"입력값 검증 오류가 발생했습니다:\n\n{err}")
        return

    for warn_msg in input_warnings:
        st.warning(f"⚠️ 기상 조건 확인 안내: {warn_msg}")

    input_df = pd.DataFrame([cleaned_input])
    func_series = input_df["functioning_day"]

    # 두 실제 모델로 예측 수행
    lr_final, lr_raw, _ = predict_with_rules(lr_model, input_df, func_series)
    rf_final, rf_raw, _ = predict_with_rules(rf_model, input_df, func_series)

    lr_pred_val = float(lr_final[0])
    rf_pred_val = float(rf_final[0])
    lr_raw_val = float(lr_raw[0])
    rf_raw_val = float(rf_raw[0])

    best_key = metadata["best_model_key"]
    best_pred_val = rf_pred_val if best_key == "random_forest" else lr_pred_val

    th = metadata["demand_thresholds"]
    demand_info = classify_demand_level(
        predicted_count=best_pred_val,
        low_threshold=float(th["low_max"]),
        high_threshold=float(th["high_min"]),
    )

    st.markdown("---")
    st.subheader("📈 머신러닝 예측 결과")

    if cleaned_input["functioning_day"] == "No":
        st.warning(
            "🚫 **서비스 미운영(점검/중단) 조건**이 선택되었습니다. "
            "실제 데이터셋에서도 미운영 시간대 대여량은 전량 0대이므로, 규칙에 따라 예상 대여량을 **0대**로 처리합니다."
        )

    # 메인 결과 카드
    st.markdown(
        f"""
        <div class="predict-main-card">
            <div style="font-size:0.95rem; color:#475569; font-weight:600;">
                예상 시간당 자전거 대여량 (기본 모델: {metadata['best_model_label_ko']})
            </div>
            <div class="predict-number">{best_pred_val:,.0f} 대 / 시간</div>
            <span class="demand-badge" style="background-color:{demand_info['badge_color']};">
                예상 수요 수준: {demand_info['level']}
            </span>
            <p style="margin:0.7rem 0 0 0; font-size:0.88rem; color:#334155;">
                {demand_info['description']}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 모델별 상세 예측값 비교 카드
    m1, m2, m3 = st.columns(3)
    with m1:
        lr_note = (
            f"원본 예측 {lr_raw_val:,.1f}대 → 음수 0 보정 적용"
            if (cleaned_input["functioning_day"] == "Yes" and lr_raw_val < 0)
            else "다중 선형회귀 모델 출력"
        )
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">다중 선형회귀 예측값</div>
                <div class="kpi-value">{lr_pred_val:,.1f}대</div>
                <div class="kpi-sub">{lr_note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        rf_note = (
            f"원본 예측 {rf_raw_val:,.1f}대 → 음수 0 보정 적용"
            if (cleaned_input["functioning_day"] == "Yes" and rf_raw_val < 0)
            else "랜덤 포레스트 회귀 출력 (기본 모델)"
        )
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">랜덤 포레스트 예측값</div>
                <div class="kpi-value">{rf_pred_val:,.1f}대</div>
                <div class="kpi-sub">{rf_note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">수요 수준 분류 기준</div>
                <div class="kpi-value" style="font-size:1.1rem; padding-top:0.2rem;">
                    낮음 &lt; {th['low_max']:,.0f}대<br>
                    보통 {th['low_max']:,.0f}~{th['high_min']:,.0f}대<br>
                    높음 ≥ {th['high_min']:,.0f}대
                </div>
                <div class="kpi-sub">학습 운영일 삼분위수(33.3% / 66.7%)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # 동일 기상 조건에서 시간대별 예상 대여량 그래프
    st.markdown("#### ⏰ 동일 기상 조건에서의 시간대별 예상 대여량 비교 (가상 조건)")
    st.markdown(
        """
        <div class="notice-box">
            <strong>해석 시 유의사항 (가상 조건 비교 안내):</strong>
            아래 그래프는 현재 입력하신 기온·습도·일사량·강수량 등의 <strong>기상 조건을 동일하게 고정한 채 시간대(0~23시)만 변경</strong>하여
            모델의 예측값을 비교한 가상 시뮬레이션입니다. 실제 하루 동안 시시각각 변하는 기상 흐름을 반영한
            <strong>일일 기상 예보가 아니므로</strong> 시간대별 경향을 비교하는 참고 자료로 활용해 주세요.
        </div>
        """,
        unsafe_allow_html=True,
    )
    fig_24h = plot_hourly_prediction_curve(cleaned_input, lr_model, rf_model, best_key)
    st.pyplot(fig_24h, width="stretch")
    plt.close(fig_24h)
    st.caption(
        "※ 다중 선형회귀는 시간대 값에 따라 직선적으로 변하는 반면, 랜덤 포레스트는 과거 데이터에서 학습한 "
        "오전 8시·오후 18시 무렵의 피크 등 비선형 패턴을 반영합니다."
    )


# =============================================================================
# 메뉴 3. 데이터 분석 (EDA)
# =============================================================================
def render_eda(eda: dict[str, Any]) -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>📊 탐색적 데이터 분석 (EDA)</h1>
            <p>
                실제 UCI 서울 공공자전거 대여량 데이터(8,760시간)를 시각화하여
                시간대, 계절, 기온, 강수량, 공휴일 여부, 변수 간 상관관계를 분석했습니다.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(["⏰ 시간·계절 패턴", "🌦️ 기상 요인 (기온·강수량)", "📅 공휴일 & 상관관계"])

    with tab1:
        st.subheader("1. 시간대별 평균 자전거 대여량")
        st.image(str(CHARTS_DIR / "01_hourly_avg_rentals.png"), width="stretch")
        st.markdown(
            f"""
            <div class="info-card">
                <h4>그래프 해석</h4>
                <p>
                    새벽 {eda['low_hour']}시에 평균 <strong>{eda['low_hour_avg']:,.1f}대</strong>로 가장 낮은 수준을 보이는 반면,
                    오전 8시 무렵에 1차 피크가 나타나고 오후 <strong>{eda['peak_hour']}시</strong>에
                    평균 <strong>{eda['peak_hour_avg']:,.1f}대</strong>로 하루 중 최대치를 기록합니다.
                    이러한 시간대 분포는 서울 공공자전거가 여가 목적뿐만 아니라 출퇴근·통학 등 일상적인 이동 수단으로
                    활용되었을 가능성을 시사합니다.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("2. 계절별 평균 자전거 대여량")
        st.image(str(CHARTS_DIR / "02_seasonal_avg_rentals.png"), width="stretch")
        s = eda["seasonal_avg"]
        st.markdown(
            f"""
            <div class="info-card">
                <h4>그래프 해석</h4>
                <p>
                    계절별 시간당 평균 대여량은 <strong>여름({s['Summer']:,.1f}대)</strong> &gt;
                    <strong>가을({s['Autumn']:,.1f}대)</strong> &gt; <strong>봄({s['Spring']:,.1f}대)</strong> &gt;
                    <strong>겨울({s['Winter']:,.1f}대)</strong> 순으로 관찰됩니다.
                    특히 겨울철은 여름철 대비 대여량이 약 5분의 1 수준으로 크게 낮아,
                    계절과 기온 조건이 자전거 대여량 변화와 밀접하게 연관되어 있을 가능성이 큽니다.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab2:
        st.subheader("3. 기온과 자전거 대여량의 관계")
        st.image(str(CHARTS_DIR / "03_temperature_vs_rentals.png"), width="stretch")
        st.markdown(
            f"""
            <div class="info-card">
                <h4>그래프 해석</h4>
                <p>
                    기온과 대여량의 피어슨 상관계수는 <strong>r = {eda['target_correlations']['temperature']:.2f}</strong>로
                    수치형 기상 변수 중 가장 뚜렷한 양의 상관관계를 보입니다.
                    약 25~30°C 부근까지는 기온이 높아질수록 평균 대여량도 함께 증가하는 경향을 보이지만,
                    33°C를 넘는 폭염 구간에서는 증가세가 완만해지거나 낮아지는 비선형 패턴이 관찰됩니다.
                    다만 상관관계만으로 기온을 대여량 변화의 단독 원인으로 단정할 수는 없으며,
                    계절·일사량·시간대 등 여러 요인이 복합적으로 작용했을 가능성이 있습니다.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("4. 강수량과 자전거 대여량의 관계")
        st.image(str(CHARTS_DIR / "04_rainfall_vs_rentals.png"), width="stretch")
        st.markdown(
            f"""
            <div class="info-card">
                <h4>그래프 해석</h4>
                <p>
                    서비스 운영 시간 기준으로 강수가 없는 시간의 평균 대여량은 <strong>{eda['rain_no_avg']:,.1f}대</strong>인 반면,
                    강수가 관측된 시간의 평균 대여량은 <strong>{eda['rain_yes_avg']:,.1f}대</strong>로 큰 폭으로 낮게 나타납니다.
                    특히 시간당 1mm를 초과하는 강수 구간에서는 대여량이 더욱 낮아지는 경향이 관찰되어,
                    강수 조건이 자전거 이용 감소와 강하게 연관되어 있을 가능성을 추론할 수 있습니다.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab3:
        st.subheader("5. 공휴일과 일반적인 날의 평균 대여량 비교")
        st.image(str(CHARTS_DIR / "05_holiday_vs_nonholiday.png"), width="stretch")
        h = eda["holiday_avg"]
        st.markdown(
            f"""
            <div class="info-card">
                <h4>그래프 해석</h4>
                <p>
                    일반적인 날(비공휴일)의 평균 대여량은 <strong>{h['No Holiday']:,.1f}대</strong>,
                    공휴일의 평균 대여량은 <strong>{h['Holiday']:,.1f}대</strong>로 집계됩니다.
                    오른쪽 시간대별 곡선을 보면 일반일은 오전 8시와 오후 18시 무렵에 뚜렷한 피크가 나타나는 반면,
                    공휴일은 오전 피크가 약해지고 오후 시간대(13~18시)에 완만하게 집중되는 차이를 보입니다.
                    이러한 패턴 차이는 일반일에는 통근·통학 수요가, 공휴일에는 오후 시간대 여가·이동 수요가
                    상대적으로 높은 비중을 차지했을 가능성을 시사합니다.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("6. 주요 수치형 변수 간 상관관계 히트맵")
        st.image(str(CHARTS_DIR / "06_correlation_heatmap.png"), width="stretch")
        st.markdown(
            f"""
            <div class="info-card">
                <h4>그래프 해석</h4>
                <p>
                    대여량과 양(+)의 상관관계가 큰 변수는 <strong>기온(r={eda['target_correlations']['temperature']:.2f})</strong>,
                    <strong>시간대(r={eda['target_correlations']['hour']:.2f})</strong>,
                    <strong>이슬점 온도(r={eda['target_correlations']['dew_point_temperature']:.2f})</strong>,
                    <strong>일사량(r={eda['target_correlations']['solar_radiation']:.2f})</strong>입니다.
                    반면 <strong>습도(r={eda['target_correlations']['humidity']:.2f})</strong>,
                    <strong>적설량(r={eda['target_correlations']['snowfall']:.2f})</strong>,
                    <strong>강수량(r={eda['target_correlations']['rainfall']:.2f})</strong>은 음(-)의 상관관계를 보입니다.
                    또한 기온과 이슬점 온도는 <strong>r={eda['temp_dewpoint_correlation']:.2f}</strong>로 매우 높은 다중공선성을 가집니다.
                    상관계수는 두 변수가 함께 변하는 선형적 연관성을 나타낼 뿐 직접적인 인과관계를 증명하지 않으므로 해석에 유의해야 합니다.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =============================================================================
# 메뉴 4. AI 모델 성능 비교
# =============================================================================
def render_model_comparison(metrics: dict[str, Any], metadata: dict[str, Any]) -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>📐 AI 모델 성능 비교 및 분석</h1>
            <p>
                동일한 시계열 분할(학습 80% / 테스트 20%) 데이터로 학습·평가한
                <strong>다중 선형회귀</strong>와 <strong>랜덤 포레스트 회귀</strong>의 실제 성능 결과를 비교합니다.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 두 알고리즘 특징 비교
    st.subheader("1. 두 머신러닝 회귀 모델의 특징")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="info-card">
                <h4>📏 다중 선형회귀 (Linear Regression)</h4>
                <ul>
                    <li>입력 변수들의 <strong>선형 결합(직선 식)</strong>으로 자전거 대여량을 예측합니다.</li>
                    <li>구조가 단순하고 학습 속도가 매우 빠르며, 계수를 해석하기 쉽습니다.</li>
                    <li><strong>한계:</strong> 오전 8시·오후 18시처럼 비선형적으로 오르내리는 시간대 패턴이나,
                        변수 간 복합 상호작용(예: 주말 × 시간대)을 충분히 표현하기 어렵고 음수 예측값이 발생할 수 있습니다.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="info-card">
                <h4>🌲 랜덤 포레스트 회귀 (Random Forest Regressor)</h4>
                <ul>
                    <li>200개의 의사결정나무(Decision Tree)를 무작위 샘플링으로 학습하고 예측값을 평균내는 <strong>앙상블 모델</strong>입니다.</li>
                    <li>시간대별 쌍봉 패턴, 폭염·강수 시 급감 같은 <strong>비선형 관계와 변수 간 상호작용</strong>을 효과적으로 포착합니다.</li>
                    <li><strong>한계:</strong> 선형회귀보다 모델 용량이 크고, 학습 데이터에 없던 새로운 추세(외삽)에는 취약할 수 있습니다.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 실제 성능 비교표
    st.subheader("2. 실제 테스트 데이터 성능 비교표 (MAE · RMSE · R²)")
    split = metrics["split_info"]
    m_full = metrics["metrics_full_test"]
    m_op = metrics["metrics_operating_only_test"]
    neg_info = metrics["negative_clipping_info"]

    st.caption(
        f"평가 분할: 시간순 학습 80% ({split['train_period']}, {split['train_total_rows']:,}건 중 운영 {split['train_operating_rows']:,}건 학습) → "
        f"테스트 20% ({split['test_period']}, 전체 {split['test_total_rows']:,}건 / 운영 {split['test_operating_rows']:,}건 · 미운영 {split['test_non_operating_rows']:,}건)"
    )

    comp_df = pd.DataFrame(
        [
            {
                "모델명": "다중 선형회귀 (Linear Regression)",
                "전체 테스트 MAE (대)": m_full["linear_regression"]["mae"],
                "전체 테스트 RMSE (대)": m_full["linear_regression"]["rmse"],
                "전체 테스트 R²": m_full["linear_regression"]["r2"],
                "운영일만 MAE (대)": m_op["linear_regression"]["mae"],
                "운영일만 RMSE (대)": m_op["linear_regression"]["rmse"],
                "운영일만 R²": m_op["linear_regression"]["r2"],
                "음수→0 보정(건)": neg_info["linear_regression_clipped_count"],
            },
            {
                "모델명": "랜덤 포레스트 회귀 (Random Forest)",
                "전체 테스트 MAE (대)": m_full["random_forest"]["mae"],
                "전체 테스트 RMSE (대)": m_full["random_forest"]["rmse"],
                "전체 테스트 R²": m_full["random_forest"]["r2"],
                "운영일만 MAE (대)": m_op["random_forest"]["mae"],
                "운영일만 RMSE (대)": m_op["random_forest"]["rmse"],
                "운영일만 R²": m_op["random_forest"]["r2"],
                "음수→0 보정(건)": neg_info["random_forest_clipped_count"],
            },
        ]
    )
    st.dataframe(comp_df, width="stretch", hide_index=True)

    st.info(
        f"✅ **기본 예측 모델 선정:** **{metadata['best_model_label_ko']}**가 "
        f"MAE({m_full[metadata['best_model_key']]['mae']:,.2f}대), "
        f"RMSE({m_full[metadata['best_model_key']]['rmse']:,.2f}대), "
        f"R²({m_full[metadata['best_model_key']]['r2']:.4f}) 모든 지표에서 더 우수한 성능을 기록하여 기본 예측 모델로 채택되었습니다. "
        f"(다중 선형회귀는 테스트셋 운영일 중 **{neg_info['linear_regression_clipped_count']}건**에서 음수를 예측하여 0으로 보정했습니다.)"
    )

    # 그래프 7 & 8
    st.subheader("3. 모델 성능 비교 및 실제값 vs 예측값 그래프")
    st.image(str(CHARTS_DIR / "07_model_comparison.png"), width="stretch")
    st.image(str(CHARTS_DIR / "08_actual_vs_predicted.png"), width="stretch")

    # 그래프 9: 특성 중요도
    st.subheader("4. 랜덤 포레스트 특성 중요도")
    st.image(str(CHARTS_DIR / "09_feature_importance.png"), width="stretch")
    st.markdown(
        """
        <div class="notice-box">
            <strong>해석 시 필수 주의사항 (인과관계 vs 예측 기여도):</strong>
            랜덤 포레스트의 특성 중요도는 모델이 대여량 예측 오차를 줄이는 과정에서 각 변수를 얼마나 자주·효과적으로
            사용했는지(<strong>예측 기여도</strong>)를 나타내는 수치입니다.
            따라서 중요도가 높다고 해서 해당 변수가 자전거 대여량 증가의 직접적인 <strong>원인(인과관계)</strong>이라고 단정할 수 없습니다.
            예를 들어 기온과 이슬점 온도는 서로 강하게 상관되어 있어 중요도가 나뉘어 반영될 수 있습니다.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 성능 분석 및 한계점
    st.subheader("5. 모델 성능 분석 및 한계점")
    st.markdown(
        """
        <div class="info-card">
            <h4>핵심 분석 포인트 및 개선 방향</h4>
            <ul>
                <li><strong>비선형성 포착 차이:</strong> 시간대(0~23시)와 대여량의 관계는 직선이 아니라 오전 8시·오후 18시 무렵에
                    두 개의 봉우리가 나타나는 쌍봉 곡선 형태입니다. 랜덤 포레스트는 이를 비선형적으로 분할하여 선형회귀 대비 오차(RMSE)를 크게 줄였습니다.</li>
                <li><strong>시계열 분할에 따른 계절 분포 차이:</strong> 미래 정보 유출을 막기 위해 마지막 20% 구간
                    (2018년 9월 중순 ~ 11월 말, 가을)을 테스트 데이터로 분리했습니다.
                    학습 데이터에는 가을 데이터가 9월 초·중순(18일)만 포함되어 있어, 늦가을(11월) 예측 오차가 일부 발생할 수 있습니다.</li>
                <li><strong>검증·최종 테스트 분리를 통한 평가 신뢰성 개선:</strong> 현재는 학습(80%)과 테스트(20%)의 2분할로 평가했습니다.
                    향후에는 <strong>별도의 검증 데이터(Validation Set)와 최종 테스트 데이터(Test Set)</strong>를 구분하여(또는 시계열 교차검증을 적용하여)
                    모델 선택 및 하이퍼파라미터 조정과 최종 성능 평가를 엄격히 분리함으로써 평가 신뢰성을 더욱 높일 수 있습니다.</li>
                <li><strong>음수 예측값 보정:</strong> 다중 선형회귀는 추운 새벽이나 강수량이 많은 조건에서 음수를 예측하는
                    구조적 한계가 있어, <code>max(0, 예측값)</code> 후처리를 적용했습니다.</li>
                <li><strong>운영일 규칙 적용의 투명성:</strong> 서비스 미운영일(223건)은 규칙으로 0대 처리되므로
                    전체 테스트 R²가 운영일 단독 R²보다 다소 높게 나타납니다. 성능을 과장하지 않기 위해 두 수치를 모두 공개합니다.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# 메뉴 5. 프로젝트 소개
# =============================================================================
def render_project_about(metadata: dict[str, Any]) -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>📘 프로젝트 소개 — SEOUL BIKE AI</h1>
            <p>
                대학교 AI 리터러시 학기말 프로젝트로 제작된 머신러닝 기반 서울 공공자전거 대여량 예측 시스템의
                제작 목적, 데이터 출처, 작동 원리 및 한계점을 정리했습니다.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            <div class="info-card">
                <h4>🎯 1. 프로젝트 제작 목적</h4>
                <p>
                    공주에서 대학 생활을 하며 공주시의 공공자전거 서비스인 <strong>‘백제씽씽’</strong>을 접한 것을 계기로,
                    기온·강수량·습도 등 기상 요인과 시간대·요일·계절 등 환경 요인에 따라 공공자전거 대여량이 어떻게 달라지는지
                    데이터와 머신러닝으로 분석·예측해 보고자 본 프로젝트를 기획했습니다.
                </p>
                <p>
                    다만 학기말 프로젝트 기간 내에 공주시의 시간별 대여 기록을 충분히 확보하기 어려워,
                    공개된 <strong>서울 공공자전거(따릉이) 대여량 데이터셋</strong>을 활용해 실제 데이터 전처리부터
                    회귀 모델 학습·비교 및 웹 예측 서비스 구현까지의 전 과정을 검증하는 데 목적을 두었습니다.
                </p>
            </div>
            <div class="info-card">
                <h4>📂 2. 데이터셋 출처 및 선정 배경</h4>
                <ul>
                    <li><strong>데이터셋명:</strong> Seoul Bike Sharing Demand Dataset</li>
                    <li><strong>제공처:</strong> UCI Machine Learning Repository</li>
                    <li><strong>공식 페이지:</strong>
                        <a href="https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand" target="_blank">
                            https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand
                        </a>
                    </li>
                    <li><strong>규모:</strong> 2017-12-01 ~ 2018-11-30, 총 8,760시간, 14개 원본 변수</li>
                    <li><strong>선정 이유:</strong> 프로젝트 기간 내 공주시 백제씽씽의 시간별 대여 데이터 확보가 어려워,
                        기상·환경 변수가 체계적으로 정리된 서울 공공자전거 공개 데이터셋을 대안으로 활용했습니다.</li>
                </ul>
            </div>
            <div class="info-card">
                <h4>🧠 3. 활용한 머신러닝 알고리즘</h4>
                <ul>
                    <li><strong>다중 선형회귀 (Linear Regression):</strong> 기준 모델(Baseline)로 선형적 기상-대여량 관계 학습</li>
                    <li><strong>랜덤 포레스트 회귀 (Random Forest Regressor):</strong> 비선형 시간·기상 패턴 학습을 위한 앙상블 모델</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="info-card">
                <h4>🛠️ 4. 사용 언어 및 라이브러리</h4>
                <ul>
                    <li><strong>언어:</strong> Python 3.10+</li>
                    <li><strong>데이터 처리:</strong> pandas, NumPy</li>
                    <li><strong>머신러닝:</strong> scikit-learn, joblib</li>
                    <li><strong>데이터 시각화:</strong> Matplotlib, Seaborn</li>
                    <li><strong>웹 서비스:</strong> Streamlit</li>
                </ul>
            </div>
            <div class="info-card">
                <h4>⚙️ 5. 전체 시스템 작동 원리</h4>
                <ol>
                    <li><strong>데이터 수집 및 전처리:</strong> CSV 로드 → 결측·중복 점검 → 날짜에서 요일 추출 → 시간순 80:20 분할</li>
                    <li><strong>누수 없는 파이프라인 학습:</strong> 학습 데이터(운영일)에서만 스케일러·원-핫 인코더·회귀 모델 학습</li>
                    <li><strong>성능 평가 및 모델 저장:</strong> MAE·RMSE·R² 비교 후 우수 모델을 <code>models/</code>에 직렬화 저장</li>
                    <li><strong>실시간 웹 추론:</strong> 사용자 입력 검증 → 저장된 모델 추론 → 미운영(0)·음수(0) 보정 → 수요 수준 및 가상 24시간 비교 그래프 출력</li>
                </ol>
            </div>
            <div class="info-card">
                <h4>🌍 6. 실제 활용 가능성, 한계점 및 개선 방향</h4>
                <ul>
                    <li><strong>활용 가능성:</strong> 기상 예보와 결합한 대여소 자전거 사전 재배치, 피크 시간대 정비 일정 수립, 시민 이용량 안내</li>
                    <li><strong>한계점 1 (지역 및 과거 데이터):</strong> 2017~2018년 서울시 전체 합계 데이터로 학습한 시스템으로, 최근 이용 문화 변화 및 공주시와 같은 중소도시의 이용 환경 차이를 직접 반영하지 못합니다.</li>
                    <li><strong>한계점 2 (공간·외부 변수 부재):</strong> 개별 대여소·자치구별 수요, 미세먼지 농도, 지역 축제·행사 등의 외부 변수는 데이터셋에 포함되지 않았습니다.</li>
                    <li><strong>개선 방향 1 (공주시 ‘백제씽씽’ 지역 맞춤형 모델):</strong> 향후 공주시의 실제 공공자전거 대여 이력과 지역 기상 데이터를 확보하여 <strong>백제씽씽에 적용할 수 있는 지역 맞춤형 예측 모델</strong>을 구축하고자 합니다.</li>
                    <li><strong>개선 방향 2 (검증·최종 테스트 분리):</strong> 향후에는 별도의 <strong>검증 데이터(Validation Set)와 최종 테스트 데이터(Test Set)</strong>를 구분해 활용함으로써 모델 선택과 최종 평가의 신뢰성을 더욱 높일 수 있습니다.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =============================================================================
# 메인 진입점
# =============================================================================
def main() -> None:
    inject_custom_css()

    # 필수 모델/메타데이터 로드 (실패 시 친절한 실행 안내)
    try:
        lr_model, rf_model = load_trained_models()
        metadata = load_json_artifact(MODELS_DIR / "model_metadata.json")
        eda = load_json_artifact(RESULTS_DIR / "eda_summary.json")
        metrics = load_json_artifact(RESULTS_DIR / "metrics_summary.json")
    except Exception as exc:
        st.error(f"프로젝트 산출물을 불러오는 중 오류가 발생했습니다:\n\n{exc}")
        st.code("python train_model.py\nstreamlit run app.py", language="bash")
        return

    # 사이드바 네비게이션
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <h2>🚲 SEOUL BIKE AI</h2>
                <p>서울 공공자전거 대여량 예측 시스템</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        menu = st.radio(
            "메뉴 선택",
            options=[
                "1. 대시보드",
                "2. AI 대여량 예측",
                "3. 데이터 분석",
                "4. AI 모델 성능 비교",
                "5. 프로젝트 소개",
            ],
            index=0,
        )

        st.markdown("---")
        best_m = metrics["metrics_full_test"][metadata["best_model_key"]]
        st.caption(
            f"**기본 예측 모델:** {metadata['best_model_label_ko']}\n\n"
            f"**테스트 R²:** {best_m['r2']:.4f} | **RMSE:** {best_m['rmse']:,.1f}대\n\n"
            f"**데이터:** UCI Seoul Bike (8,760건)\n\n"
            "※ 과거 데이터 기반 학기말 프로젝트 학습용 시스템"
        )

    # 선택된 메뉴 렌더링
    if menu == "1. 대시보드":
        render_dashboard(metadata, eda, metrics)
    elif menu == "2. AI 대여량 예측":
        render_prediction(lr_model, rf_model, metadata)
    elif menu == "3. 데이터 분석":
        render_eda(eda)
    elif menu == "4. AI 모델 성능 비교":
        render_model_comparison(metrics, metadata)
    elif menu == "5. 프로젝트 소개":
        render_project_about(metadata)


if __name__ == "__main__":
    main()
