"""
서울 공공자전거(따릉이) 대여량 예측 시스템 - 전처리, EDA, 머신러닝 모델 학습 및 평가
======================================================================================
[코드 출처 및 작성 구분 안내]
- 이 스크립트는 대학교 AI 리터러시 학기말 프로젝트 구현을 위해 새롭게 작성된(AI 지원 생성)
  코드입니다.
- scikit-learn 공식 문서의 Pipeline, ColumnTransformer, LinearRegression,
  RandomForestRegressor 사용 패턴과 Matplotlib/Seaborn 표준 시각화 API를 참고하여
  UCI Seoul Bike Sharing Demand 데이터셋에 맞게 구현하였습니다.
- 주의: 본 시스템은 2017년 12월 ~ 2018년 11월 과거 데이터를 학습한 교육/학습용 예측 모델입니다.

[실행 방법]
    python train_model.py

[생성되는 산출물]
- charts/*.png                : 탐색적 데이터 분석(EDA) 6종 + 모델 평가 3종 그래프
- models/linear_regression.joblib : 학습된 다중 선형회귀 파이프라인
- models/random_forest.joblib     : 학습된 랜덤 포레스트 회귀 파이프라인
- models/model_metadata.json      : 기본 모델, 수요 수준 기준, 데이터셋 요약 메타정보
- results/metrics_summary.json    : 두 모델의 실제 평가 지표(MAE, RMSE, R²) 및 세부 결과
- results/model_comparison.csv    : 모델 성능 비교표(CSV)
- results/test_predictions.csv    : 테스트 데이터 실제값 및 두 모델 예측값
- results/eda_summary.json        : 웹 대시보드 및 보고서용 실제 통계 수치
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Jupyter Notebook(ipykernel) 환경이 아닐 때만 비대화형 'Agg' 백엔드 사용
# (Linux 서버/CLI 실행 시 GUI 창 없이 PNG 저장 가능, 노트북에서는 인라인 그래프 표시 유지)
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from preprocessing import (  # noqa: E402
    CATEGORICAL_FEATURES,
    DAY_OF_WEEK_KO,
    FEATURE_LABELS_KO,
    HOLIDAY_KO,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    SEASON_KO,
    TARGET_COLUMN,
    chronological_train_test_split,
    load_raw_dataset,
    predict_with_rules,
    preprocess_dataframe,
)

# 프로젝트 경로 설정 (현재 파일 기준 상대 경로)
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "SeoulBikeData.csv"
MODELS_DIR = BASE_DIR / "models"
CHARTS_DIR = BASE_DIR / "charts"
RESULTS_DIR = BASE_DIR / "results"

# 따릉이 브랜드 컬러 팔레트 (초록색 & 깔끔한 중립 회색/흰색)
DDAREUNGI_GREEN = "#00A862"
DDAREUNGI_DARK = "#006B3E"
DDAREUNGI_LIGHT = "#6EE7B7"
ACCENT_BLUE = "#2563EB"
ACCENT_AMBER = "#D97706"
ACCENT_SLATE = "#475569"


def configure_korean_font() -> str:
    """
    운영체제(Windows / macOS / Linux·Streamlit Cloud)에 설치된 한글 폰트를 자동으로 찾아
    Matplotlib에 등록·적용합니다. 한글 깨짐(□□□)과 마이너스 기호(-) 깨짐을 방지합니다.
    """
    # Linux(Streamlit Community Cloud 등)에서 packages.txt로 설치된 나눔/노토 폰트 파일 직접 등록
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
    installed_fonts = {f.name for f in font_manager.fontManager.ttflist}

    selected_font = "DejaVu Sans"
    for font_name in candidates:
        if font_name in installed_fonts:
            selected_font = font_name
            break

    plt.rcParams["font.family"] = selected_font
    plt.rcParams["axes.unicode_minus"] = False  # 마이너스(-) 부호 깨짐 방지
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["grid.color"] = "#E2E8F0"
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["grid.alpha"] = 0.7
    return selected_font


def save_figure(fig: plt.Figure, filename: str) -> Path:
    """그래프를 고해상도(DPI 150) PNG 파일로 charts/ 폴더에 저장합니다."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CHARTS_DIR / filename
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def generate_eda_charts_and_summary(df: pd.DataFrame) -> dict[str, Any]:
    """
    전처리된 전체 데이터셋을 기반으로 6종의 탐색적 데이터 분석(EDA) 그래프를 생성하고
    웹 대시보드 및 보고서에서 재사용할 실제 통계 요약(JSON)을 반환합니다.
    """
    # 서비스 운영 시간 데이터(대여량 패턴 분석 참고용)와 전체 데이터를 함께 집계
    operating_df = df[df["functioning_day"] == "Yes"].copy()

    # -------------------------------------------------------------------------
    # 그래프 1: 시간대별 평균 자전거 대여량
    # -------------------------------------------------------------------------
    hourly_all = df.groupby("hour")[TARGET_COLUMN].mean()
    hourly_op = operating_df.groupby("hour")[TARGET_COLUMN].mean()
    peak_hour = int(hourly_all.idxmax())
    peak_hour_avg = float(hourly_all.max())
    low_hour = int(hourly_all.idxmin())
    low_hour_avg = float(hourly_all.min())

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        hourly_all.index,
        hourly_all.values,
        marker="o",
        linewidth=2.5,
        color=DDAREUNGI_GREEN,
        label="전체 데이터 평균 (미운영 포함)",
    )
    ax.plot(
        hourly_op.index,
        hourly_op.values,
        marker="s",
        linewidth=1.8,
        linestyle="--",
        color=DDAREUNGI_DARK,
        alpha=0.8,
        label="서비스 운영일 평균",
    )
    ax.fill_between(hourly_all.index, hourly_all.values, color=DDAREUNGI_GREEN, alpha=0.12)
    ax.annotate(
        f"최고 피크: {peak_hour}시 ({peak_hour_avg:,.0f}대)",
        xy=(peak_hour, peak_hour_avg),
        xytext=(peak_hour - 5.5, peak_hour_avg + 60),
        arrowprops={"arrowstyle": "->", "color": DDAREUNGI_DARK, "lw": 1.4},
        fontsize=10,
        fontweight="bold",
        color=DDAREUNGI_DARK,
    )
    ax.set_title("시간대별 평균 서울 공공자전거 대여량", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("시간대 (시)", fontsize=11)
    ax.set_ylabel("평균 자전거 대여량 (대/시간)", fontsize=11)
    ax.set_xticks(range(0, 24))
    ax.set_ylim(0, hourly_op.max() * 1.18)
    ax.grid(True)
    ax.legend(loc="upper left", frameon=True)
    save_figure(fig, "01_hourly_avg_rentals.png")

    # -------------------------------------------------------------------------
    # 그래프 2: 계절별 평균 자전거 대여량
    # -------------------------------------------------------------------------
    season_order = ["Spring", "Summer", "Autumn", "Winter"]
    season_avg = df.groupby("seasons")[TARGET_COLUMN].mean().reindex(season_order)
    season_labels = [SEASON_KO[s] for s in season_order]
    season_colors = ["#34D399", "#00A862", "#F59E0B", "#60A5FA"]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    bars = ax.bar(season_labels, season_avg.values, color=season_colors, width=0.58, edgecolor="#1E293B", linewidth=0.6)
    for bar, val in zip(bars, season_avg.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 22,
            f"{val:,.1f}대",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_title("계절별 평균 서울 공공자전거 대여량", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("계절", fontsize=11)
    ax.set_ylabel("평균 자전거 대여량 (대/시간)", fontsize=11)
    ax.set_ylim(0, season_avg.max() * 1.18)
    ax.grid(axis="y")
    save_figure(fig, "02_seasonal_avg_rentals.png")

    # -------------------------------------------------------------------------
    # 그래프 3: 기온과 자전거 대여량의 관계 (산점도 + 구간별 평균 추세선)
    # -------------------------------------------------------------------------
    temp_bins = pd.cut(operating_df["temperature"], bins=np.arange(-20, 42, 3))
    temp_binned = operating_df.groupby(temp_bins, observed=False).agg(
        temp_mid=("temperature", "mean"),
        mean_rentals=(TARGET_COLUMN, "mean"),
        cnt=(TARGET_COLUMN, "count"),
    )
    temp_binned = temp_binned[temp_binned["cnt"] >= 10]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.scatter(
        operating_df["temperature"],
        operating_df[TARGET_COLUMN],
        alpha=0.18,
        s=14,
        color=DDAREUNGI_GREEN,
        label="시간별 관측치 (운영일)",
    )
    ax.plot(
        temp_binned["temp_mid"],
        temp_binned["mean_rentals"],
        color="#DC2626",
        linewidth=2.8,
        marker="o",
        markersize=5,
        label="기온 구간별 평균 대여량 추세",
    )
    ax.set_title("기온과 시간당 자전거 대여량의 관계", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("기온 (°C)", fontsize=11)
    ax.set_ylabel("자전거 대여량 (대/시간)", fontsize=11)
    ax.grid(True)
    ax.legend(loc="upper left", frameon=True)
    save_figure(fig, "03_temperature_vs_rentals.png")

    # -------------------------------------------------------------------------
    # 그래프 4: 강수량과 자전거 대여량의 관계 (2패널: 구간별 평균 + 강수 시 산점도)
    # -------------------------------------------------------------------------
    rain_categories = pd.cut(
        operating_df["rainfall"],
        bins=[-0.01, 0.0, 1.0, 5.0, 100.0],
        labels=["비 없음\n(0mm)", "약한 비\n(0~1mm)", "보통 비\n(1~5mm)", "강한 비\n(5mm 초과)"],
    )
    rain_group_avg = operating_df.groupby(rain_categories, observed=False)[TARGET_COLUMN].mean()
    rain_group_cnt = operating_df.groupby(rain_categories, observed=False)[TARGET_COLUMN].count()
    rain_only = operating_df[operating_df["rainfall"] > 0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    bar_colors = [DDAREUNGI_GREEN, "#60A5FA", "#3B82F6", "#1D4ED8"]
    bars = ax1.bar(rain_group_avg.index.astype(str), rain_group_avg.values, color=bar_colors, width=0.58)
    for bar, val, cnt in zip(bars, rain_group_avg.values, rain_group_cnt.values):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 18,
            f"{val:,.0f}대\n(n={cnt:,})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax1.set_title("강수량 구간별 평균 대여량 (운영일)", fontsize=12.5, fontweight="bold", pad=12)
    ax1.set_xlabel("시간당 강수량 구간", fontsize=10.5)
    ax1.set_ylabel("평균 자전거 대여량 (대/시간)", fontsize=10.5)
    ax1.set_ylim(0, rain_group_avg.max() * 1.25)
    ax1.grid(axis="y")

    ax2.scatter(
        rain_only["rainfall"],
        rain_only[TARGET_COLUMN],
        alpha=0.45,
        s=24,
        color=ACCENT_BLUE,
        label="강수 발생 시간 (rainfall > 0mm)",
    )
    ax2.set_title("강수량에 따른 대여량 분포 (비 오는 시간)", fontsize=12.5, fontweight="bold", pad=12)
    ax2.set_xlabel("강수량 (mm)", fontsize=10.5)
    ax2.set_ylabel("자전거 대여량 (대/시간)", fontsize=10.5)
    ax2.grid(True)
    ax2.legend(loc="upper right", frameon=True)
    fig.suptitle("강수량과 서울 공공자전거 대여량의 관계", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_figure(fig, "04_rainfall_vs_rentals.png")

    # -------------------------------------------------------------------------
    # 그래프 5: 공휴일과 일반적인 날의 평균 대여량 비교 (전체 평균 + 시간대별 패턴)
    # -------------------------------------------------------------------------
    holiday_order = ["No Holiday", "Holiday"]
    holiday_avg = df.groupby("holiday")[TARGET_COLUMN].mean().reindex(holiday_order)
    holiday_hourly = df.groupby(["holiday", "hour"])[TARGET_COLUMN].mean().unstack(level=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    h_labels = ["일반적인 날\n(비공휴일)", "공휴일"]
    bars = ax1.bar(h_labels, holiday_avg.values, color=[DDAREUNGI_GREEN, ACCENT_AMBER], width=0.5)
    for bar, val in zip(bars, holiday_avg.values):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 16,
            f"{val:,.1f}대",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    ax1.set_title("공휴일 여부별 평균 대여량", fontsize=12.5, fontweight="bold", pad=12)
    ax1.set_xlabel("구분", fontsize=10.5)
    ax1.set_ylabel("평균 자전거 대여량 (대/시간)", fontsize=10.5)
    ax1.set_ylim(0, holiday_avg.max() * 1.2)
    ax1.grid(axis="y")

    ax2.plot(
        holiday_hourly.index,
        holiday_hourly["No Holiday"],
        marker="o",
        linewidth=2.2,
        color=DDAREUNGI_GREEN,
        label="일반적인 날 (비공휴일)",
    )
    ax2.plot(
        holiday_hourly.index,
        holiday_hourly["Holiday"],
        marker="^",
        linewidth=2.2,
        color=ACCENT_AMBER,
        label="공휴일",
    )
    ax2.set_title("공휴일 vs 일반일 시간대별 평균 대여량 패턴", fontsize=12.5, fontweight="bold", pad=12)
    ax2.set_xlabel("시간대 (시)", fontsize=10.5)
    ax2.set_ylabel("평균 자전거 대여량 (대/시간)", fontsize=10.5)
    ax2.set_xticks(range(0, 24, 2))
    ax2.grid(True)
    ax2.legend(loc="upper left", frameon=True)
    fig.suptitle("공휴일과 일반적인 날의 자전거 대여량 비교", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_figure(fig, "05_holiday_vs_nonholiday.png")

    # -------------------------------------------------------------------------
    # 그래프 6: 주요 수치형 변수 간 상관관계 히트맵
    # -------------------------------------------------------------------------
    corr_cols = [TARGET_COLUMN] + NUMERIC_FEATURES
    corr_matrix = df[corr_cols].corr(numeric_only=True)
    corr_labels = [FEATURE_LABELS_KO[c] for c in corr_cols]
    corr_display = corr_matrix.copy()
    corr_display.index = corr_labels
    corr_display.columns = corr_labels

    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    sns.heatmap(
        corr_display,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.6,
        linecolor="#F1F5F9",
        cbar_kws={"label": "피어슨 상관계수 (r)"},
        ax=ax,
    )
    ax.set_title("주요 수치형 변수 간 상관관계 히트맵", fontsize=14, fontweight="bold", pad=14)
    plt.xticks(rotation=35, ha="right", fontsize=9.5)
    plt.yticks(rotation=0, fontsize=9.5)
    fig.tight_layout()
    save_figure(fig, "06_correlation_heatmap.png")

    # 요일별 평균 대여량도 요약 통계에 함께 저장
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_avg = df.groupby("day_of_week")[TARGET_COLUMN].mean().reindex(dow_order)

    # 상관관계 (대여량과의 상관계수)
    target_corrs = {
        col: round(float(corr_matrix.loc[TARGET_COLUMN, col]), 4)
        for col in NUMERIC_FEATURES
    }

    eda_summary: dict[str, Any] = {
        "overall_mean_rentals": round(float(df[TARGET_COLUMN].mean()), 2),
        "overall_median_rentals": round(float(df[TARGET_COLUMN].median()), 2),
        "overall_max_rentals": int(df[TARGET_COLUMN].max()),
        "overall_min_rentals": int(df[TARGET_COLUMN].min()),
        "operating_mean_rentals": round(float(operating_df[TARGET_COLUMN].mean()), 2),
        "peak_hour": peak_hour,
        "peak_hour_avg": round(peak_hour_avg, 2),
        "low_hour": low_hour,
        "low_hour_avg": round(low_hour_avg, 2),
        "hourly_avg": {str(int(h)): round(float(v), 2) for h, v in hourly_all.items()},
        "seasonal_avg": {s: round(float(season_avg[s]), 2) for s in season_order},
        "holiday_avg": {h: round(float(holiday_avg[h]), 2) for h in holiday_order},
        "day_of_week_avg": {d: round(float(dow_avg[d]), 2) for d in dow_order},
        "rain_no_avg": round(float(operating_df[operating_df["rainfall"] == 0][TARGET_COLUMN].mean()), 2),
        "rain_yes_avg": round(float(operating_df[operating_df["rainfall"] > 0][TARGET_COLUMN].mean()), 2),
        "target_correlations": target_corrs,
        "temp_dewpoint_correlation": round(float(corr_matrix.loc["temperature", "dew_point_temperature"]), 4),
    }
    return eda_summary


def build_linear_regression_pipeline() -> Pipeline:
    """
    다중 선형회귀(Linear Regression) 파이프라인을 구성합니다.

    [데이터 유출 방지 핵심]
    - StandardScaler(평균/표준편차 계산)와 OneHotEncoder(범주 목록 학습)를
      scikit-learn Pipeline 안에 포함시켰습니다.
    - 따라서 model.fit(X_train, y_train)을 호출할 때 오직 '학습 데이터'의 통계만
      학습되고, 테스트 데이터에는 학습된 변환 기준만 그대로 적용됩니다.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )


def build_random_forest_pipeline() -> Pipeline:
    """
    랜덤 포레스트 회귀(Random Forest Regressor) 파이프라인을 구성합니다.

    트리 기반 모델은 변수 크기(스케일)에 민감하지 않으므로 수치형 변수는 그대로 전달하고,
    범주형 변수(계절, 공휴일, 요일)만 원-핫 인코딩합니다.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=20,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """실제값과 예측값을 비교하여 MAE, RMSE, R²를 계산합니다."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
    }


def compute_grouped_feature_importance(rf_pipeline: Pipeline) -> list[dict[str, Any]]:
    """
    랜덤 포레스트의 특성 중요도를 원-핫 인코딩 이전의 '원래 입력 변수(12개)' 단위로
    합산하여 직관적으로 해석할 수 있게 정리합니다.

    [주의]
    특성 중요도는 모델이 예측 오차를 줄이는 데 각 변수가 기여한 정도를 나타내며,
    변수와 대여량 사이의 '인과관계'를 증명하는 지표는 아닙니다.
    """
    preprocessor: ColumnTransformer = rf_pipeline.named_steps["preprocessor"]
    regressor: RandomForestRegressor = rf_pipeline.named_steps["regressor"]
    importances = regressor.feature_importances_

    # ColumnTransformer 출력 피처 이름 순서 복원
    ohe: OneHotEncoder = preprocessor.named_transformers_["cat"]
    cat_feature_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
    all_transformed_names = list(NUMERIC_FEATURES) + cat_feature_names

    grouped_scores: dict[str, float] = {feat: 0.0 for feat in MODEL_FEATURES}
    for name, score in zip(all_transformed_names, importances):
        if name in NUMERIC_FEATURES:
            grouped_scores[name] += float(score)
        else:
            # 예: "seasons_Winter" -> "seasons"로 원래 변수에 합산
            matched_parent = next((c for c in CATEGORICAL_FEATURES if name.startswith(f"{c}_")), None)
            if matched_parent is not None:
                grouped_scores[matched_parent] += float(score)

    ranked = sorted(grouped_scores.items(), key=lambda kv: kv[1], reverse=True)
    return [
        {
            "feature": feat,
            "label_ko": FEATURE_LABELS_KO.get(feat, feat),
            "importance": round(score, 4),
            "importance_pct": round(score * 100.0, 2),
        }
        for feat, score in ranked
    ]


def generate_model_charts(
    metrics_full: dict[str, dict[str, float]],
    test_df: pd.DataFrame,
    lr_preds: np.ndarray,
    rf_preds: np.ndarray,
    best_model_key: str,
    feature_importance_list: list[dict[str, Any]],
) -> None:
    """모델 성능 비교, 실제 vs 예측 비교, 특성 중요도 그래프 3종을 PNG로 저장합니다."""

    # -------------------------------------------------------------------------
    # 그래프 7: 모델 성능 비교 (MAE, RMSE, R²)
    # -------------------------------------------------------------------------
    model_names = ["다중 선형회귀\n(Linear Regression)", "랜덤 포레스트 회귀\n(Random Forest)"]
    lr_m = metrics_full["linear_regression"]
    rf_m = metrics_full["random_forest"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    chart_specs = [
        ("MAE (평균 절대 오차, 낮을수록 우수)", [lr_m["mae"], rf_m["mae"]], "대", "{:,.1f}"),
        ("RMSE (평균 제곱근 오차, 낮을수록 우수)", [lr_m["rmse"], rf_m["rmse"]], "대", "{:,.1f}"),
        ("R² (결정계수, 1에 가까울수록 우수)", [lr_m["r2"], rf_m["r2"]], "", "{:.4f}"),
    ]
    colors = ["#64748B", DDAREUNGI_GREEN]

    for ax, (title, values, unit, fmt) in zip(axes, chart_specs):
        bars = ax.bar(model_names, values, color=colors, width=0.52)
        for bar, v in zip(bars, values):
            label_text = f"{fmt.format(v)}{unit}"
            y_offset = max(values) * 0.03 if max(values) > 0 else 0.02
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + y_offset,
                label_text,
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
            )
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        if unit == "":
            ax.set_ylim(0, min(1.08, max(1.0, max(values) * 1.18)))
        else:
            ax.set_ylim(0, max(values) * 1.22)
        ax.grid(axis="y")

    fig.suptitle("머신러닝 회귀 모델 성능 비교 (테스트 데이터 20% 기준)", fontsize=14, fontweight="bold", y=1.03)
    fig.tight_layout()
    save_figure(fig, "07_model_comparison.png")

    # -------------------------------------------------------------------------
    # 그래프 8: 실제 대여량 vs 예측 대여량 비교 (산점도 + 시계열 7일 샘플)
    # -------------------------------------------------------------------------
    y_true = test_df[TARGET_COLUMN].to_numpy()
    best_preds = rf_preds if best_model_key == "random_forest" else lr_preds
    best_label = "랜덤 포레스트" if best_model_key == "random_forest" else "다중 선형회귀"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # 좌측: 실제 vs 예측 산점도 (두 모델 비교)
    ax1.scatter(y_true, lr_preds, alpha=0.28, s=16, color="#64748B", label="다중 선형회귀 예측")
    ax1.scatter(y_true, rf_preds, alpha=0.38, s=18, color=DDAREUNGI_GREEN, label="랜덤 포레스트 예측")
    max_val = float(max(y_true.max(), lr_preds.max(), rf_preds.max())) * 1.05
    ax1.plot([0, max_val], [0, max_val], color="#DC2626", linestyle="--", linewidth=1.8, label="완벽한 예측선 (y = x)")
    ax1.set_title("실제 대여량 vs 예측 대여량 (테스트셋 전체)", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("실제 자전거 대여량 (대/시간)", fontsize=10.5)
    ax1.set_ylabel("예측 자전거 대여량 (대/시간)", fontsize=10.5)
    ax1.set_xlim(0, max_val)
    ax1.set_ylim(0, max_val)
    ax1.grid(True)
    ax1.legend(loc="upper left", frameon=True)

    # 우측: 테스트 구간 중 운영일이 연속된 7일(168시간) 시계열 비교
    # 테스트 데이터 초반 168시간(7일)을 시각화하여 일간 패턴 추종력 확인
    sample_n = min(168, len(test_df))
    x_idx = np.arange(sample_n)
    ax2.plot(x_idx, y_true[:sample_n], color="#0F172A", linewidth=2.0, label="실제 대여량")
    ax2.plot(x_idx, best_preds[:sample_n], color=DDAREUNGI_GREEN, linewidth=1.8, linestyle="--", label=f"{best_label} 예측")
    ax2.plot(x_idx, lr_preds[:sample_n], color="#94A3B8", linewidth=1.2, linestyle=":", label="다중 선형회귀 예측")
    start_d = test_df["date"].iloc[0].strftime("%Y-%m-%d")
    end_d = test_df["date"].iloc[sample_n - 1].strftime("%Y-%m-%d")
    ax2.set_title(f"테스트 초반 7일 시간별 추세 비교 ({start_d} ~ {end_d})", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("경과 시간 (시간)", fontsize=10.5)
    ax2.set_ylabel("자전거 대여량 (대/시간)", fontsize=10.5)
    ax2.grid(True)
    ax2.legend(loc="upper right", frameon=True)

    fig.suptitle("실제 대여량과 모델 예측 대여량 비교", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_figure(fig, "08_actual_vs_predicted.png")

    # -------------------------------------------------------------------------
    # 그래프 9: 랜덤 포레스트 특성 중요도
    # -------------------------------------------------------------------------
    fi_sorted = list(reversed(feature_importance_list))  # 가로 막대그래프에서 큰 값이 위로 오도록 정렬
    labels = [item["label_ko"] for item in fi_sorted]
    values_pct = [item["importance_pct"] for item in fi_sorted]
    bar_colors = [DDAREUNGI_GREEN if v >= 10 else "#34D399" if v >= 3 else "#94A3B8" for v in values_pct]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(labels, values_pct, color=bar_colors, height=0.66)
    for bar, v in zip(bars, values_pct):
        ax.text(
            v + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.2f}%",
            va="center",
            ha="left",
            fontsize=9.8,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_title("랜덤 포레스트 회귀 모델의 특성 중요도 (원래 변수 단위 합산)", fontsize=13.5, fontweight="bold", pad=14)
    ax.set_xlabel("예측 기여도 / 특성 중요도 (%)", fontsize=11)
    ax.set_ylabel("입력 변수", fontsize=11)
    ax.set_xlim(0, max(values_pct) * 1.18)
    ax.grid(axis="x")
    fig.text(
        0.5,
        -0.02,
        "※ 특성 중요도는 모델이 대여량을 예측할 때 각 변수를 얼마나 활용했는지(예측 기여도)를 나타내며, 인과관계를 의미하지 않습니다.",
        ha="center",
        fontsize=9.5,
        color="#475569",
    )
    fig.tight_layout()
    save_figure(fig, "09_feature_importance.png")


def main() -> None:
    """전체 데이터 전처리 -> EDA -> 모델 학습/평가 -> 산출물 저장 파이프라인을 실행합니다."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    font_name = configure_korean_font()
    print("=" * 72)
    print("SEOUL BIKE AI - 머신러닝 데이터 전처리, EDA 및 모델 학습 시작")
    print(f"적용된 한글 그래프 폰트: {font_name}")
    print("=" * 72)

    # 1. 원본 데이터 로드 및 전처리
    raw_df = load_raw_dataset(DATA_PATH)
    df, audit_info = preprocess_dataframe(raw_df)
    print(
        f"[1/6] 데이터 로드 및 전처리 완료: 총 {audit_info['total_rows']:,}건 "
        f"({audit_info['date_min']} ~ {audit_info['date_max']})"
    )
    print(
        f"      결측값: {audit_info['missing_values_total']}건 | "
        f"중복행: {audit_info['duplicate_rows']}건 | "
        f"서비스 미운영: {audit_info['functioning_no_count']}건 "
        f"(미운영 중 대여량 != 0 건수: {audit_info['non_functioning_nonzero_rentals']}건)"
    )

    # 2. 탐색적 데이터 분석(EDA) 및 6종 그래프 생성
    eda_summary = generate_eda_charts_and_summary(df)
    print(
        f"[2/6] EDA 그래프 6종 저장 완료 -> {CHARTS_DIR}\n"
        f"      전체 평균 대여량: {eda_summary['overall_mean_rentals']:,.1f}대 | "
        f"최고 피크 시간대: {eda_summary['peak_hour']}시 ({eda_summary['peak_hour_avg']:,.1f}대)"
    )

    # 3. 시간 순서에 따른 80% 학습 / 20% 테스트 분리 (데이터 유출 방지)
    train_df, test_df = chronological_train_test_split(df, train_ratio=0.8)

    # 서비스 미운영 데이터 처리:
    # - 미운영(Functioning Day == 'No')은 시스템 중단으로 인해 기상 조건과 무관하게 항상 대여량이 0입니다.
    # - 따라서 회귀 모델은 '학습 데이터 중 서비스 운영 시간(Yes)'만으로 학습하고,
    #   예측 시 미운영(No)이면 규칙적으로 0을 반환하도록 설계하여 기상-수요 관계 왜곡을 방지합니다.
    train_operating_df = train_df[train_df["functioning_day"] == "Yes"].copy()
    test_operating_mask = (test_df["functioning_day"] == "Yes").to_numpy()

    X_train_op = train_operating_df[MODEL_FEATURES]
    y_train_op = train_operating_df[TARGET_COLUMN].to_numpy()
    y_test_full = test_df[TARGET_COLUMN].to_numpy()

    print(
        f"[3/6] 시계열 분할 완료 (80% / 20%):\n"
        f"      학습 데이터 전체: {len(train_df):,}건 ({train_df['date'].min().strftime('%Y-%m-%d')} ~ {train_df['date'].max().strftime('%Y-%m-%d')})\n"
        f"        └ 회귀 학습에 사용한 운영일 데이터: {len(train_operating_df):,}건 (미운영 {len(train_df) - len(train_operating_df)}건 제외)\n"
        f"      테스트 데이터 전체: {len(test_df):,}건 ({test_df['date'].min().strftime('%Y-%m-%d')} ~ {test_df['date'].max().strftime('%Y-%m-%d')})\n"
        f"        └ 운영일: {int(test_operating_mask.sum()):,}건 | 미운영일: {int((~test_operating_mask).sum()):,}건"
    )

    # 수요 수준(낮음 / 보통 / 높음) 기준 계산:
    # 테스트 데이터 유출을 막기 위해 오직 학습 데이터(운영일) 대여량 분포의 삼분위수(33.3%, 66.7%) 사용
    demand_q33 = float(np.percentile(y_train_op, 33.33))
    demand_q67 = float(np.percentile(y_train_op, 66.67))

    # 4. 두 가지 회귀 모델 학습 (동일한 학습 데이터 사용)
    print("[4/6] 모델 학습 중 (다중 선형회귀 & 랜덤 포레스트 회귀)...")
    lr_model = build_linear_regression_pipeline()
    lr_model.fit(X_train_op, y_train_op)

    rf_model = build_random_forest_pipeline()
    rf_model.fit(X_train_op, y_train_op)

    # 5. 테스트 데이터 평가 (후처리 규칙: 미운영=0, 음수 예측값=0 보정 적용)
    lr_preds_full, lr_raw_full, lr_neg_cnt = predict_with_rules(lr_model, test_df, test_df["functioning_day"])
    rf_preds_full, rf_raw_full, rf_neg_cnt = predict_with_rules(rf_model, test_df, test_df["functioning_day"])

    # 전체 테스트셋(1,752건) 평가 지표 (실제 서비스 운영 규칙 포함)
    metrics_full = {
        "linear_regression": evaluate_predictions(y_test_full, lr_preds_full),
        "random_forest": evaluate_predictions(y_test_full, rf_preds_full),
    }

    # 참고용: 서비스 운영일만(1,529건) 순수 기상/시간 회귀 평가 지표
    metrics_operating_only = {
        "linear_regression": evaluate_predictions(y_test_full[test_operating_mask], lr_preds_full[test_operating_mask]),
        "random_forest": evaluate_predictions(y_test_full[test_operating_mask], rf_preds_full[test_operating_mask]),
    }

    # 참고용: 음수 클리핑 적용 전(운영일 기준) 원본 선형회귀 지표
    metrics_lr_raw_operating = evaluate_predictions(
        y_test_full[test_operating_mask],
        lr_raw_full[test_operating_mask],
    )

    # 더 우수한 모델 자동 선택 (RMSE가 낮고 R²가 높은 모델)
    best_model_key = (
        "random_forest"
        if metrics_full["random_forest"]["rmse"] <= metrics_full["linear_regression"]["rmse"]
        else "linear_regression"
    )
    best_model_label_ko = "랜덤 포레스트 회귀" if best_model_key == "random_forest" else "다중 선형회귀"

    feature_importance_list = compute_grouped_feature_importance(rf_model)

    print("[5/6] 테스트 데이터 평가 결과 (전체 테스트 1,752건, 미운영=0 및 음수 0 보정 적용):")
    print(
        f"      - 다중 선형회귀     : MAE={metrics_full['linear_regression']['mae']:,.2f}, "
        f"RMSE={metrics_full['linear_regression']['rmse']:,.2f}, "
        f"R²={metrics_full['linear_regression']['r2']:.4f} (음수 보정 {lr_neg_cnt}건)"
    )
    print(
        f"      - 랜덤 포레스트 회귀: MAE={metrics_full['random_forest']['mae']:,.2f}, "
        f"RMSE={metrics_full['random_forest']['rmse']:,.2f}, "
        f"R²={metrics_full['random_forest']['r2']:.4f} (음수 보정 {rf_neg_cnt}건)"
    )
    print("      [참고] 서비스 운영일만(1,529건) 순수 회귀 성능:")
    print(
        f"      - 다중 선형회귀     : MAE={metrics_operating_only['linear_regression']['mae']:,.2f}, "
        f"RMSE={metrics_operating_only['linear_regression']['rmse']:,.2f}, "
        f"R²={metrics_operating_only['linear_regression']['r2']:.4f}"
    )
    print(
        f"      - 랜덤 포레스트 회귀: MAE={metrics_operating_only['random_forest']['mae']:,.2f}, "
        f"RMSE={metrics_operating_only['random_forest']['rmse']:,.2f}, "
        f"R²={metrics_operating_only['random_forest']['r2']:.4f}"
    )
    print(f"      -> 기본 예측 모델로 선정: {best_model_label_ko} ({best_model_key})")

    # 6. 모델 평가 그래프 3종 및 모델/결과 파일 저장
    generate_model_charts(
        metrics_full=metrics_full,
        test_df=test_df,
        lr_preds=lr_preds_full,
        rf_preds=rf_preds_full,
        best_model_key=best_model_key,
        feature_importance_list=feature_importance_list,
    )

    joblib.dump(lr_model, MODELS_DIR / "linear_regression.joblib", compress=3)
    joblib.dump(rf_model, MODELS_DIR / "random_forest.joblib", compress=3)

    # 모델 성능 비교표 CSV
    comparison_df = pd.DataFrame(
        [
            {
                "모델명": "다중 선형회귀 (Linear Regression)",
                "전체_테스트_MAE": metrics_full["linear_regression"]["mae"],
                "전체_테스트_RMSE": metrics_full["linear_regression"]["rmse"],
                "전체_테스트_R2": metrics_full["linear_regression"]["r2"],
                "운영일_테스트_MAE": metrics_operating_only["linear_regression"]["mae"],
                "운영일_테스트_RMSE": metrics_operating_only["linear_regression"]["rmse"],
                "운영일_테스트_R2": metrics_operating_only["linear_regression"]["r2"],
                "음수_예측_보정건수": lr_neg_cnt,
            },
            {
                "모델명": "랜덤 포레스트 회귀 (Random Forest Regressor)",
                "전체_테스트_MAE": metrics_full["random_forest"]["mae"],
                "전체_테스트_RMSE": metrics_full["random_forest"]["rmse"],
                "전체_테스트_R2": metrics_full["random_forest"]["r2"],
                "운영일_테스트_MAE": metrics_operating_only["random_forest"]["mae"],
                "운영일_테스트_RMSE": metrics_operating_only["random_forest"]["rmse"],
                "운영일_테스트_R2": metrics_operating_only["random_forest"]["r2"],
                "음수_예측_보정건수": rf_neg_cnt,
            },
        ]
    )
    comparison_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False, encoding="utf-8-sig")

    # 테스트셋 상세 예측 결과 CSV
    pred_out = test_df[["date", "hour", "seasons", "holiday", "day_of_week", "functioning_day", TARGET_COLUMN]].copy()
    pred_out["date"] = pred_out["date"].dt.strftime("%Y-%m-%d")
    pred_out["lr_pred"] = np.round(lr_preds_full, 2)
    pred_out["rf_pred"] = np.round(rf_preds_full, 2)
    pred_out.to_csv(RESULTS_DIR / "test_predictions.csv", index=False, encoding="utf-8-sig")

    # 데이터셋 수치형 피처 요약 통계 (웹 앱 기본값/설명용)
    feature_stats = {}
    for col in NUMERIC_FEATURES:
        feature_stats[col] = {
            "min": round(float(df[col].min()), 2),
            "max": round(float(df[col].max()), 2),
            "mean": round(float(df[col].mean()), 2),
            "median": round(float(df[col].median()), 2),
        }

    metrics_payload = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "split_info": {
            "method": "chronological_80_20",
            "train_total_rows": int(len(train_df)),
            "train_operating_rows": int(len(train_operating_df)),
            "train_non_operating_rows": int(len(train_df) - len(train_operating_df)),
            "train_period": f"{train_df['date'].min().strftime('%Y-%m-%d')} ~ {train_df['date'].max().strftime('%Y-%m-%d')}",
            "test_total_rows": int(len(test_df)),
            "test_operating_rows": int(test_operating_mask.sum()),
            "test_non_operating_rows": int((~test_operating_mask).sum()),
            "test_period": f"{test_df['date'].min().strftime('%Y-%m-%d')} ~ {test_df['date'].max().strftime('%Y-%m-%d')}",
        },
        "best_model_key": best_model_key,
        "best_model_label_ko": best_model_label_ko,
        "metrics_full_test": metrics_full,
        "metrics_operating_only_test": metrics_operating_only,
        "negative_clipping_info": {
            "method": "예측값이 0 미만인 경우 대여량은 음수가 될 수 없으므로 np.clip(y_pred, 0, None)으로 0대 처리",
            "linear_regression_clipped_count": lr_neg_cnt,
            "random_forest_clipped_count": rf_neg_cnt,
            "linear_regression_raw_operating_metrics": metrics_lr_raw_operating,
        },
        "feature_importance": feature_importance_list,
    }

    metadata_payload = {
        "project_name": "SEOUL BIKE AI",
        "dataset_source_url": "https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand",
        "audit_info": audit_info,
        "best_model_key": best_model_key,
        "best_model_label_ko": best_model_label_ko,
        "demand_thresholds": {
            "basis": "학습 데이터(서비스 운영 시간) 시간당 대여량 분포의 삼분위수(33.3%, 66.7%)",
            "low_max": round(demand_q33, 1),
            "high_min": round(demand_q67, 1),
            "train_operating_mean": round(float(y_train_op.mean()), 1),
            "train_operating_median": round(float(np.median(y_train_op)), 1),
        },
        "feature_stats": feature_stats,
        "day_of_week_ko": DAY_OF_WEEK_KO,
        "season_ko": SEASON_KO,
        "holiday_ko": HOLIDAY_KO,
    }

    (RESULTS_DIR / "metrics_summary.json").write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (RESULTS_DIR / "eda_summary.json").write_text(
        json.dumps(eda_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (MODELS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"[6/6] 모든 모델, 결과 파일 및 9종 그래프 저장 완료!")
    print(f"      - 모델 폴더  : {MODELS_DIR}")
    print(f"      - 그래프 폴더: {CHARTS_DIR}")
    print(f"      - 결과 폴더  : {RESULTS_DIR}")


if __name__ == "__main__":
    main()
