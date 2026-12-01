"""
SEOUL BIKE AI - 전처리, 모델 예측, 예외 처리, Streamlit 웹 서비스 자동화 테스트
===============================================================================
[코드 출처 안내]
- 이 테스트 코드는 프로젝트의 모든 기능이 실제로 오류 없이 동작하는지 검증하기 위해
  새롭게 작성된(AI 지원 생성) pytest 테스트 스위트입니다.

[실행 방법]
    pytest tests/test_system.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing import (  # noqa: E402
    MODEL_FEATURES,
    chronological_train_test_split,
    classify_demand_level,
    load_raw_dataset,
    predict_with_rules,
    preprocess_dataframe,
    validate_prediction_input,
)


def test_dataset_exists_and_preprocesses_cleanly() -> None:
    """실제 UCI 원본 CSV 파일이 존재하고 결측치/중복 없이 시간순 전처리되는지 확인합니다."""
    raw_df = load_raw_dataset(PROJECT_ROOT / "data" / "SeoulBikeData.csv")
    df, audit = preprocess_dataframe(raw_df)

    assert audit["total_rows"] == 8760
    assert audit["missing_values_total"] == 0
    assert audit["duplicate_rows"] == 0
    assert audit["non_functioning_nonzero_rentals"] == 0
    assert set(MODEL_FEATURES).issubset(set(df.columns))
    assert df["date"].is_monotonic_increasing


def test_chronological_split_has_no_time_leakage() -> None:
    """80:20 시계열 분할에서 테스트 데이터가 학습 데이터보다 미래 시점인지 확인합니다."""
    raw_df = load_raw_dataset(PROJECT_ROOT / "data" / "SeoulBikeData.csv")
    df, _ = preprocess_dataframe(raw_df)
    train_df, test_df = chronological_train_test_split(df, train_ratio=0.8)

    assert len(train_df) == 7008
    assert len(test_df) == 1752
    assert train_df["date"].max() < test_df["date"].min()


def test_all_expected_artifacts_generated() -> None:
    """모델 2종, 메타데이터, 성능 결과 파일, PNG 그래프 9종이 모두 생성되었는지 확인합니다."""
    expected_files = [
        PROJECT_ROOT / "models" / "linear_regression.joblib",
        PROJECT_ROOT / "models" / "random_forest.joblib",
        PROJECT_ROOT / "models" / "model_metadata.json",
        PROJECT_ROOT / "results" / "metrics_summary.json",
        PROJECT_ROOT / "results" / "model_comparison.csv",
        PROJECT_ROOT / "results" / "test_predictions.csv",
        PROJECT_ROOT / "results" / "eda_summary.json",
        PROJECT_ROOT / "charts" / "01_hourly_avg_rentals.png",
        PROJECT_ROOT / "charts" / "02_seasonal_avg_rentals.png",
        PROJECT_ROOT / "charts" / "03_temperature_vs_rentals.png",
        PROJECT_ROOT / "charts" / "04_rainfall_vs_rentals.png",
        PROJECT_ROOT / "charts" / "05_holiday_vs_nonholiday.png",
        PROJECT_ROOT / "charts" / "06_correlation_heatmap.png",
        PROJECT_ROOT / "charts" / "07_model_comparison.png",
        PROJECT_ROOT / "charts" / "08_actual_vs_predicted.png",
        PROJECT_ROOT / "charts" / "09_feature_importance.png",
    ]
    for path in expected_files:
        assert path.exists() and path.stat().st_size > 0, f"산출물 누락 또는 빈 파일: {path}"


def test_non_functioning_day_always_returns_zero() -> None:
    """서비스 미운영(No) 입력 시 두 모델 모두 반드시 0대를 예측하는지 검증합니다."""
    lr_model = joblib.load(PROJECT_ROOT / "models" / "linear_regression.joblib")
    rf_model = joblib.load(PROJECT_ROOT / "models" / "random_forest.joblib")

    sample = pd.DataFrame(
        [
            {
                "hour": 18,
                "temperature": 22.0,
                "humidity": 50.0,
                "wind_speed": 1.5,
                "visibility": 2000.0,
                "dew_point_temperature": 10.0,
                "solar_radiation": 0.5,
                "rainfall": 0.0,
                "snowfall": 0.0,
                "seasons": "Spring",
                "holiday": "No Holiday",
                "day_of_week": "Wednesday",
                "functioning_day": "No",
            }
        ]
    )
    lr_pred, _, _ = predict_with_rules(lr_model, sample, sample["functioning_day"])
    rf_pred, _, _ = predict_with_rules(rf_model, sample, sample["functioning_day"])

    assert lr_pred[0] == 0.0
    assert rf_pred[0] == 0.0


def test_negative_prediction_is_clipped_to_zero() -> None:
    """극한 기상 조건에서 선형회귀가 음수를 예측해도 최종 결과는 0 이상으로 보정되는지 검증합니다."""
    lr_model = joblib.load(PROJECT_ROOT / "models" / "linear_regression.joblib")
    rf_model = joblib.load(PROJECT_ROOT / "models" / "random_forest.joblib")

    extreme_cold_rain = pd.DataFrame(
        [
            {
                "hour": 3,
                "temperature": -18.0,
                "humidity": 98.0,
                "wind_speed": 6.0,
                "visibility": 100.0,
                "dew_point_temperature": -19.0,
                "solar_radiation": 0.0,
                "rainfall": 30.0,
                "snowfall": 8.0,
                "seasons": "Winter",
                "holiday": "Holiday",
                "day_of_week": "Sunday",
                "functioning_day": "Yes",
            }
        ]
    )
    lr_final, lr_raw, neg_cnt = predict_with_rules(lr_model, extreme_cold_rain, extreme_cold_rain["functioning_day"])
    rf_final, _, _ = predict_with_rules(rf_model, extreme_cold_rain, extreme_cold_rain["functioning_day"])

    assert lr_raw[0] < 0
    assert neg_cnt == 1
    assert lr_final[0] == 0.0
    assert rf_final[0] >= 0.0


def test_invalid_inputs_raise_value_error_and_inconsistent_weather_warns() -> None:
    """범위 초과/잘못된 범주는 ValueError, 물리적 비일관 조합은 경고 메시지를 반환하는지 확인합니다."""
    base = {
        "hour": 14,
        "temperature": 20.0,
        "humidity": 50.0,
        "wind_speed": 2.0,
        "visibility": 1500.0,
        "dew_point_temperature": 10.0,
        "solar_radiation": 1.0,
        "rainfall": 0.0,
        "snowfall": 0.0,
        "seasons": "Spring",
        "holiday": "No Holiday",
        "day_of_week": "Friday",
        "functioning_day": "Yes",
    }

    # 정상 입력 -> 오류 및 경고 없음
    cleaned, warnings = validate_prediction_input(base)
    assert cleaned["hour"] == 14
    assert warnings == []

    # 비정상 범위 (습도 150%) -> ValueError
    bad_humidity = dict(base, humidity=150.0)
    with pytest.raises(ValueError):
        validate_prediction_input(bad_humidity)

    # 잘못된 계절 문자열 -> ValueError
    bad_season = dict(base, seasons="Monsoon")
    with pytest.raises(ValueError):
        validate_prediction_input(bad_season)

    # 기상학적 비일관성 (이슬점 온도 > 기온) -> 경고 반환
    inconsistent = dict(base, temperature=10.0, dew_point_temperature=18.0)
    _, warn_list = validate_prediction_input(inconsistent)
    assert len(warn_list) >= 1


def test_demand_level_classification() -> None:
    """수요 수준 분류(낮음/보통/높음/미운영)가 임계값 기준대로 동작하는지 검증합니다."""
    metadata = json.loads((PROJECT_ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))
    low_t = metadata["demand_thresholds"]["low_max"]
    high_t = metadata["demand_thresholds"]["high_min"]

    assert classify_demand_level(0, low_t, high_t)["level"] == "미운영 / 수요 없음"
    assert classify_demand_level(low_t - 10, low_t, high_t)["level"] == "낮음"
    assert classify_demand_level((low_t + high_t) / 2, low_t, high_t)["level"] == "보통"
    assert classify_demand_level(high_t + 50, low_t, high_t)["level"] == "높음"


def test_streamlit_app_all_menus_and_prediction() -> None:
    """Streamlit AppTest로 5개 메뉴 렌더링 및 AI 예측 버튼 실행 시 예외가 없는지 검증합니다."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"대시보드 렌더링 오류: {at.exception}"

    # 2. AI 대여량 예측 메뉴 전환 및 버튼 클릭 테스트
    at.sidebar.radio[0].set_value("2. AI 대여량 예측").run()
    assert not at.exception, f"예측 페이지 렌더링 오류: {at.exception}"

    # 폼 제출 버튼 클릭
    at.button[-1].click().run()
    assert not at.exception, f"예측 실행 오류: {at.exception}"

    # 3. 데이터 분석 메뉴
    at.sidebar.radio[0].set_value("3. 데이터 분석").run()
    assert not at.exception, f"데이터 분석 페이지 오류: {at.exception}"

    # 4. AI 모델 성능 비교 메뉴
    at.sidebar.radio[0].set_value("4. AI 모델 성능 비교").run()
    assert not at.exception, f"모델 성능 비교 페이지 오류: {at.exception}"

    # 5. 프로젝트 소개 메뉴
    at.sidebar.radio[0].set_value("5. 프로젝트 소개").run()
    assert not at.exception, f"프로젝트 소개 페이지 오류: {at.exception}"
