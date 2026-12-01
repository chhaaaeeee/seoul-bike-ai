"""
서울 공공자전거(따릉이) 대여량 예측 시스템 - 데이터 전처리 및 예측 공통 모듈
==========================================================================
[코드 출처 안내]
- 이 파일은 AI 리터러시 프로젝트 구현을 위해 새롭게 작성된(AI 지원 생성) 코드입니다.
- scikit-learn, pandas, NumPy의 공식 문서에 제시된 표준 전처리 패턴(ColumnTransformer,
  Pipeline 등)을 참고하여 서울 공공자전거 데이터셋에 맞게 구성하였습니다.

[초보자를 위한 핵심 개념]
- train_model.py(모델 학습)와 app.py(웹 서비스)가 똑같은 전처리 규칙을 사용하도록
  공통 함수와 상수를 한 파일에 모아 두었습니다.
- 이렇게 하면 학습할 때와 실제 예측할 때 컬럼 이름이나 요일 변환 방식이 달라져서
  생기는 오류(학습-서비스 불일치)를 막을 수 있습니다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# =============================================================================
# 1. 원본 CSV 컬럼명 <-> 내부 표준 컬럼명 매핑
#    원본 UCI CSV 파일은 'Temperature(°C)'처럼 특수문자(°C)와 공백이 포함되어 있어
#    코드에서 안전하게 다루기 위해 영문 표준 이름으로 정리합니다.
# =============================================================================
RAW_TO_CLEAN_COLUMNS: dict[str, str] = {
    "Date": "date",
    "Rented Bike Count": "rented_bike_count",
    "Hour": "hour",
    "Temperature(°C)": "temperature",
    "Humidity(%)": "humidity",
    "Wind speed (m/s)": "wind_speed",
    "Visibility (10m)": "visibility",
    "Dew point temperature(°C)": "dew_point_temperature",
    "Solar Radiation (MJ/m2)": "solar_radiation",
    "Rainfall(mm)": "rainfall",
    "Snowfall (cm)": "snowfall",
    "Seasons": "seasons",
    "Holiday": "holiday",
    "Functioning Day": "functioning_day",
}

# 모델 입력으로 사용하는 수치형 변수 9개
NUMERIC_FEATURES: list[str] = [
    "hour",
    "temperature",
    "humidity",
    "wind_speed",
    "visibility",
    "dew_point_temperature",
    "solar_radiation",
    "rainfall",
    "snowfall",
]

# 모델 입력으로 사용하는 범주형 변수 3개
# (functioning_day는 'No'일 때 대여량이 구조적으로 0이므로 규칙으로 별도 처리)
CATEGORICAL_FEATURES: list[str] = [
    "seasons",
    "holiday",
    "day_of_week",
]

# 모델에 최종 입력되는 12개 피처 (서비스 운영일은 예측 단계에서 규칙으로 적용)
MODEL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# 타깃(예측 대상) 변수
TARGET_COLUMN: str = "rented_bike_count"

# 요일 숫자(0~6) -> 영문 / 한국어 매핑 (pandas.dt.dayofweek 기준: 0=월요일, 6=일요일)
DAY_OF_WEEK_EN: dict[int, str] = {
    0: "Monday",
    1: "Tuesday",
    2: "Wednesday",
    3: "Thursday",
    4: "Friday",
    5: "Saturday",
    6: "Sunday",
}

DAY_OF_WEEK_KO: dict[str, str] = {
    "Monday": "월요일",
    "Tuesday": "화요일",
    "Wednesday": "수요일",
    "Thursday": "목요일",
    "Friday": "금요일",
    "Saturday": "토요일",
    "Sunday": "일요일",
}

SEASON_KO: dict[str, str] = {
    "Spring": "봄",
    "Summer": "여름",
    "Autumn": "가을",
    "Winter": "겨울",
}

HOLIDAY_KO: dict[str, str] = {
    "No Holiday": "평일/일반일 (비공휴일)",
    "Holiday": "공휴일",
}

FUNCTIONING_KO: dict[str, str] = {
    "Yes": "운영함",
    "No": "미운영 (점검/중단)",
}

# 한국어 변수명 (그래프 및 표 출력용)
FEATURE_LABELS_KO: dict[str, str] = {
    "hour": "시간대 (시)",
    "temperature": "기온 (°C)",
    "humidity": "습도 (%)",
    "wind_speed": "풍속 (m/s)",
    "visibility": "가시거리 (10m)",
    "dew_point_temperature": "이슬점 온도 (°C)",
    "solar_radiation": "일사량 (MJ/m²)",
    "rainfall": "강수량 (mm)",
    "snowfall": "적설량 (cm)",
    "seasons": "계절",
    "holiday": "공휴일 여부",
    "day_of_week": "요일",
    "functioning_day": "서비스 운영 여부",
    "rented_bike_count": "시간당 자전거 대여량 (대)",
}

# 허용 입력 범위 (비정상적인 입력값 예외 처리용)
# 실제 서울 기상 관측 가능 범위와 UCI 데이터셋 범위를 반영하였습니다.
VALID_INPUT_RANGES: dict[str, tuple[float, float]] = {
    "hour": (0, 23),
    "temperature": (-30.0, 45.0),
    "humidity": (0.0, 100.0),
    "wind_speed": (0.0, 30.0),
    "visibility": (0.0, 2000.0),
    "dew_point_temperature": (-40.0, 35.0),
    "solar_radiation": (0.0, 5.0),
    "rainfall": (0.0, 100.0),
    "snowfall": (0.0, 50.0),
}

VALID_CATEGORIES: dict[str, list[str]] = {
    "seasons": ["Spring", "Summer", "Autumn", "Winter"],
    "holiday": ["No Holiday", "Holiday"],
    "day_of_week": [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ],
    "functioning_day": ["Yes", "No"],
}


def load_raw_dataset(csv_path: str | Path) -> pd.DataFrame:
    """
    UCI Seoul Bike Sharing Demand CSV 파일을 읽어 데이터프레임으로 반환합니다.

    원본 CSV 파일은 기온 기호(°) 때문에 UTF-8이 아닌 'cp1252'(또는 'latin1')로
    인코딩되어 있습니다. 인코딩 오류를 방지하기 위해 순차적으로 읽기를 시도합니다.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"데이터셋 파일을 찾을 수 없습니다: {path}")

    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "cp1252", "latin1"):
        try:
            df = pd.read_csv(path, encoding=encoding)
            # 컬럼명 앞뒤 공백 정리
            df.columns = [c.strip() for c in df.columns]
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
            continue

    raise RuntimeError(f"CSV 파일 인코딩을 해석할 수 없습니다: {last_error}")


def preprocess_dataframe(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    원본 데이터프레임을 전처리하여 분석 및 학습에 바로 사용할 수 있는 형태로 변환합니다.

    수행 작업:
    1. 결측값 및 중복 데이터 개수 점검 (리포트용 감사 정보 기록)
    2. 특수문자가 포함된 컬럼명을 내부 표준 영문 컬럼명으로 통일
    3. 'Date' 문자열(DD/MM/YYYY)을 datetime 자료형으로 변환
    4. 날짜에서 요일(day_of_week) 파생 변수 추출
    5. 수치형/범주형 자료형 명시적 변환
    6. 시간 순서(date, hour)로 오름차순 정렬 (시계열 분할 시 미래 정보 유출 방지)
    """
    df = raw_df.copy()

    # 1. 원본 데이터 품질 점검
    missing_before = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    duplicate_rows = int(df.duplicated().sum())

    # 2. 컬럼명 표준화 (일부 환경에서 '°' 문자가 다르게 디코딩될 수 있어 보정)
    rename_map: dict[str, str] = {}
    for col in df.columns:
        if col in RAW_TO_CLEAN_COLUMNS:
            rename_map[col] = RAW_TO_CLEAN_COLUMNS[col]
        elif col.startswith("Temperature"):
            rename_map[col] = "temperature"
        elif col.startswith("Dew point temperature"):
            rename_map[col] = "dew_point_temperature"
    df = df.rename(columns=rename_map)

    required_cols = set(RAW_TO_CLEAN_COLUMNS.values())
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"필수 컬럼이 누락되었습니다: {sorted(missing_cols)}")

    # 중복 행이 존재하면 제거 (UCI 원본에는 0건)
    if duplicate_rows > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # 3. 날짜(Date) 자료형 변환 (UCI 원본 형식: 일/월/연도 -> dayfirst=True)
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="raise")

    # 4. 날짜에서 요일 추출 (0=월요일 ~ 6=일요일 -> 영문 요일명)
    df["day_of_week_num"] = df["date"].dt.dayofweek
    df["day_of_week"] = df["day_of_week_num"].map(DAY_OF_WEEK_EN)

    # 5. 자료형 명시적 변환
    df["rented_bike_count"] = pd.to_numeric(df["rented_bike_count"], errors="raise").astype(int)
    df["hour"] = pd.to_numeric(df["hour"], errors="raise").astype(int)
    for col in NUMERIC_FEATURES:
        if col != "hour":
            df[col] = pd.to_numeric(df[col], errors="raise").astype(float)

    for col in ("seasons", "holiday", "functioning_day", "day_of_week"):
        df[col] = df[col].astype(str).str.strip()

    # 6. 시간 순서대로 정렬 (과거 -> 미래)
    df = df.sort_values(by=["date", "hour"]).reset_index(drop=True)

    # 서비스 미운영 데이터 확인
    non_functioning_df = df[df["functioning_day"] == "No"]
    non_functioning_count = int(len(non_functioning_df))
    non_functioning_nonzero = int((non_functioning_df["rented_bike_count"] != 0).sum())

    audit_info: dict[str, Any] = {
        "total_rows": int(len(df)),
        "total_columns_raw": int(raw_df.shape[1]),
        "missing_values_total": int(sum(missing_before.values())),
        "missing_values_by_column": missing_before,
        "duplicate_rows": duplicate_rows,
        "date_min": df["date"].min().strftime("%Y-%m-%d"),
        "date_max": df["date"].max().strftime("%Y-%m-%d"),
        "functioning_yes_count": int((df["functioning_day"] == "Yes").sum()),
        "functioning_no_count": non_functioning_count,
        "non_functioning_nonzero_rentals": non_functioning_nonzero,
    }
    return df, audit_info


def chronological_train_test_split(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    시간 순서에 따라 데이터를 학습용(80%)과 테스트용(20%)으로 분리합니다.

    [왜 무작위로 섞지 않나요?]
    자전거 대여량은 시간의 흐름을 가진 시계열 데이터입니다.
    무작위로 섞으면 미래 시점의 데이터가 학습에 포함되어 실제 예측보다
    성능이 부풀려지는 '데이터 유출(Data Leakage)'이 발생할 수 있습니다.
    """
    if not (0.5 <= train_ratio <= 0.95):
        raise ValueError("train_ratio는 0.5 이상 0.95 이하로 설정해야 합니다.")

    # 이미 정렬되어 있더라도 안전하게 시간순 정렬 보장
    df_sorted = df.sort_values(by=["date", "hour"]).reset_index(drop=True)
    split_index = int(len(df_sorted) * train_ratio)

    train_df = df_sorted.iloc[:split_index].copy().reset_index(drop=True)
    test_df = df_sorted.iloc[split_index:].copy().reset_index(drop=True)
    return train_df, test_df


def validate_prediction_input(user_input: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """
    웹 서비스나 테스트에서 전달된 입력값이 정상적인지 검증합니다.

    반환값:
    - cleaned: 자료형이 정리된 입력 딕셔너리
    - warnings: 물리적으로 부자연스럽지만 예측은 가능한 경우의 안내 메시지 목록
                (예: 이슬점 온도가 기온보다 높은 경우)

    잘못된 범위나 허용되지 않은 범주값이 들어오면 ValueError를 발생시킵니다.
    """
    errors: list[str] = []
    warnings: list[str] = []
    cleaned: dict[str, Any] = {}

    # 1. 수치형 입력 검증
    for col, (min_val, max_val) in VALID_INPUT_RANGES.items():
        if col not in user_input:
            errors.append(f"필수 입력 항목 '{FEATURE_LABELS_KO.get(col, col)}'이(가) 누락되었습니다.")
            continue

        raw_val = user_input[col]
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            errors.append(f"'{FEATURE_LABELS_KO.get(col, col)}'은(는) 숫자로 입력해야 합니다.")
            continue

        if np.isnan(val) or np.isinf(val):
            errors.append(f"'{FEATURE_LABELS_KO.get(col, col)}'에 유효하지 않은 숫자(NaN/Inf)가 입력되었습니다.")
            continue

        if val < min_val or val > max_val:
            errors.append(
                f"'{FEATURE_LABELS_KO.get(col, col)}'은(는) {min_val} ~ {max_val} 범위여야 합니다. (입력값: {val})"
            )
            continue

        cleaned[col] = int(round(val)) if col == "hour" else val

    # 2. 범주형 입력 검증
    for col, allowed in VALID_CATEGORIES.items():
        if col not in user_input:
            errors.append(f"필수 선택 항목 '{FEATURE_LABELS_KO.get(col, col)}'이(가) 누락되었습니다.")
            continue

        val_str = str(user_input[col]).strip()
        if val_str not in allowed:
            errors.append(
                f"'{FEATURE_LABELS_KO.get(col, col)}'의 값 '{val_str}'은(는) 허용되지 않습니다. 허용값: {allowed}"
            )
            continue
        cleaned[col] = val_str

    if errors:
        raise ValueError("\n".join(errors))

    # 3. 기상학적 일관성 경고 (예측은 수행하되 사용자에게 알림)
    if cleaned["dew_point_temperature"] > cleaned["temperature"]:
        warnings.append(
            "이슬점 온도("
            f"{cleaned['dew_point_temperature']:.1f}°C)가 현재 기온({cleaned['temperature']:.1f}°C)보다 높게 입력되었습니다. "
            "실제 대기에서는 이슬점 온도가 기온 이하이므로 예측 정확도가 떨어질 수 있습니다."
        )

    if cleaned["temperature"] > 5.0 and cleaned["snowfall"] > 0.0:
        warnings.append(
            f"기온이 {cleaned['temperature']:.1f}°C로 영상임에도 적설량({cleaned['snowfall']:.1f}cm)이 입력되었습니다. "
            "학습 데이터에 드문 조합이므로 해석에 주의해 주세요."
        )

    if cleaned["hour"] in (0, 1, 2, 3, 4, 22, 23) and cleaned["solar_radiation"] > 0.2:
        warnings.append(
            f"야간 시간대({cleaned['hour']}시)에 일사량({cleaned['solar_radiation']:.2f} MJ/m²)이 높게 입력되었습니다."
        )

    return cleaned, warnings


def predict_with_rules(
    model: Any,
    input_df: pd.DataFrame,
    functioning_day_series: pd.Series,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    학습된 회귀 모델을 사용해 예측하고, 두 가지 도메인 후처리 규칙을 적용합니다.

    [후처리 규칙]
    1. 서비스 미운영 처리: functioning_day == 'No'인 행은 실제 대여가 불가능하므로 0으로 설정합니다.
    2. 음수 예측값 처리: 다중 선형회귀 등은 구조적으로 음수 대여량을 예측할 수 있습니다.
       자전거 대여량은 0대 미만이 될 수 없으므로 0 미만 값은 0으로 보정(clipping)합니다.

    반환값:
    - final_preds: 후처리(미운영 0 + 음수 0 보정)가 적용된 최종 예측값 배열
    - raw_preds: 모델이 직접 출력한 원본 예측값 배열 (분석/디버깅용)
    - negative_clipped_count: 운영일 중 음수 예측되어 0으로 보정된 건수
    """
    raw_preds = np.asarray(model.predict(input_df[MODEL_FEATURES]), dtype=float)
    is_operating = (functioning_day_series.astype(str).str.strip() == "Yes").to_numpy()

    # 운영일 중 음수로 예측된 건수 집계
    negative_clipped_count = int(np.sum((raw_preds < 0) & is_operating))

    # 규칙 적용: 음수는 0으로 보정, 서비스 미운영은 무조건 0
    clipped_preds = np.clip(raw_preds, 0.0, None)
    final_preds = np.where(is_operating, clipped_preds, 0.0)

    return final_preds, raw_preds, negative_clipped_count


def classify_demand_level(
    predicted_count: float,
    low_threshold: float,
    high_threshold: float,
) -> dict[str, str]:
    """
    예측된 시간당 대여량을 실제 데이터 분포 기준에 따라 '낮음 / 보통 / 높음'으로 분류합니다.

    기준은 학습 데이터(서비스 운영 시간) 대여량의 삼분위수(하위 33.3%, 상위 33.3%)를 사용합니다.
    """
    if predicted_count <= 0:
        return {
            "level": "미운영 / 수요 없음",
            "badge_color": "#64748B",
            "description": "서비스 미운영 상태이거나 예상 대여량이 0대입니다.",
        }
    if predicted_count < low_threshold:
        return {
            "level": "낮음",
            "badge_color": "#2563EB",
            "description": f"운영 시간 기준 하위 33.3%({low_threshold:.0f}대 미만)에 해당하는 한산한 수요입니다.",
        }
    if predicted_count < high_threshold:
        return {
            "level": "보통",
            "badge_color": "#00A862",
            "description": f"운영 시간 기준 중위 구간({low_threshold:.0f}대 ~ {high_threshold:.0f}대 미만)에 해당하는 일반적인 수요입니다.",
        }
    return {
        "level": "높음",
        "badge_color": "#D97706",
        "description": f"운영 시간 기준 상위 33.3%({high_threshold:.0f}대 이상)에 해당하는 높은 수요입니다. 자전거 재배치가 필요할 수 있습니다.",
    }
