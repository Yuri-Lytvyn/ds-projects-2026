"""Юніт-тести передобробки Проєкту 1: ознаки й валідація вхідних даних (pytest test_features.py)."""
import numpy as np
import pandas as pd
import pytest

from features import FEATURE_NAMES, FT_TO_KM, RAW_FEATURES, add_features
from predictor import HousePricePredictor

HOUSE = {"TOT_LVG_AREA": 2000, "LND_SQFOOT": 8000, "SPEC_FEAT_VAL": 5000, "age": 30, "structure_quality": 4,
         "month_sold": 6, "LATITUDE": 25.72, "LONGITUDE": -80.27, "OCEAN_DIST": 6300, "WATER_DIST": 500,
         "CNTR_DIST": 31750, "SUBCNTR_DI": 20000, "RAIL_DIST": 3000, "HWY_DIST": 8000, "avno60plus": 0}
REQUEST = {"living_area_m2": 180, "land_area_m2": 700, "extras_usd": 10000, "age": 25, "quality": 4, "month": 6}


def test_raw_row_matches_schema():
    assert set(HOUSE) == set(RAW_FEATURES)


def test_all_features_created_without_gaps():
    X = add_features(pd.DataFrame([HOUSE]))[FEATURE_NAMES]
    assert X.shape == (1, 22) and not X.isna().any().any()


def test_engineered_values():
    r = add_features(pd.DataFrame([HOUSE])).iloc[0]
    assert r["living_to_land"] == pytest.approx(0.25)
    assert r["log_living_area"] == pytest.approx(np.log1p(2000))
    assert r["ocean_km"] == pytest.approx(6300 * FT_TO_KM)          # ≈ 1,92 км
    assert r["rot_45"] == pytest.approx(25.72 - 80.27)
    assert r["rot_m45"] == pytest.approx(25.72 + 80.27)


def test_zero_land_does_not_break_ratio():
    r = add_features(pd.DataFrame([{**HOUSE, "LND_SQFOOT": 0}])).iloc[0]
    assert np.isfinite(r["living_to_land"])


def test_input_frame_is_not_modified():
    df = pd.DataFrame([HOUSE])
    add_features(df)
    assert list(df.columns) == list(HOUSE)


def test_validation_accepts_correct_request():
    HousePricePredictor.validate(REQUEST)


@pytest.mark.parametrize("field, value", [("quality", 7), ("living_area_m2", 10), ("month", 13), ("age", -1)])
def test_validation_rejects_out_of_range(field, value):
    with pytest.raises(ValueError, match=field):
        HousePricePredictor.validate({**REQUEST, field: value})


def test_validation_rejects_missing_field():
    with pytest.raises(ValueError, match="Відсутнє поле: age"):
        HousePricePredictor.validate({k: v for k, v in REQUEST.items() if k != "age"})
