"""Юніт-тести ознак Проєкту 2: лаги й погода не «підглядають» у майбутнє (pytest test_features.py)."""
import numpy as np
import pandas as pd
import pytest

from walmart_features import WEATHER, add_calendar_features, add_lag_features, climate_norm


def series(n=500):
    dates = pd.date_range("2015-01-01", periods=n, freq="D")
    return pd.DataFrame({"date": dates, "store": "CA_1", "cat": "FOODS", "units": np.arange(n, dtype=float),
                         "event": ""})


def test_lag_values():
    df = add_lag_features(series())
    r = df.iloc[400]
    assert r["lag_28"] == 400 - 28 and r["lag_364"] == 400 - 364
    assert r["roll_mean_7"] == pytest.approx(np.mean(np.arange(400 - 34, 400 - 27)))
    assert r["dow_mean_4w"] == pytest.approx(np.mean([372, 365, 358, 351]))


def test_features_do_not_use_last_28_days():
    """Ознаки дня t залежать лише від продажів до t−28: зміна днів t−27…t їх не змінює."""
    base = series()
    changed = base.copy()
    changed.loc[changed.index[-28:], "units"] = 10 ** 6
    cols = [c for c in add_lag_features(base.copy()).columns if c.startswith(("lag_", "roll_", "dow_mean"))]
    a, b = add_lag_features(base)[cols].iloc[-1], add_lag_features(changed)[cols].iloc[-1]
    pd.testing.assert_series_equal(a, b)


def test_lags_are_computed_per_series():
    two = pd.concat([series(100), series(100).assign(store="TX_1", units=1000.0)], ignore_index=True)
    df = add_lag_features(two)
    tx = df[df["store"] == "TX_1"]
    assert tx["lag_28"].dropna().eq(1000).all()        # лаги TX_1 не беруться з ряду CA_1


def test_climate_norm_ignores_weather_after_cutoff():
    dates = pd.date_range("2012-01-01", "2016-06-30", freq="D")
    w = pd.DataFrame({"date": dates, "state": "WI", "temp": 10.0, "precip": 1.0, "snow": 0.0})
    future = w["date"] > "2016-05-22"
    w_spoiled = w.copy()
    w_spoiled.loc[future, WEATHER] = 999.0
    target = pd.date_range("2016-05-23", periods=5)
    a = climate_norm(w, target, "WI", pd.Timestamp("2016-05-22"))
    b = climate_norm(w_spoiled, target, "WI", pd.Timestamp("2016-05-22"))
    pd.testing.assert_frame_equal(a, b)
    assert a["temp"].eq(10.0).all()


def test_calendar_features_and_unknown_event():
    df = series(10).assign(event=["Christmas"] + [""] * 8 + ["NewEvent"])
    out = add_calendar_features(df, {"Christmas": 5})
    assert out["event_code"].tolist() == [5] + [0] * 9     # невідома подія → 0, а не помилка
    assert out["dow"].iloc[0] == pd.Timestamp("2015-01-01").dayofweek and out["dom"].iloc[0] == 1
