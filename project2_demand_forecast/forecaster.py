"""Моделі Проєкту 2: Prophet з регресорами, глобальний LightGBM і їх комбінації для 30 рядів Walmart."""
import logging
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from walmart_features import (CATEGORICAL, HORIZON, LGB_FEATURES, STORES, WEATHER, add_calendar_features,
                              add_lag_features, climate_norm)

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
PROPHET_REGRESSORS = ["snap"] + WEATHER
# гнучкий тренд (changepoint_prior_scale=0.3) і зламки тренду аж до 95 % історії — підібрано на бектесті
PROPHET_PARAMS = dict(yearly_seasonality=10, weekly_seasonality=True, daily_seasonality=False,
                      changepoint_prior_scale=0.3, changepoint_range=0.95, seasonality_mode="multiplicative")
LGB_PARAMS = dict(objective="tweedie", tweedie_variance_power=1.1, n_estimators=900, learning_rate=0.03,
                  num_leaves=31, min_child_samples=40, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  reg_lambda=1.0, random_state=42, verbose=-1, n_jobs=-1)
# модель корекції залишків Prophet: проста й сильно регуляризована (залишки здебільшого — шум)
RESIDUAL_PARAMS = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                       feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, reg_lambda=10.0,
                       random_state=42, verbose=-1, n_jobs=-1)


def holidays_frame(known):
    """Події календаря M5 у форматі Prophet (усі дати до кінця даних, щоб модель знала й майбутні свята)."""
    ev = known.drop_duplicates("date")
    rows = [(d, n) for col in ["event", "event2"] for d, n in zip(ev["date"], ev[col]) if isinstance(n, str) and n]
    return pd.DataFrame(rows, columns=["ds", "holiday"]).assign(lower_window=0, upper_window=0)


def build_frame(sales, known, weather, cutoff, until, ev_codes):
    """Таблиця «магазин × категорія × день» до дати until.

    Після cutoff (останній відомий день) продажі невідомі, а погоду замінено кліматичною нормою —
    рівно так, як буде під час справжнього прогнозу.
    """
    df = known[known["date"] <= until].merge(sales[["date", "store", "cat", "units"]],
                                              on=["date", "store", "cat"], how="left")
    df.loc[df["date"] > cutoff, "units"] = np.nan
    df["state"] = df["store"].str[:2]
    df = df.merge(weather, on=["date", "state"], how="left")
    fut = df["date"] > cutoff
    if fut.any():
        for state in df.loc[fut, "state"].unique():
            m = fut & (df["state"] == state)
            dates = df.loc[m, "date"].drop_duplicates().sort_values()
            norm = climate_norm(weather, dates, state, cutoff).set_index(dates.values)
            df.loc[m, WEATHER] = norm.loc[df.loc[m, "date"]].values
    return add_lag_features(add_calendar_features(df, ev_codes))


def _fit_prophet_series(key, train_df, predict_df, holidays):
    warnings.filterwarnings("ignore")
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    from prophet import Prophet
    from prophet.serialize import model_to_json

    m = Prophet(**PROPHET_PARAMS, holidays=holidays)
    for r in PROPHET_REGRESSORS:
        m.add_regressor(r, mode="multiplicative")
    m.fit(train_df.rename(columns={"date": "ds", "units": "y"})[["ds", "y"] + PROPHET_REGRESSORS])
    full = pd.concat([train_df, predict_df])[["date"] + PROPHET_REGRESSORS].rename(columns={"date": "ds"})
    fc = m.predict(full)
    out = pd.DataFrame({"date": fc["ds"].values, "store": key[0], "cat": key[1],
                        "prophet": np.clip(fc["yhat"].values, 0, None)})
    return key, out, model_to_json(m)


def fit_prophet_all(frame, cutoff, holidays, n_jobs=-1):
    """Окрема модель Prophet на кожен із 30 рядів; повертає прогнози на всі дати frame і моделі (JSON)."""
    tasks = []
    for key, g in frame.groupby(["store", "cat"]):
        tasks.append(delayed(_fit_prophet_series)(key, g[g["date"] <= cutoff], g[g["date"] > cutoff], holidays))
    results = Parallel(n_jobs=n_jobs)(tasks)
    preds = pd.concat([r[1] for r in results], ignore_index=True)
    return preds, {f"{k[0]}|{k[1]}": js for k, _, js in results}


def fit_lgb(train, target, extra=(), params=None):
    feats = LGB_FEATURES + list(extra)
    model = lgb.LGBMRegressor(**(params or LGB_PARAMS))
    model.fit(train[feats], target, categorical_feature=CATEGORICAL)
    return model, feats


def train_rows(frame, cutoff):
    return frame[(frame["date"] <= cutoff) & frame["lag_364"].notna()]


def combine(prophet, lgbm, residual):
    """Три варіанти поєднання: середнє двох моделей і гібрид (Prophet + LightGBM-поправка залишків)."""
    return {"Prophet": prophet, "LightGBM": lgbm, "Ансамбль": (prophet + lgbm) / 2,
            "Гібрид": np.clip(prophet + residual, 0, None)}


class WalmartForecaster:
    """Модель для сервісу: прогноз продажів трьох категорій магазину Walmart на 1–28 днів після 22.05.2016."""

    def __init__(self, prophet_json, lgb_model, lgb_feats, res_model, res_feats, history, known, weather,
                 ev_codes, best, q90):
        self.prophet_json = prophet_json
        self.lgb_model, self.lgb_feats = lgb_model, lgb_feats
        self.res_model, self.res_feats = res_model, res_feats
        self.history = history     # останні 400 днів продажів (для лагів)
        self.known = known         # SNAP, події, знижки, асортимент — відомі наперед
        self.weather = weather     # погода до 22.05.2016 (для кліматичної норми)
        self.ev_codes = ev_codes   # коди подій календаря, як під час навчання
        self.best = best           # назва найкращого варіанта за бектестом
        self.q90 = q90             # 90-й перцентиль відносної похибки за категоріями (для запасу)
        self._cache = {}

    @property
    def last_date(self):
        return self.history["date"].max()

    def _prophet(self, key):
        if key not in self._cache:
            from prophet.serialize import model_from_json
            m = model_from_json(self.prophet_json[key])
            m.uncertainty_samples = 0  # інтервали не потрібні — прогноз утричі швидший
            self._cache[key] = m
        return self._cache[key]

    def predict(self, store, horizon=HORIZON, snap=True, all_models=False):
        """Прогноз для трьох категорій магазину. snap=False — сценарій «без днів виплат SNAP»."""
        if store not in STORES:
            raise KeyError(f"Невідомий магазин: {store}. Доступні: {list(STORES)}")
        if not 1 <= int(horizon) <= HORIZON:
            raise ValueError(f"Горизонт прогнозу має бути від 1 до {HORIZON} днів")
        until = self.last_date + pd.Timedelta(days=int(horizon))
        known = self.known[(self.known["store"] == store) & (self.known["date"] <= until)].copy()
        if not snap:
            known.loc[known["date"] > self.last_date, "snap"] = 0
        frame = build_frame(self.history[self.history["store"] == store], known, self.weather,
                            self.last_date, until, self.ev_codes)
        frame = frame[frame["date"] > self.last_date].sort_values(["cat", "date"])
        p = np.concatenate([np.clip(self._prophet(f"{store}|{c}").predict(
            frame[frame["cat"] == c][["date"] + PROPHET_REGRESSORS].rename(columns={"date": "ds"}))["yhat"].values,
            0, None) for c in sorted(frame["cat"].unique())])
        frame["prophet"] = p
        variants = combine(p, np.clip(self.lgb_model.predict(frame[self.lgb_feats]), 0, None),
                           self.res_model.predict(frame[self.res_feats]))
        frame["forecast"] = np.round(variants[self.best])
        if all_models:
            for n, v in variants.items():
                frame[n] = np.round(v)
        cols = ["date", "cat", "forecast", "snap", "event", "temp"] + (list(variants) if all_models else [])
        return frame[cols].reset_index(drop=True)

