"""Сервісний шар: перетворює зрозумілі параметри будинку (м², район) на ознаки моделі і повертає прогноз."""
import json
import os

import joblib
import numpy as np
import pandas as pd

from features import FEATURE_NAMES, NEIGHBORHOODS, SQFT_TO_M2, add_features, explain_price

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")


class HousePricePredictor:
    def __init__(self, model_dir=MODEL_DIR):
        self.model = joblib.load(os.path.join(model_dir, "price_model.pkl"))
        self.lookup = joblib.load(os.path.join(model_dir, "location_lookup.pkl"))
        with open(os.path.join(model_dir, "model_info.json"), encoding="utf-8") as f:
            self.info = json.load(f)
        self.interval = self.info["interval_80"]

    @staticmethod
    def validate(p):
        rules = {"living_area_m2": (30, 600), "land_area_m2": (50, 6000), "extras_usd": (0, 200000),
                 "age": (0, 120), "quality": (1, 5), "month": (1, 12)}
        for k, (lo, hi) in rules.items():
            if k not in p:
                raise ValueError(f"Відсутнє поле: {k}")
            if not lo <= float(p[k]) <= hi:
                raise ValueError(f"Поле {k}={p[k]} поза межами [{lo}; {hi}]")

    def location(self, p):
        if "neighborhood" in p:
            if p["neighborhood"] not in NEIGHBORHOODS:
                raise ValueError(f"Невідомий район. Доступні: {', '.join(NEIGHBORHOODS)}")
            lat, lon = NEIGHBORHOODS[p["neighborhood"]]
        elif "lat" in p and "lon" in p:
            lat, lon = float(p["lat"]), float(p["lon"])
            if not (25.4 <= lat <= 26.0 and -80.6 <= lon <= -80.1):
                raise ValueError("Координати поза межами Маямі")
        else:
            raise ValueError("Вкажіть neighborhood або lat і lon")
        return self.lookup.lookup(lat, lon)

    def features(self, p):
        self.validate(p)
        loc = self.location(p)
        row = {
            "TOT_LVG_AREA": float(p["living_area_m2"]) / SQFT_TO_M2,
            "LND_SQFOOT": float(p["land_area_m2"]) / SQFT_TO_M2,
            "SPEC_FEAT_VAL": float(p["extras_usd"]),
            "age": float(p["age"]), "structure_quality": int(p["quality"]), "month_sold": int(p["month"]),
            **{k: v for k, v in loc.items() if k != "nearest_km"},
        }
        return add_features(pd.DataFrame([row]))[FEATURE_NAMES], loc

    def predict(self, p, explain=True):
        X, loc = self.features(p)
        price = float(self.model.predict(X)[0])
        out = {
            "predicted_price": round(price, -2),
            "price_range": {"min": round(price * (1 + self.interval["low"]), -2),
                            "max": round(price * (1 + self.interval["high"]), -2)},
            "currency": "USD",
            "location": {"lat": loc["LATITUDE"], "lon": loc["LONGITUDE"],
                         "ocean_km": round(loc["OCEAN_DIST"] * 0.0003048, 2),
                         "center_km": round(loc["CNTR_DIST"] * 0.0003048, 2),
                         "airport_noise": bool(loc["avno60plus"]), "nearest_sale_km": round(loc["nearest_km"], 2)},
        }
        if explain:
            base, expl = explain_price(self.model.models[1], X)
            out["average_house_price"] = round(base, -2)
            out["factors"] = [{"factor": r.factor, "effect_pct": round(r.pct, 1)} for r in expl.itertuples()]
        return out
