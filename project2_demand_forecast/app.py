"""
Flask REST API «Попит у Walmart»: прогноз щоденних продажів трьох категорій товарів магазину на 1–28 днів.

Модель навчена на реальних продажах до 22.05.2016; прогноз робиться на дні з 23.05.2016,
для яких відомі й реальні продажі, тому відповідь містить їх для порівняння.

Ендпоінти:
  GET  /health     — стан сервісу
  GET  /catalog    — магазини, категорії, період навчання, точність моделі
  GET  /exam       — підсумок «іспиту»: похибка на 28 днях, яких модель не бачила
  POST /forecast   — прогноз: {"store": "CA_1", "horizon": 14, "snap": true}

Запуск: python app.py  (порт 5001)
"""
import json
import logging
import os

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

from walmart_features import BASE_DIR, CATS, DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
log = logging.getLogger("walmart-api")

app = Flask(__name__)
app.json.ensure_ascii = False
forecaster = joblib.load(os.path.join(BASE_DIR, "models", "walmart_forecaster.pkl"))
with open(os.path.join(BASE_DIR, "models", "catalog.json"), encoding="utf-8") as f:
    CATALOG = json.load(f)
with open(os.path.join(BASE_DIR, "metrics.json"), encoding="utf-8") as f:
    METRICS = json.load(f)
ACTUAL = pd.read_csv(os.path.join(DATA_DIR, "walmart_exam.csv"), parse_dates=["date"])


def make_forecast(data):
    store = str(data["store"])
    if store not in CATALOG["stores"]:
        raise ValueError(f"Невідомий магазин {store}. Доступні: {list(CATALOG['stores'])}")
    snap = data.get("snap", True)
    if not isinstance(snap, bool):
        raise ValueError("snap має бути true або false")
    fc = forecaster.predict(store, horizon=int(data.get("horizon", 14)), snap=snap)
    fc = fc.merge(ACTUAL[ACTUAL["store"] == store][["date", "cat", "units"]], on=["date", "cat"], how="left")
    totals = {}
    for cat, g in fc.groupby("cat"):
        t = {"forecast": int(g["forecast"].sum()), "recommended_stock_90":
             int(round(g["forecast"].sum() * (1 + forecaster.q90[cat])))}
        if g["units"].notna().all():
            t["actual"] = int(g["units"].sum())
            t["wape_pct"] = round(float(np.abs(g["forecast"] - g["units"]).sum() / g["units"].sum() * 100), 2)
        totals[cat] = t
    daily = []
    for d, g in fc.groupby("date"):
        row = {"date": d.strftime("%Y-%m-%d"), "snap": int(g["snap"].iloc[0]), "event": g["event"].iloc[0] or None}
        for cat in CATS:
            r = g[g["cat"] == cat].iloc[0]
            row[cat] = {"forecast": int(r["forecast"]), "actual": None if pd.isna(r["units"]) else int(r["units"])}
        daily.append(row)
    return {"store": store, "store_name": CATALOG["stores"][store], "model": forecaster.best,
            "trained_until": CATALOG["train_end"], "horizon": len(daily), "snap": snap,
            "totals": totals, "daily": daily}


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": forecaster.best, "trained_until": CATALOG["train_end"]})


@app.route("/catalog")
def catalog():
    return jsonify(CATALOG)


@app.route("/exam")
def exam():
    e = METRICS["exam"]
    return jsonify({"window": e["window"], "model": METRICS["best"],
                    "wape_pct": round(e["metrics"][METRICS["best"]]["WAPE_pct"], 2),
                    "bias_pct": round(e["metrics"][METRICS["best"]]["Bias_pct"], 2),
                    "naive_wape_pct": round(e["metrics"]["Seasonal Naive"]["WAPE_pct"], 2),
                    "per_category_wape": {k: round(v[METRICS["best"]], 2) for k, v in e["per_category_wape"].items()},
                    "totals": e["totals"]})


@app.route("/forecast", methods=["POST"])
def forecast():
    try:
        data = request.get_json(force=True, silent=True)
        if not isinstance(data, dict) or "store" not in data:
            raise ValueError("Очікується JSON-об'єкт з полем store, наприклад {\"store\": \"CA_1\"}")
        result = make_forecast(data)
        log.info("forecast store=%s horizon=%s snap=%s", data["store"], result["horizon"], result["snap"])
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001)
