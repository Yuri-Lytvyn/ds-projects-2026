"""
Flask REST API кредитного скорингу з поясненням рішення.

Ендпоінти:
  GET  /health                — стан сервісу
  GET  /model/info            — ваги ансамблю, поріг, метрики
  GET  /clients               — анкети типових клієнтів
  GET  /clients/<name>        — рішення банку для клієнта
  POST /score                 — оцінка анкети клієнта:
       {"limit": 50000, "age": 21, "education": 2,
        "pay_status": [0, 0, 0, 0, -1, -1],        # від найсвіжішого місяця до найстарішого
        "bills": [47000, 46500, 46000, 45200, 1200, 800],
        "paid": [1800, 1800, 1700, 1200, 800, 900]}

Запуск: python app.py  (порт 5002)
"""
import json
import logging
import os
import time

import joblib
import pandas as pd
from flask import Flask, jsonify, request

from credit_model import CLIENTS, EDUCATION, profile, probability_to_score, risk_grade

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("credit-api")

app = Flask(__name__)
app.json.ensure_ascii = False
model = joblib.load(os.path.join(BASE_DIR, "models", "credit_model.pkl"))
with open(os.path.join(BASE_DIR, "models", "model_info.json"), encoding="utf-8") as f:
    MODEL_INFO = json.load(f)


def parse(data):
    for k in ("limit", "age", "education", "pay_status", "bills", "paid"):
        if k not in data:
            raise ValueError(f"Відсутнє поле: {k}")
    if not 1_000 <= float(data["limit"]) <= 2_000_000:
        raise ValueError("limit — кредитний ліміт від 1 000 до 2 000 000 NT$")
    if not 18 <= int(data["age"]) <= 100:
        raise ValueError("age — вік від 18 до 100 років")
    if int(data["education"]) not in EDUCATION:
        raise ValueError(f"education — одне з {EDUCATION}")
    for k in ("pay_status", "bills", "paid"):
        if not isinstance(data[k], list) or len(data[k]) != 6:
            raise ValueError(f"{k} — список із 6 значень (від найсвіжішого місяця)")
    if any(not -2 <= int(s) <= 8 for s in data["pay_status"]):
        raise ValueError("pay_status: -2 не користувався, -1 сплатив усе, 0 мінімальний платіж, 1..8 — місяців затримки")
    if any(float(p) < 0 for p in data["paid"]):
        raise ValueError("paid не може бути від'ємним")
    return profile(float(data["limit"]), int(data["age"]), int(data["education"]),
                   [int(s) for s in data["pay_status"]], [float(b) for b in data["bills"]],
                   [float(p) for p in data["paid"]])


def score(row):
    df = pd.DataFrame([row])
    p = float(model.predict_proba(df)[0])
    expl = model.explain(df)[0]
    return {"probability_of_default": round(p, 4), "credit_score": int(probability_to_score(p)[0]),
            "risk_grade": risk_grade(p), "decision": "схвалити" if p < model.threshold else "відмовити",
            "threshold": round(model.threshold, 3),
            "model_probabilities": {k: round(float(v[0]), 4) for k, v in model.predict_proba_each(df).items()},
            "explanation": [{"factor": g, "impact": round(v, 3),
                             "direction": "підвищує ризик" if v > 0 else "знижує ризик"} for g, v in expl[:5]]}


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/model/info")
def model_info():
    return jsonify(MODEL_INFO)


@app.route("/clients")
def clients():
    return jsonify({n: {"who": w, "story": s, "profile": p} for n, (w, s, p) in CLIENTS.items()})


@app.route("/clients/<name>")
def client(name):
    if name not in CLIENTS:
        return jsonify({"error": f"Невідомий клієнт. Доступні: {', '.join(CLIENTS)}"}), 404
    who, story, prof = CLIENTS[name]
    return jsonify(dict(score(prof), name=name, who=who, story=story))


@app.route("/score", methods=["POST"])
def score_endpoint():
    t = time.time()
    try:
        data = request.get_json(force=True)
        if not isinstance(data, dict):
            raise ValueError("Очікується JSON-об'єкт анкети")
        result = score(parse(data))
        result["latency_ms"] = round((time.time() - t) * 1000, 1)
        log.info("score p=%.3f -> %s", result["probability_of_default"], result["decision"])
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5002)
