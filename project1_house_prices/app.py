"""
Flask REST API «Будинки Маямі»: миттєва оцінка вартості будинку в Маямі.

Ендпоінти:
  GET  /health            — стан сервісу
  GET  /neighborhoods     — список районів з медіанною ціною продажів
  GET  /model/info        — модель і її точність
  POST /predict/price     — оцінка одного будинку
       {"neighborhood": "Coral Gables", "living_area_m2": 180, "land_area_m2": 700,
        "extras_usd": 10000, "age": 25, "quality": 4, "month": 6}
       замість neighborhood можна передати "lat" і "lon"

Запуск: python app.py  (порт 5000);  у Docker: gunicorn --bind 0.0.0.0:5000 app:app
"""
import logging
import time

from flask import Flask, jsonify, request

from predictor import HousePricePredictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("miami-homes-api")

app = Flask(__name__)
app.json.ensure_ascii = False
predictor = HousePricePredictor()


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": predictor.info["model"]})


@app.route("/neighborhoods")
def neighborhoods():
    return jsonify(predictor.info["neighborhoods"])


@app.route("/model/info")
def model_info():
    info = {k: v for k, v in predictor.info.items() if k != "neighborhoods"}
    return jsonify(info)


@app.route("/predict/price", methods=["POST"])
def predict_price():
    t = time.time()
    try:
        data = request.get_json(force=True)
        if not isinstance(data, dict):
            raise ValueError("Очікується JSON-об'єкт з параметрами будинку")
        result = predictor.predict(data)
        result["latency_ms"] = round((time.time() - t) * 1000, 1)
        log.info("price %.0f USD", result["predicted_price"])
        return jsonify(result)
    except Exception as e:
        log.warning("bad request: %s", e)
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
