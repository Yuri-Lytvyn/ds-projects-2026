# Проєкт 1. Прогнозування цін нерухомості — «Будинки Маямі»

Модель оцінює вартість будинку в Маямі за реальними продажами 2016 року
(датасет MiamiHousing2016, OpenML id 43093 — 13 932 будинки).

| Файл | Призначення |
|---|---|
| `features.py` | ознаки, райони, пошук характеристик місця за координатами, ансамбль, пояснення ціни |
| `train.py` | EDA, навчання (лінійна регресія, Random Forest, XGBoost, LightGBM, ансамбль), графіки |
| `predictor.py` | перетворення зрозумілих параметрів (м², район) у прогноз, валідація вхідних даних |
| `app.py` | Flask REST API (`/health`, `/neighborhoods`, `/model/info`, `/predict/price`) |
| `streamlit_app.py` | сайт: оцінка будинку, порівняння районів, карта цін, якість моделі |
| `test_api.py` | тести REST API |
| `test_features.py` | юніт-тести ознак і валідації |
| `requirements.txt` | залежності із закріпленими версіями (`requirements-dev.txt` — плюс pytest, `requirements.lock.txt` — повний `pip freeze`) |
| `Dockerfile`, `.dockerignore`, `healthcheck.py` | контейнер (gunicorn) з перевіркою стану |

## Запуск (Python 3.10)
```
python -m venv .venv
.venv\Scripts\activate             # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -v                # 7 тестів API + юніт-тести ознак
python app.py                      # API: http://localhost:5000
streamlit run streamlit_app.py     # сайт: http://localhost:8501
python train.py                    # перенавчання: ~8 хв (підбір гіперпараметрів)
```
Навчена модель уже лежить у `models/`, тож `train.py` для запуску API й сайту не потрібен.

Приклад запиту:
```
curl -X POST http://localhost:5000/predict/price -H "Content-Type: application/json" -d "{\"neighborhood\": \"Coral Gables\", \"living_area_m2\": 180, \"land_area_m2\": 700, \"extras_usd\": 10000, \"age\": 25, \"quality\": 4, \"month\": 6}"
```

## Docker
```
docker build -t miami-homes .
docker run -d -p 5000:5000 miami-homes                                                    # REST API
docker run -d -p 8501:8501 miami-homes streamlit run streamlit_app.py --server.address=0.0.0.0   # сайт
```
