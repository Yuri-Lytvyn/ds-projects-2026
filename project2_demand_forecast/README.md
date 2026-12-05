# Проєкт 2. Прогнозування попиту в рітейлі — «Попит у Walmart»

Прогноз щоденних продажів 10 магазинів Walmart у трьох категоріях (продукти, товари для дому, хобі)
на 1–28 днів наперед.

**Дані — реальні.** Набір змагання M5 (Makridakis, Spiliotis, Assimakopoulos, 2022): продажі 3 049 товарів
у 10 магазинах Каліфорнії, Техасу та Вісконсину за 29.01.2011 – 19.06.2016, календар свят і подій,
дні виплат продовольчої допомоги SNAP, щотижневі ціни. Погода штатів — архів Open-Meteo.

**Як перевіряємо.** Модель навчається на днях до 22.05.2016. Останні 28 днів (23.05 – 19.06.2016) вона не бачить:
це «іспит», де прогноз порівнюється з реальними продажами.

| Файл | Призначення |
|---|---|
| `prepare_data.py` | завантаження M5 і погоди, агрегація до 30 рядів «магазин × категорія» |
| `walmart_features.py` | константи (магазини, категорії, події), календарні й лагові ознаки, кліматична норма |
| `forecaster.py` | Prophet з регресорами, глобальний LightGBM, ансамбль і гібрид, клас `WalmartForecaster` |
| `train.py` | EDA, бектест (3 вікна по 28 днів), іспит, графіки, навчання фінальної моделі |
| `app.py` | Flask REST API (`/health`, `/catalog`, `/exam`, `/forecast`) |
| `streamlit_app.py` | сайт: «чек прогнозу» з порівнянням із фактом, графік, чинники попиту, точність |
| `test_api.py` | тести REST API |
| `test_features.py` | юніт-тести ознак: лаги й погода не «підглядають» у майбутнє |
| `requirements.txt` | залежності із закріпленими версіями (`requirements-dev.txt` — плюс pytest, `requirements.lock.txt` — повний `pip freeze`) |
| `Dockerfile`, `.dockerignore`, `healthcheck.py` | контейнер (gunicorn) з перевіркою стану |

## Запуск (Python 3.10)
```
python -m venv .venv
.venv\Scripts\activate             # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -v                # 7 тестів API + юніт-тести ознак
python app.py                      # API: http://localhost:5001
streamlit run streamlit_app.py     # сайт: http://localhost:8501
```
Агреговані дані (`data/*.csv`) і навчена модель (`models/`) уже в репозиторії. Повторити все з нуля:
```
python prepare_data.py             # завантажує ≈50 МБ M5 у data/raw/ і погоду Open-Meteo
python train.py                    # ≈2 хв: EDA, бектест, іспит, модель, графіки, metrics.json
```

Приклад запиту:
```
curl -X POST http://localhost:5001/forecast -H "Content-Type: application/json" -d "{\"store\": \"CA_3\", \"horizon\": 14}"
```

## Docker
```
docker build -t walmart-demand .
docker run -d -p 5001:5001 walmart-demand                                                   # REST API
docker run -d -p 8501:8501 walmart-demand streamlit run streamlit_app.py --server.address=0.0.0.0   # сайт
```
