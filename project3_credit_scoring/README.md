# Проєкт 3. Кредитний скоринг — «Чи дасть банк кредит?»

Модель навчена на UCI «Default of Credit Card Clients» (30 000 реальних клієнтів банку, Тайвань, 2005;
OpenML id 42477). Анкети типових клієнтів вигадані й використовуються лише для демонстрації.

| Файл | Призначення |
|---|---|
| `credit_model.py` | завантаження даних, ознаки, анкети типових клієнтів, ансамбль, бал і класи ризику |
| `train.py` | EDA, навчання LogReg / RF / LightGBM / XGBoost / ансамблю, вибір порогу, графіки |
| `app.py` | Flask REST API (`/health`, `/model/info`, `/clients`, `/clients/<ім'я>`, `/score`) |
| `streamlit_app.py` | сайт: типові клієнти, власна анкета, точність моделі |
| `test_api.py` | тести REST API |
| `test_features.py` | юніт-тести ознак, шкали балів і класів ризику |
| `requirements.txt` | залежності із закріпленими версіями (`requirements-dev.txt` — плюс pytest, `requirements.lock.txt` — повний `pip freeze`) |
| `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `healthcheck.py` | два контейнери (API і сайт) з перевіркою стану |

## Запуск (Python 3.10)
```
python -m venv .venv
.venv\Scripts\activate             # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -v                # 6 тестів API + юніт-тести ознак
python app.py                      # API: http://localhost:5002
streamlit run streamlit_app.py     # сайт: http://localhost:8501
python train.py                    # перенавчання: ~1,5 хв
```
Навчена модель уже лежить у `models/`, тож `train.py` для запуску API й сайту не потрібен.

Приклад запиту:
```
curl -X POST http://localhost:5002/score -H "Content-Type: application/json" -d "{\"limit\": 50000, \"age\": 21, \"education\": 2, \"pay_status\": [0, 0, 0, 0, -1, -1], \"bills\": [47000, 46500, 46000, 45200, 1200, 800], \"paid\": [1800, 1800, 1700, 1200, 800, 900]}"
```

## Docker
```
docker compose up --build -d       # credit-api :5002 і credit-ui :8501 (сайт стартує, коли API здоровий)
docker compose ps                  # стан і healthcheck
docker compose down
```
