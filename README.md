# Проєкт з розробки системи аналізу даних — Проєкти 1–3

[![tests](https://github.com/Yuri-Lytvyn/ds-projects-2026/actions/workflows/tests.yml/badge.svg)](https://github.com/Yuri-Lytvyn/ds-projects-2026/actions/workflows/tests.yml)

Литвин Юрій, ФеІ-46, ЛНУ ім. Івана Франка, кафедра системного проєктування, 2026.

| Проєкт | Тема | Папка | Звіт | Сайт |
|---|---|---|---|---|
| 1. Прогнозування цін нерухомості | Скільки коштує будинок у Маямі — 13 932 реальні продажі | `project1_house_prices/` | `Звіт_Проєкт1_Ціни_нерухомості_Маямі.docx` | Будинки Маямі |
| 2. Прогнозування попиту в рітейлі | Попит у Walmart — реальні щоденні продажі 10 магазинів (дані змагання M5), перевірка на 28 днях, яких модель не бачила | `project2_demand_forecast/` | `Звіт_Проєкт2_Попит_Walmart.docx` | Попит у Walmart |
| 3. Кредитний скоринг | Чи дасть банк кредит — 30 000 реальних клієнтів банку, 7 типових анкет | `project3_credit_scoring/` | `Звіт_Проєкт3_Кредитний_скоринг.docx` | Чи дасть банк кредит |

Кожен проєкт — окремий POC з однаковою структурою: `train.py` (EDA, навчання, валідація, графіки, `metrics.json`),
`app.py` (Flask REST API), `streamlit_app.py` (сайт), `test_api.py` і `test_features.py` (тести),
`requirements.txt` (закріплені версії), `Dockerfile`. Навчені моделі лежать у `models/`.

## Запуск будь-якого проєкту (Python 3.10)
```
cd project1_house_prices            # або project2_demand_forecast, project3_credit_scoring
python -m venv .venv
.venv\Scripts\activate              # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -v
python app.py                       # REST API: порт 5000 / 5001 / 5002
streamlit run streamlit_app.py      # сайт: http://localhost:8501
```
Docker: `docker build -t <назва> .` у папці проєкту (для Проєкту 3 — `docker compose up --build`); деталі — у README проєктів.

## CI
GitHub Actions (`.github/workflows/tests.yml`) на кожен push запускає тести всіх трьох проєктів
на Ubuntu з Python 3.10 і збирає три Docker-образи.

## Звіти
Звіти генеруються скриптами з `reports/` (`python reports/report1.py` тощо) на основі фактичних метрик і графіків,
після чого `reports/finalize.ps1` через MS Word оновлює зміст і робить PDF-копії.
