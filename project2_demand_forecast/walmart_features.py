"""
Спільні константи й ознаки Проєкту 2 «Попит у Walmart».

Дані — офіційний набір змагання M5 (Makridakis et al., 2022): щоденні продажі 3 049 товарів
у 10 магазинах Walmart трьох штатів США за 29.01.2011 – 19.06.2016. Ми прогнозуємо продажі
кожного магазину в трьох категоріях товарів (10 × 3 = 30 часових рядів).
"""
import os

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
HORIZON = 28                                   # горизонт прогнозу, як у змаганні M5
TRAIN_END = pd.Timestamp("2016-05-22")         # останній день, який бачить модель
EXAM_START = pd.Timestamp("2016-05-23")        # 28 днів «іспиту»: реальні продажі, яких модель не бачила
EXAM_END = pd.Timestamp("2016-06-19")

STATES = {"CA": "Каліфорнія", "TX": "Техас", "WI": "Вісконсин"}
STORES = {s: f"{STATES[s[:2]]}, магазин {s[-1]}" for s in
          ["CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3"]}
CATS = {"FOODS": "Продукти", "HOUSEHOLD": "Товари для дому", "HOBBIES": "Хобі та дозвілля"}
STORE_CODE = {s: i for i, s in enumerate(STORES)}
CAT_CODE = {c: i for i, c in enumerate(CATS)}
STATE_CODE = {s: i for i, s in enumerate(STATES)}

# Точні адреси магазинів у M5 не розкриті, тому погоду штату беремо з його найбільшого міста.
WEATHER_CITIES = {"CA": ("Лос-Анджелес", 34.05, -118.24, "America/Los_Angeles"),
                  "TX": ("Х'юстон", 29.76, -95.37, "America/Chicago"),
                  "WI": ("Мілуокі", 43.04, -87.91, "America/Chicago")}
WEATHER = ["temp", "precip", "snow"]

EVENTS_UA = {
    "Christmas": "Різдво", "Thanksgiving": "День подяки", "NewYear": "Новий рік", "SuperBowl": "Супербоул",
    "LaborDay": "День праці", "MemorialDay": "День пам'яті", "IndependenceDay": "День незалежності",
    "Father's day": "День батька", "Mother's day": "День матері", "Easter": "Великдень",
    "OrthodoxEaster": "Православний Великдень", "OrthodoxChristmas": "Православне Різдво",
    "Halloween": "Гелловін", "ValentinesDay": "День святого Валентина", "NBAFinalsStart": "початок фіналу NBA",
    "NBAFinalsEnd": "кінець фіналу NBA", "Ramadan starts": "початок Рамадану", "Eid al-Fitr": "Ід аль-Фітр",
    "EidAlAdha": "Ід аль-Адха", "PresidentsDay": "День президентів", "MartinLutherKingDay": "День Мартіна Лютера Кінга",
    "ColumbusDay": "День Колумба", "VeteransDay": "День ветеранів", "StPatricksDay": "День святого Патрика",
    "Cinco De Mayo": "Сінко де Майо", "LentStart": "початок Великого посту", "LentWeek2": "2-й тиждень посту",
    "Purim End": "кінець Пуриму", "Pesach End": "кінець Песаху", "Chanukah End": "кінець Хануки",
}

LAGS = [28, 35, 42, 49, 56, 364]
LGB_FEATURES = (["store_code", "cat_code", "state_code", "dow", "dom", "month", "weekofyear", "dayofyear",
                 "event_code", "snap", "promo_share", "price_index", "n_items"] + WEATHER +
                [f"lag_{k}" for k in LAGS] + ["roll_mean_7", "roll_mean_28", "roll_mean_91", "dow_mean_4w"])
CATEGORICAL = ["store_code", "cat_code", "state_code", "event_code"]


def load_sales(with_exam=False):
    """Щоденні продажі (шт.) 30 рядів магазин × категорія; іспитові 28 днів — лише на вимогу."""
    df = pd.read_csv(os.path.join(DATA_DIR, "walmart_sales.csv"), parse_dates=["date"])
    if with_exam:
        exam = pd.read_csv(os.path.join(DATA_DIR, "walmart_exam.csv"), parse_dates=["date"])
        df = pd.concat([df, exam], ignore_index=True)
    return df.sort_values(["store", "cat", "date"]).reset_index(drop=True)


def load_known():
    """Те, що відомо наперед: дні SNAP, події календаря, знижки, асортимент (до 19.06.2016)."""
    k = pd.read_csv(os.path.join(DATA_DIR, "walmart_known.csv"), parse_dates=["date"])
    k["event"] = k["event"].fillna("")
    return k


def load_weather():
    return pd.read_csv(os.path.join(DATA_DIR, "weather.csv"), parse_dates=["date"])


def event_codes(known):
    names = sorted(n for n in known["event"].unique() if n)
    return {n: i + 1 for i, n in enumerate(names)}


def climate_norm(weather, dates, state, until):
    """Кліматична норма штату на дати прогнозу: середнє за попередні роки ±7 днів від дня року."""
    w = weather[(weather["state"] == state) & (weather["date"] <= until)].copy()
    w["doy"] = w["date"].dt.dayofyear
    out = []
    for d in pd.to_datetime(dates):
        doy = d.dayofyear
        dist = np.minimum(np.abs(w["doy"] - doy), 366 - np.abs(w["doy"] - doy))
        out.append(w.loc[dist <= 7, WEATHER].mean().values)
    return pd.DataFrame(out, columns=WEATHER, index=range(len(out)))


def add_calendar_features(df, ev_codes):
    d = df["date"]
    df["dow"] = d.dt.dayofweek
    df["dom"] = d.dt.day
    df["month"] = d.dt.month
    df["weekofyear"] = d.dt.isocalendar().week.astype(int)
    df["dayofyear"] = d.dt.dayofyear
    df["event_code"] = df["event"].map(ev_codes).fillna(0).astype(int)
    df["store_code"] = df["store"].map(STORE_CODE)
    df["cat_code"] = df["cat"].map(CAT_CODE)
    df["state_code"] = df["store"].str[:2].map(STATE_CODE)
    return df


def add_lag_features(df):
    """Лаги не коротші за горизонт (28 днів): на весь прогноз вони відомі заздалегідь, без «підглядання»."""
    df = df.sort_values(["store", "cat", "date"])
    g = df.groupby(["store", "cat"])["units"]
    for k in LAGS:
        df[f"lag_{k}"] = g.shift(k)
    s28 = g.shift(28)
    grp = [df["store"], df["cat"]]
    df["roll_mean_7"] = s28.groupby(grp).transform(lambda s: s.rolling(7).mean())
    df["roll_mean_28"] = s28.groupby(grp).transform(lambda s: s.rolling(28).mean())
    df["roll_mean_91"] = s28.groupby(grp).transform(lambda s: s.rolling(91).mean())
    df["dow_mean_4w"] = df[["lag_28", "lag_35", "lag_42", "lag_49"]].mean(axis=1)
    return df
