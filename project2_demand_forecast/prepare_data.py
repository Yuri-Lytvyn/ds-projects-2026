"""
Підготовка даних Проєкту 2 з реального набору M5 (Walmart).

1. Завантажує архів M5 (дзеркало офіційних файлів змагання на GitHub, без реєстрації) у data/raw/m5.zip.
2. Сумує продажі 30 490 рядів «товар × магазин» до 30 рядів «магазин × категорія».
3. Будує таблицю того, що відомо наперед: дні SNAP, події календаря, знижки й асортимент (з цін).
4. Завантажує реальну погоду трьох штатів з архіву Open-Meteo.

Результат:
  data/walmart_sales.csv  — продажі 29.01.2011 – 22.05.2016 (на них модель навчається)
  data/walmart_exam.csv   — реальні продажі 23.05 – 19.06.2016 (лише для перевірки прогнозу)
  data/walmart_known.csv  — SNAP, події, знижки, асортимент на всі дні
  data/weather.csv        — температура, опади, сніг по штатах
Запуск: python prepare_data.py
"""
import io
import json
import os
import urllib.request
import zipfile

import pandas as pd

from walmart_features import DATA_DIR, EXAM_END, TRAIN_END, WEATHER_CITIES

M5_URL = "https://github.com/Nixtla/m5-forecasts/raw/main/datasets/m5.zip"
RAW = os.path.join(DATA_DIR, "raw", "m5.zip")


def download_m5():
    if not os.path.exists(RAW):
        os.makedirs(os.path.dirname(RAW), exist_ok=True)
        print("Завантаження M5 (≈50 МБ) ...")
        urllib.request.urlretrieve(M5_URL, RAW)
    return zipfile.ZipFile(RAW)


def read(z, name, **kw):
    with z.open(name) as f:
        return pd.read_csv(io.BytesIO(f.read()), **kw)


def aggregate_sales(z, calendar):
    d2date = {f"d_{i + 1}": d for i, d in enumerate(calendar["date"])}
    parts = []
    for name in ["sales_train_evaluation.csv", "sales_test_evaluation.csv"]:
        s = read(z, name)
        dcols = [c for c in s.columns if c.startswith("d_")]
        agg = s.groupby(["store_id", "cat_id"])[dcols].sum()
        long = agg.stack().rename("units").reset_index()
        long.columns = ["store", "cat", "d", "units"]
        long["date"] = long["d"].map(d2date)
        parts.append(long[["date", "store", "cat", "units"]])
    return pd.concat(parts, ignore_index=True).sort_values(["store", "cat", "date"])


def price_features(z, calendar):
    """Знижка = ціна нижча за 95 % від максимальної за останні 8 тижнів (звичайної ціни товару)."""
    p = read(z, "sell_prices.csv")
    p["cat"] = p["item_id"].str.split("_").str[0]
    p = p.sort_values(["store_id", "item_id", "wm_yr_wk"])
    reg = p.groupby(["store_id", "item_id"])["sell_price"].transform(lambda s: s.rolling(8, min_periods=1).max())
    p["disc"] = (p["sell_price"] < 0.95 * reg).astype(float)
    p["rel"] = p["sell_price"] / reg
    w = p.groupby(["store_id", "cat", "wm_yr_wk"]).agg(promo_share=("disc", "mean"), price_index=("rel", "mean"),
                                                       n_items=("item_id", "size")).reset_index()
    w = w.rename(columns={"store_id": "store"})
    days = calendar[["date", "wm_yr_wk"]]
    return w.merge(days, on="wm_yr_wk").drop(columns="wm_yr_wk")


def download_weather():
    frames = []
    for state, (city, lat, lon, tz) in WEATHER_CITIES.items():
        url = (f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
               f"&start_date=2011-01-29&end_date={EXAM_END.date()}"
               f"&daily=temperature_2m_mean,precipitation_sum,snowfall_sum&timezone={tz}")
        with urllib.request.urlopen(url, timeout=120) as r:
            d = json.load(r)["daily"]
        frames.append(pd.DataFrame({"date": pd.to_datetime(d["time"]), "state": state,
                                    "temp": d["temperature_2m_mean"], "precip": d["precipitation_sum"],
                                    "snow": d["snowfall_sum"]}))
        print(f"  погода {state} ({city}): {len(d['time'])} днів")
    return pd.concat(frames, ignore_index=True)


def main():
    z = download_m5()
    calendar = read(z, "calendar.csv", parse_dates=["date"])
    sales = aggregate_sales(z, calendar)
    sales[sales["date"] <= TRAIN_END].to_csv(os.path.join(DATA_DIR, "walmart_sales.csv"), index=False)
    sales[sales["date"] > TRAIN_END].to_csv(os.path.join(DATA_DIR, "walmart_exam.csv"), index=False)
    print(f"Продажі: {len(sales)} рядків, {sales['date'].min().date()} – {sales['date'].max().date()}")

    prices = price_features(z, calendar)
    known = sales[["date", "store", "cat"]].merge(prices, on=["date", "store", "cat"], how="left")
    cal = calendar.set_index("date")
    known["snap"] = [int(cal.at[d, f"snap_{s[:2]}"]) for d, s in zip(known["date"], known["store"])]
    known["event"] = known["date"].map(cal["event_name_1"])
    known["event_type"] = known["date"].map(cal["event_type_1"])
    known["event2"] = known["date"].map(cal["event_name_2"])
    known.to_csv(os.path.join(DATA_DIR, "walmart_known.csv"), index=False)
    print(f"Відомі наперед ознаки: {len(known)} рядків")

    download_weather().to_csv(os.path.join(DATA_DIR, "weather.csv"), index=False)
    print("Готово")


if __name__ == "__main__":
    main()
