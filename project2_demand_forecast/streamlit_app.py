"""
Сайт «Попит у Walmart»: скільки товарів продасть магазин за наступні дні — і скільки продав насправді.
Модель навчена на реальних продажах до 22.05.2016 і прогнозує дні, яких не бачила.
Запуск: streamlit run streamlit_app.py
"""
import datetime as dt
import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from walmart_features import BASE_DIR, CATS, DATA_DIR, EVENTS_UA, STATES, STORES, WEATHER_CITIES

INK, MUTED, PAPER = "#1D2327", "#5E646A", "#FBFAF4"
CCOL = {"FOODS": "#2F7D4F", "HOUSEHOLD": "#2F5D8C", "HOBBIES": "#C2672B"}
SHORT = {"FOODS": "Продукти", "HOUSEHOLD": "Для дому", "HOBBIES": "Хобі"}
SNAP_FILL = "rgba(224, 161, 0, 0.13)"
UA_DOW = ["пн", "вт", "ср", "чт", "пт", "сб", "нд"]
UA_MONTH_GEN = ["січня", "лютого", "березня", "квітня", "травня", "червня", "липня", "серпня", "вересня",
                "жовтня", "листопада", "грудня"]
MONO = "'IBM Plex Mono', ui-monospace, monospace"
COND = "'IBM Plex Sans Condensed', 'IBM Plex Sans', sans-serif"

st.set_page_config(page_title="Попит у Walmart", layout="wide")
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans+Condensed:wght@600;700&display=swap');
.block-container {{padding-top: 2.2rem; max-width: 1220px;}}
[data-testid="stMarkdownContainer"] p.title {{font-family: {COND}; font-size: 2.7rem !important; font-weight: 700;
    line-height: 1.05; margin: 0; color: {INK};}}
[data-testid="stMarkdownContainer"] p.lead {{font-size: 1.04rem !important; color: {MUTED}; margin: 0.4rem 0 1.2rem 0;
    max-width: 54rem;}}
.receipt {{position: relative; background: {PAPER}; border: 1px solid #E6E3D8; border-bottom: none;
    padding: 1.1rem 1.2rem 1.2rem; font-family: {MONO}; color: {INK}; font-size: 0.9rem; margin: 0.3rem 0 1.6rem;
    filter: drop-shadow(0 2px 2px rgba(0,0,0,0.06));}}
.receipt::after {{content: ""; position: absolute; left: -1px; right: -1px; bottom: -9px; height: 9px;
    background: linear-gradient(135deg, {PAPER} 25%, transparent 25%) 0 0 / 18px 18px repeat-x,
                linear-gradient(225deg, {PAPER} 25%, transparent 25%) 0 0 / 18px 18px repeat-x;}}
.receipt .head {{text-align: center; font-weight: 600; letter-spacing: 0.18em; font-size: 0.95rem;}}
.receipt .sub {{text-align: center; color: {MUTED}; font-size: 0.8rem; margin-top: 0.15rem;}}
.receipt .sep {{border-top: 1.5px dashed #B9B5A8; margin: 0.7rem 0;}}
.receipt table {{width: 100%; border-collapse: collapse; border: none; font-size: 0.86rem;}}
.receipt th, .receipt td {{border: none; padding: 0.12rem 0; background: none;}}
.receipt th {{color: {MUTED}; font-weight: 400; text-align: right; font-size: 0.75rem;}}
.receipt td.n {{text-align: right; white-space: nowrap; padding-left: 0.6rem;}}
.receipt .dot {{display: inline-block; width: 0.55rem; height: 0.55rem; border-radius: 50%; margin-right: 0.4rem;}}
.receipt .row {{display: flex; justify-content: space-between; gap: 0.8rem; padding: 0.1rem 0;}}
.receipt .row b {{font-weight: 600;}}
.receipt .big {{font-size: 1.05rem; font-weight: 600;}}
.receipt .foot {{text-align: center; color: {MUTED}; font-size: 0.74rem; margin-top: 0.8rem; letter-spacing: 0.06em;}}
.note {{color: {MUTED}; font-size: 0.86rem;}}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load():
    fc = joblib.load(os.path.join(BASE_DIR, "models", "walmart_forecaster.pkl"))
    with open(os.path.join(BASE_DIR, "metrics.json"), encoding="utf-8") as f:
        metrics = json.load(f)
    actual = pd.read_csv(os.path.join(DATA_DIR, "walmart_exam.csv"), parse_dates=["date"])
    return fc, metrics, actual


forecaster, metrics, actual = load()
start = (forecaster.last_date + pd.Timedelta(days=1)).date()
best = forecaster.best
fmt = lambda v: f"{v:,.0f}".replace(",", " ")
pct = lambda v, sign=False: (f"{v:+.1f}" if sign else f"{v:.1f}").replace(".", ",").replace("-", "−") + " %"
date_text = lambda d: f"{d.day} {UA_MONTH_GEN[d.month - 1]}"
day_label = lambda d: f"{d:%d.%m}, {UA_DOW[d.weekday()]}"


def days_word(n):
    if n % 10 == 1 and n % 100 != 11:
        return "день"
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return "дні"
    return "днів"


@st.cache_data(show_spinner="Рахуємо прогноз…")
def run_forecast(store, horizon, snap):
    return forecaster.predict(store, horizon=horizon, snap=snap)


with st.sidebar:
    st.header("Попит у магазинах")
    state = st.radio("Штат", list(STATES), format_func=STATES.get)
    store = st.selectbox("Магазин", [s for s in STORES if s.startswith(state)],
                         format_func=lambda s: f"Магазин {s[-1]} ({s})")
    horizon = st.slider("Днів прогнозу", 7, 28, 28)
    snap = st.toggle("Дні виплат SNAP", value=True)
    st.caption("SNAP — державна продовольча допомога у США. Гроші на картки приходять у визначені дні "
               "місяця, і тоді люди купують більше продуктів. Вимкніть, щоб побачити прогноз без цих днів.")
    show_actual = st.toggle("Показати реальні продажі", value=True)

fc = run_forecast(store, horizon, snap)
end = start + dt.timedelta(days=horizon - 1)
fc = fc.merge(actual[actual["store"] == store][["date", "cat", "units"]], on=["date", "cat"], how="left")
tot = fc.groupby("cat")[["forecast", "units"]].sum().reindex(list(CATS))
wape = float(np.abs(fc["forecast"] - fc["units"]).sum() / fc["units"].sum() * 100)
diff = float(tot["forecast"].sum() / tot["units"].sum() * 100 - 100)
stock = sum(tot.loc[c, "forecast"] * (1 + forecaster.q90[c]) for c in CATS)
snap_days = int(fc.drop_duplicates("date")["snap"].sum())

st.markdown(f"""
<p class="title">{STATES[state]}, магазин {store[-1]}</p>
<p class="lead">Модель бачила реальні продажі цього магазину до 22 травня 2016 року. Вона прогнозує наступні
{horizon} {days_word(horizon)} — з {date_text(start)} по {date_text(end)} {end.year}. Справжні продажі за ці дні
відомі, але модель їх не бачила, тож прогноз можна чесно перевірити.</p>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["Прогноз", "Дані", "Що впливає на попит", "Точність"])
with tab1:
    left, right = st.columns([1.9, 1], gap="large")
    with right:
        rows = "".join(
            f"<tr><td><span class='dot' style='background:{CCOL[c]}'></span>{SHORT[c]}</td>"
            f"<td class='n'>{fmt(tot.loc[c, 'forecast'])}</td>"
            f"<td class='n'>{fmt(tot.loc[c, 'units']) if show_actual else '·····'}</td></tr>" for c in CATS)
        check = (f"<div class='row'><span>Різниця з фактом</span><b>{pct(diff, True)}</b></div>"
                 f"<div class='row'><span>Похибка по днях</span><b>{pct(wape)}</b></div>") if show_actual else \
            "<div class='row'><span>Факт приховано</span><span>—</span></div>"
        st.markdown(f"""
<div class="receipt">
  <div class="head">ЧЕК ПРОГНОЗУ</div>
  <div class="sub">{store} · {start:%d.%m}–{end:%d.%m.%Y}</div>
  <div class="sep"></div>
  <table><tr><th></th><th>прогноз</th><th>факт</th></tr>{rows}</table>
  <div class="sep"></div>
  <div class="row big"><span>РАЗОМ</span><span>{fmt(tot['forecast'].sum())}</span></div>
  {check}
  <div class="sep"></div>
  <div class="row"><span>Завезти з запасом*</span><b>{fmt(stock)}</b></div>
  <div class="row"><span>Днів SNAP у періоді</span><b>{snap_days if snap else 'вимкнено'}</b></div>
  <div class="foot">* вистачить у 9 днях із 10<br>ОДИНИЦЬ ТОВАРУ · МОДЕЛЬ {best.upper()}</div>
</div>
""", unsafe_allow_html=True)
        st.markdown("<p class='note'>«Похибка по днях» (WAPE) — на скільки відсотків у сумі помилився прогноз "
                    "кожного дня кожної категорії.</p>", unsafe_allow_html=True)

    with left:
        cat = st.segmented_control("Категорія", list(CATS), format_func=CATS.get, default="FOODS",
                                   label_visibility="collapsed") or "FOODS"
        hist = forecaster.history[(forecaster.history["store"] == store) & (forecaster.history["cat"] == cat)]
        hist = hist[hist["date"] > forecaster.last_date - pd.Timedelta(days=35)]
        f = fc[fc["cat"] == cat]
        fig = go.Figure()
        snap_dates = f.loc[f["snap"] == 1, "date"]
        if snap and len(snap_dates):
            fig.add_vrect(x0=snap_dates.min() - pd.Timedelta(hours=12), x1=snap_dates.max() + pd.Timedelta(hours=12),
                          fillcolor=SNAP_FILL, line_width=0, layer="below")
            fig.add_annotation(x=snap_dates.min(), y=1.06, yref="paper", text="дні SNAP", showarrow=False,
                               xanchor="left", font=dict(color="#8A6A00", size=12))
        fig.add_trace(go.Scatter(x=hist["date"], y=hist["units"], name="Продажі до прогнозу",
                                 line=dict(color="#A7ABAF", width=1.6)))
        if show_actual:
            fig.add_trace(go.Scatter(x=f["date"], y=f["units"], name="Реальні продажі", mode="lines+markers",
                                     line=dict(color=INK, width=1.4), marker=dict(size=4)))
        fig.add_trace(go.Scatter(x=f["date"], y=f["forecast"], name="Прогноз моделі",
                                 line=dict(color=CCOL[cat], width=3.2)))
        fig.add_vline(x=pd.Timestamp(start) - pd.Timedelta(hours=12), line_dash="dot", line_color="#8E9296")
        fig.add_annotation(x=pd.Timestamp(start), y=1.06, yref="paper", text="прогноз →", showarrow=False,
                           xanchor="right", font=dict(color=MUTED, size=12))
        for d, e in f.drop_duplicates("date")[["date", "event"]].itertuples(index=False):
            if isinstance(e, str) and e:
                fig.add_annotation(x=d, y=0.02, yref="paper", text=EVENTS_UA.get(e, e), showarrow=False,
                                   textangle=-90, xanchor="left", yanchor="bottom", font=dict(color=MUTED, size=11))
        fig.update_layout(height=430, font=dict(family="IBM Plex Sans, sans-serif", color=INK, size=13),
                          plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=8, r=8, t=40, b=8),
                          yaxis=dict(title=f"{CATS[cat]}: одиниць за день", gridcolor="#EEEDEA", rangemode="tozero"),
                          xaxis=dict(gridcolor="#F5F4F1", tickformat="%d.%m",
                                     range=[hist["date"].min(), pd.Timestamp(end) + pd.Timedelta(days=1)]),
                          legend=dict(orientation="h", y=-0.12), separators=", ", hovermode="x unified")
        st.plotly_chart(fig, width="stretch")

    with st.expander("Прогноз по днях"):
        table = fc.pivot_table(index="date", columns="cat", values="forecast").reindex(columns=list(CATS))
        table.columns = [CATS[c] for c in table.columns]
        if show_actual:
            fact = fc.pivot_table(index="date", columns="cat", values="units").reindex(columns=list(CATS))
            for c in CATS:
                table[f"{CATS[c]}, факт"] = fact[c]
        table.insert(0, "Дата", [day_label(d) for d in table.index])
        table.insert(1, "SNAP", ["так" if s else "" for s in fc.drop_duplicates("date")["snap"]])
        st.dataframe(table, width="stretch", hide_index=True, height=300)

with tab2:
    e = metrics["eda"]
    st.markdown(f"""
**Звідки дані.** Це справжні продажі мережі Walmart, які компанія відкрила для міжнародного змагання з
прогнозування **M5** (2020 рік, понад 5 000 команд). У наборі {fmt(e['n_items'])} товарів у 10 магазинах трьох штатів
США — Каліфорнії, Техасу та Вісконсину — за кожен день з 29 січня 2011 по 19 червня 2016 року.

**Що ми прогнозуємо.** Ми сумуємо продажі товарів у три категорії — продукти, товари для дому, хобі — і отримуємо
{e['n_series']} рядів «магазин × категорія», у кожному — {fmt(e['n_days'])} день, разом {fmt(e['total_units'])} проданих одиниць.
Модель вчиться на днях до 22 травня 2016 року, а останні 28 днів (23 травня — 19 червня) лишаються «іспитом».

**Що ще відомо наперед.** Календар свят і подій, дні виплат SNAP у кожному штаті, ціни товарів (з них рахуємо
знижки та розмір асортименту) і погода: точні адреси магазинів приховані, тому беремо погоду найбільшого міста штату
({", ".join(WEATHER_CITIES[s][0] for s in STATES)}) з архіву Open-Meteo.
""")
    st.image(os.path.join(BASE_DIR, "figures", "01_sales_timeline.png"))
    st.image(os.path.join(BASE_DIR, "figures", "04_stores.png"))

with tab3:
    e = metrics["eda"]
    sl = e["snap_lift_pct"]["Продукти"]
    ev = e["events_pct"]
    snow = list(e["snow_effect_wi_pct"].values())[-1]
    st.markdown(f"""
- **Дні SNAP** — найсильніший «стимул» у даних: продукти в ці дні продаються більше на {pct(sl['Каліфорнія'])}
  у Каліфорнії, {pct(sl['Техас'])} у Техасі і {pct(sl['Вісконсин'])} у Вісконсині. На інші категорії ефект малий.
- **Вихідні**: у суботу й неділю продажі на 20–25 % вищі за середній день.
- **Свята**: у Різдво магазини зачинені, у День подяки продажі падають на {pct(-ev['Thanksgiving'])},
  а в День праці (перший понеділок вересня) — зростають на {pct(ev['LaborDay'])}.
- **Погода**: у Вісконсині снігопад понад 8 см «з'їдає» {pct(-snow)} продажів. У Каліфорнії й Техасі погода
  впливає мало.
- **Знижки**: Walmart майже не робить акцій (стратегія «щодня низькі ціни»), тож знижки на попит майже не впливають.
""")
    st.image(os.path.join(BASE_DIR, "figures", "02_weekday_snap.png"))
    st.image(os.path.join(BASE_DIR, "figures", "03_events_weather.png"))
    st.image(os.path.join(BASE_DIR, "figures", "07_feature_importance.png"))

with tab4:
    o = metrics["overall"]
    x = metrics["exam"]["metrics"]
    names = ["Seasonal Naive", "Prophet", "LightGBM", "Ансамбль", "Гібрид"]
    desc = {"Seasonal Naive": "повтор останнього тижня", "Prophet": "тренд + сезонність + свята для кожного ряду",
            "LightGBM": "одна модель градієнтного бустингу на всі 30 рядів",
            "Ансамбль": "середнє Prophet і LightGBM", "Гібрид": "LightGBM виправляє помилки Prophet"}
    st.markdown(f"Спершу моделі перевірено на трьох вікнах по 28 днів (березень — травень 2016), а потім найкращу — "
                f"**{best}** — на «іспиті»: 28 днях, яких вона не бачила.")
    st.dataframe(pd.DataFrame({
        "Модель": [n + (" ✓ обрана" if n == best else "") for n in names], "Як працює": [desc[n] for n in names],
        "Похибка на 3 вікнах": [pct(o[n]["WAPE_pct"]) for n in names],
        "Похибка на іспиті": [pct(x[n]["WAPE_pct"]) for n in names],
        "Зміщення на іспиті": [pct(x[n]["Bias_pct"], True) for n in names]}), width="stretch", hide_index=True)
    st.image(os.path.join(BASE_DIR, "figures", "08_exam.png"))
    st.image(os.path.join(BASE_DIR, "figures", "05_model_comparison.png"))
