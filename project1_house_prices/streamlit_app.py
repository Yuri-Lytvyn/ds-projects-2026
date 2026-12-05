"""
Сайт «Будинки Маямі»: скільки коштує будинок у Маямі і чому.
Запуск: streamlit run streamlit_app.py
"""
import json
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from features import NEIGHBORHOODS, QUALITY_LABELS, SQFT_TO_M2
from predictor import HousePricePredictor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PINK, VIOLET, CYAN, ORANGE, INK = "#E8457F", "#6C3FD1", "#009FD4", "#FF8A3D", "#1D1438"
MONTHS = ["січень", "лютий", "березень", "квітень", "травень", "червень", "липень", "серпень", "вересень",
          "жовтень", "листопад", "грудень"]

st.set_page_config(page_title="Будинки Маямі", layout="wide")
st.markdown(f"""
<style>
.block-container {{padding-top: 2.2rem; max-width: 1180px;}}
[data-testid="stMarkdownContainer"] p.title {{font-size: 2.6rem !important; font-weight: 500; line-height: 1.1;
    letter-spacing: -0.01em; margin: 0 0 0.3rem 0; color: {INK};}}
[data-testid="stMarkdownContainer"] p.lead {{font-size: 1.1rem !important; margin: 0 0 1rem 0; max-width: 46rem;
    color: #4A4260;}}
.sunset {{display: grid; gap: 3px; width: 13rem; margin-bottom: 1.2rem;}}
.sunset span {{display: block; height: 4px;}}
[data-testid="stMarkdownContainer"] p.price {{font-size: 4.4rem !important; font-weight: 300; line-height: 1;
    margin: 0.5rem 0 0.6rem 0; color: {INK}; letter-spacing: -0.02em;}}
[data-testid="stMarkdownContainer"] p.facts {{font-size: 1.08rem !important; color: #4A4260; max-width: 52rem;
    margin-bottom: 1.2rem;}}
p.facts b {{color: {INK}; font-weight: 500;}}
.noise {{color: {PINK}; font-weight: 500;}}
</style>
<p class="title">Будинки Маямі</p>
<p class="lead">Оцінка вартості будинку за 13 932 реальними продажами в окрузі Маямі-Дейд.
Задайте будинок ліворуч і оберіть район.</p>
<div class="sunset"><span style="background:{ORANGE}"></span><span style="background:{PINK}"></span>
<span style="background:{VIOLET}"></span><span style="background:{CYAN}"></span></div>
""", unsafe_allow_html=True)


@st.cache_resource
def load():
    pred = HousePricePredictor()
    data = pd.read_csv(os.path.join(BASE_DIR, "data", "miami_housing.csv"))
    with open(os.path.join(BASE_DIR, "metrics.json"), encoding="utf-8") as f:
        metrics = json.load(f)
    return pred, data, metrics


predictor, data, metrics = load()
money = lambda v: f"{v:,.0f}".replace(",", " ")
km = lambda v: f"{v:.1f}".replace(".", ",")


def style(fig, height, title):
    fig.update_layout(height=height, title=dict(text=title, x=0, font=dict(size=17)),
                      font=dict(family="Jost, sans-serif", color=INK, size=13), plot_bgcolor="white",
                      paper_bgcolor="white", margin=dict(l=10, r=50, t=50, b=40), showlegend=False,
                      separators=", ")
    fig.update_xaxes(gridcolor="#ECEFF3", zeroline=True, zerolinecolor="#C9CFD8")
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    fig.update_traces(cliponaxis=False)
    return fig


with st.sidebar:
    st.subheader("Будинок")
    area = st.slider("Житлова площа, м²", 50, 500, 180, 10)
    land = st.slider("Ділянка, м²", 150, 3000, 750, 50)
    quality = st.select_slider("Якість будівлі", options=[1, 2, 3, 4, 5], value=4,
                               format_func=lambda q: QUALITY_LABELS[q])
    age = st.slider("Вік, років", 0, 90, 25)
    extras = st.slider("Басейн, тераса, гараж, $", 0, 60000, 8000, 1000)
    month = st.selectbox("Місяць продажу", list(range(1, 13)), index=5, format_func=lambda m: MONTHS[m - 1])
house = {"living_area_m2": area, "land_area_m2": land, "extras_usd": extras, "age": age, "quality": quality,
         "month": month}

tab1, tab2, tab3 = st.tabs(["Оцінка", "Карта цін", "Точність моделі"])

with tab1:
    place = st.selectbox("Район", list(NEIGHBORHOODS), index=1)
    res = predictor.predict(dict(house, neighborhood=place))
    lo, hi = res["price_range"]["min"], res["price_range"]["max"]
    loc = res["location"]
    noise = ' <span class="noise">Будинок у зоні шуму від аеропорту.</span>' if loc["airport_noise"] else ""
    st.markdown(f"""
<p class="price">{money(res['predicted_price'])}&nbsp;$</p>
<p class="facts">Справжня ціна таких будинків зазвичай від <b>{money(lo)}</b> до <b>{money(hi)}&nbsp;$</b>.
До океану <b>{km(loc['ocean_km'])}&nbsp;км</b>, до центру Маямі <b>{km(loc['center_km'])}&nbsp;км</b>.{noise}</p>
""", unsafe_allow_html=True)

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        f = pd.DataFrame(res["factors"]).query("abs(effect_pct) >= 0.5").iloc[::-1]
        fig = go.Figure(go.Bar(x=f["effect_pct"], y=f["factor"], orientation="h",
                               marker_color=[PINK if v > 0 else CYAN for v in f["effect_pct"]],
                               text=[f"{v:+.0f}%" for v in f["effect_pct"]], textposition="outside"))
        lim = max(abs(f["effect_pct"]).max() * 1.3, 10)
        fig.update_xaxes(range=[-max(abs(f["effect_pct"].min()) * 1.4, lim / 4), lim], ticksuffix="%")
        st.plotly_chart(style(fig, 400, "Чому така ціна"), width="stretch")
        st.caption(f"Відсоток показує, наскільки чинник робить будинок дорожчим (рожеве) чи дешевшим (блакитне) "
                   f"порівняно із середнім будинком у Маямі за {money(res['average_house_price'])} $.")
    with right:
        rows = [{"Район": n.split(" (")[0],
                 "Ціна": predictor.predict(dict(house, neighborhood=n), explain=False)["predicted_price"]}
                for n in NEIGHBORHOODS]
        comp = pd.DataFrame(rows).sort_values("Ціна")
        chosen = place.split(" (")[0]
        fig2 = go.Figure(go.Bar(x=comp["Ціна"], y=comp["Район"], orientation="h",
                                marker_color=[PINK if n == chosen else "#C9B8F0" for n in comp["Район"]],
                                text=[f"{v / 1000:,.0f} тис.".replace(",", " ") for v in comp["Ціна"]],
                                textposition="outside"))
        fig2.update_xaxes(range=[0, comp["Ціна"].max() * 1.28], showticklabels=False)
        st.plotly_chart(style(fig2, 400, "Цей будинок в інших районах"), width="stretch")
        st.caption("Ті самі площа, вік і якість; змінюється лише розташування.")

with tab2:
    sample = data.sample(6000, random_state=1).copy()
    sample["Ціна, $"] = sample["price"]
    sample["Площа, м²"] = (sample["TOT_LVG_AREA"] * SQFT_TO_M2).round()
    fig = px.scatter_map(sample, lat="LATITUDE", lon="LONGITUDE", color="Ціна, $",
                         color_continuous_scale=[CYAN, VIOLET, PINK, ORANGE], range_color=(100_000, 1_200_000),
                         hover_data={"Площа, м²": True, "LATITUDE": False, "LONGITUDE": False},
                         zoom=9.2, height=620, map_style="carto-positron")
    fig.update_traces(marker=dict(size=6, opacity=0.75))
    nb = pd.DataFrame([{"Район": k.split(" (")[0], "lat": v[0], "lon": v[1]} for k, v in NEIGHBORHOODS.items()])
    fig.add_trace(go.Scattermap(lat=nb["lat"], lon=nb["lon"], mode="markers+text", text=nb["Район"],
                                textposition="top right", textfont=dict(size=13, color=INK),
                                marker=dict(size=9, color=INK), name="Райони", showlegend=False))
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), font=dict(family="Jost, sans-serif"), separators=", ",
                      coloraxis_colorbar=dict(title="Ціна, $", tickformat=",.0f"))
    st.plotly_chart(fig, width="stretch")
    st.caption("Кожна точка — будинок, проданий у 2016 році (показано 6 000 з 13 932). Найдорожчі — уздовж "
               "узбережжя та на острові Key Biscayne.")

with tab3:
    r = pd.DataFrame(metrics["test_results"]).T
    st.write("Точність на 2 787 будинках, яких модель не бачила під час навчання.")
    st.dataframe(pd.DataFrame({
        "R²": r["R2"].round(3),
        "Середня помилка, $": r["MAE"].map(money),
        "Типова похибка, %": r["MedAPE"].round(1),
        "У межах ±10 %": (r["within_10"].round(1)).astype(str) + " %",
    }), width="stretch")
    c1, c2 = st.columns(2)
    c1.image(os.path.join(BASE_DIR, "figures", "07_factor_importance.png"))
    c2.image(os.path.join(BASE_DIR, "figures", "06_pred_vs_actual.png"))
