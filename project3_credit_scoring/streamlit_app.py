"""
Сайт «Чи дасть банк кредит?» — кредитний скоринг з поясненням рішення.
Запуск: streamlit run streamlit_app.py
"""
import json
import os

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from credit_model import CLIENTS, EDUCATION, MONTHS, PAY_STATUS, profile, probability_to_score, risk_grade

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INK, NAVY, GREEN, RED, RULE = "#172033", "#1F3A5F", "#1E7A4C", "#B3261E", "#E3E6EA"
SERIF = "'IBM Plex Serif', Georgia, serif"
MONTH_NAMES = {"вер": "вересень", "сер": "серпень", "лип": "липень", "чер": "червень", "тра": "травень",
               "кві": "квітень"}

st.set_page_config(page_title="Чи дасть банк кредит", layout="wide")
st.markdown(f"""
<style>
.block-container {{padding-top: 2.2rem; max-width: 1150px;}}
[data-testid="stMarkdownContainer"] p.title {{font-family: {SERIF}; font-size: 2.3rem !important; font-weight: 600;
    line-height: 1.15; margin: 0; color: {INK};}}
[data-testid="stMarkdownContainer"] p.lead {{font-size: 1.05rem !important; color: #4B5565; margin: 0.4rem 0 1.2rem 0;
    max-width: 46rem;}}
.doc {{position: relative; border: 1px solid {RULE}; border-top: 4px solid {NAVY}; padding: 1.3rem 1.6rem 1.2rem 1.6rem;
    margin: 0.6rem 0 1.2rem 0; max-width: 1100px;}}
.doc-name {{font-family: {SERIF}; font-size: 1.7rem; font-weight: 600; margin: 0; color: {INK};}}
.doc-story {{font-size: 1.02rem; color: #4B5565; margin: 0.25rem 0 0.9rem 0; max-width: calc(100% - 17rem);}}
.doc-facts {{font-size: 1.02rem; margin: 0; color: {INK};}}
.stamp {{position: absolute; top: 1.4rem; right: 2rem; transform: rotate(-8deg); font-family: {SERIF};
    font-size: 1.55rem; font-weight: 600; letter-spacing: 0.12em; padding: 0.35rem 1rem;
    border: 4px double currentColor; border-radius: 6px; opacity: 0.88;}}
.stamp.ok {{color: {GREEN};}}
.stamp.no {{color: {RED};}}
.scale {{position: relative; height: 10px; margin: 1.6rem 0 0.4rem 0; max-width: 34rem; border-radius: 5px;}}
.scale .dot {{position: absolute; top: -7px; width: 24px; height: 24px; margin-left: -12px; border-radius: 50%;
    background: #fff; border: 4px solid {INK};}}
.scale-labels {{display: flex; justify-content: space-between; max-width: 34rem; font-size: 0.88rem; color: #6B7482;}}
</style>
<p class="title">Чи дасть банк кредит</p>
<p class="lead">Модель навчена на кредитних історіях 30 000 реальних клієнтів банку. Оберіть одного з типових
клієнтів або заповніть власну анкету — модель оцінить ризик прострочки й пояснить рішення.</p>
""", unsafe_allow_html=True)


@st.cache_resource
def load():
    model = joblib.load(os.path.join(BASE_DIR, "models", "credit_model.pkl"))
    with open(os.path.join(BASE_DIR, "metrics.json"), encoding="utf-8") as f:
        return model, json.load(f)


model, metrics = load()
nts = lambda v: f"{v:,.0f}".replace(",", " ")  # нерозривний пробіл між тисячами

with st.sidebar:
    st.header("Політика банку")
    threshold = st.slider("Відмовляти, якщо ризик прострочки вищий за, %", 5, 60, int(round(model.threshold * 100)), 1)
    threshold /= 100
    st.caption(f"Рекомендований поріг — {model.threshold * 100:.0f} %: прострочка коштує банку вп'ятеро більше, "
               f"ніж відмова надійному клієнту.")


def decision(row, name, story):
    df = pd.DataFrame([row])
    p = float(model.predict_proba(df)[0])
    score = int(probability_to_score(p)[0])
    border = int(probability_to_score(threshold)[0])
    ok = p < threshold
    pos = (score - 300) / 550 * 100
    edge = (border - 300) / 550 * 100
    st.markdown(f"""
<div class="doc">
  <div class="stamp {'ok' if ok else 'no'}">{'СХВАЛЕНО' if ok else 'ВІДМОВЛЕНО'}</div>
  <p class="doc-name">{name}</p>
  <p class="doc-story">{story}</p>
  <p class="doc-facts">Ризик прострочки <b>{p * 100:.0f}&nbsp;%</b>. Кредитний бал <b>{score}</b> із 850, клас ризику
  <b>{risk_grade(p)}</b>. Банк видає кредит від {border} балів.</p>
  <div class="scale" style="background: linear-gradient(90deg, #F1C9C5 0%, #F1C9C5 {edge}%, #CDE7D8 {edge}%, #CDE7D8 100%);">
    <span class="dot" style="left: {pos:.1f}%"></span></div>
  <div class="scale-labels"><span>300</span><span>850</span></div>
</div>
""", unsafe_allow_html=True)
    ex = pd.DataFrame(model.explain(df)[0], columns=["factor", "impact"]).iloc[::-1]
    fig = go.Figure(go.Bar(x=ex["impact"], y=ex["factor"], orientation="h",
                           marker_color=[RED if v > 0 else GREEN for v in ex["impact"]]))
    fig.update_layout(height=320, title=dict(text="Чому таке рішення", x=0, font=dict(family=SERIF, size=18)),
                      font=dict(family="IBM Plex Sans, sans-serif", color=INK, size=13), plot_bgcolor="white",
                      paper_bgcolor="white", margin=dict(l=10, r=20, t=50, b=40), separators=", ",
                      xaxis=dict(title="вплив на ризик", gridcolor="#EEF0F3", zeroline=True,
                                 zerolinecolor="#9AA3AF"))
    return fig


tab1, tab2, tab3 = st.tabs(["Типові клієнти", "Моя анкета", "Точність моделі"])

with tab1:
    name = st.segmented_control("Клієнт", list(CLIENTS), default="Андрій", label_visibility="collapsed") or "Андрій"
    who, story, prof = CLIENTS[name]
    story = (f"{story} Кредитний ліміт {nts(prof['limit'])} NT$, освіта — {EDUCATION[prof['education']]}.")
    fig = decision(prof, f"{name}, {who}", story)
    left, right = st.columns([1.15, 1], gap="large")
    hist = pd.DataFrame({
        "Місяць": [MONTH_NAMES[m] for m in MONTHS],
        "Як платив": [PAY_STATUS[min(prof[f"pay_status_{i}"], 6)] for i in range(1, 7)],
        "Рахунок, NT$": [nts(prof[f"bill_{i}"]) for i in range(1, 7)],
        "Сплатив, NT$": [nts(prof[f"paid_{i}"]) for i in range(1, 7)],
    })
    left.markdown("**Історія платежів за пів року**")
    left.dataframe(hist, hide_index=True, width="stretch")
    right.plotly_chart(fig, width="stretch")
    right.caption("Червоне підвищує ризик прострочки, зелене — знижує.")

with tab2:
    with st.form("anketa"):
        c1, c2, c3 = st.columns(3)
        limit = c1.number_input("Кредитний ліміт, NT$", 10_000, 1_000_000, 100_000, 10_000)
        age = c2.number_input("Вік", 18, 80, 25)
        edu = c3.selectbox("Освіта", list(EDUCATION), index=1, format_func=EDUCATION.get)
        c1, c2 = st.columns(2)
        debt = c1.number_input("Поточний борг за карткою, NT$", 0, 1_000_000, 30_000, 1_000)
        pay = c2.number_input("Скільки платите щомісяця, NT$", 0, 1_000_000, 3_000, 500)
        st.write("Як ви платили останні 6 місяців, починаючи з останнього:")
        cols = st.columns(6)
        statuses = [cols[i].selectbox(MONTH_NAMES[MONTHS[i]], [-2, -1, 0, 1, 2, 3], index=2,
                                      format_func=PAY_STATUS.get, key=f"s{i}") for i in range(6)]
        submitted = st.form_submit_button("Оцінити анкету", type="primary")
    if submitted:
        st.plotly_chart(decision(profile(limit, age, edu, statuses, [debt] * 6, [pay] * 6), "Ваша анкета",
                                 f"Борг {nts(debt)} NT$ при ліміті {nts(limit)} NT$, щомісячний платіж {nts(pay)} NT$."),
                        width="stretch")

with tab3:
    r = pd.DataFrame(metrics["test_results"]).T
    st.write("Якість на 6 000 клієнтах, яких модель не бачила під час навчання.")
    st.dataframe(pd.DataFrame({"ROC-AUC": r["ROC_AUC"].round(3), "Gini": r["Gini"].round(3), "KS": r["KS"].round(3),
                               "Виявлено прострочок, %": (r["Recall"] * 100).round(1),
                               "Схвалено заявок, %": (r["approval_rate"] * 100).round(1)}), width="stretch")
    c1, c2 = st.columns(2)
    c1.image(os.path.join(BASE_DIR, "figures", "06_factor_importance.png"))
    c2.image(os.path.join(BASE_DIR, "figures", "07_clients.png"))
