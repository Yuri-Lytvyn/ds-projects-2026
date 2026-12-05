"""
Проєкт 2. Прогнозування попиту в рітейлі: «Попит у Walmart» — реальні продажі 10 магазинів (дані M5).

Що прогнозуємо: скільки одиниць товару продасть кожен магазин за день у трьох категоріях
(продукти, товари для дому, хобі) на 28 днів наперед.
Моделі:
  1. Seasonal Naive (бейзлайн): повтор останнього відомого тижня;
  2. Prophet з регресорами: дні SNAP, свята й події, погода (окрема модель на кожен із 30 рядів);
  3. LightGBM — одна глобальна модель на лагових, календарних і зовнішніх ознаках;
  4. Ансамбль (середнє Prophet і LightGBM) та гібрид (LightGBM виправляє залишки Prophet).
Оцінка: rolling-origin backtesting — 3 вікна по 28 днів (29.02 – 22.05.2016), а потім «іспит»:
прогноз на 23.05 – 19.06.2016 порівнюємо з реальними продажами, яких модель не бачила.
Запуск: python prepare_data.py (один раз), потім python train.py
"""
import json
import os
import time
import warnings

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import forecaster as F
from walmart_features import (BASE_DIR, CATS, EVENTS_UA, EXAM_END, EXAM_START, HORIZON, STATES, STORES,
                              TRAIN_END, WEATHER, WEATHER_CITIES, event_codes, load_known, load_sales, load_weather)

warnings.filterwarnings("ignore")
FIG_DIR = os.path.join(BASE_DIR, "figures")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
sns.set_theme(style="whitegrid", font="DejaVu Sans")
FOLD_STARTS = [pd.Timestamp("2016-02-29"), pd.Timestamp("2016-03-28"), pd.Timestamp("2016-04-25")]
NAMES = ["Seasonal Naive", "Prophet", "LightGBM", "Ансамбль", "Гібрид"]
MCOL = {"Seasonal Naive": "#A3A3A3", "Prophet": "#7A9CC6", "LightGBM": "#2F5D8C", "Ансамбль": "#C2672B",
        "Гібрид": "#7B5EA7"}
CCOL = {"FOODS": "#2F7D4F", "HOUSEHOLD": "#2F5D8C", "HOBBIES": "#C2672B"}
ABLATION = {"дні SNAP": ["snap"], "свята й події": ["event_code"], "погода": WEATHER,
            "ціни й асортимент": ["promo_share", "price_index", "n_items"]}


def save(name, dpi=150):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name), dpi=dpi)
    plt.close("all")


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "WAPE_pct": float(np.abs(e).sum() / y.sum() * 100), "Bias_pct": float(e.sum() / y.sum() * 100)}


def eda(sales, known, weather):
    df = sales.merge(known, on=["date", "store", "cat"]).copy()
    df["state"] = df["store"].str[:2]
    info = {"n_rows": int(len(sales)), "n_series": int(sales.groupby(["store", "cat"]).ngroups),
            "date_min": str(sales["date"].min().date()), "date_max": str(sales["date"].max().date()),
            "n_days": int(sales["date"].nunique()), "total_units": int(sales["units"].sum()),
            "missing": int(sales.isna().sum().sum()), "n_items": 3049, "n_item_series": 30490}
    info["mean_daily_by_cat"] = {c: round(float(v), 0) for c, v in
                                 df.groupby("cat")["units"].sum().div(df["date"].nunique()).items()}
    info["share_by_cat_pct"] = {c: round(float(v), 1) for c, v in
                                (df.groupby("cat")["units"].sum() / df["units"].sum() * 100).items()}

    # 1. Часовий ряд: усі 10 магазинів разом по категоріях
    tot = df.pivot_table(index="date", columns="cat", values="units", aggfunc="sum")
    fig, ax = plt.subplots(figsize=(13, 4.8))
    for c in CATS:
        ax.plot(tot.index, tot[c], lw=0.4, color=CCOL[c], alpha=0.45)
        ax.plot(tot.index, tot[c].rolling(28, center=True).mean(), lw=2, color=CCOL[c], label=CATS[c])
    xmas = [pd.Timestamp(f"{y}-12-25") for y in range(2011, 2016)]
    ax.scatter(xmas, [-900] * len(xmas), marker="^", s=55, color="#B23A48", zorder=5,
               label="Різдво: магазини зачинені")
    ax.set_ylim(bottom=-1500)
    ax.set_ylabel("Продано одиниць за день")
    ax.set_title("Продажі 10 магазинів Walmart за категоріями, 2011–2016 (лінія — середнє за 4 тижні)")
    ax.legend(loc="upper left")
    save("01_sales_timeline.png")
    years = sales.assign(y=sales["date"].dt.year).groupby("y")["units"].sum()
    info["growth_2012_2015_pct"] = round(float(years[2015] / years[2012] * 100 - 100), 1)
    info["christmas_units"] = {str(d.date()): int(v) for d, v in tot.sum(axis=1).items() if d.strftime("%m-%d") == "12-25"}

    # 2. День тижня і SNAP
    df["dow"] = df["date"].dt.dayofweek
    df = df[df["date"].dt.strftime("%m-%d") != "12-25"]
    dow = (df.groupby(["cat", "dow"])["units"].mean() / df.groupby("cat")["units"].mean() * 100 - 100).unstack()
    df["ym"] = df["date"].dt.to_period("M")
    df["rel"] = df["units"] / df.groupby(["store", "cat", "ym"])["units"].transform("mean")
    snap = df.groupby(["cat", "state", "snap"])["rel"].mean().unstack()
    snap_lift = (snap[1] / snap[0] * 100 - 100).unstack()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    days = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Нд"]
    x = np.arange(7)
    for i, c in enumerate(CATS):
        axes[0].bar(x + (i - 1) * 0.26, dow.loc[c].values, 0.26, color=CCOL[c], label=CATS[c])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(days)
    axes[0].axhline(0, color="#444", lw=0.8)
    axes[0].set_ylabel("Відхилення від середнього дня, %")
    axes[0].set_title("Вихідні дають на 20–25 % більше продажів")
    axes[0].legend(fontsize=9)
    xs = np.arange(3)
    for i, c in enumerate(CATS):
        vals = snap_lift.loc[c, list(STATES)].values
        axes[1].bar(xs + (i - 1) * 0.26, vals, 0.26, color=CCOL[c], label=CATS[c])
        if c == "FOODS":
            for xx, v in zip(xs + (i - 1) * 0.26, vals):
                axes[1].text(xx, v + 0.5, f"+{v:.0f}%", ha="center", fontsize=10, fontweight="bold", color=CCOL[c])
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(list(STATES.values()))
    axes[1].set_ylabel("Приріст продажів у дні SNAP, %")
    axes[1].set_title("Дні виплат продовольчої допомоги SNAP")
    axes[1].legend(fontsize=9)
    save("02_weekday_snap.png")
    info["dow_pct"] = {CATS[c]: {d: round(float(v), 1) for d, v in zip(days, dow.loc[c])} for c in CATS}
    info["snap_lift_pct"] = {CATS[c]: {STATES[s]: round(float(snap_lift.loc[c, s]), 1) for s in STATES} for c in CATS}
    info["snap_days_per_month"] = 10

    # 3. Свята та погода
    # подію порівнюємо з тим самим днем тижня того ж місяця (Супербоул і Великдень завжди в неділю)
    df["rel_dow"] = df["units"] / df.groupby(["store", "cat", "ym", "dow"])["units"].transform("mean")
    ev = df[df["event"] != ""].groupby("event")["rel_dow"].mean()
    ev = pd.concat([ev, pd.Series({"Christmas": 0.0})]) * 100 - 100   # у Різдво продажі ≈ 0 (магазини зачинені)
    pick = ev.sort_values()
    pick = pd.concat([pick.head(6), pick.tail(5)])
    w = weather.copy()
    dfw = df.merge(w, on=["date", "state"])
    dfw = dfw.sort_values(["store", "cat", "date"])
    dfw["base"] = dfw.groupby(["store", "cat"])["units"].transform(lambda s: s.rolling(29, center=True, min_periods=15).median())
    dfw["r"] = dfw["units"] / dfw["base"]
    dfw["r"] = dfw["r"] / dfw.groupby(["store", "cat", "dow"])["r"].transform("median")
    wi = dfw[dfw["state"] == "WI"]
    snow = wi.groupby(pd.cut(wi["snow"], [-1, 0.5, 3, 8, 100], labels=["без снігу", "до 3 см", "3–8 см",
                                                                         "понад 8 см"]), observed=True)["r"]
    snow_eff = (snow.mean() / snow.mean().iloc[0] * 100 - 100)
    snow_days = (wi.drop_duplicates("date").groupby(pd.cut(wi.drop_duplicates("date")["snow"], [-1, 0.5, 3, 8, 100]),
                                                    observed=True).size())
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    labels = [EVENTS_UA.get(e, e) for e in pick.index]
    axes[0].barh(labels, pick.values, color=["#B23A48" if v < 0 else "#2F7D4F" for v in pick.values])
    for i, v in enumerate(pick.values):
        axes[0].text(v + (1.5 if v >= 0 else -1.5), i, f"{v:+.0f}%", va="center", ha="left" if v >= 0 else "right",
                     fontsize=9)
    axes[0].axvline(0, color="#444", lw=0.8)
    axes[0].set_xlim(-115, 30)
    axes[0].set_xlabel("Продажі в день події відносно того ж дня тижня цього місяця, %")
    axes[0].set_title("Свята й події: найсильніші ефекти")
    axes[1].bar(snow_eff.index.astype(str), snow_eff.values, color=["#9DB4C0", "#7A9CC6", "#4F7CAC", "#2F4F7C"])
    for i, (v, n) in enumerate(zip(snow_eff.values, snow_days.values)):
        axes[1].text(i, v - 1.5 if v < 0 else v + 0.5, f"{v:+.0f}%\n({n} дн.)", ha="center",
                     va="top" if v < 0 else "bottom", fontsize=9)
    axes[1].axhline(0, color="#444", lw=0.8)
    axes[1].set_ylim(min(snow_eff.values) * 1.35, 6)
    axes[1].set_ylabel("Зміна продажів, %")
    axes[1].set_title("Снігопад у Вісконсині (погода Мілуокі)")
    save("03_events_weather.png")
    info["events_pct"] = {e: round(float(v), 1) for e, v in ev.sort_values().items()}
    info["snow_effect_wi_pct"] = {str(k): round(float(v), 1) for k, v in snow_eff.items()}
    info["snow_days_wi"] = {str(k): int(v) for k, v in zip(snow_eff.index, snow_days.values)}

    # 4. Магазини
    st = sales.groupby(["store", "cat"])["units"].mean().unstack()[list(CATS)]
    fig, ax = plt.subplots(figsize=(12, 4.3))
    left = np.zeros(len(st))
    for c in CATS:
        ax.bar(st.index, st[c], bottom=left, color=CCOL[c], label=CATS[c])
        left += st[c].values
    for i, v in enumerate(left):
        ax.text(i, v + 60, f"{v:,.0f}".replace(",", " "), ha="center", fontsize=9)
    ax.set_ylabel("Одиниць за день (середнє)")
    ax.set_title("Середні щоденні продажі кожного магазину")
    ax.legend(ncol=3, loc="upper right")
    save("04_stores.png")
    info["store_mean_daily"] = {s: round(float(v), 0) for s, v in zip(st.index, left)}
    return info


def seasonal_naive(sales, cutoff, test):
    last = sales[(sales["date"] > cutoff - pd.Timedelta(days=7)) & (sales["date"] <= cutoff)]
    lw = last.assign(dow=last["date"].dt.dayofweek).set_index(["store", "cat", "dow"])["units"]
    return lw.reindex(pd.MultiIndex.from_arrays([test["store"], test["cat"], test["date"].dt.dayofweek])).values


def run_window(sales, truth, known, weather, ev, hol, start, ablation=False):
    """Навчає всі моделі на даних до start і прогнозує 28 днів від start."""
    cutoff = start - pd.Timedelta(days=1)
    until = start + pd.Timedelta(days=HORIZON - 1)
    frame = F.build_frame(sales, known, weather, cutoff, until, ev)
    pp, prophet_json = F.fit_prophet_all(frame, cutoff, hol)
    frame = frame.merge(pp, on=["date", "store", "cat"], how="left")
    tr = F.train_rows(frame, cutoff)
    te = frame[frame["date"] > cutoff].sort_values(["store", "cat", "date"]).copy()
    m_lgb, feats = F.fit_lgb(tr, tr["units"])
    m_res, rfeats = F.fit_lgb(tr, tr["units"] - tr["prophet"], ["prophet"], F.RESIDUAL_PARAMS)
    variants = F.combine(te["prophet"].values, np.clip(m_lgb.predict(te[feats]), 0, None), m_res.predict(te[rfeats]))
    res = te[["date", "store", "cat", "snap", "event"]].copy()
    res["units"] = truth.set_index(["store", "cat", "date"])["units"].reindex(
        pd.MultiIndex.from_frame(res[["store", "cat", "date"]])).values
    res["Seasonal Naive"] = seasonal_naive(sales, cutoff, te)
    for n, v in variants.items():
        res[n] = v
    abl = {}
    if ablation:
        for group, cols in ABLATION.items():
            fs = [f for f in feats if f not in cols]
            mm = lgb.LGBMRegressor(**F.LGB_PARAMS).fit(tr[fs], tr["units"],
                                                       categorical_feature=[c for c in F.CATEGORICAL if c in fs])
            abl[group] = np.clip(mm.predict(te[fs]), 0, None)
    return res, abl, (m_lgb, feats, m_res, rfeats, prophet_json, frame)


def feature_importance(model, feats):
    labels = {"roll_mean_7": "середнє за тиждень (4 тижні тому)", "roll_mean_28": "середнє за 4 тижні",
              "roll_mean_91": "середнє за 3 місяці", "dow_mean_4w": "той самий день тижня (4 тижні)",
              "lag_28": "продажі 28 днів тому", "lag_35": "продажі 35 днів тому", "lag_42": "продажі 42 дні тому",
              "lag_49": "продажі 49 днів тому", "lag_56": "продажі 56 днів тому", "lag_364": "продажі рік тому",
              "dow": "день тижня", "dom": "число місяця", "month": "місяць", "weekofyear": "тиждень року",
              "dayofyear": "день року", "event_code": "свято / подія", "snap": "день SNAP",
              "promo_share": "частка товарів зі знижкою", "price_index": "індекс цін", "n_items": "кількість товарів",
              "temp": "температура", "precip": "опади", "snow": "сніг", "store_code": "магазин",
              "cat_code": "категорія", "state_code": "штат"}
    imp = pd.Series(model.booster_.feature_importance("gain"), index=feats)
    imp.index = [labels.get(i, i) for i in imp.index]
    return (imp / imp.sum() * 100).sort_values(ascending=False)


def save_importance(imp):
    top = imp.head(12).sort_values()
    plt.figure(figsize=(9.5, 5.2))
    plt.barh(top.index, top.values, color="#2F5D8C")
    for i, v in enumerate(top.values):
        plt.text(v + 0.4, i, f"{v:.1f}%".replace(".", ","), va="center", fontsize=9)
    plt.xlabel("Частка важливості (gain), %")
    plt.title("Що найбільше використовує LightGBM (фінальна модель)")
    save("07_feature_importance.png")


def main():
    t0 = time.time()
    sales, known, weather = load_sales(), load_known(), load_weather()
    exam = load_sales(with_exam=True)
    exam = exam[exam["date"] >= EXAM_START]
    ev, hol = event_codes(known), F.holidays_frame(known)
    print(f"Дані: {len(sales)} рядків, {sales['date'].min().date()} – {sales['date'].max().date()}")
    eda_info = eda(sales, known, weather)

    folds, fold_m, abl_all, last_models = [], [], [], None
    for i, s in enumerate(FOLD_STARTS, 1):
        print(f"  вікно {i}: {s.date()} — {(s + pd.Timedelta(days=HORIZON - 1)).date()}")
        r, abl, mdl = run_window(sales, sales, known, weather, ev, hol, s, ablation=True)
        r["fold"] = i
        for g, p in abl.items():
            r[f"abl:{g}"] = p
        folds.append(r)
        fm = {n: metrics(r["units"], r[n]) for n in NAMES}
        fold_m.append(fm)
        last_models = mdl
        print("    WAPE: " + ", ".join(f"{n}={fm[n]['WAPE_pct']:.2f}%" for n in NAMES))
    allr = pd.concat(folds, ignore_index=True)
    overall = {n: metrics(allr["units"], allr[n]) for n in NAMES}
    best = min(NAMES[1:], key=lambda n: overall[n]["WAPE_pct"])
    print(f"Найкращий варіант на бектесті: {best}")
    per_fold = {n: [fm[n]["WAPE_pct"] for fm in fold_m] for n in NAMES}
    per_cat = {CATS[c]: {n: metrics(g["units"], g[n])["WAPE_pct"] for n in NAMES} for c, g in allr.groupby("cat")}
    per_state = {STATES[s]: {n: metrics(g["units"], g[n])["WAPE_pct"] for n in NAMES}
                 for s, g in allr.groupby(allr["store"].str[:2])}
    ablation = {g: metrics(allr["units"], allr[f"abl:{g}"])["WAPE_pct"] - overall["LightGBM"]["WAPE_pct"]
                for g in ABLATION}
    rel = (allr["units"] - allr[best]) / allr[best].clip(lower=1)
    q90 = {c: float(np.quantile(rel[allr["cat"] == c], 0.9)) for c in CATS}

    # 5. Порівняння моделей
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.7))
    vals = [overall[n]["WAPE_pct"] for n in NAMES]
    axes[0].bar(range(len(NAMES)), vals, color=[MCOL[n] for n in NAMES])
    axes[0].set_xticks(range(len(NAMES)))
    axes[0].set_xticklabels(["Seasonal\nNaive", "Prophet", "LightGBM", "Ансамбль", "Гібрид"])
    for i, v in enumerate(vals):
        axes[0].text(i, v + 0.15, f"{v:.1f}%".replace(".", ","), ha="center", fontsize=10)
    axes[0].set_title("Похибка WAPE за 3 вікна перевірки, % (менше — краще)")
    x = np.arange(len(FOLD_STARTS))
    for j, n in enumerate(NAMES):
        axes[1].bar(x + (j - 2) * 0.16, per_fold[n], width=0.16, color=MCOL[n], label=n)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{s:%d.%m}–{s + pd.Timedelta(days=HORIZON - 1):%d.%m.%Y}" for s in FOLD_STARTS])
    axes[1].set_title("WAPE, % у кожному вікні")
    axes[1].legend(fontsize=8, ncol=3)
    save("05_model_comparison.png")

    # 6. Приклади прогнозу (останнє вікно)
    lastf = allr[allr["fold"] == len(FOLD_STARTS)]
    examples = [("CA_3", "FOODS"), ("TX_2", "HOUSEHOLD"), ("WI_2", "HOBBIES")]
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for ax, (s, c) in zip(axes, examples):
        hist = sales[(sales["store"] == s) & (sales["cat"] == c) & (sales["date"] >= FOLD_STARTS[-1] - pd.Timedelta(days=35))]
        r = lastf[(lastf["store"] == s) & (lastf["cat"] == c)]
        ax.plot(hist["date"], hist["units"], color="#222", lw=1.3, label="Реальні продажі")
        for n, ls in [("Prophet", "--"), ("LightGBM", ":"), (best, "-")]:
            ax.plot(r["date"], r[n], color=MCOL[n], ls=ls, lw=2.2 if n == best else 1.3, label=n)
        ax.axvline(FOLD_STARTS[-1], color="#888", ls="--")
        ax.set_title(f"{STORES[s]} — {CATS[c]}")
        ax.set_ylabel("Одиниць за день")
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d.%m"))
    h, l = axes[0].get_legend_handles_labels()
    uniq = dict(zip(l, h))
    axes[0].legend(uniq.values(), uniq.keys(), ncol=4, fontsize=9, loc="upper left")
    save("06_forecast_examples.png")

    # Фінальна модель: навчання на всіх даних до 22.05.2016 і «іспит» на 28 реальних днях
    print("Фінальна модель і іспит на 23.05 – 19.06.2016 ...")
    r_exam, _, (m_lgb, feats, m_res, rfeats, prophet_json, frame) = run_window(
        sales, exam, known, weather, ev, hol, EXAM_START)
    exam_m = {n: metrics(r_exam["units"], r_exam[n]) for n in NAMES}
    exam_cat = {CATS[c]: {n: metrics(g["units"], g[n])["WAPE_pct"] for n in NAMES} for c, g in r_exam.groupby("cat")}
    exam_store = {s: metrics(g["units"], g[best])["WAPE_pct"] for s, g in r_exam.groupby("store")}
    exam_tot = {"forecast": int(r_exam[best].round().sum()), "actual": int(r_exam["units"].sum())}
    r_exam.to_csv(os.path.join(MODEL_DIR, "exam_predictions.csv"), index=False)
    allr.drop(columns=[c for c in allr.columns if c.startswith("abl:")]).to_csv(
        os.path.join(MODEL_DIR, "backtest_predictions.csv"), index=False)

    # 8. Іспит: усі магазини разом по категоріях + похибка кожного магазину
    fig = plt.figure(figsize=(14, 8.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1])
    hist = sales[sales["date"] > TRAIN_END - pd.Timedelta(days=28)]
    for i, c in enumerate(CATS):
        ax = fig.add_subplot(gs[0, i])
        h = hist[hist["cat"] == c].groupby("date")["units"].sum()
        e = r_exam[r_exam["cat"] == c].groupby("date")[["units", best]].sum()
        ax.plot(h.index, h.values, color="#999", lw=1.2)
        ax.plot(e.index, e["units"], color="#222", lw=1.4, label="Реальні продажі")
        ax.plot(e.index, e[best], color=MCOL[best], lw=2.2, label=f"Прогноз ({best})")
        ax.axvline(EXAM_START, color="#888", ls="--")
        w = metrics(e["units"], e[best])["WAPE_pct"]
        ax.set_title(f"{CATS[c]}\n10 магазинів разом, похибка {w:.1f} %".replace(".", ","), fontsize=11)
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d.%m"))
        if i == 0:
            ax.set_ylabel("Одиниць за день, 10 магазинів")
            ax.legend(fontsize=8, loc="lower left")
    ax = fig.add_subplot(gs[1, :])
    es = pd.Series(exam_store)
    ax.bar([STORES[s].replace(", магазин ", " ") for s in es.index], es.values, color="#5E7A87")
    for i, v in enumerate(es.values):
        ax.text(i, v + 0.15, f"{v:.1f}%".replace(".", ","), ha="center", fontsize=9)
    ax.set_ylabel("WAPE, %")
    ax.set_title("Похибка прогнозу кожного магазину на іспиті (усі 3 категорії, щоденні продажі)")
    save("08_exam.png")

    # 9. Компоненти Prophet для найбільшого ряду
    from prophet.serialize import model_from_json
    pm = model_from_json(prophet_json["CA_3|FOODS"])
    comp_df = frame[(frame["store"] == "CA_3") & (frame["cat"] == "FOODS") & (frame["date"] <= TRAIN_END)]
    fc = pm.predict(comp_df[["date"] + F.PROPHET_REGRESSORS].rename(columns={"date": "ds"}))
    fig = pm.plot_components(fc)
    ua_y = {"trend": "тренд, од./день", "holidays": "свята", "weekly": "день тижня", "yearly": "сезон року",
            "extra_regressors_multiplicative": "SNAP і погода"}
    ua_x = {"ds": "", "Day of week": "", "Day of year": ""}
    days = {"Sunday": "Нд", "Monday": "Пн", "Tuesday": "Вт", "Wednesday": "Ср", "Thursday": "Чт", "Friday": "Пт",
            "Saturday": "Сб"}
    months = {"January": "січня", "February": "лютого", "March": "березня", "April": "квітня", "May": "травня",
              "June": "червня", "July": "липня", "August": "серпня", "September": "вересня", "October": "жовтня",
              "November": "листопада", "December": "грудня"}
    for ax in fig.axes:
        ax.set_ylabel(ua_y.get(ax.get_ylabel(), ax.get_ylabel()))
        ax.set_xlabel(ua_x.get(ax.get_xlabel(), ax.get_xlabel()))
        labels = [t.get_text() for t in ax.get_xticklabels()]
        if any(l in days for l in labels):
            ax.set_xticks(ax.get_xticks(), [days.get(l, l) for l in labels])
        elif any(l.split(" ")[0] in months for l in labels if l):
            ax.set_xticks(ax.get_xticks(), [f"{l.split(' ')[1]} {months[l.split(' ')[0]]}" if l else l
                                            for l in labels])
    fig.set_size_inches(10, 12)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "09_prophet_components.png"), dpi=110)
    plt.close("all")

    final_imp = feature_importance(m_lgb, feats)
    save_importance(final_imp)
    history = sales[sales["date"] > TRAIN_END - pd.Timedelta(days=400)][["date", "store", "cat", "units"]]
    fcobj = F.WalmartForecaster(prophet_json, m_lgb, feats, m_res, rfeats, history, known,
                                weather[weather["date"] <= TRAIN_END], ev, best, q90)
    joblib.dump(fcobj, os.path.join(MODEL_DIR, "walmart_forecaster.pkl"), compress=3)
    with open(os.path.join(MODEL_DIR, "catalog.json"), "w", encoding="utf-8") as f:
        json.dump({"stores": STORES, "categories": CATS, "states": STATES,
                   "weather_cities": {s: v[0] for s, v in WEATHER_CITIES.items()},
                   "train_end": str(TRAIN_END.date()), "exam": [str(EXAM_START.date()), str(EXAM_END.date())],
                   "horizon": HORIZON, "model": best, "backtest_wape_pct": round(overall[best]["WAPE_pct"], 2),
                   "exam_wape_pct": round(exam_m[best]["WAPE_pct"], 2)}, f, ensure_ascii=False, indent=2)
    out = {"eda": eda_info, "test_windows": [f"{s.date()} — {(s + pd.Timedelta(days=HORIZON - 1)).date()}"
                                             for s in FOLD_STARTS],
           "best": best, "overall": overall, "per_fold_wape": per_fold, "per_category_wape": per_cat,
           "per_state_wape": per_state, "ablation_wape_increase_pp": ablation, "safety_q90": q90,
           "exam": {"window": f"{EXAM_START.date()} — {EXAM_END.date()}", "metrics": exam_m,
                    "per_category_wape": exam_cat, "per_store_wape": exam_store, "totals": exam_tot},
           "feature_importance_top12": final_imp.head(12).round(1).to_dict(),
           "total_time_s": round(time.time() - t0, 1)}
    with open(os.path.join(BASE_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("Бектест:")
    for n in NAMES:
        print(f"  {n:16s} WAPE={overall[n]['WAPE_pct']:.2f}%  Bias={overall[n]['Bias_pct']:+.2f}%")
    print("Іспит:")
    for n in NAMES:
        print(f"  {n:16s} WAPE={exam_m[n]['WAPE_pct']:.2f}%  Bias={exam_m[n]['Bias_pct']:+.2f}%")
    print("Вплив груп ознак (пп):", {k: round(v, 2) for k, v in ablation.items()})
    print(f"Готово за {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
