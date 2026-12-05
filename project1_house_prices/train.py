"""
Проєкт 1. Прогнозування цін нерухомості: «Скільки коштує будинок у Маямі?»

Дані: MiamiHousing2016 (OpenML) — 13 932 реальні продажі
будинків в окрузі Маямі-Дейд у 2016 році.

Pipeline: завантаження -> EDA -> інженерія ознак -> розбиття -> навчання
(лінійна регресія, Random Forest, XGBoost, LightGBM, ансамбль XGBoost + LightGBM)
-> оцінка -> важливість чинників -> збереження моделі для сайту та API.
Запуск: python train.py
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
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import (FACTOR_GROUPS, FEATURE_NAMES, NEIGHBORHOODS, SQFT_TO_M2, AveragingEnsemble, LocationLookup,
                      add_features, explain_price, load_data)

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "figures")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")
PINK, BLUE, PURPLE, GRAY = "#e4508f", "#2b8cbe", "#7b4ba8", "#999999"


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name), dpi=150)
    plt.close("all")


def neighborhood_stats(df):
    out = {}
    for name, (lat, lon) in NEIGHBORHOODS.items():
        d = np.hypot((df["LATITUDE"] - lat) * 111, (df["LONGITUDE"] - lon) * 100)
        near = df[d < 1.5]
        out[name] = {"lat": lat, "lon": lon, "n_sales": int(len(near)), "median_price": float(near["price"].median())}
    return out


def eda(df):
    info = {"n_rows": int(len(df)), "n_cols": int(df.shape[1]), "missing": int(df.isna().sum().sum()),
            "price_median": float(df["price"].median()), "price_mean": float(df["price"].mean()),
            "price_min": float(df["price"].min()), "price_max": float(df["price"].max()),
            "area_median_m2": float(df["TOT_LVG_AREA"].median() * SQFT_TO_M2),
            "describe": df.describe().round(2).to_dict()}

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(df["price"] / 1000, bins=70, ax=axes[0], color=PINK)
    axes[0].set_title("Ціни будинків")
    axes[0].set_xlabel("Ціна, тис. $")
    axes[0].set_ylabel("Кількість будинків")
    sns.histplot(np.log10(df["price"]), bins=70, ax=axes[1], color=BLUE)
    axes[1].set_title("Ті самі ціни в логарифмічній шкалі")
    axes[1].set_xlabel("log10(ціна)")
    save("01_price_distribution.png")

    nb = neighborhood_stats(df)
    plt.figure(figsize=(8, 8.5))
    sc = plt.scatter(df["LONGITUDE"], df["LATITUDE"], c=np.log10(df["price"]), cmap="plasma", s=3, alpha=0.6)
    cb = plt.colorbar(sc, shrink=0.7)
    ticks = [5, 5.5, 6, 6.3]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{10 ** t / 1000:,.0f} тис. $".replace(",", " ") for t in ticks])
    for name, s in nb.items():
        plt.annotate(name.split(" (")[0], (s["lon"], s["lat"]), fontsize=8, weight="bold",
                     bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.75))
    plt.xlabel("Довгота")
    plt.ylabel("Широта")
    plt.title("Карта цін будинків у Маямі")
    save("02_price_map.png")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    sns.boxplot(data=df, x="structure_quality", y=df["price"] / 1000, ax=axes[0], color=PURPLE, showfliers=False)
    axes[0].set_xlabel("Якість будівлі (1–5)")
    axes[0].set_ylabel("Ціна, тис. $")
    axes[0].set_title("Ціна за якістю будівлі")
    axes[1].scatter(df["TOT_LVG_AREA"] * SQFT_TO_M2, df["price"] / 1000, s=3, alpha=0.25, color=BLUE)
    axes[1].set_xlabel("Житлова площа, м²")
    axes[1].set_ylabel("Ціна, тис. $")
    axes[1].set_title("Ціна і площа")
    axes[1].set_ylim(0, 2000)
    bins = pd.cut(df["OCEAN_DIST"] * 0.0003048, [0, 1, 2, 3, 5, 8, 12, 16, 25])
    med = df.groupby(bins, observed=True)["price"].median() / 1000
    axes[2].bar([str(i).replace("(", "").replace("]", "").replace(", ", "–") for i in med.index], med.values,
                color=PINK)
    axes[2].set_xlabel("Відстань до океану, км")
    axes[2].set_ylabel("Медіанна ціна, тис. $")
    axes[2].set_title("Чим ближче до океану — тим дорожче")
    axes[2].tick_params(axis="x", rotation=30)
    save("03_price_drivers.png")
    info["median_by_ocean_km"] = {str(k): round(float(v), 1) for k, v in med.items()}
    info["median_by_quality"] = (df.groupby("structure_quality")["price"].median() / 1000).round(1).to_dict()

    plt.figure(figsize=(9, 7.5))
    cols = ["price", "TOT_LVG_AREA", "LND_SQFOOT", "SPEC_FEAT_VAL", "structure_quality", "age",
            "OCEAN_DIST", "WATER_DIST", "CNTR_DIST", "HWY_DIST", "RAIL_DIST", "avno60plus"]
    names = ["Ціна", "Житл. площа", "Ділянка", "Басейн/тераса", "Якість", "Вік", "До океану", "До води",
             "До центру", "До автостради", "До залізниці", "Шум літаків"]
    corr = df[cols].corr()
    corr.index = corr.columns = names
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True, cbar_kws={"shrink": 0.7})
    plt.title("Кореляції ознак")
    save("04_correlation.png")
    info["corr_with_price"] = corr["Ціна"].round(3).to_dict()
    return info, nb


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rel = np.abs(y_pred - y_true) / y_true
    return {"MAE": float(mean_absolute_error(y_true, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": float(r2_score(y_true, y_pred)), "MAPE": float(rel.mean() * 100),
            "MedAPE": float(np.median(rel) * 100), "within_10": float((rel <= 0.10).mean() * 100),
            "within_20": float((rel <= 0.20).mean() * 100)}


def main():
    t0 = time.time()
    df = load_data()
    os.makedirs(os.path.join(BASE_DIR, "data"), exist_ok=True)
    df.to_csv(os.path.join(BASE_DIR, "data", "miami_housing.csv"), index=False)  # копія для сайту
    print(f"Дані: {len(df)} будинків")
    eda_info, nb_stats = eda(df)

    data = add_features(df)
    X, y = data[FEATURE_NAMES], np.log1p(data["price"])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    price_test = np.expm1(y_test)

    print("Підбір гіперпараметрів LightGBM ...")
    search = RandomizedSearchCV(
        lgb.LGBMRegressor(random_state=RANDOM_STATE, verbose=-1, n_jobs=-1),
        {"n_estimators": [800, 1500, 2500], "learning_rate": [0.02, 0.03, 0.05], "num_leaves": [31, 63, 127],
         "min_child_samples": [10, 20, 40], "feature_fraction": [0.6, 0.8, 0.9], "bagging_fraction": [0.7, 0.9],
         "bagging_freq": [1], "reg_lambda": [0.0, 1.0, 5.0]},
        n_iter=15, cv=3, scoring="neg_root_mean_squared_error", random_state=RANDOM_STATE, n_jobs=1)
    search.fit(X_train, y_train)
    best = search.best_params_
    print("  найкращі:", best)

    models = {
        "Лінійна регресія (бейзлайн)": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(n_estimators=400, min_samples_split=5, min_samples_leaf=2,
                                               max_features=0.5, n_jobs=-1, random_state=RANDOM_STATE),
        "XGBoost": xgb.XGBRegressor(n_estimators=1500, max_depth=6, learning_rate=0.03, subsample=0.8,
                                    colsample_bytree=0.8, random_state=RANDOM_STATE, n_jobs=-1),
        "LightGBM": lgb.LGBMRegressor(**best, random_state=RANDOM_STATE, verbose=-1, n_jobs=-1),
    }
    results, preds = {}, {}
    for name, m in models.items():
        t = time.time()
        m.fit(X_train, y_train)
        preds[name] = np.expm1(m.predict(X_test))
        results[name] = metrics(price_test, preds[name])
        results[name]["time_s"] = round(time.time() - t, 1)
        print(f"{name:30s} R2={results[name]['R2']:.4f} MAE=${results[name]['MAE']:,.0f} MedAPE={results[name]['MedAPE']:.1f}%")
    ens = AveragingEnsemble([models["XGBoost"], models["LightGBM"]])
    ENS = "Ансамбль XGBoost + LightGBM"
    preds[ENS] = ens.predict(X_test)
    results[ENS] = metrics(price_test, preds[ENS])
    results[ENS]["time_s"] = round(results["XGBoost"]["time_s"] + results["LightGBM"]["time_s"], 1)
    print(f"{ENS:30s} R2={results[ENS]['R2']:.4f} MAE=${results[ENS]['MAE']:,.0f} MedAPE={results[ENS]['MedAPE']:.1f}%")

    kf = KFold(5, shuffle=True, random_state=RANDOM_STATE)
    cv = {}
    for name in ["Random Forest", "XGBoost", "LightGBM"]:
        s = -cross_val_score(models[name], X_train, y_train, cv=kf, scoring="neg_root_mean_squared_error")
        cv[name] = {"rmse_log_mean": float(s.mean()), "rmse_log_std": float(s.std())}
        print(f"CV {name}: RMSE(log) = {s.mean():.4f} ± {s.std():.4f}")

    # --- графіки результатів
    res = pd.DataFrame(results).T
    order = res.sort_values("R2").index
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    axes[0].barh(order, res.loc[order, "R2"], color=PURPLE)
    axes[0].set_xlim(0.6, 1.0)
    axes[0].set_title("Точність R² (чим ближче до 1, тим краще)")
    for i, v in enumerate(res.loc[order, "R2"]):
        axes[0].text(v + 0.003, i, f"{v:.3f}", va="center")
    axes[1].barh(order, res.loc[order, "MedAPE"], color=PINK)
    axes[1].set_title("Типова похибка, % від ціни (медіана)")
    for i, v in enumerate(res.loc[order, "MedAPE"]):
        axes[1].text(v + 0.2, i, f"{v:.1f}%", va="center")
    save("05_model_comparison.png")

    plt.figure(figsize=(6.5, 6))
    plt.scatter(price_test / 1000, preds[ENS] / 1000, s=4, alpha=0.3, color=BLUE)
    lim = [30, 3000]
    plt.plot(lim, lim, "--", color=PINK)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlim(lim)
    plt.ylim(lim)
    plt.xlabel("Справжня ціна, тис. $")
    plt.ylabel("Прогноз моделі, тис. $")
    plt.title("Прогноз проти реальної ціни (тестові будинки)")
    save("06_pred_vs_actual.png")

    # Важливість груп чинників: середній |SHAP| LightGBM
    lgbm = models["LightGBM"]
    contrib = lgbm.predict(X_test, pred_contrib=True)[:, :-1]
    shap_df = pd.DataFrame(contrib, columns=FEATURE_NAMES)
    group_imp = {g: float(shap_df[[c for c in cols if c in shap_df]].sum(axis=1).abs().mean())
                 for g, cols in FACTOR_GROUPS.items()}
    gi = pd.Series(group_imp).sort_values()
    gi_pct = gi / gi.sum() * 100
    plt.figure(figsize=(8.5, 5))
    plt.barh(gi_pct.index, gi_pct.values, color=PURPLE)
    for i, v in enumerate(gi_pct.values):
        plt.text(v + 0.3, i, f"{v:.1f}%", va="center")
    plt.xlabel("Частка впливу на ціну, %")
    plt.title("Що найбільше впливає на ціну будинку")
    save("07_factor_importance.png")

    # Приклад пояснення: будинок у Coral Gables і в Little Haiti з однаковими параметрами
    lookup = LocationLookup(df)
    examples = {}
    house = {"TOT_LVG_AREA": 2000, "LND_SQFOOT": 8000, "SPEC_FEAT_VAL": 8000, "age": 30,
             "structure_quality": 4, "month_sold": 6}
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharex=True)
    for ax, place in zip(axes, ["Coral Gables", "Little Haiti"]):
        loc = lookup.lookup(*NEIGHBORHOODS[place])
        row = add_features(pd.DataFrame([{**house, **{k: loc[k] for k in loc if k != "nearest_km"}}]))[FEATURE_NAMES]
        price = float(ens.predict(row)[0])
        base, expl = explain_price(lgbm, row)
        examples[place] = {"price": price, "base_price": base,
                           "factors": expl.head(6)[["factor", "pct"]].round(1).to_dict(orient="records")}
        e = expl.head(7).iloc[::-1]
        ax.barh(e["factor"], e["pct"], color=[PINK if v > 0 else BLUE for v in e["pct"]])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(f"{place}: прогноз {price / 1000:,.0f} тис. $".replace(",", " "))
        ax.set_xlabel("Вплив на ціну, % (відносно середнього будинку)")
    save("08_explanation_example.png")

    # Інтервал похибки для сайту/API: 80 % будинків потрапляють у межі
    rel = (price_test.values - preds[ENS]) / preds[ENS]
    interval = {"low": float(np.quantile(rel, 0.10)), "high": float(np.quantile(rel, 0.90))}

    joblib.dump(ens, os.path.join(MODEL_DIR, "price_model.pkl"))
    joblib.dump(lookup, os.path.join(MODEL_DIR, "location_lookup.pkl"))
    model_info = {"model": ENS, "target": "log1p(price)", "features": FEATURE_NAMES, "interval_80": interval,
                  "test_metrics": results[ENS], "neighborhoods": nb_stats}
    with open(os.path.join(MODEL_DIR, "model_info.json"), "w", encoding="utf-8") as f:
        json.dump(model_info, f, ensure_ascii=False, indent=2)
    out = {"eda": eda_info, "n_train": int(len(X_train)), "n_test": int(len(X_test)), "best_lgb_params": best,
           "test_results": results, "cv": cv, "factor_importance_pct": gi_pct.sort_values(ascending=False).round(1).to_dict(),
           "examples": examples, "interval_80": interval, "neighborhoods": nb_stats,
           "total_time_s": round(time.time() - t0, 1)}
    with open(os.path.join(BASE_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Готово за {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
