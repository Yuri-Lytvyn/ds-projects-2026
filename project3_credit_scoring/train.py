"""
Проєкт 3. Кредитний скоринг: «Чи дасть банк кредит?»

Дані: UCI «Default of Credit Card Clients» (Yeh & Lien, 2009) — 30 000 реальних клієнтів банку з Тайваню:
кредитний ліміт, вік, освіта, історія платежів за 6 місяців, рахунки та платежі. Ціль — прострочка
наступного місяця (дефолт). Стать і сімейний стан свідомо не використовуються.

Моделі: логістична регресія (бейзлайн), Random Forest, LightGBM, XGBoost, зважений ансамбль.
Поріг рішення — за вартістю помилок (дефолт коштує банку в 5 разів більше, ніж відмова надійному клієнту).
Пояснення рішень: SHAP (TreeSHAP у LightGBM). Запуск: python train.py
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from credit_model import (BASE, CLIENTS, FACTOR_GROUPS, FEATURES, CreditScoringEnsemble, add_features,
                          load_data, probability_to_score, risk_grade)

warnings.filterwarnings("ignore")
RS = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR, MODEL_DIR = os.path.join(BASE_DIR, "figures"), os.path.join(BASE_DIR, "models")
for d in (FIG_DIR, MODEL_DIR, os.path.join(BASE_DIR, "data")):
    os.makedirs(d, exist_ok=True)
sns.set_theme(style="whitegrid")
GOOD, BAD = "#2a9d8f", "#e63946"
COST_FN, COST_FP = 5, 1


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name), dpi=150)
    plt.close("all")


def ks(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def best_threshold(y, p):
    grid = np.linspace(0.05, 0.95, 181)
    costs = [COST_FN * np.sum((p < t) & (y == 1)) + COST_FP * np.sum((p >= t) & (y == 0)) for t in grid]
    return float(grid[int(np.argmin(costs))]), grid, np.array(costs)


def evaluate(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    auc = roc_auc_score(y, p)
    return {"ROC_AUC": float(auc), "Gini": float(2 * auc - 1), "KS": ks(y, p),
            "PR_AUC": float(average_precision_score(y, p)), "Brier": float(brier_score_loss(y, p)),
            "threshold": float(t), "Accuracy": float(accuracy_score(y, pred)),
            "Precision": float(precision_score(y, pred, zero_division=0)), "Recall": float(recall_score(y, pred)),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp), "cost": int(COST_FN * fn + COST_FP * fp),
            "approval_rate": float(1 - pred.mean())}


def eda(df):
    d = add_features(df)
    info = {"n_rows": int(len(df)), "default_rate": float(df["default"].mean()), "missing": int(df.isna().sum().sum()),
            "limit_median": float(df["limit"].median()), "age_median": float(df["age"].median())}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    df["default"].map({0: "Повернули", 1: "Прострочили"}).value_counts().plot.bar(ax=axes[0], color=[GOOD, BAD], rot=0)
    axes[0].set_title("30 000 клієнтів банку")
    axes[0].set_ylabel("Кількість")
    st = d["pay_status_1"].clip(-2, 4)
    rate = d.groupby(st)["default"].mean() * 100
    labels = {-2: "не корист.", -1: "сплатив усе", 0: "мінім. платіж", 1: "затр. 1 міс", 2: "затр. 2 міс",
              3: "затр. 3 міс", 4: "затр. 4+ міс"}
    axes[1].bar([labels[int(i)] for i in rate.index], rate.values,
                color=[GOOD if v < 25 else BAD for v in rate.values])
    axes[1].set_title("Частка дефолтів за статусом останнього платежу")
    axes[1].set_ylabel("%")
    axes[1].tick_params(axis="x", rotation=30)
    ub = pd.cut(d["utilization"], [-10, 0.1, 0.3, 0.5, 0.7, 0.9, 100],
                labels=["<10%", "10–30%", "30–50%", "50–70%", "70–90%", ">90%"])
    ur = d.groupby(ub, observed=True)["default"].mean() * 100
    axes[2].bar(ur.index.astype(str), ur.values, color="#e9c46a")
    axes[2].set_title("Частка дефолтів за використанням ліміту")
    axes[2].set_ylabel("%")
    save("01_default_drivers.png")
    info["default_by_status"] = {labels[int(k)]: round(float(v), 1) for k, v in rate.items()}
    info["default_by_utilization"] = {str(k): round(float(v), 1) for k, v in ur.items()}

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    lb = pd.qcut(df["limit"], 5)
    lr = df.groupby(lb, observed=True)["default"].mean() * 100
    axes[0].bar([f"{int(i.left / 1000)}–{int(i.right / 1000)} тис." for i in lr.index], lr.values, color="#457b9d")
    axes[0].set_title("Дефолти за кредитним лімітом (NT$)")
    axes[0].set_ylabel("%")
    ab = pd.cut(df["age"], [20, 25, 30, 40, 50, 80], labels=["21–25", "26–30", "31–40", "41–50", "51+"])
    ar = df.groupby(ab, observed=True)["default"].mean() * 100
    axes[1].bar(ar.index.astype(str), ar.values, color="#8d99ae")
    axes[1].set_title("Дефолти за віком")
    axes[1].set_ylabel("%")
    save("02_limit_age.png")
    info["default_by_limit"] = {f"{int(i.left)}–{int(i.right)}": round(float(v), 1) for i, v in lr.items()}
    info["default_by_age"] = {str(k): round(float(v), 1) for k, v in ar.items()}
    return info


def main():
    t0 = time.time()
    df = load_data()
    df.to_csv(os.path.join(BASE_DIR, "data", "credit_clients.csv"), index=False)
    print(f"Дані: {len(df)} клієнтів, дефолтів {df['default'].mean():.1%}")
    eda_info = eda(df)

    X, y = df[BASE], df["default"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RS)

    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
    skf = StratifiedKFold(5, shuffle=True, random_state=RS)
    lr_oof = cross_val_predict(logreg, add_features(X_tr)[FEATURES], y_tr, cv=skf, method="predict_proba")[:, 1]
    logreg.fit(add_features(X_tr)[FEATURES], y_tr)

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=400, max_depth=12, min_samples_leaf=20,
                                                max_features="sqrt", n_jobs=-1, random_state=RS),
        "LightGBM": lgb.LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=50,
                                       feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, reg_lambda=5,
                                       random_state=RS, verbose=-1),
        "XGBoost": xgb.XGBClassifier(n_estimators=500, learning_rate=0.03, max_depth=5, subsample=0.8,
                                     colsample_bytree=0.8, reg_lambda=5, min_child_weight=10, eval_metric="auc",
                                     random_state=RS, n_jobs=-1),
    }
    ens = CreditScoringEnsemble(models).fit(X_tr, y_tr)
    print("CV ROC-AUC:", {k: round(v, 4) for k, v in ens.cv_auc.items()})
    thr = best_threshold(y_tr.values, ens.oof_["ensemble"])[0]
    ens.threshold = thr

    LR, ENS = "Логістична регресія (бейзлайн)", "Ансамбль RF + LightGBM + XGBoost"
    probs = ens.predict_proba_each(X_te)
    probs[LR] = logreg.predict_proba(add_features(X_te)[FEATURES])[:, 1]
    probs[ENS] = ens.predict_proba(X_te)
    oof = dict(ens.oof_, **{LR: lr_oof})
    results = {n: evaluate(y_te.values, p, best_threshold(y_tr.values, oof["ensemble" if n == ENS else n])[0])
               for n, p in probs.items()}
    at05 = evaluate(y_te.values, probs[ENS], 0.5)
    for n, r in results.items():
        print(f"{n:36s} AUC={r['ROC_AUC']:.4f} KS={r['KS']:.3f} поріг={r['threshold']:.3f} схвалено={r['approval_rate']:.0%}")

    order = [LR, "Random Forest", "LightGBM", "XGBoost", ENS]
    colors = ["#999999", "#2a9d8f", "#457b9d", "#8d5fd3", "#e63946"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3))
    for n, c in zip(order, colors):
        fpr, tpr, _ = roc_curve(y_te, probs[n])
        axes[0].plot(fpr, tpr, color=c, lw=2.2 if n == ENS else 1.2, label=f"{n} (AUC={results[n]['ROC_AUC']:.3f})")
        pr, rc, _ = precision_recall_curve(y_te, probs[n])
        axes[1].plot(rc, pr, color=c, lw=2.2 if n == ENS else 1.2, label=f"{n} (AP={results[n]['PR_AUC']:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set(xlabel="Частка «добрих», яким помилково відмовлено", ylabel="Частка виявлених дефолтів",
                title="ROC-криві (тест, 6000 клієнтів)")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall криві")
    axes[1].legend(fontsize=8)
    save("03_roc_pr.png")

    thr_grid, costs = best_threshold(y_tr.values, ens.oof_["ensemble"])[1:]
    r = results[ENS]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    sns.heatmap(np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]]), annot=True, fmt="d", cmap="Blues", cbar=False,
                ax=axes[0], xticklabels=["Видати", "Відмовити"], yticklabels=["Повернув", "Прострочив"])
    axes[0].set_title(f"Рішення ансамблю на тесті (поріг {thr:.2f})")
    axes[1].plot(thr_grid, costs / 1000, color="#457b9d")
    axes[1].axvline(thr, color=BAD, ls="--", label=f"оптимум {thr:.2f}")
    axes[1].axvline(0.5, color="gray", ls=":", label="0,50")
    axes[1].set(xlabel="Поріг ймовірності дефолту", ylabel="Вартість помилок, тис. умовних од.",
                title="Вартість помилок: прострочка = 5, відмова = 1")
    axes[1].legend()
    save("04_threshold_cost.png")

    scores = probability_to_score(probs[ENS])
    plt.figure(figsize=(9, 4))
    plt.hist([scores[y_te.values == 0], scores[y_te.values == 1]], bins=30, stacked=True, color=[GOOD, BAD],
             label=["повернули", "прострочили"])
    plt.axvline(probability_to_score(thr)[0], color="k", ls="--", label="межа рішення")
    plt.xlabel("Кредитний бал (300–850)")
    plt.ylabel("Клієнтів")
    plt.title("Розподіл кредитних балів")
    plt.legend()
    save("05_score_distribution.png")

    contrib = ens.models["LightGBM"].predict(add_features(X_te)[FEATURES], pred_contrib=True)[:, :-1]
    sh = pd.DataFrame(contrib, columns=FEATURES)
    gi = pd.Series({g: float(sh[c].sum(axis=1).abs().mean()) for g, c in FACTOR_GROUPS.items()})
    gi = (gi / gi.sum() * 100).sort_values()
    plt.figure(figsize=(8.5, 4.5))
    plt.barh(gi.index, gi.values, color="#457b9d")
    for i, v in enumerate(gi.values):
        plt.text(v + 0.5, i, f"{v:.1f}%", va="center")
    plt.xlabel("Частка впливу на рішення, %")
    plt.title("Що найбільше впливає на рішення банку")
    save("06_factor_importance.png")

    # Типові клієнти банку
    final = CreditScoringEnsemble({k: type(m)(**m.get_params()) for k, m in models.items()}).fit(X, y)
    final.threshold = best_threshold(y.values, final.oof_["ensemble"])[0]
    chars = pd.DataFrame([c[2] for c in CLIENTS.values()], index=list(CLIENTS))
    cp = final.predict_proba(chars)
    char_res = {}
    for name, p, ex in zip(CLIENTS, cp, final.explain(chars)):
        char_res[name] = {"probability": float(p), "score": int(probability_to_score(p)[0]), "grade": risk_grade(p),
                          "decision": "схвалити" if p < final.threshold else "відмовити",
                          "top_factors": [(g, round(v, 3)) for g, v in ex[:3]]}
        print(f"  {name:18s} P={p:.3f} бал={char_res[name]['score']} -> {char_res[name]['decision']}")
    s = pd.Series(cp, index=[f"{n}, {CLIENTS[n][0]}" for n in CLIENTS]).sort_values()
    plt.figure(figsize=(10, 4.5))
    plt.barh(s.index, s.values * 100, color=[GOOD if v < final.threshold else BAD for v in s.values])
    plt.axvline(final.threshold * 100, color="k", ls="--", label=f"поріг відмови {final.threshold * 100:.0f}%")
    for i, v in enumerate(s.values):
        plt.text(v * 100 + 1, i, f"{v * 100:.0f}% · бал {probability_to_score(v)[0]}", va="center",
                 bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
    plt.xlim(0, 110)
    plt.xlabel("Ймовірність прострочки, %")
    plt.title("Рішення банку для типових клієнтів")
    plt.legend(loc="lower right")
    save("07_clients.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), sharex=True)
    for ax, name in zip(axes, ["Олена", "Віктор"]):
        ex = dict(final.explain(chars.loc[[name]])[0])
        e = pd.Series(ex).sort_values(key=abs).tail(6)
        ax.barh(e.index, e.values, color=[BAD if v > 0 else GOOD for v in e.values])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(f"{name}, {CLIENTS[name][0]}: ризик прострочки {char_res[name]['probability'] * 100:.0f}%")
        ax.set_xlabel("Внесок у ризик (червоне — підвищує, зелене — знижує)")
    save("08_explanations.png")

    joblib.dump(final, os.path.join(MODEL_DIR, "credit_model.pkl"))
    info = {"model": ENS, "weights": final.weights, "cv_auc": final.cv_auc, "threshold": final.threshold,
            "test_metrics": results[ENS]}
    with open(os.path.join(MODEL_DIR, "model_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    out = {"eda": eda_info, "n_train": int(len(X_tr)), "n_test": int(len(X_te)), "cv_auc": ens.cv_auc,
           "weights": ens.weights, "threshold": thr, "test_results": results, "ensemble_at_0.5": at05,
           "factor_importance_pct": gi.sort_values(ascending=False).round(1).to_dict(), "clients": char_res,
           "final_threshold": final.threshold, "total_time_s": round(time.time() - t0, 1)}
    with open(os.path.join(BASE_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Готово за {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
