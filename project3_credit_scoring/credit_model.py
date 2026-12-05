"""Спільний код Проєкту 3 «Чи дасть банк кредит?»: дані, ознаки, типові клієнти, ансамбль."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

MONTHS = ["вер", "сер", "лип", "чер", "тра", "кві"]  # 1 = вересень 2005 (найсвіжіший), 6 = квітень
PAY = [f"pay_status_{i}" for i in range(1, 7)]      # статус оплати: -2 не користувався, -1 сплатив усе,
BILL = [f"bill_{i}" for i in range(1, 7)]           # 0 мінімальний платіж, 1..8 — затримка на N місяців
PAID = [f"paid_{i}" for i in range(1, 7)]
BASE = ["limit", "education", "age"] + PAY + BILL + PAID
ENGINEERED = ["utilization", "avg_utilization", "max_delay", "n_delays", "recent_delay", "pay_ratio",
              "avg_pay_ratio", "debt_growth"]
FEATURES = BASE + ENGINEERED

EDUCATION = {1: "магістр / аспірант", 2: "університет (бакалавр)", 3: "школа / коледж", 4: "інше"}
PAY_STATUS = {-2: "не користувався карткою", -1: "сплатив усе вчасно", 0: "мінімальний платіж",
              1: "затримка 1 міс.", 2: "затримка 2 міс.", 3: "затримка 3 міс.", 4: "затримка 4 міс.",
              5: "затримка 5 міс.", 6: "затримка 6+ міс."}

FACTOR_GROUPS = {
    "Затримки платежів": PAY + ["max_delay", "n_delays", "recent_delay"],
    "Використання ліміту": ["utilization", "avg_utilization"],
    "Скільки повертає з боргу": PAID + ["pay_ratio", "avg_pay_ratio"],
    "Розмір боргу": BILL + ["debt_growth"],
    "Кредитний ліміт": ["limit"],
    "Вік": ["age"],
    "Освіта": ["education"],
}


def load_data():
    """UCI «Default of Credit Card Clients» (Yeh & Lien, 2009) через OpenML (id 42477)."""
    from sklearn.datasets import fetch_openml
    f = fetch_openml(data_id=42477, as_frame=True, parser="auto").frame
    cols = ["limit", "sex", "education", "marriage", "age"] + PAY + BILL + PAID + ["default"]
    f.columns = cols
    f = f.astype(float)
    f["education"] = f["education"].where(f["education"].isin([1, 2, 3]), 4)  # 0, 5, 6 -> «інше»
    f["default"] = f["default"].astype(int)
    # стать і сімейний стан не використовуємо: модель не повинна дискримінувати за ними
    return f.drop(columns=["sex", "marriage"])


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    lim = df["limit"].clip(lower=1)
    df["utilization"] = df["bill_1"] / lim
    df["avg_utilization"] = df[BILL].mean(axis=1) / lim
    pays = df[PAY].values
    df["max_delay"] = pays.max(axis=1)
    df["n_delays"] = (pays > 0).sum(axis=1)
    df["recent_delay"] = df["pay_status_1"].clip(lower=0)
    # платіж місяця t гасить рахунок попереднього місяця t+1
    ratios = [df[f"paid_{i}"] / df[f"bill_{i + 1}"].clip(lower=1) for i in range(1, 6)]
    df["pay_ratio"] = ratios[0].clip(upper=2)
    df["avg_pay_ratio"] = pd.concat(ratios, axis=1).clip(upper=2).mean(axis=1)
    df["debt_growth"] = (df["bill_1"] - df["bill_6"]) / lim
    return df


def profile(limit, age, education, statuses, bills, paid):
    """Анкета клієнта: статуси/рахунки/платежі — від найсвіжішого місяця до найстарішого (6 значень)."""
    row = {"limit": limit, "education": education, "age": age}
    row.update({f"pay_status_{i + 1}": s for i, s in enumerate(statuses)})
    row.update({f"bill_{i + 1}": b for i, b in enumerate(bills)})
    row.update({f"paid_{i + 1}": p for i, p in enumerate(paid)})
    return row


# Типові клієнти банку: вигадані, але реалістичні анкети (суми в NT$, як у датасеті).
# Модель навчена лише на реальних клієнтах; ці анкети показують, як вона приймає рішення.
CLIENTS = {
    "Олена": ("бухгалтерка, 34 роки",
              "Користується карткою щомісяця на продукти й комунальні послуги і щоразу гасить борг повністю.",
              profile(180_000, 34, 2, [-1] * 6, [24_000, 31_000, 19_000, 27_000, 22_000, 25_000],
                      [31_000, 19_000, 27_000, 22_000, 25_000, 23_000])),
    "Сергій": ("IT-спеціаліст, 29 років",
               "Великий ліміт і великі витрати, але майже завжди сплачує все; одного разу вніс лише мінімальний "
               "платіж.",
               profile(500_000, 29, 1, [-1, -1, -1, 0, -1, -1], [85_000, 120_000, 96_000, 140_000, 70_000, 88_000],
                       [120_000, 96_000, 90_000, 70_000, 88_000, 75_000])),
    "Ігор": ("підприємець, 45 років",
             "Тримає на картці великий борг для бізнесу й платить частинами; влітку раз затримав платіж на місяць.",
             profile(300_000, 45, 2, [0, 1, 0, 0, 0, 0], [182_000, 176_000, 190_000, 165_000, 158_000, 150_000],
                     [12_000, 0, 15_000, 10_000, 9_000, 8_000])),
    "Марія": ("пенсіонерка, 64 роки",
              "Невеликий ліміт, витрачає мало — ліки й продукти — і завжди платить вчасно.",
              profile(40_000, 64, 3, [-1] * 6, [3_200, 4_100, 2_800, 3_900, 3_500, 3_000],
                      [4_100, 2_800, 3_900, 3_500, 3_000, 3_300])),
    "Наталія": ("менеджерка, 27 років",
                "Отримала картку пів року тому й почала користуватися нею лише цього місяця — кредитної історії "
                "майже немає.",
                profile(60_000, 27, 2, [-1, -2, -2, -2, -2, -2], [6_500, 0, 0, 0, 0, 0], [0] * 6)),
    "Андрій": ("студент, 21 рік",
               "П'ять місяців тому купив телефон у розстрочку на картку: ліміт майже вичерпано, платить лише "
               "мінімальний платіж.",
               profile(30_000, 21, 2, [0, 0, 0, 0, 0, -1], [28_800, 28_100, 27_500, 26_900, 26_000, 4_000],
                       [1_500, 1_500, 1_500, 1_500, 1_400, 4_000])),
    "Віктор": ("водій, 38 років",
               "Три місяці тому втратив роботу: картка вичерпана, два останні місяці нічого не платив.",
               profile(50_000, 38, 3, [2, 2, 1, 0, 0, 0], [52_000, 51_000, 50_000, 48_000, 46_000, 44_000],
                       [0, 0, 500, 1_500, 1_500, 1_500])),
}


def probability_to_score(p_bad):
    """Ймовірність дефолту -> бал 300–850 (кожні +40 балів подвоюють шанси, що клієнт поверне борг)."""
    p = np.clip(np.atleast_1d(np.asarray(p_bad, float)), 1e-4, 1 - 1e-4)
    return np.clip(500 + 40 / np.log(2) * np.log((1 - p) / p), 300, 850).round().astype(int)


def risk_grade(p):
    for limit, grade in [(0.10, "A"), (0.20, "B"), (0.35, "C"), (0.50, "D")]:
        if p < limit:
            return grade
    return "E"


class CreditScoringEnsemble:
    """Зважений ансамбль (RF + LightGBM + XGBoost); вага моделі пропорційна (ROC-AUC − 0,5) на 5-fold CV."""

    def __init__(self, models):
        self.models = models
        self.weights, self.cv_auc, self.oof_ = {}, {}, {}
        self.threshold = 0.5

    @staticmethod
    def _X(df):
        return add_features(df)[FEATURES]

    def fit(self, df, y, seed=42):
        X = self._X(df)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for name, m in self.models.items():
            self.oof_[name] = cross_val_predict(m, X, y, cv=skf, method="predict_proba")[:, 1]
            self.cv_auc[name] = roc_auc_score(y, self.oof_[name])
            m.fit(X, y)
        raw = {n: max(a - 0.5, 0) for n, a in self.cv_auc.items()}
        self.weights = {n: v / sum(raw.values()) for n, v in raw.items()}
        self.oof_["ensemble"] = sum(self.weights[n] * self.oof_[n] for n in self.models)
        return self

    def predict_proba_each(self, df):
        X = self._X(df)
        return {n: m.predict_proba(X)[:, 1] for n, m in self.models.items()}

    def predict_proba(self, df):
        return sum(self.weights[n] * p for n, p in self.predict_proba_each(df).items())

    def explain(self, df):
        """SHAP-внески LightGBM, згруповані в зрозумілі чинники (у лог-шансах дефолту)."""
        contrib = self.models["LightGBM"].predict(self._X(df), pred_contrib=True)
        out = []
        for row in contrib:
            v = pd.Series(row[:-1], index=FEATURES)
            groups = {g: float(v[cols].sum()) for g, cols in FACTOR_GROUPS.items()}
            out.append(sorted(groups.items(), key=lambda kv: -abs(kv[1])))
        return out
