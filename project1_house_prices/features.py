"""Спільний код Проєкту 1 «Будинки Маямі»: дані, ознаки, ансамбль, пояснення прогнозу.

Модель навчається на реальних продажах будинків у Маямі (округ Маямі-Дейд, 2016 р.).
"""
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

FT_TO_KM = 0.0003048
SQFT_TO_M2 = 0.092903

# Вихідні характеристики будинку, які задає користувач
HOUSE_INPUTS = ["TOT_LVG_AREA", "LND_SQFOOT", "SPEC_FEAT_VAL", "age", "structure_quality", "month_sold"]
# Характеристики місця: відстані до океану, води, центру, автостради тощо
LOCATION_INPUTS = ["LATITUDE", "LONGITUDE", "OCEAN_DIST", "WATER_DIST", "CNTR_DIST", "SUBCNTR_DI",
                   "RAIL_DIST", "HWY_DIST", "avno60plus"]
RAW_FEATURES = HOUSE_INPUTS + LOCATION_INPUTS

ENGINEERED = ["log_living_area", "log_land_area", "living_to_land", "ocean_km", "center_km", "rot_45", "rot_m45"]
FEATURE_NAMES = RAW_FEATURES + ENGINEERED

LABELS = {
    "TOT_LVG_AREA": "Житлова площа", "LND_SQFOOT": "Площа ділянки", "SPEC_FEAT_VAL": "Басейн, тераса тощо",
    "age": "Вік будинку", "structure_quality": "Якість будівлі", "month_sold": "Місяць продажу",
    "LATITUDE": "Широта", "LONGITUDE": "Довгота", "OCEAN_DIST": "Відстань до океану",
    "WATER_DIST": "Відстань до води", "CNTR_DIST": "Відстань до центру", "SUBCNTR_DI": "Відстань до субцентру",
    "RAIL_DIST": "Відстань до залізниці", "HWY_DIST": "Відстань до автостради", "avno60plus": "Шум літаків",
}

# Зрозумілі групи чинників для пояснення ціни (сума SHAP-внесків ознак групи)
FACTOR_GROUPS = {
    "Розмір будинку": ["TOT_LVG_AREA", "log_living_area"],
    "Розмір ділянки": ["LND_SQFOOT", "log_land_area", "living_to_land"],
    "Басейн, тераса, гараж": ["SPEC_FEAT_VAL"],
    "Якість будівлі": ["structure_quality"],
    "Вік будинку": ["age"],
    "Близькість до океану й води": ["OCEAN_DIST", "ocean_km", "WATER_DIST"],
    "Близькість до центру": ["CNTR_DIST", "center_km", "SUBCNTR_DI"],
    "Район (координати)": ["LATITUDE", "LONGITUDE", "rot_45", "rot_m45"],
    "Транспорт (залізниця, автострада)": ["RAIL_DIST", "HWY_DIST"],
    "Шум літаків": ["avno60plus"],
    "Сезон продажу": ["month_sold"],
}

# Райони Маямі, у яких є достатньо продажів у датасеті
NEIGHBORHOODS = {
    "Key Biscayne (острів)": (25.694, -80.163),
    "Coral Gables": (25.721, -80.268),
    "Pinecrest": (25.667, -80.308),
    "Coconut Grove": (25.728, -80.243),
    "Kendall": (25.679, -80.317),
    "Doral": (25.819, -80.355),
    "Little Havana": (25.765, -80.219),
    "North Miami": (25.890, -80.187),
    "Hialeah": (25.858, -80.278),
    "Little Haiti": (25.832, -80.196),
    "Miami Gardens": (25.942, -80.245),
    "Homestead": (25.468, -80.477),
}

QUALITY_LABELS = {1: "1 — дуже низька", 2: "2 — нижче середньої", 3: "3 — середня", 4: "4 — добра", 5: "5 — відмінна"}


def load_data():
    from sklearn.datasets import fetch_openml
    # OpenML id 43093: https://www.openml.org/search?type=data&id=43093
    df = fetch_openml(data_id=43093, as_frame=True, parser="auto").frame
    return df.drop(columns=["PARCELNO"]).rename(columns={"SALE_PRC": "price"})


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_living_area"] = np.log1p(df["TOT_LVG_AREA"])
    df["log_land_area"] = np.log1p(df["LND_SQFOOT"])
    df["living_to_land"] = df["TOT_LVG_AREA"] / df["LND_SQFOOT"].clip(lower=1)
    df["ocean_km"] = df["OCEAN_DIST"] * FT_TO_KM
    df["center_km"] = df["CNTR_DIST"] * FT_TO_KM
    # повернуті координати: деревам легше описати діагональне узбережжя
    df["rot_45"] = df["LATITUDE"] + df["LONGITUDE"]
    df["rot_m45"] = df["LATITUDE"] - df["LONGITUDE"]
    return df


class LocationLookup:
    """Підставляє характеристики місця (відстані, шум літаків) за координатами з найближчих реальних будинків."""

    def __init__(self, df, k=15):
        self.ref = df[LOCATION_INPUTS].reset_index(drop=True)
        self.nn = NearestNeighbors(n_neighbors=k).fit(np.c_[df["LATITUDE"] * 111, df["LONGITUDE"] * 100])

    def lookup(self, lat, lon):
        dist, idx = self.nn.kneighbors([[lat * 111, lon * 100]])
        near = self.ref.iloc[idx[0]]
        out = near.median().to_dict()
        out["avno60plus"] = int(near["avno60plus"].mean() >= 0.5)
        out["LATITUDE"], out["LONGITUDE"] = lat, lon
        out["nearest_km"] = float(dist[0][0])
        return out


class AveragingEnsemble:
    """Усереднення прогнозів XGBoost і LightGBM (модель прогнозує log ціни)."""

    def __init__(self, models, weights=None):
        self.models = models
        self.weights = weights or [1 / len(models)] * len(models)

    def predict_log(self, X):
        return sum(w * m.predict(X) for m, w in zip(self.models, self.weights))

    def predict(self, X):
        return np.expm1(self.predict_log(X))


def explain_price(lgb_model, X_row: pd.DataFrame):
    """Пояснення прогнозу: як кожна група чинників змінює ціну відносно «середнього» будинку.

    LightGBM повертає SHAP-внески в логарифмі ціни; exp(внесок) − 1 — це відносна зміна ціни.
    """
    contrib = lgb_model.predict(X_row, pred_contrib=True)[0]
    values = pd.Series(contrib[:-1], index=X_row.columns)
    base_price = float(np.expm1(contrib[-1]))
    rows = []
    for group, cols in FACTOR_GROUPS.items():
        v = float(values[[c for c in cols if c in values.index]].sum())
        rows.append({"factor": group, "log_effect": v, "pct": (np.exp(v) - 1) * 100})
    return base_price, pd.DataFrame(rows).sort_values("log_effect", key=abs, ascending=False)
