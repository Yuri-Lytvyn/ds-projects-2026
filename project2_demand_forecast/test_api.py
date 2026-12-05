"""Автоматичні тести REST API «Попит у Walmart» (python test_api.py або pytest)."""
from app import app

client = app.test_client()


def test_health():
    body = client.get("/health").get_json()
    assert body["status"] == "ok" and body["trained_until"] == "2016-05-22"


def test_catalog():
    body = client.get("/catalog").get_json()
    assert len(body["stores"]) == 10 and len(body["categories"]) == 3


def test_forecast_shape():
    body = client.post("/forecast", json={"store": "CA_1", "horizon": 14}).get_json()
    assert body["horizon"] == 14 and len(body["daily"]) == 14
    assert body["daily"][0]["date"] == "2016-05-23"
    assert all(d["FOODS"]["forecast"] > 0 for d in body["daily"])
    for t in body["totals"].values():
        assert t["recommended_stock_90"] >= t["forecast"] and t["actual"] > 0


def test_forecast_is_close_to_reality():
    """Модель не бачила цих днів, але сумарний прогноз на 28 днів має бути близьким до факту."""
    body = client.post("/forecast", json={"store": "TX_2", "horizon": 28}).get_json()
    for t in body["totals"].values():
        assert abs(t["forecast"] / t["actual"] - 1) < 0.15
        assert t["wape_pct"] < 25


def test_snap_increases_food_demand():
    base = client.post("/forecast", json={"store": "WI_1", "horizon": 28}).get_json()
    no_snap = client.post("/forecast", json={"store": "WI_1", "horizon": 28, "snap": False}).get_json()
    assert base["totals"]["FOODS"]["forecast"] > no_snap["totals"]["FOODS"]["forecast"] * 1.02


def test_exam():
    body = client.get("/exam").get_json()
    assert body["wape_pct"] < body["naive_wape_pct"]


def test_validation():
    assert client.post("/forecast", json={"store": "NY_1"}).status_code == 400
    assert client.post("/forecast", json={"store": "CA_1", "horizon": 60}).status_code == 400
    assert client.post("/forecast", json={"store": "CA_1", "snap": "так"}).status_code == 400
    assert client.post("/forecast", data="не json").status_code == 400


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: OK")
    r = client.post("/forecast", json={"store": "CA_3", "horizon": 7}).get_json()
    print({k: r[k] for k in ("store_name", "model", "totals")}, r["daily"][:1])
