"""Автоматичні тести REST API (python test_api.py або pytest test_api.py)."""
from app import app

HOUSE = {"living_area_m2": 180, "land_area_m2": 700, "extras_usd": 10000, "age": 25, "quality": 4, "month": 6}
client = app.test_client()


def test_health():
    assert client.get("/health").get_json()["status"] == "ok"


def test_neighborhoods():
    body = client.get("/neighborhoods").get_json()
    assert "Coral Gables" in body and body["Coral Gables"]["n_sales"] > 0


def test_predict_by_neighborhood():
    r = client.post("/predict/price", json=dict(HOUSE, neighborhood="Coral Gables"))
    body = r.get_json()
    assert r.status_code == 200
    assert 100_000 < body["predicted_price"] < 3_000_000
    assert body["price_range"]["min"] < body["predicted_price"] < body["price_range"]["max"]
    assert len(body["factors"]) > 5


def test_predict_by_coordinates():
    r = client.post("/predict/price", json=dict(HOUSE, lat=25.76, lon=-80.22))
    assert r.status_code == 200


def test_location_matters():
    rich = client.post("/predict/price", json=dict(HOUSE, neighborhood="Key Biscayne (острів)")).get_json()
    poor = client.post("/predict/price", json=dict(HOUSE, neighborhood="Homestead")).get_json()
    assert rich["predicted_price"] > 2 * poor["predicted_price"]  # той самий будинок, різні райони


def test_bigger_house_costs_more():
    small = client.post("/predict/price", json=dict(HOUSE, neighborhood="Kendall", living_area_m2=100)).get_json()
    big = client.post("/predict/price", json=dict(HOUSE, neighborhood="Kendall", living_area_m2=300)).get_json()
    assert big["predicted_price"] > small["predicted_price"]


def test_validation_errors():
    assert client.post("/predict/price", json=dict(HOUSE, neighborhood="Liberty City")).status_code == 400
    assert client.post("/predict/price", json=dict(HOUSE, lat=50.45, lon=30.52)).status_code == 400
    bad = dict(HOUSE, neighborhood="Doral")
    del bad["age"]
    assert client.post("/predict/price", json=bad).status_code == 400


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: OK")
    import json
    print(json.dumps(client.post("/predict/price", json=dict(HOUSE, neighborhood="Coral Gables")).get_json(),
                     ensure_ascii=False, indent=1))
