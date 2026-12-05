"""Автоматичні тести REST API кредитного скорингу (python test_api.py або pytest)."""
from app import app

RELIABLE = {"limit": 300000, "age": 40, "education": 1, "pay_status": [-1] * 6,
            "bills": [20000, 18000, 25000, 21000, 19000, 22000], "paid": [18000, 25000, 21000, 19000, 22000, 20000]}
RISKY = {"limit": 30000, "age": 25, "education": 3, "pay_status": [3, 2, 2, 1, 0, 0],
         "bills": [31000, 30500, 30000, 29500, 29000, 28000], "paid": [0, 0, 500, 0, 1000, 1000]}
client = app.test_client()


def test_health():
    assert client.get("/health").status_code == 200


def test_reliable_client_approved():
    body = client.post("/score", json=RELIABLE).get_json()
    assert body["decision"] == "схвалити" and body["credit_score"] > 600
    assert len(body["explanation"]) == 5


def test_risky_client_rejected():
    body = client.post("/score", json=RISKY).get_json()
    assert body["decision"] == "відмовити" and body["probability_of_default"] > 0.4


def test_delays_increase_risk():
    good = client.post("/score", json=RELIABLE).get_json()["probability_of_default"]
    late = client.post("/score", json=dict(RELIABLE, pay_status=[2, 2, 1, 0, 0, 0])).get_json()["probability_of_default"]
    assert late > good


def test_clients():
    assert len(client.get("/clients").get_json()) == 7
    assert client.get("/clients/Олена").get_json()["decision"] == "схвалити"
    assert client.get("/clients/Віктор").get_json()["decision"] == "відмовити"
    assert client.get("/clients/Невідомий").status_code == 404


def test_validation():
    assert client.post("/score", json=dict(RELIABLE, pay_status=[0, 0])).status_code == 400
    assert client.post("/score", json=dict(RELIABLE, age=12)).status_code == 400
    bad = dict(RELIABLE)
    del bad["limit"]
    assert client.post("/score", json=bad).status_code == 400


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: OK")
    import json
    print(json.dumps(client.get("/clients/Андрій").get_json(), ensure_ascii=False, indent=1)[:900])
