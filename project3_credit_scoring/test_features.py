"""Юніт-тести ознак і шкали балів Проєкту 3 (pytest test_features.py)."""
import numpy as np
import pandas as pd
import pytest

from credit_model import BASE, FEATURES, add_features, probability_to_score, profile, risk_grade

ANDRIY = profile(50000, 21, 2, [0, 0, 0, 0, -1, -1], [47000, 46500, 46000, 45200, 1200, 800],
                 [1800, 1800, 1700, 1200, 800, 900])


def row(**kw):
    return add_features(pd.DataFrame([{**ANDRIY, **kw}])).iloc[0]


def test_profile_has_all_base_fields():
    assert set(ANDRIY) == set(BASE)


def test_engineered_values():
    r = row()
    assert r["utilization"] == pytest.approx(47000 / 50000)
    assert r["max_delay"] == 0 and r["n_delays"] == 0 and r["recent_delay"] == 0
    assert r["pay_ratio"] == pytest.approx(1800 / 46500)        # платіж вересня гасить рахунок серпня
    assert r["debt_growth"] == pytest.approx((47000 - 800) / 50000)


def test_delays_are_counted():
    r = row(pay_status_1=2, pay_status_2=1, pay_status_3=-1)
    assert r["max_delay"] == 2 and r["n_delays"] == 2 and r["recent_delay"] == 2


def test_zero_bill_does_not_break_ratio():
    r = row(bill_2=0, paid_1=5000)
    assert r["pay_ratio"] == 2                                   # обрізано зверху, без ділення на нуль


def test_all_model_features_present():
    X = add_features(pd.DataFrame([ANDRIY]))[FEATURES]
    assert X.shape == (1, 29) and not X.isna().any().any()


def test_score_scale():
    s = probability_to_score([0.5, 0.2, 0.18, 0.05, 1e-9, 0.999])
    assert s[0] == 500                                           # шанси 1:1
    assert s[1] < s[3]                                           # менший ризик — вищий бал
    assert s[2] == 588                                           # межа видачі кредиту на сайті
    assert s.min() >= 300 and s.max() <= 850
    assert probability_to_score(1 / 3)[0] - probability_to_score(0.5)[0] == 40   # +40 балів = шанси ×2


@pytest.mark.parametrize("p, grade", [(0.05, "A"), (0.15, "B"), (0.229, "C"), (0.4, "D"), (0.6, "E")])
def test_risk_grades(p, grade):
    assert risk_grade(p) == grade
