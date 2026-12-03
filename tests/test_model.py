"""保存済みモデル (models/model.joblib) で推論できることのテスト。"""

from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pytest

from bike_demand.features import build_day_frame

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.joblib"


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL_PATH)


def predict(model, **kwargs):
    base = dict(day=date(2026, 6, 10), t_min=18, t_max=27, humidity=55, wind=2)
    return model.predict(build_day_frame(**{**base, **kwargs}))


def test_predicts_24_finite_values(model):
    pred = predict(model)
    assert pred.shape == (24,)
    assert np.isfinite(pred).all()


def test_weekday_commute_peak_is_in_the_evening(model):
    pred = predict(model)  # 2026-06-10 は水曜日
    assert 17 <= int(np.argmax(pred)) <= 19
    assert pred[8] > pred[4]  # 朝 8 時は早朝 4 時より多い


def test_heavy_rain_lowers_demand(model):
    dry = predict(model).sum()
    rainy = predict(model, rain_mm=10.0, rain_hours=(0, 23)).sum()
    assert rainy < dry * 0.5


def test_cold_winter_day_is_lower_than_mild_day(model):
    winter = predict(model, day=date(2026, 1, 14), t_min=-10, t_max=-2, humidity=40).sum()
    mild = predict(model).sum()
    assert winter < mild
