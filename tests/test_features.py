"""特徴量づくり (bike_demand/features.py) のテスト。"""

from datetime import date

import numpy as np

from bike_demand.features import FEATURES, build_day_frame, hourly_temperature


def test_hourly_temperature_stays_between_min_and_max():
    temps = hourly_temperature(10, 20)
    assert temps.shape == (24,)
    assert temps.min() == 10 and temps.max() == 20
    assert np.argmin(temps) == 5  # 明け方に最低
    assert np.argmax(temps) == 14  # 午後に最高


def test_hourly_temperature_accepts_swapped_inputs():
    assert np.allclose(hourly_temperature(20, 10), hourly_temperature(10, 20))


def test_build_day_frame_has_24_rows_in_model_column_order():
    X = build_day_frame(date(2026, 12, 5), t_min=0, t_max=8, humidity=50, wind=2)
    assert list(X.columns) == FEATURES
    assert len(X) == 24
    assert X["hour"].tolist() == list(range(24))


def test_calendar_flags():
    saturday = build_day_frame(date(2026, 12, 5), t_min=0, t_max=8, humidity=50, wind=2)
    monday = build_day_frame(date(2026, 12, 7), t_min=0, t_max=8, humidity=50, wind=2, is_holiday=True)
    assert saturday["is_weekend"].eq(1).all() and saturday["day_of_week"].eq(5).all()
    assert monday["is_weekend"].eq(0).all() and monday["is_holiday"].eq(1).all()
    assert monday["month"].eq(12).all()


def test_rain_only_in_given_hours():
    X = build_day_frame(
        date(2026, 6, 1), t_min=18, t_max=26, humidity=80, wind=1, rain_mm=3.0, rain_hours=(9, 11)
    )
    assert X.loc[X["hour"].between(9, 11), "rain"].eq(3.0).all()
    assert X.loc[~X["hour"].between(9, 11), "rain"].eq(0).all()


def test_humidity_is_raised_only_while_raining():
    X = build_day_frame(
        date(2026, 6, 1), t_min=18, t_max=26, humidity=50, wind=1, rain_mm=3.0, rain_hours=(9, 11)
    )
    assert X.loc[X["hour"].between(9, 11), "humidity"].eq(90).all()
    assert X.loc[~X["hour"].between(9, 11), "humidity"].eq(50).all()
