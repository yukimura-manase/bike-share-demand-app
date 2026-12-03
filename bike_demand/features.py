"""学習 (train.py) と推論 (app.py) で共通に使う、データの読み込みと特徴量づくり。

学習時と推論時で前処理が食い違うと、モデルが学習時と違う形の入力を受け取り、
予測が静かにずれます。そこで、特徴量を作る処理をこのファイル 1 か所にまとめ、
両方から同じ関数を呼びます。
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

# 元データの列名 (英語・単位つき) を、扱いやすい短い名前に置き換える
RAW_COLUMNS = {
    "Date": "date",
    "Rented Bike Count": "count",
    "Hour": "hour",
    "Temperature(°C)": "temp",
    "Humidity(%)": "humidity",
    "Wind speed (m/s)": "wind",
    "Visibility (10m)": "visibility",
    "Dew point temperature(°C)": "dew_point",
    "Solar Radiation (MJ/m2)": "solar",
    "Rainfall(mm)": "rain",
    "Snowfall (cm)": "snow",
    "Seasons": "season",
    "Holiday": "holiday",
    "Functioning Day": "functioning",
}

# モデルに渡す特徴量の列 (この順番で渡す)。
# 天気予報で手に入る項目だけを使う。視程・露点温度・日射量は一般の天気予報に
# 出ないことが多く、アプリの利用者が入力できないため使わない (train.py で影響を確認)。
FEATURES = [
    "hour",
    "temp",
    "humidity",
    "wind",
    "rain",
    "snow",
    "month",
    "day_of_week",
    "is_weekend",
    "is_holiday",
]

TARGET = "count"

# 雨の時間帯に使う湿度の下限 (%)。学習データでは、雨が降っている時間の湿度は中央値 94%、
# 4 分の 3 が 87% 以上だった。雨の時間も 1 日の湿度 (例: 55%) のままにすると、
# 「湿度が低いのに雨」という学習データにほとんど無い組み合わせになり、雨による減り方を
# 小さく見積もってしまう (動作確認で気づいた)。そこで雨の時間帯は湿度を 90% 以上として扱う。
RAIN_HUMIDITY_FLOOR = 90.0


def load_raw(path: str | Path) -> pd.DataFrame:
    """UCI の SeoulBikeData.csv を読み込み、列名と型を整える。"""
    df = pd.read_csv(path)
    df = df.rename(columns=RAW_COLUMNS)
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y")
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """日付から月・曜日・週末フラグを、Holiday 列から祝日フラグを作る。"""
    out = df.copy()
    out["month"] = out["date"].dt.month
    out["day_of_week"] = out["date"].dt.day_of_week  # 0 = 月曜 … 6 = 日曜
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_holiday"] = (out["holiday"] == "Holiday").astype(int)
    return out


def prepare_training_frame(path: str | Path) -> pd.DataFrame:
    """学習用のデータを作る。

    「Functioning Day = No」の日は貸出サービスが止まっていて貸出台数が必ず 0 なので、
    需要の予測には使えないため除く。
    """
    df = load_raw(path)
    df = df[df["functioning"] == "Yes"].copy()
    df = add_calendar_features(df)
    return df.reset_index(drop=True)


def hourly_temperature(t_min: float, t_max: float) -> np.ndarray:
    """最低気温・最高気温から、24 時間分の気温を補間する。

    天気予報では 1 日の最低・最高気温がよく示されるため、利用者にはその 2 つだけを
    入力してもらう。気温はおおむね明け方 (5 時ごろ) に最低、午後 (14 時ごろ) に最高に
    なるので、5→14 時を上り、14→翌 5 時を下りの半周期の余弦 (cos) 曲線でつなぐ。
    (実際の気温の動きを単純にした近似です)
    """
    t_min, t_max = float(min(t_min, t_max)), float(max(t_min, t_max))
    span = t_max - t_min
    temps = np.empty(24)
    for h in range(24):
        if 5 <= h <= 14:  # 明け方から午後にかけて上がる
            frac = (h - 5) / 9
            temps[h] = t_min + span * (1 - np.cos(np.pi * frac)) / 2
        else:  # 午後から翌朝にかけて下がる (0〜4 時は前日 24〜28 時として扱う)
            hh = h if h > 14 else h + 24
            frac = (hh - 14) / 15
            temps[h] = t_max - span * (1 - np.cos(np.pi * frac)) / 2
    return temps


def build_day_frame(
    day: date,
    *,
    t_min: float,
    t_max: float,
    humidity: float,
    wind: float,
    rain_mm: float = 0.0,
    rain_hours: tuple[int, int] | None = None,
    snow_cm: float = 0.0,
    is_holiday: bool = False,
) -> pd.DataFrame:
    """アプリの入力 (ある日の天気予報) から、モデルに渡す 24 行 (0〜23 時) の表を作る。

    rain_hours は (開始時, 終了時) で、その時間帯 (両端を含む) に 1 時間あたり
    rain_mm の雨が降るものとして扱う。雨の時間帯の湿度は RAIN_HUMIDITY_FLOOR 以上にする。
    """
    hours = np.arange(24)
    rain = np.zeros(24)
    hum = np.full(24, float(humidity))
    if rain_mm > 0 and rain_hours is not None:
        start, end = rain_hours
        raining = (hours >= start) & (hours <= end)
        rain[raining] = rain_mm
        hum[raining] = np.maximum(hum[raining], RAIN_HUMIDITY_FLOOR)
    snow = np.full(24, float(snow_cm))

    frame = pd.DataFrame(
        {
            "date": pd.Timestamp(day),
            "hour": hours,
            "temp": hourly_temperature(t_min, t_max),
            "humidity": hum,
            "wind": float(wind),
            "rain": rain,
            "snow": snow,
            "holiday": "Holiday" if is_holiday else "No Holiday",
        }
    )
    frame = add_calendar_features(frame)
    return frame[FEATURES]
