"""シェアサイクル需要予報 (Streamlit アプリ)。

翌日の天気予報 (最低・最高気温、湿度、風速、雨・積雪) と日付を入力すると、
学習済みモデル (models/model.joblib) で 0〜23 時の貸出台数の見込みを予測して表示する。

ローカルで動かす:
    streamlit run app.py
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from bike_demand.features import build_day_frame

ROOT = Path(__file__).resolve().parent
WEEKDAYS = ["月", "火", "水", "木", "金", "土", "日"]
SEASONS = {12: "冬", 1: "冬", 2: "冬", 3: "春", 4: "春", 5: "春", 6: "夏", 7: "夏", 8: "夏", 9: "秋", 10: "秋", 11: "秋"}

st.set_page_config(page_title="シェアサイクル需要予報", page_icon="🚲", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "model.joblib")


@st.cache_data
def load_metrics() -> dict:
    return json.loads((ROOT / "models" / "metrics.json").read_text())


def predict_day(model, **inputs) -> pd.DataFrame:
    """1 日分 (24 時間) の入力表を作って予測し、結果の表を返す。"""
    X = build_day_frame(**inputs)
    pred = np.clip(model.predict(X), 0, None)  # 台数はマイナスにならないので 0 で切る
    return X.assign(pred=np.round(pred).astype(int))


model = load_model()
metrics = load_metrics()
mae_by_hour = {int(k): v for k, v in metrics["test_mae_by_hour"].items()}
typical = {int(k): v for k, v in metrics["monthly_typical_weather"].items()}
# 公開先のサーバーは世界標準時 (UTC) で動くため、「明日」は日本時間 (ソウルと同じ UTC+9) で決める
default_day = datetime.now(ZoneInfo("Asia/Tokyo")).date() + timedelta(days=1)
tw = typical[default_day.month]  # 入力欄の初期値は、明日の月の平均的な天気にする

st.title("🚲 シェアサイクル需要予報")
st.write(
    "翌日の天気予報を入れると、**時間帯ごとの貸出台数の見込み** を表示します。"
    "自転車の再配置 (足りなくなりそうな駐輪場への補充) や、スタッフの配置を前日に決めるための目安です。"
)
st.caption("入力欄は左のサイドバーにあります (スマートフォンでは左上の「>>」から開きます)。")

# ---- 入力 (サイドバー) ----
with st.sidebar:
    st.header("予報を入力")
    with st.form("inputs"):
        day = st.date_input("日付", value=default_day)
        is_holiday = st.checkbox("祝日", help="土日は日付から自動で判定します。祝日のときだけ印を付けてください。")

        st.subheader("気温")
        t_min, t_max = st.slider(
            "最低気温 〜 最高気温 (℃)", min_value=-17, max_value=39,
            value=(int(round(tw["t_min"])), int(round(tw["t_max"]))),
            help="学習データの範囲 (-17〜39℃) で入力できます。1 時間ごとの気温は、この 2 つから補間します。"
            "初期値は、その月の平均的な値です。",
        )
        humidity = st.slider(
            "湿度 (%)", 0, 98, int(round(tw["humidity"])), help="雨の時間帯は、湿度を 90% 以上として予測します。"
        )
        wind = st.slider("風速 (m/s)", 0.0, 7.0, round(tw["wind"], 1), step=0.1)

        st.subheader("雨・雪")
        rainy = st.toggle("雨が降る")
        rain_hours = st.slider("雨の時間帯 (時)", 0, 23, (9, 15))
        rain_mm = st.slider("1 時間あたりの降水量 (mm)", 0.5, 30.0, 2.0, step=0.5)
        snow_cm = st.slider("積雪 (cm)", 0.0, 8.0, 0.0, step=0.5)

        submitted = st.form_submit_button("予測する", type="primary", width="stretch")

inputs = dict(
    day=day,
    t_min=t_min,
    t_max=t_max,
    humidity=humidity,
    wind=wind,
    rain_mm=rain_mm if rainy else 0.0,
    rain_hours=rain_hours if rainy else None,
    snow_cm=snow_cm,
    is_holiday=is_holiday,
)
result = predict_day(model, **inputs)
result["band"] = result["hour"].map(mae_by_hour)

# ---- 結果 ----
weekday = WEEKDAYS[day.weekday()]
kind = "祝日" if is_holiday else ("週末" if day.weekday() >= 5 else "平日")
st.subheader(f"{day:%Y年%-m月%-d日} ({weekday}) ・ {SEASONS[day.month]} ・ {kind}")

total = int(result["pred"].sum())
peak = result.loc[result["pred"].idxmax()]
morning = int(result.loc[result["hour"].between(7, 9), "pred"].sum())
evening = int(result.loc[result["hour"].between(17, 19), "pred"].sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric("1 日の貸出台数 (見込み)", f"{total:,} 台")
c2.metric(f"ピーク ({int(peak['hour'])} 時台)", f"{int(peak['pred']):,} 台/時")
c3.metric("朝 7〜9 時の合計", f"{morning:,} 台")
c4.metric("夕方 17〜19 時の合計", f"{evening:,} 台")

if rainy:
    dry = predict_day(model, **{**inputs, "rain_mm": 0.0, "rain_hours": None})
    diff = total - int(dry["pred"].sum())
    st.info(f"雨が降らなかった場合と比べると、1 日の貸出は **{diff:+,} 台** の見込みです。")

chart_df = result.assign(
    low=lambda d: np.clip(d["pred"] - d["band"], 0, None),
    high=lambda d: d["pred"] + d["band"],
    temp=lambda d: d["temp"].round(1),
)
base = alt.Chart(chart_df).encode(x=alt.X("hour:O", title="時刻 (時台)", axis=alt.Axis(labelAngle=0)))
bars = base.mark_bar(color="#F58518", opacity=0.85).encode(
    y=alt.Y("pred:Q", title="貸出台数 (台/時)"),
    tooltip=[
        alt.Tooltip("hour:O", title="時刻"),
        alt.Tooltip("pred:Q", title="予測 (台/時)", format=","),
        alt.Tooltip("band:Q", title="誤差の目安 ± (台)", format=".0f"),
        alt.Tooltip("temp:Q", title="気温 (℃)"),
        alt.Tooltip("rain:Q", title="降水量 (mm)"),
    ],
)
errors = base.mark_rule(color="#555555", opacity=0.6).encode(y="low:Q", y2="high:Q")
st.altair_chart(bars + errors, width="stretch")
st.caption(
    "棒が予測、細い線が誤差の目安です。線の長さは、テスト用データでのその時間帯の平均の外れ幅 (MAE) の上下分です。"
)

with st.expander("時間ごとの表を見る・CSV で保存する"):
    table = pd.DataFrame(
        {
            "時刻": result["hour"].astype(str) + " 時台",
            "気温 (℃, 補間)": result["temp"].round(1),
            "湿度 (%)": result["humidity"].round(0).astype(int),
            "降水量 (mm)": result["rain"],
            "予測 (台/時)": result["pred"],
            "誤差の目安 (± 台)": result["band"].round(0).astype(int),
        }
    )
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button(
        "CSV をダウンロード",
        table.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"bike_demand_{day:%Y%m%d}.csv",
        mime="text/csv",
    )

# ---- このアプリについて ----
with st.expander("このアプリについて (データ・モデル・注意点)"):
    test = metrics["test"]
    base_mae = metrics["test_baseline"]["MAE"]
    st.markdown(
        f"""
**モデル**: {metrics["final_model"]}。日付・時刻・天気の 10 項目から、1 時間あたりの貸出台数を予測します。

**評価** (各月 22 日以降のテスト用データ、学習には使っていない日):
平均の外れ幅 (MAE) **{test["MAE"]:.0f} 台/時**、決定係数 R² **{test["R2"]:.2f}**。
「時刻 × 平日/週末の過去の平均」で予測する方法 (MAE {base_mae:.0f} 台/時) より誤差が小さくなりました。
目標は MAE {metrics["target_mae"]:.0f} 台/時 以下です。

**注意点**
- ソウル市の公共シェアサイクル (2017年12月〜2018年11月) の実績で学習したモデルです。ほかの都市・年では、利用者数の規模や傾向が違うため、そのままは当てはまりません。
- 駐輪場ごとではなく、サービス全体の 1 時間あたりの貸出台数を予測します。
- 1 時間ごとの気温は最低・最高気温からの補間 (近似) です。雨は指定した時間帯に一定の量で降るものとして扱います。
- 予測は目安です。イベント・工事・システム停止などの影響は入っていません。

**データの出典とクレジット**
- データ: Sathishkumar V E (2020). *Seoul Bike Sharing Demand*. UCI Machine Learning Repository. [https://doi.org/10.24432/C5F62R](https://doi.org/10.24432/C5F62R)
- ライセンス: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- 元の論文: Sathishkumar V E, Jangwoo Park, Yongyun Cho. *Using data mining techniques for bike sharing demand prediction in metropolitan city.* Computer Communications, 153, 353–366 (2020).
- 加工: 列名の変換と、貸出を休止していた日 (Functioning Day = No) の除外をしたうえで学習に使っています。
"""
    )

st.caption("データ: Seoul Bike Sharing Demand (UCI Machine Learning Repository, CC BY 4.0)")
