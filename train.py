"""シェアサイクルの貸出台数を予測するモデルを学習・評価し、ファイルに保存するスクリプト。

使い方:
    python train.py

出力:
    models/model.joblib   … アプリが読み込む学習済みモデル (前処理つきのパイプライン)
    models/metrics.json   … 評価結果 (モデルの比較・テストデータでの指標・学習時の条件)
    reports/*.png         … 評価の図 (モデルの比較・予測と実績・特徴量の重要度)

評価の方針:
    - 評価指標は MAE (平均絶対誤差: 予測が平均で何台ずれるか)。目標は 1 時間あたり 150 台以下
      (全時間帯の平均貸出台数 約 730 台の 2 割程度)。あわせて R² (決定係数) も見る。
    - 同じ日の前後の時間は天気も需要も似ているため、1 日の中の時間を学習用とテスト用に
      分けると、テストが簡単になりすぎる。そこで「日」を単位に分け、各月の 1〜21 日を学習用、
      22 日以降をテスト用にする。交差検証 (ハイパーパラメータ調整) も日単位 (GroupKFold) で分ける。
    - テストデータは最後の 1 回の評価にだけ使い、モデル選びや調整には使わない。
    - 交差検証で比べ、最も良かった勾配ブースティングを、目的変数の対数変換あり・なしの両方で
      ハイパーパラメータ調整し、交差検証の MAE が小さいほうを採用する。
"""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from bike_demand.features import FEATURES, TARGET, prepare_training_frame

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "SeoulBikeData.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
RANDOM_STATE = 0
TARGET_MAE = 150.0
TEST_FROM_DAY = 22  # 各月の 22 日以降をテスト用にする

# 天気予報に出にくいため本番の特徴量からは外した列 (影響の確認用に比較だけする)
EXTRA_WEATHER = ["visibility", "dew_point", "solar"]

FEATURE_LABELS = {
    "hour": "時刻",
    "temp": "気温",
    "humidity": "湿度",
    "wind": "風速",
    "rain": "降水量",
    "snow": "積雪",
    "month": "月",
    "day_of_week": "曜日",
    "is_weekend": "週末",
    "is_holiday": "祝日",
    "visibility": "視程",
    "dew_point": "露点温度",
    "solar": "日射量",
}


def set_japanese_font() -> None:
    """図の日本語が文字化けしないよう、使える日本語フォントを選ぶ (無ければ既定のまま)。"""
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "Noto Sans CJK JP", "IPAexGothic"]:
        if name in available:
            plt.rcParams["font.family"] = name
            return


def evaluate(y_true, y_pred) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


class HourWeekendMeanBaseline:
    """比較の基準 (ベースライン): 「時刻 × 平日/週末」ごとの過去の平均をそのまま予測にする。

    機械学習のモデルが、この単純な方法よりどれだけ良くなったかを確かめるために使う。
    """

    def fit(self, X: pd.DataFrame, y: pd.Series):
        table = pd.DataFrame({"hour": X["hour"], "is_weekend": X["is_weekend"], "y": y})
        self.table_ = table.groupby(["hour", "is_weekend"])["y"].mean()
        self.overall_ = float(y.mean())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        keys = list(zip(X["hour"], X["is_weekend"]))
        return np.array([self.table_.get(k, self.overall_) for k in keys])


def make_linear(features: list[str]) -> Pipeline:
    categorical = [c for c in ["hour", "month", "day_of_week"] if c in features]
    numeric = [c for c in features if c not in categorical]
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", StandardScaler(), numeric),
        ]
    )
    return Pipeline([("pre", pre), ("model", LinearRegression())])


def make_random_forest() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE
    )


def make_hgb(log_target: bool, **params) -> object:
    """勾配ブースティング (HistGradientBoostingRegressor)。

    log_target=True のときは、貸出台数を log(1 + 台数) に変えて学習し、予測を元の台数に戻す。
    台数は 0 に近い深夜と 3,000 台を超える夕方とで桁が違い、右に裾の長い分布なので、
    対数にすると大きな値に引っ張られにくくなる。
    """
    model = HistGradientBoostingRegressor(random_state=RANDOM_STATE, **params)
    if not log_target:
        return model
    return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    set_japanese_font()

    df = prepare_training_frame(DATA_PATH)
    is_test = df["date"].dt.day >= TEST_FROM_DAY
    train, test = df[~is_test], df[is_test]
    groups = train["date"].dt.strftime("%Y-%m-%d")  # 交差検証は日単位で分ける
    cv = GroupKFold(n_splits=5)
    print(f"学習用: {len(train):,} 行 ({train['date'].nunique()} 日) / テスト用: {len(test):,} 行 ({test['date'].nunique()} 日)")

    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    # 1. モデルの比較 (学習用データの中の交差検証で比べる。テストデータは使わない)
    candidates = {
        "ベースライン (時刻×平日/週末の平均)": HourWeekendMeanBaseline(),
        "線形回帰": make_linear(FEATURES),
        "ランダムフォレスト": make_random_forest(),
        "勾配ブースティング": make_hgb(log_target=False),
        "勾配ブースティング + 対数変換": make_hgb(log_target=True),
    }
    comparison = []
    for name, model in candidates.items():
        if isinstance(model, HourWeekendMeanBaseline):
            maes = []
            for tr_idx, va_idx in cv.split(X_train, y_train, groups):
                m = HourWeekendMeanBaseline().fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
                maes.append(mean_absolute_error(y_train.iloc[va_idx], m.predict(X_train.iloc[va_idx])))
            maes = np.array(maes)
        else:
            maes = -cross_val_score(
                model, X_train, y_train, groups=groups, cv=cv, scoring="neg_mean_absolute_error"
            )
        comparison.append({"model": name, "cv_mae_mean": float(maes.mean()), "cv_mae_std": float(maes.std())})
        print(f"  {name}: 交差検証 MAE {maes.mean():.1f} ± {maes.std():.1f}")

    # 2. 勾配ブースティング (対数変換あり・なし) のハイパーパラメータを調整し、良いほうを選ぶ
    tuned = []
    for name, log_target in [("勾配ブースティング", False), ("勾配ブースティング + 対数変換", True)]:
        prefix = "regressor__" if log_target else ""
        search = GridSearchCV(
            make_hgb(log_target=log_target),
            param_grid={
                prefix + "learning_rate": [0.05, 0.1],
                prefix + "max_leaf_nodes": [31, 63],
                prefix + "max_iter": [300, 600],
                prefix + "l2_regularization": [0.0, 1.0],
            },
            scoring="neg_mean_absolute_error",
            cv=cv,
            n_jobs=-1,
        )
        search.fit(X_train, y_train, groups=groups)
        params = {k.removeprefix(prefix): v for k, v in search.best_params_.items()}
        tuned.append({"model": name, "log_target": log_target, "cv_mae": float(-search.best_score_),
                      "params": params, "estimator": search.best_estimator_})
        print(f"  調整後の{name}: 交差検証 MAE {-search.best_score_:.1f} / パラメータ {params}")
    chosen = min(tuned, key=lambda t: t["cv_mae"])
    best_params, best_log = chosen["params"], chosen["log_target"]
    print(f"  → 採用: {chosen['model']}")

    # 3. 天気の項目を増やすと、どれだけ良くなるか (アプリで入力してもらえない項目なので確認だけ)
    extra_maes = -cross_val_score(
        make_hgb(log_target=best_log, **best_params), train[FEATURES + EXTRA_WEATHER], y_train,
        groups=groups, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1,
    )
    feature_set_check = {
        "features": FEATURES + EXTRA_WEATHER,
        "cv_mae_mean": float(extra_maes.mean()),
        "cv_mae_std": float(extra_maes.std()),
        "cv_mae_without": float(chosen["cv_mae"]),
    }
    print(f"  (参考) 視程・露点・日射量を足した場合: 交差検証 MAE {extra_maes.mean():.1f} ± {extra_maes.std():.1f}"
          f" (足さない場合 {chosen['cv_mae']:.1f})")

    # 4. テストデータで 1 回だけ評価する
    best = chosen["estimator"]
    test_pred = np.clip(best.predict(X_test), 0, None)
    test_metrics = evaluate(y_test, test_pred)
    base_pred = HourWeekendMeanBaseline().fit(X_train, y_train).predict(X_test)
    baseline_metrics = evaluate(y_test, base_pred)
    print(f"テスト: MAE {test_metrics['MAE']:.1f} / RMSE {test_metrics['RMSE']:.1f} / R² {test_metrics['R2']:.3f}"
          f" (ベースライン MAE {baseline_metrics['MAE']:.1f})")
    print("目標 (MAE 150 台以下): " + ("達成" if test_metrics["MAE"] <= TARGET_MAE else "未達"))

    # 時間帯別の誤差 (どの時間帯が外れやすいか)
    err = pd.DataFrame({"hour": test["hour"].values, "abs_err": np.abs(y_test.values - test_pred)})
    mae_by_hour = err.groupby("hour")["abs_err"].mean().round(1).to_dict()

    # 特徴量の重要度 (テストデータで各列をシャッフルしたとき、MAE がどれだけ悪くなるか)
    imp = permutation_importance(
        best, X_test, y_test, scoring="neg_mean_absolute_error", n_repeats=5,
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    importance = (
        pd.Series(imp.importances_mean, index=FEATURES).sort_values(ascending=False).round(1).to_dict()
    )

    # 5. 図を保存する (スライド・README 用)
    save_figures(comparison, test, test_pred, importance)

    # 6. 公開するモデルは、評価の済んだ設定のまま、学習用 + テスト用の全データで学習し直す
    final_model = make_hgb(log_target=best_log, **best_params)
    final_model.fit(df[FEATURES], df[TARGET])
    joblib.dump(final_model, MODEL_DIR / "model.joblib", compress=3)

    # アプリの入力欄の初期値に使う「月ごとの平均的な天気」(日ごとの最低・最高気温などの中央値)
    daily = df.groupby("date").agg(
        t_min=("temp", "min"), t_max=("temp", "max"), humidity=("humidity", "mean"), wind=("wind", "mean")
    )
    monthly_weather = {
        int(m): {k: round(float(v), 1) for k, v in g.median().items()}
        for m, g in daily.groupby(daily.index.month)
    }

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": {
            "source": "Seoul Bike Sharing Demand (UCI Machine Learning Repository, CC BY 4.0)",
            "period": f"{df['date'].min():%Y-%m-%d} 〜 {df['date'].max():%Y-%m-%d}",
            "rows_used": int(len(df)),
            "rows_excluded_non_functioning": 295,
            "split": f"各月の 1〜{TEST_FROM_DAY - 1} 日を学習用、{TEST_FROM_DAY} 日以降をテスト用 (日単位)",
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
        },
        "features": FEATURES,
        "target": "1 時間あたりの貸出台数",
        "metric": "MAE (平均絶対誤差)",
        "target_mae": TARGET_MAE,
        "model_comparison_cv": comparison,
        "extra_weather_features_cv": feature_set_check,
        "tuning_cv": [{k: v for k, v in t.items() if k != "estimator"} for t in tuned],
        "chosen_model": chosen["model"],
        "best_params": best_params,
        "cv_mae_tuned": float(chosen["cv_mae"]),
        "test": test_metrics,
        "test_baseline": baseline_metrics,
        "test_mae_by_hour": mae_by_hour,
        "permutation_importance_mae": importance,
        "monthly_typical_weather": monthly_weather,
        "final_model": f"{chosen['model']} (HistGradientBoostingRegressor)。評価後に全データで学習し直したもの",
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    print(f"保存しました: {MODEL_DIR / 'model.joblib'} ({(MODEL_DIR / 'model.joblib').stat().st_size / 1e6:.2f} MB)")


def save_figures(comparison, test: pd.DataFrame, test_pred: np.ndarray, importance: dict) -> None:
    # モデルの比較
    fig, ax = plt.subplots(figsize=(8, 4))
    names = [c["model"] for c in comparison]
    means = [c["cv_mae_mean"] for c in comparison]
    stds = [c["cv_mae_std"] for c in comparison]
    ax.barh(names[::-1], means[::-1], xerr=stds[::-1], color="#4C78A8")
    ax.axvline(TARGET_MAE, color="#E45756", linestyle="--", label=f"目標 MAE {TARGET_MAE:.0f} 台")
    ax.set_xlabel("交差検証の MAE (台/時、小さいほど良い)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    # 予測と実績 (テスト期間のうち 1 週間)
    t = test.assign(pred=test_pred)
    t = t[(t["date"] >= "2018-06-22") & (t["date"] <= "2018-06-28")]
    x = t["date"] + pd.to_timedelta(t["hour"], unit="h")
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(x, t["count"], label="実績", color="#333333", linewidth=1.4)
    ax.plot(x, t["pred"], label="予測", color="#F58518", linewidth=1.4)
    ax.set_ylabel("貸出台数 (台/時)")
    ax.set_title("テスト期間の予測と実績 (2018-06-22〜06-28)")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "pred_vs_actual.png", dpi=150)
    plt.close(fig)

    # 特徴量の重要度
    imp = pd.Series(importance)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([FEATURE_LABELS[k] for k in imp.index[::-1]], imp.values[::-1], color="#54A24B")
    ax.set_xlabel("並べ替えたときの MAE の悪化 (台/時)")
    ax.set_title("特徴量の重要度 (Permutation Importance)")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "permutation_importance.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
