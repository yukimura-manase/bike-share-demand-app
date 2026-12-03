"""アプリ (app.py) を画面なしで動かすテスト (Streamlit の AppTest)。"""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_runs_and_shows_prediction():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "1 日の貸出台数 (見込み)" in labels


def test_rain_shows_difference_message():
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.toggle[0].set_value(True)
    at.button[0].click().run()  # フォームの「予測する」
    assert not at.exception
    assert any("雨が降らなかった場合" in i.value for i in at.info)
