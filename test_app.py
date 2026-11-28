"""Headless check of the Streamlit app. Run after export_app.py: python -B test_app.py"""

from streamlit.testing.v1 import AppTest

APP = "app/streamlit_app.py"


def test_app():
    at = AppTest.from_file(APP).run(timeout=60)
    assert not at.exception, at.exception
    table = at.dataframe[0].value
    assert len(table) == 5, "one row per concert"
    assert table["Chance"].is_monotonic_decreasing, "sorted by chance"

    at.slider[0].set_value(0.01).run(timeout=60)
    assert (at.dataframe[0].value["Prediction"] == "Buys").all(), "a low cut-off says everyone buys"
    at.slider[0].set_value(0.99).run(timeout=60)
    assert not at.exception
    assert len(at.get("arrow_vega_lite_chart")) == 1, "the 'why' chart is shown"

    first = at.selectbox[0].value
    at.button[0].click().run(timeout=60)        # "Random person"
    assert not at.exception and at.selectbox[0].value != first


def test_reasons_show_the_persons_value():
    import importlib.util
    spec = importlib.util.spec_from_file_location("app_module", APP)
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)                # UI only runs under streamlit, not on import
    assert app.describe("travel_match", 0.0, True) == "Searched travel to the concert city: no"
    assert app.describe("travel_match", 1.0, True) == "Searched travel to the concert city: yes"
    assert app.describe("art_plays", 0.0, False) == "Plays of this artist: 0"
    assert app.describe("dist_km", 412.37, False) == "Distance from home to the venue: 412"
    assert app.describe("art_play_share", 0.0567, False) == "Share of their listening on this artist: 0.057"
    assert app.describe("art_recency_days", float("nan"), False) == "Days since they last played this artist: unknown"


def test_push_is_not_shown_as_a_number():
    at = AppTest.from_file(APP).run(timeout=60)
    spec = at.get("arrow_vega_lite_chart")[0].proto.spec
    assert "not a percentage" in spec and '"format"' not in spec


if __name__ == "__main__":
    test_reasons_show_the_persons_value()
    test_push_is_not_shown_as_a_number()
    test_app()
    print("test_app passed")
