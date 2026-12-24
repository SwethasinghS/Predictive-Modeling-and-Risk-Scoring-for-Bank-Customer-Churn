"""Smoke tests for the Streamlit app. Run from the project root:  python -m pytest tests"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
PAGES = ["app_pages/calculator.py", "app_pages/whatif.py", "app_pages/distribution.py",
         "app_pages/importance.py", "app_pages/insights.py"]


def app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=60).run()


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = app()
    at.switch_page(page).run()
    assert not at.exception, at.exception


def test_calculator_flags_high_risk_customer():
    at = app()
    at.number_input(key="calc_age").set_value(55)
    at.segmented_control(key="calc_products").set_value(3)
    at.toggle(key="calc_active").set_value(False)
    at.selectbox(key="calc_geo").select("Germany")
    at.form_submit_button[0].click().run()
    assert not at.exception
    assert at.error, "a 55-year-old inactive German customer with 3 products should be flagged"
    assert at.session_state["customer"]["NumOfProducts"] == 3.0


def test_whatif_engagement_lowers_risk():
    at = app()
    at.switch_page("app_pages/whatif.py").run()
    base = float(at.metric[0].value.rstrip("%"))
    at.toggle(key="wi_active_0").set_value(True)
    at.segmented_control(key="wi_products_0").set_value(2).run()
    assert not at.exception
    assert float(at.metric[1].value.rstrip("%")) < base


def test_threshold_changes_confusion_matrix():
    at = app()
    at.switch_page("app_pages/distribution.py").run()
    recall_default = at.metric[3].value
    at.slider(key="threshold").set_value(0.1).run()
    assert not at.exception
    assert float(at.metric[3].value.rstrip("%")) > float(recall_default.rstrip("%"))
