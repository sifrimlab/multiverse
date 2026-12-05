"""The served GUI (`make gui`): GUI v2 renders, navigates, and honours old links."""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = "multiverse/gui_v2.py"


@pytest.fixture
def at(tmp_path, monkeypatch):
    monkeypatch.setenv("MULTIVERSE_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("MULTIVERSE_GUI_TELEMETRY", "0")
    return AppTest.from_file(APP_PATH, default_timeout=30)


def test_app_renders_every_view(at):
    at.run()
    assert not at.exception
    views = at.sidebar.radio(key="v2_tab")
    assert list(views.options) == ["Catalog", "Configure", "Run", "Results", "Report",
                                   "Analysis", "Status", "Settings"]
    for view in views.options:
        at.sidebar.radio(key="v2_tab").set_value(view).run()
        assert not at.exception, view


def test_nav_switches_to_results(at):
    at.run()
    at.sidebar.radio(key="v2_tab").set_value("Results").run()
    assert not at.exception
    assert any("No runs" in i.value for i in at.info)


@pytest.mark.parametrize("slug,view", [("execute", "Run"), ("results", "Results"),
                                       ("registry", "Catalog"), ("analysis", "Analysis"),
                                       ("configure", "Configure"), ("run", "Run"),
                                       ("report", "Report"), ("status", "Status")])
def test_old_tab_links_land_on_their_view(at, slug, view):
    at.query_params["tab"] = slug
    at.run()
    assert not at.exception
    assert at.sidebar.radio(key="v2_tab").value == view


def test_old_ui_v2_links_still_work(at):
    at.query_params["ui"] = "v2"
    at.run()
    assert not at.exception and at.title[0].value.startswith("Multiverse")
