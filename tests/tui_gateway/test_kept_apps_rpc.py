"""apps.* RPC: a kept preview reopens from the profile's home, and its saved entries survive a
new revision of its page."""

from __future__ import annotations

import pytest

from hermes_constants import get_hermes_home
from tui_gateway import server


def _call(method, params=None):
    resp = server._methods[method](1, params or {})
    assert "error" not in resp, resp.get("error")
    return resp["result"]


def _error(method, params):
    resp = server._methods[method](1, params)
    assert "error" in resp, resp
    return resp["error"]["code"]


def test_kept_app_reopens_and_keeps_entries_across_a_new_revision():
    source = "session-1:html:tracker"
    kept = _call("apps.keep", {"title": "Reading tracker", "html": "<h1>v1</h1>", "upkeep": "stateful",
                               "network": False, "source": source})["app"]
    _call("apps.data.set", {"id": kept["id"], "entries": {"books": '["Dune"]'}})

    # A cosmetic update of the same preview is the next revision of the same app.
    again = _call("apps.keep", {"title": "Reading tracker", "html": "<h1 class=big>v2</h1>",
                                "upkeep": "stateful", "network": False, "source": source})["app"]
    assert again["id"] == kept["id"] and again["revision"] == 2

    # What a restarted client sees: list from disk, then open by id.
    listed = _call("apps.list")["apps"]
    assert [app["id"] for app in listed] == [kept["id"]]
    opened = _call("apps.get", {"id": kept["id"]})
    assert opened["html"] == "<h1 class=big>v2</h1>"
    assert opened["data"] == {"books": '["Dune"]'}
    assert opened["app"]["network"] is False
    app_dir = get_hermes_home() / "apps" / kept["id"]
    assert (app_dir / "index.html").read_text() == "<h1 class=big>v2</h1>"
    assert (app_dir / "revisions" / "1.html").read_text() == "<h1>v1</h1>"


@pytest.mark.parametrize("params", [
    {"title": "x", "html": "<p>x</p>", "upkeep": "scheduled"},
    {"title": "  ", "html": "<p>x</p>", "upkeep": "static"},
    {"title": "x", "html": "   ", "upkeep": "static"},
])
def test_keep_refuses_unknown_upkeep_and_empty_input(params):
    assert _error("apps.keep", params) in (4000, 5083)
    assert _call("apps.list")["apps"] == []


def test_an_app_kept_in_one_profile_is_invisible_to_another(tmp_path, monkeypatch):
    launch = get_hermes_home()
    work = launch / "profiles" / "work"
    work.mkdir(parents=True)
    (work / "config.yaml").write_text("model:\n  default: fixture\n")
    kept = _call("apps.keep", {"title": "Work log", "html": "<p>w</p>", "upkeep": "stateful",
                               "profile": "work"})["app"]
    assert (work / "apps" / kept["id"] / "index.html").is_file()
    assert not (launch / "apps").exists()
    assert _call("apps.list")["apps"] == []
    assert _error("apps.get", {"id": kept["id"]}) == 5082
    assert _error("apps.data.set", {"id": kept["id"], "entries": {"k": "v"}}) == 5082
    assert [a["id"] for a in _call("apps.list", {"profile": "work"})["apps"]] == [kept["id"]]


def test_static_app_keeps_no_entries_and_unknown_ids_never_reach_the_disk():
    kept = _call("apps.keep", {"title": "Clock", "html": "<p>tick</p>", "upkeep": "static"})["app"]
    assert _error("apps.data.set", {"id": kept["id"], "entries": {"k": "v"}}) == 5083
    assert not (get_hermes_home() / "apps" / kept["id"] / "data.json").exists()
    for bad in ("../" + kept["id"], "missing-app", ""):
        assert _error("apps.get", {"id": bad}) == 5082
    _call("apps.remove", {"id": kept["id"]})
    assert _call("apps.list")["apps"] == []
