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


def test_concurrent_updates_each_get_their_own_revision(monkeypatch):
    import threading

    from hermes_cli import kept_apps

    source = "session-1:html:race"
    kept = _call("apps.keep", {"title": "Race", "html": "<p>r1</p>", "upkeep": "stateful", "source": source})["app"]
    slow_read = kept_apps.read_json_or_empty

    def read_slowly(path):  # widen the read-then-write window the way a busy host does
        value = slow_read(path)
        threading.Event().wait(0.05)  # health: allow HX013 -- the widened read-then-write window is the race under test
        return value

    monkeypatch.setattr(kept_apps, "read_json_or_empty", read_slowly)
    start = threading.Barrier(6)
    results: list[dict] = []

    def update(n):
        start.wait()
        results.append(_call("apps.keep", {"title": "Race", "html": f"<p>u{n}</p>", "upkeep": "stateful",
                                           "source": source})["app"])

    workers = [threading.Thread(target=update, args=(n,)) for n in range(6)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    assert sorted(app["revision"] for app in results) == [2, 3, 4, 5, 6, 7]
    app_dir = get_hermes_home() / "apps" / kept["id"]
    assert sorted(p.name for p in (app_dir / "revisions").iterdir()) == [f"{n}.html" for n in range(1, 8)]
    opened = _call("apps.get", {"id": kept["id"]})
    # The page and the record it is published with come from the same update.
    assert opened["app"]["revision"] == 7
    assert opened["html"] == (app_dir / "revisions" / "7.html").read_text()


@pytest.mark.platforms("posix")
def test_a_save_stuck_behind_one_agent_never_delays_another_agent(monkeypatch):
    import fcntl
    import threading
    import time

    from hermes_cli import auth

    launch = get_hermes_home()
    real_file_lock = auth._file_lock
    parked = threading.Event()

    def file_lock(path, *args):  # signal once a save holds its thread lock and asks for the disk lock
        if path == launch / "apps" / ".lock":
            parked.set()
        return real_file_lock(path, *args)

    monkeypatch.setattr(auth, "_file_lock", file_lock)
    work = launch / "profiles" / "work"
    work.mkdir(parents=True)
    (work / "config.yaml").write_text("model:\n  default: fixture\n")
    (launch / "apps").mkdir()
    # Another process (a CLI, a second window) is mid-save of the launch agent's apps. flock on a
    # separately opened file conflicts exactly like a second process holding it.
    holder = open(launch / "apps" / ".lock", "a+", encoding="utf-8")
    fcntl.flock(holder, fcntl.LOCK_EX)
    try:
        stuck = threading.Thread(target=server._methods["apps.keep"], args=(1, {
            "title": "Mine", "html": "<p>m</p>", "upkeep": "static"}), daemon=True)
        stuck.start()
        assert parked.wait(10)  # the launch agent's save now waits on the other process's lock
        assert stuck.is_alive()
        began = time.monotonic()
        kept = _call("apps.keep", {"title": "Work log", "html": "<p>w</p>", "upkeep": "static",
                                   "profile": "work"})["app"]
        assert time.monotonic() - began < 2.0
        assert (work / "apps" / kept["id"] / "index.html").is_file()
    finally:
        holder.close()
    stuck.join(10)
    assert [a["title"] for a in _call("apps.list")["apps"]] == ["Mine"]


def test_published_error_codes_are_the_ones_the_handlers_return():
    import json
    from pathlib import Path

    from tui_gateway import methods_kept_apps as handlers

    spec = json.loads((Path(__file__).resolve().parents[2] / "apps/shared/src/gateway-contract.openrpc.json")
                      .read_text(encoding="utf-8"))
    docs = {m["name"]: m.get("description", "") + m.get("summary", "") for m in spec["methods"]}
    assert f"({handlers._E_NO_APP} when the id is unknown)" in docs["apps.get"]
    assert f"refused ({handlers._E_APP_ARG})" in docs["apps.data.set"]
