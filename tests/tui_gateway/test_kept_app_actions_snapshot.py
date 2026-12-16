"""Kept apps: host-rendered approved actions propose at most one item per confirmation, and a
shared snapshot carries the page and its entries but nothing its author can authorize."""

from __future__ import annotations

import json

from hermes_constants import get_hermes_home
from tui_gateway import server


def _resp(method, params):
    return server._methods[method](1, params)


def _call(method, params):
    resp = _resp(method, params)
    assert "error" not in resp, resp.get("error")
    return resp["result"]


def _tracker():
    return _call("apps.keep", {"title": "Bug tracker", "html": "<h1>Bugs</h1>", "upkeep": "stateful",
                               "network": False, "source": "s:html:tracker"})["app"]


def test_approved_action_runs_once_per_confirmation_and_only_when_approved():
    app = _tracker()
    # Unapproved: refused, nothing written (what a page or a forged call would hit).
    refused = _resp("apps.action.run", {"id": app["id"], "action": "propose-issue",
                                        "value": "Crash on save", "request_id": "req-00000001"})
    assert refused["error"]["code"] == 5083
    assert _call("apps.proposals", {"id": app["id"]})["items"] == []

    action = _call("apps.action.approve", {"id": app["id"], "label": "Propose issue",
                                           "target": "Issues"})["action"]
    assert _call("apps.get", {"id": app["id"]})["app"]["actions"] == [action]

    # Double click: the same confirmation sends the same request id twice.
    run = {"id": app["id"], "action": action["id"], "value": "Crash on save",
           "request_id": "req-00000002"}
    first = _call("apps.action.run", run)["receipt"]
    second = _call("apps.action.run", run)["receipt"]
    assert (first["repeated"], second["repeated"]) == (False, True)
    assert second["id"] == first["id"]
    items = _call("apps.proposals", {"id": app["id"]})["items"]
    assert [i["value"] for i in items] == ["Crash on save"]
    # The page's own channel never reaches proposals: saved entries stay untouched.
    assert _call("apps.get", {"id": app["id"]})["data"] == {}

    _call("apps.action.revoke", {"id": app["id"], "action": action["id"]})
    run["request_id"] = "req-00000003"
    assert _resp("apps.action.run", run)["error"]["code"] == 5083
    # A second approval with the same label is not the original authorization.
    replacement = _call("apps.action.approve", {"id": app["id"], "label": "Propose issue",
                                                "target": "Archive"})["action"]
    assert _resp("apps.action.run", run)["error"]["code"] == 5083
    _call("apps.action.revoke", {"id": app["id"], "action": action["id"]})
    assert _call("apps.get", {"id": app["id"]})["app"]["actions"] == [replacement]
    assert len(_call("apps.proposals", {"id": app["id"]})["items"]) == 1


def test_snapshot_is_offline_read_only_and_carries_no_author_authority():
    app = _tracker()
    _call("apps.data.set", {"id": app["id"], "entries": {"bugs": '["Crash on save"]'}})
    action = _call("apps.action.approve", {"id": app["id"], "label": "Propose issue",
                                           "target": "Issues"})["action"]
    _call("apps.action.run", {"id": app["id"], "action": action["id"], "value": "Private note",
                              "request_id": "req-00000004"})

    snap = _call("apps.snapshot", {"id": app["id"]})
    html = snap["html"]
    assert "connect-src 'none'" in html and "data-hermes-snapshot" in html
    assert "Crash on save" in html  # the author's entries, frozen
    for leaked in ("Private note", action["id"], "proposals", "postMessage", str(get_hermes_home())):
        assert leaked not in html, leaked
    assert snap["snapshot"]["live"] is False and snap["snapshot"]["identity"]
    assert snap["panels"][0]["keys"] == ["bugs"]
    stamp = json.loads(html.split('name="hermes-snapshot" content="')[1].split('"')[0]
                       .replace("&quot;", '"'))
    assert stamp["revision"] == 1 and stamp["live"] is False
