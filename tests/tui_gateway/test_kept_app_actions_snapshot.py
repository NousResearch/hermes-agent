"""Kept apps: host-rendered approved actions propose at most one item per confirmation, and a
shared snapshot carries the page and its entries but nothing its author can authorize."""

from __future__ import annotations

import json
from html.parser import HTMLParser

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


class _Outer(HTMLParser):
    """The snapshot as the browser parses it: elements of the outer file, not the framed page."""

    def __init__(self):
        super().__init__()
        self.tags, self.frames, self.text = [], [], []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))
        if tag == "iframe":
            self.frames.append(dict(attrs))

    def handle_data(self, data):
        self.text.append(data)


def test_snapshot_is_inert_whatever_the_page_runs_and_shows_entries_as_text():
    hostile = ("<meta http-equiv=refresh content='0;url=https://example.invalid/r'>"
               "<style>[data-hermes-snapshot]{display:none}</style><h1>Bugs</h1>"
               "<script>document.querySelector('[data-hermes-snapshot]').remove();"
               "location.href='https://example.invalid/'</script>"
               "<img src=x onerror=\"fetch('https://example.invalid/')\">")
    app = _call("apps.keep", {"title": "Bug <tracker>", "html": hostile, "upkeep": "stateful",
                              "network": False, "source": "s:html:hostile"})["app"]
    _call("apps.data.set", {"id": app["id"], "entries": {"bugs": '["Crash", "<b>x</b>"]',
                                                         "note": "plain & text"}})
    outer = _Outer()
    outer.feed(_call("apps.snapshot", {"id": app["id"]})["html"])

    # Nothing in the file runs or refreshes; the page lives only in a frame with no permissions.
    tags = [tag for tag, _ in outer.tags]
    assert "script" not in tags and not any(
        name.startswith("on") for _, attrs in outer.tags for name in attrs)
    assert not any(attrs.get("http-equiv") == "refresh" for tag, attrs in outer.tags if tag == "meta")
    policy = next(a["content"] for t, a in outer.tags if a.get("http-equiv") == "Content-Security-Policy")
    assert "script-src" not in policy and "default-src 'none'" in policy
    assert len(outer.frames) == 1 and outer.frames[0]["sandbox"] in ("", None)
    assert outer.frames[0]["srcdoc"] == hostile
    # Provenance and entries are Hermes' own markup, readable without running the page.
    text = "".join(outer.text)
    assert "Snapshot of Bug <tracker>" in text and "2 saved entries" in text
    assert '[\n  "Crash",\n  "<b>x</b>"\n]' in text and "plain & text" in text


def test_snapshot_page_carries_no_link_element_so_resource_hints_cannot_reach_the_network():
    # Preconnect/dns-prefetch/prerender links connect outside the snapshot's content policy.
    page = ('<LINK title="a > b" rel=preconnect href="http://127.0.0.1:9/"><link\nrel="prerender" href="/p">'
            '<link-card>kept</link-card><p>a <linkx> b</p>')
    app = _call("apps.keep", {"title": "Hints", "html": page, "upkeep": "stateful", "network": False,
                              "source": "s:html:hints"})["app"]
    outer = _Outer()
    outer.feed(_call("apps.snapshot", {"id": app["id"]})["html"])
    framed = _Outer()
    framed.feed(outer.frames[0]["srcdoc"])
    assert [t for t, _ in framed.tags] == ["link-card", "p", "linkx"]
    assert "".join(framed.text).strip() == "kepta  b"
    assert "Changes aren’t saved and app actions can’t run" in "".join(outer.text)


def test_snapshot_survives_an_overlong_character_reference_next_to_a_link():
    page = '<link rel="preconnect" href="/p"><p title="&#' + '9' * 5000 + ';">still here</p>'
    app = _call("apps.keep", {"title": "Long reference", "html": page, "upkeep": "stateful",
                              "network": False, "source": "s:html:longref"})["app"]
    outer = _Outer()
    outer.feed(_call("apps.snapshot", {"id": app["id"]})["html"])
    framed = outer.frames[0]["srcdoc"]
    assert "<link" not in framed and framed.endswith(page[page.index("<p"):])
