"""Managed connectors on the connection operation.

Contracts:
- connect/reconnect mint ONE operation, block the turn via the callback, return per-target
  outcomes; links live on the target and never in the model result on a desktop session
- off-desktop (no callback): result carries connect_url and returns at once (PR3 delivers it)
- reconnect is a repair: active → connected with no gateway mint; force → always reinitiate
- the watcher polls the gateway once per tick, transitions targets, settles on all-resolved
- ``wait`` is gone from the schema
- ``statusReason`` from the mint is kept as detail; the generic list copy never overwrites it
"""

import json
import threading
from unittest.mock import patch

import pytest

from tests.connect_card import CONTINUE, Person, run, skip
from tools.connectors import live
from tools.connectors.tool import manage_connections


@pytest.fixture(autouse=True)
def _clean_live():
    live._open.clear()
    yield
    live._open.clear()


class GatewayFake:
    """Scripted gateway.

    ``flips`` maps connector -> the account read on which that account first answers ``active``;
    ``rows`` maps connector -> the status each successive read answers (the last value repeats, an
    entry may be ``None`` for a 404 or an exception to raise). ``list_connectors`` is the reconnect
    repair check only; the watcher reads accounts."""

    def __init__(self, connected=(), flips=None, rows=None, mint_status="initiated", status_reason=None,
                 mint_connection_id=True, mint_overrides=None):
        self.connected = set(connected)
        self.flips = dict(flips or {})
        self.rows = dict(rows or {})
        self.mint_status = mint_status
        self.mint_overrides = dict(mint_overrides or {})
        self.status_reason = status_reason
        self.mint_connection_id = mint_connection_id
        self.lists = 0
        self.mints = []
        self.reads = []  # (connection_id, timeout) in call order
        self.slug_of = {}  # connection id -> connector slug

    def list_connectors(self, *, timeout=None):
        self.lists += 1
        return [{"connector": s, "enabled": True, "connected": s in self.connected} for s in ("gmail", "notion")]

    def connections(self, connectors, *, reinitiate=False, alias=None, connection_id=None, return_to=None, op=None):
        self.mints.append({"connectors": tuple(connectors), "reinitiate": reinitiate, "alias": alias,
                           "return_to": return_to, "op": op})
        results = []
        for slug in connectors:
            status = self.mint_overrides.get(slug, self.mint_status)
            row = {"connector": slug, "status": status, "reinitiated": reinitiate}
            if status == "initiated":
                row["connect_url"] = f"https://connect.example/{slug}/{len(self.mints)}"
            if self.mint_connection_id and status in ("initiated", "active"):
                connection_id = f"ca_{slug}_{len(self.mints)}"
                self.slug_of[connection_id] = slug
                row["connection_id"] = connection_id
            if self.status_reason:
                row["status_reason"] = self.status_reason
            results.append(row)
        return {"results": results, "summary": {"total": len(connectors)}}

    def account_status(self, connection_id, *, timeout=None):
        self.reads.append((connection_id, timeout))
        slug = self.slug_of.get(connection_id, "")
        nth = sum(1 for cid, _ in self.reads if cid == connection_id)
        status = self._status_of(slug, nth)
        if isinstance(status, Exception):
            raise status
        if status is None:
            return None
        return {"connectionId": connection_id, "connector": slug, "status": status,
                "statusReason": self.status_reason or "", "label": f"{slug}_a", "active": status == "active",
                "createdAt": "2026-09-14T10:00:00.000Z", "updatedAt": "2026-09-14T10:00:00.000Z"}

    def _status_of(self, slug, nth):
        script = self.rows.get(slug)
        if script:
            return script[min(nth, len(script)) - 1]
        flip = self.flips.get(slug)
        if flip is not None and nth >= flip:
            return "active"
        return "active" if slug in self.connected and not self.flips else "pending"


def _run(args, gw, *, callback=None, tick=0.0, platform="desktop"):
    # Two seams read the surface: managed decides whether a card exists, the client decides whether a
    # return target rides the mint.
    with patch("tools.connectors.managed.WATCH_TICK_SECONDS", tick), \
         patch("tools.connectors.gateway.client.session_platform", return_value=platform):
        return json.loads(manage_connections(
            args, client_factory=lambda: gw, card_channel=callback, session_id="s1",
        ))


# ---------------------------------------------------------------------------
# schema
# ---------------------------------------------------------------------------






# ---------------------------------------------------------------------------
# desktop: one op, blocks, no URL in the result
# ---------------------------------------------------------------------------


def test_desktop_connect_mints_once_emits_the_card_and_returns_outcomes_without_urls():
    gw = GatewayFake(flips={"gmail": 2, "notion": 3})
    cb = Person()
    out = _run({"action": "connect", "connectors": ["gmail", "notion"]}, gw, callback=cb)

    assert [m["connectors"] for m in gw.mints] == [("gmail", "notion")]  # one mint for every target, up front
    payload = cb.first
    assert payload["op_id"] == out["op_id"]
    assert [t["name"] for t in payload["targets"]] == ["gmail", "notion"]
    assert all(t["kind"] == "connector" and t["action"] == "connect" for t in payload["targets"])
    assert out["status"] == "settled" and out["settled_by"] == "all_resolved"
    assert {t["state"] for t in out["targets"]} == {"connected"}
    assert "connect_url" not in json.dumps(out)
    assert not live._open  # closed on settle


def test_the_sign_in_link_is_on_the_card():
    person = Person()
    _run({"action": "connect", "connectors": ["gmail"]}, GatewayFake(flips={"gmail": 2}), callback=person)
    assert person.first["targets"][0]["connect_url"].startswith("https://connect.example/gmail/")


def test_nothing_connected_by_the_deadline_ends_the_row_not_connected():
    gw = GatewayFake()
    with patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 0.5):
        out = _run({"action": "connect", "connectors": ["gmail"]}, gw, callback=Person(), tick=0.1)
    assert out["settled_by"] == "deadline"
    assert out["targets"][0]["state"] == "not_connected"
    assert len(gw.reads) > 1


def test_a_refused_sign_in_fails_the_row_and_stops_the_watcher_reading():
    from tools.connectors.gateway.errors import GatewayAuthError

    gw = GatewayFake(rows={"gmail": [GatewayAuthError("token rejected", code="UNAUTHORIZED", status=401)]})
    with patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 1.0):
        out = _run({"action": "connect", "connectors": ["gmail"]}, gw, callback=Person(), tick=0.0)
    assert len(gw.reads) == 1
    assert "sign-in was refused" in out["targets"][0]["detail"]


def test_the_watcher_reads_one_account_per_target_per_tick_and_never_the_list():
    """The per-account route replaced the list walk: the watch loop asks for the accounts the mint
    named and nothing else, once each per tick, and stops reading a target once it resolves."""
    gw = GatewayFake(flips={"gmail": 3, "notion": 2})
    _run({"action": "connect", "connectors": ["gmail", "notion"]}, gw, callback=Person())
    reads = [connection_id for connection_id, _ in gw.reads]
    assert gw.lists == 0
    assert reads.count("ca_gmail_1") == 3
    assert reads.count("ca_notion_1") == 2  # connected on read 2; never read again
    assert set(reads) == {"ca_gmail_1", "ca_notion_1"}


def test_a_skipped_app_does_not_hold_up_the_one_that_connects():
    out = _run({"action": "connect", "connectors": ["gmail", "notion"]}, GatewayFake(flips={"gmail": 3}),
               callback=Person(skip("notion")), tick=0.01)
    by = {t["name"]: t for t in out["targets"]}
    assert by["gmail"]["state"] == "connected" and by["notion"]["state"] == "skipped"
    assert out["settled_by"] == "all_resolved"


@pytest.mark.parametrize("refused", [False, True], ids=["a new link", "refused"])
def test_try_again_on_the_card_makes_one_new_link_or_leaves_the_row_as_it_was(refused):
    from tools.connectors.gateway.errors import ToolGatewayError

    def shown(data):
        (row,) = data["targets"]
        if row["state"] == "failed" and not person.presses and not gw.retried:
            gw.retried = True
            if refused:
                gw.connections = lambda *_a, **_k: (_ for _ in ()).throw(ToolGatewayError("down", status=503))
            gw.rows["gmail"] = ["pending"]  # the new account waits for its sign-in
            person.presses.append(run("gmail"))
        elif gw.retried:
            seen.append((row["state"], row.get("connect_url")))
            said.append(row.get("detail"))
            if not person.presses and (row["state"] == "initiated" or "new link" in row.get("detail", "")):
                person.presses.append(CONTINUE)

    gw, seen, said = GatewayFake(rows={"gmail": ["failed"]}), [], []
    gw.retried = False
    person = Person(on_shown=shown)
    with patch("tools.connectors.managed.managed_client", lambda **_: gw), \
         patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 2.0):
        _run({"action": "connect", "connectors": ["gmail"]}, gw, callback=person, tick=0.05)
    assert [mint["reinitiate"] for mint in gw.mints] == ([False] if refused else [False, True])
    assert (("initiated", "https://connect.example/gmail/2") in seen) is not refused
    assert person.presses == []
    if refused:
        assert (seen[-1], said[-1]) == (("failed", None), "A new link could not be made. Try again in a moment.")


def test_mint_failure_detail_survives_on_every_listed_slug():
    gw = GatewayFake(mint_status="failed", status_reason="vendor: bad scope")
    with patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 0.05):
        out = _run({"action": "connect", "connectors": ["gmail", "notion"]}, gw,
                   callback=Person(), tick=0.01)
    by = {t["name"]: t for t in out["targets"]}
    assert by["gmail"]["state"] == "not_connected"
    assert by["gmail"]["detail"] == "vendor: bad scope"
    assert by["notion"]["detail"] == "vendor: bad scope"


def test_a_guessed_slug_fails_naming_the_listed_one_and_status_names_it_too():
    # The gateway lists granola as granola_mcp and refuses "granola" as a policy block, with the
    # reason in its instruction.
    class Fake(GatewayFake):
        def list_connectors(self, *, timeout=None):
            self.lists += 1
            return [{"connector": s, "enabled": True, "connected": False} for s in ("gmail", "granola_mcp")]

        def connections(self, connectors, **kw):
            out = super().connections(connectors, **kw)
            for row in out["results"]:
                row["instruction"] = "This connector is not allowed by your organization's policy."
            return out

    gw = Fake(mint_status="failed")
    card = Person()
    with patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 30.0):
        out = _run({"action": "connect", "connectors": ["granola"]}, gw, callback=card, tick=0.01)
    assert card.shown == [] and out["settled_by"] == "all_resolved"
    assert out["targets"][0]["detail"] == "'granola' is not a connector slug; use granola_mcp"

    gw = Fake(mint_status="failed")
    with patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 0.05):
        out = _run({"action": "connect", "connectors": ["gmail"]}, gw, callback=Person(), tick=0.01)
    assert out["targets"][0]["detail"] == "This connector is not allowed by your organization's policy."

    with patch("tools.connectors.managed.portal_accounts", return_value=[]):
        out = _run({"action": "status", "connectors": ["granola"]}, Fake())
    assert out["connectors"] == []
    assert out["unknown"] == {"granola": "'granola' is not a connector slug; use granola_mcp"}


# ---------------------------------------------------------------------------
# reconnect = repair
# ---------------------------------------------------------------------------


def test_reconnect_on_an_active_target_makes_no_gateway_mint():
    gw = GatewayFake(connected={"gmail"})
    out = _run({"action": "reconnect", "connectors": ["gmail"]}, gw, callback=Person())
    assert gw.mints == []
    assert out["targets"][0]["state"] == "connected"
    assert out["settled_by"] == "all_resolved"


def test_reconnect_force_always_reinitiates_even_when_active():
    gw = GatewayFake(connected={"gmail"}, flips={"gmail": 1})
    with patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 0.05):
        _run({"action": "reconnect", "connectors": ["gmail"], "force": True}, gw, callback=Person(), tick=0.01)
    assert [(m["connectors"], m["reinitiate"]) for m in gw.mints] == [(("gmail",), True)]


def test_reconnect_on_a_disconnected_target_reinitiates():
    gw = GatewayFake(flips={"gmail": 2})
    _run({"action": "reconnect", "connectors": ["gmail"]}, gw, callback=Person())
    assert [(m["connectors"], m["reinitiate"]) for m in gw.mints] == [(("gmail",), True)]


# ---------------------------------------------------------------------------
# off-desktop: links in the result, returns at once
# ---------------------------------------------------------------------------


def test_off_desktop_connect_returns_links_and_does_not_block():
    gw = GatewayFake()
    out = _run({"action": "connect", "connectors": ["gmail"]}, gw, callback=None, platform="cli")
    assert out["status"] == "initiated"
    assert out["targets"][0]["connect_url"].startswith("https://connect.example/gmail/")
    assert "op_id" in out
    assert gw.lists == 0 and gw.reads == []  # no watcher without a card
    assert not live._open


def test_the_card_channel_decides_the_card_path_on_tui():
    gw = GatewayFake(flips={"gmail": 1})
    cb = Person()
    out = _run({"action": "connect", "connectors": ["gmail"]}, gw, callback=cb, platform="tui")
    assert cb.first["targets"][0]["name"] == "gmail"
    assert out["targets"][0]["state"] == "connected"
    assert "connect_url" not in out["targets"][0]


# ---------------------------------------------------------------------------
# one open op per session
# ---------------------------------------------------------------------------


def test_second_connect_while_an_operation_is_open_is_refused():
    gw = GatewayFake()
    from tools.connectors import operation as op
    operation = op.ConnectionOperation([op.Target("gmail", "connector", "connect")], session_key="s1")
    live.open(operation)
    out = _run({"action": "connect", "connectors": ["notion"]}, gw, callback=Person())
    assert "already open" in out["error"] and operation.op_id in out["error"]
    assert gw.mints == []


# ---------------------------------------------------------------------------
# settle races and terminal targets (verification findings P1-1, P1-7, P1-8)
# ---------------------------------------------------------------------------


def test_connected_read_on_a_failed_target_is_ignored_not_an_error():
    """A failed mint whose account later reads connected must not raise out of the watcher."""
    gw = GatewayFake(mint_status="failed", status_reason="denied", flips={"gmail": 1})
    with patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 0.05):
        out = _run({"action": "connect", "connectors": ["gmail"]}, gw, callback=Person(), tick=0.01)
    assert "error" not in out
    assert out["targets"][0]["state"] in {"failed", "not_connected"}
    assert out["targets"][0]["detail"] == "denied"


def test_continue_ends_the_operation_with_the_app_not_connected():
    out = _run({"action": "connect", "connectors": ["gmail"]}, GatewayFake(), callback=Person(CONTINUE), tick=0.01)
    assert (out["settled_by"], out["targets"][0]["state"]) == ("continue", "not_connected")


def test_interrupt_wakes_the_loop_and_settles_before_the_next_tick():
    from tools.context import set_interrupt

    gw = GatewayFake()
    worker = {}

    def shown(_data):
        worker["tid"] = threading.current_thread().ident
        def stop():
            set_interrupt(True, worker["tid"])
        threading.Timer(0.02, stop).start()

    import time
    started = time.monotonic()
    try:
        with patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 10):
            out = _run({"action": "connect", "connectors": ["gmail"]}, gw, callback=Person(on_shown=shown), tick=5.0)
    finally:
        set_interrupt(False, worker.get("tid"))
    assert out["settled_by"] == "interrupt"
    assert time.monotonic() - started < 2.0  # woke on the interrupt, not on the 5 s tick
