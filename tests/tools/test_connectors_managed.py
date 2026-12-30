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
import time
from unittest.mock import patch

import pytest

from tools.connectors import contract as c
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
        self.list_timeouts = []  # timeout per list_connectors call, in call order
        self.list_retries = []  # retries per list_connectors call, in call order
        self.mints = []
        self.reads = []  # (connection_id, timeout) in call order
        self.slug_of = {}  # connection id -> connector slug

    def list_connectors(self, *, timeout=None, retries=None):
        self.lists += 1
        self.list_timeouts.append(timeout)
        self.list_retries.append(retries)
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


def _desktop_callback(answer=None):
    """A callback that emits the card and returns immediately (fire-and-forget, PR2 shape)."""
    seen = []

    def cb(payload):
        seen.append(payload)
        return answer

    cb.seen = seen
    return cb


def _run(args, gw, *, callback=None, tick=0.0, platform="desktop"):
    # Two seams read the surface: managed decides whether a card exists, the client decides whether a
    # return target rides the mint.
    with patch("tools.connectors.managed.WATCH_TICK_SECONDS", tick), \
         patch("tools.connectors.gateway.client.session_platform", return_value=platform):
        return json.loads(manage_connections(
            args, client_factory=lambda: gw, connection_callback=callback, session_id="s1",
        ))


# ---------------------------------------------------------------------------
# schema
# ---------------------------------------------------------------------------






# ---------------------------------------------------------------------------
# desktop: one op, blocks, no URL in the result
# ---------------------------------------------------------------------------


def test_desktop_connect_mints_once_emits_the_card_and_returns_outcomes_without_urls():
    gw = GatewayFake(flips={"gmail": 2, "notion": 3})
    cb = _desktop_callback()
    out = _run({"action": "connect", "connectors": ["gmail", "notion"]}, gw, callback=cb)

    assert [m["connectors"] for m in gw.mints] == [("gmail", "notion")]  # one mint for every target, up front
    (payload,) = cb.seen
    assert payload["op_id"] == out["op_id"]
    assert [t["name"] for t in payload["targets"]] == ["gmail", "notion"]
    assert all(t["kind"] == "connector" and t["action"] == "connect" for t in payload["targets"])
    assert out["status"] == "settled" and out["settled_by"] == "all_resolved"
    assert {t["state"] for t in out["targets"]} == {"connected"}
    assert "connect_url" not in json.dumps(out)
    assert live.current("s1") is None  # closed on settle


def test_desktop_connect_url_stays_on_the_live_operation_for_the_panel():
    gw = GatewayFake(flips={"gmail": 2})
    captured = {}

    def cb(payload):
        captured["op"] = live.get("s1", payload["op_id"])

    _run({"action": "connect", "connectors": ["gmail"]}, gw, callback=cb)
    snap = captured["op"].result()["targets"][0]
    assert snap["connect_url"].startswith("https://connect.example/gmail/")


def test_watcher_transitions_on_flip_and_settles_by_deadline_when_nothing_flips():
    gw = GatewayFake()
    # Drive the watcher's clock by ticks, not time spent minting the operation or scheduling it.
    with patch("tools.connectors.run.time") as clock:
        def card(payload):
            clock.time.return_value = payload["deadline_at"] - 2

        def advance(_operation, tick):
            clock.time.return_value += tick

        with patch("tools.connectors.run._sleep_until_wake", side_effect=advance):
            out = _run({"action": "connect", "connectors": ["gmail"]}, gw, callback=card, tick=1)
    assert out["settled_by"] == "deadline"
    assert out["targets"][0]["state"] == "not_connected"
    assert len(gw.reads) == 2  # it polled at deadline-2 and deadline-1, then settled at the deadline


def test_a_refused_sign_in_fails_the_row_and_stops_the_watcher_reading():
    from tools.connectors.gateway.errors import GatewayAuthError

    gw = GatewayFake(rows={"gmail": [GatewayAuthError("token rejected", code="UNAUTHORIZED", status=401)]})
    with patch("tools.connectors.run.time") as clock:
        def card(payload):
            clock.time.return_value = payload["deadline_at"] - 3

        def advance(_operation, tick):
            clock.time.return_value += tick

        with patch("tools.connectors.run._sleep_until_wake", side_effect=advance):
            out = _run({"action": "connect", "connectors": ["gmail"]}, gw, callback=card, tick=1)
    assert len(gw.reads) == 1  # three ticks ran before the deadline; only the first one read
    assert "sign-in was refused" in out["targets"][0]["detail"]


def test_the_watcher_reads_one_account_per_target_per_tick_and_never_the_list():
    """The per-account route replaced the list walk: the watch loop asks for the accounts the mint
    named and nothing else, once each per tick, and stops reading a target once it resolves."""
    gw = GatewayFake(flips={"gmail": 3, "notion": 2})
    _run({"action": "connect", "connectors": ["gmail", "notion"]}, gw, callback=_desktop_callback())
    reads = [connection_id for connection_id, _ in gw.reads]
    assert gw.lists == 0
    assert reads.count("ca_gmail_1") == 3
    assert reads.count("ca_notion_1") == 2  # connected on read 2; never read again
    assert set(reads) == {"ca_gmail_1", "ca_notion_1"}


def test_a_slow_read_past_the_deadline_does_not_stack_one_second_per_target():
    """The per-read floor was max(_MIN_READ_SECONDS, remaining): once the deadline passed, every
    remaining live target still got a fresh one-second read, so an N-target op settled ~N seconds
    late instead of at deadline."""
    gw = GatewayFake()
    reads = []

    def slow_read(connection_id, *, timeout=None):
        reads.append(connection_id)
        threading.Event().wait(timeout or 0)  # health: allow HX013 -- the stalled read consuming its full timeout IS the behaviour under test
        return {"status": "pending", "statusReason": ""}

    gw.account_status = slow_read

    started = time.monotonic()
    with patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 1.5):
        out = _run({"action": "connect", "connectors": ["gmail", "notion"]}, gw,
                   callback=_desktop_callback(), tick=0.01)
    elapsed = time.monotonic() - started

    assert out["settled_by"] == "deadline"
    assert len(reads) == 1  # the read in flight at the deadline; the second target was skipped
    assert elapsed < 2.0  # pre-fix: ~1.5s + ~1.0s extra read


def test_a_stalled_gateway_read_cannot_retry_past_the_deadline():
    """account_status retried a transport failure with the same timeout, so one stalled read
    could block for twice the remaining deadline and the next target paid the floor again.
    Through the real client: the mint succeeds, the read stalls once inside the deadline, and
    the operation still settles on time."""
    from tools.connectors.gateway.client import ConnectorClient

    read_timeouts = []

    class FakeResponse:
        def __init__(self, status_code, body):
            self.status_code = status_code
            self._body = body
            self.text = json.dumps(body)

        def json(self):
            return self._body

    class StalledTransport:
        """Serves the mint, then stalls every account read for its full timeout and fails it."""

        def request(self, method, url, *, headers=None, json=None, timeout=None):
            if url.endswith("/connections"):
                names = (json or {}).get("connectors", [])
                return FakeResponse(200, {
                    "results": [{"connector": s, "status": "initiated",
                                 "connectUrl": f"https://connect.example/{s}",
                                 "connectionId": f"ca_{s}"} for s in names],
                    "summary": {"total": len(names), "initiated": len(names)}})
            read_timeouts.append(timeout)
            threading.Event().wait(timeout or 0)  # health: allow HX013 -- the stalled read consuming its full timeout IS the behaviour under test
            raise TimeoutError("stalled")

    client = ConnectorClient(
        transport=StalledTransport(),
        endpoint_resolver=lambda: "https://tool-gateway.test",
        header_provider=lambda url: {"Authorization": "Bearer t"},
    )

    started = time.monotonic()
    with patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 1.5):
        out = _run({"action": "connect", "connectors": ["gmail", "notion"]}, client,
                   callback=_desktop_callback(), tick=0.01)
    elapsed = time.monotonic() - started

    assert out["settled_by"] == "deadline"
    # One stalled read consumed the deadline; no retry re-spent it, and the second target's
    # read never started. Pre-fix: four requests (~1.5+1.5 for gmail, ~1.0+1.0 for notion).
    assert len(read_timeouts) == 1 and 0 < read_timeouts[0] <= 1.5
    assert elapsed < 2.5


def test_a_read_in_the_deadlines_last_second_still_lands_a_flip():
    """The deadline guard must not blind the last fraction of the window: a target that flips to
    active with sub-second remaining still connects rather than dying not_connected."""
    gw = GatewayFake(flips={"gmail": 1})
    with patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 0.3):
        out = _run({"action": "connect", "connectors": ["gmail"]}, gw,
                   callback=_desktop_callback(), tick=0.01)
    assert out["targets"][0]["state"] == "connected"
    assert out["settled_by"] == "all_resolved"


def test_respond_from_the_card_skips_a_target_and_wakes_the_loop():
    gw = GatewayFake(flips={"gmail": 2})
    done = threading.Event()

    def cb(payload):
        def answer():
            operation = live.get("s1", payload["op_id"])
            operation.transition("notion", c.TargetState.skipped, c.Actor.user)
            done.set()
        threading.Timer(0.02, answer).start()

    out = _run({"action": "connect", "connectors": ["gmail", "notion"]}, gw, callback=cb, tick=0.01)
    assert done.wait(timeout=2)  # settlement can wake the watcher before the callback returns
    by = {t["name"]: t for t in out["targets"]}
    assert by["gmail"]["state"] == "connected" and by["notion"]["state"] == "skipped"
    assert out["settled_by"] == "all_resolved"


def test_mint_failure_detail_survives_on_every_listed_slug():
    gw = GatewayFake(mint_status="failed", status_reason="vendor: bad scope")
    with patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 0.05):
        out = _run({"action": "connect", "connectors": ["gmail", "notion"]}, gw,
                   callback=_desktop_callback(), tick=0.01)
    by = {t["name"]: t for t in out["targets"]}
    assert by["gmail"]["state"] == "not_connected"
    assert by["gmail"]["detail"] == "vendor: bad scope"
    assert by["notion"]["detail"] == "vendor: bad scope"


def test_a_guessed_slug_fails_naming_the_listed_one_and_status_names_it_too():
    # The gateway lists granola as granola_mcp and refuses "granola" as a policy block, with the
    # reason in its instruction.
    class Fake(GatewayFake):
        def list_connectors(self, *, timeout=None, retries=None):
            self.lists += 1
            return [{"connector": s, "enabled": True, "connected": False} for s in ("gmail", "granola_mcp")]

        def connections(self, connectors, **kw):
            out = super().connections(connectors, **kw)
            for row in out["results"]:
                row["instruction"] = "This connector is not allowed by your organization's policy."
            return out

    gw = Fake(mint_status="failed")
    card = _desktop_callback()
    with patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 30.0):
        out = _run({"action": "connect", "connectors": ["granola"]}, gw, callback=card, tick=0.01)
    assert card.seen == [] and out["settled_by"] == "all_resolved"
    assert out["targets"][0]["detail"] == "'granola' is not a connector slug; use granola_mcp"

    gw = Fake(mint_status="failed")
    with patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 0.05):
        out = _run({"action": "connect", "connectors": ["gmail"]}, gw, callback=_desktop_callback(), tick=0.01)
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
    out = _run({"action": "reconnect", "connectors": ["gmail"]}, gw, callback=_desktop_callback())
    assert gw.mints == []
    assert out["targets"][0]["state"] == "connected"
    assert out["settled_by"] == "all_resolved"


def test_reconnect_force_always_reinitiates_even_when_active():
    gw = GatewayFake(connected={"gmail"}, flips={"gmail": 1})
    with patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 0.05):
        _run({"action": "reconnect", "connectors": ["gmail"], "force": True}, gw, callback=_desktop_callback(), tick=0.01)
    assert [(m["connectors"], m["reinitiate"]) for m in gw.mints] == [(("gmail",), True)]


def test_reconnect_on_a_disconnected_target_reinitiates():
    gw = GatewayFake(flips={"gmail": 2})
    _run({"action": "reconnect", "connectors": ["gmail"]}, gw, callback=_desktop_callback())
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
    assert live.current("s1") is None


def test_callback_presence_decides_the_card_path_on_tui():
    gw = GatewayFake(flips={"gmail": 1})
    cb = _desktop_callback()
    out = _run({"action": "connect", "connectors": ["gmail"]}, gw, callback=cb, platform="tui")
    assert len(cb.seen) == 1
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
    out = _run({"action": "connect", "connectors": ["notion"]}, gw, callback=_desktop_callback())
    assert "already open" in out["error"] and operation.op_id in out["error"]
    assert gw.mints == []


# ---------------------------------------------------------------------------
# settle races and terminal targets (verification findings P1-1, P1-7, P1-8)
# ---------------------------------------------------------------------------


def test_connected_read_on_a_failed_target_is_ignored_not_an_error():
    """A failed mint whose account later reads connected must not raise out of the watcher."""
    gw = GatewayFake(mint_status="failed", status_reason="denied", flips={"gmail": 1})
    with patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 0.05):
        out = _run({"action": "connect", "connectors": ["gmail"]}, gw, callback=_desktop_callback(), tick=0.01)
    assert "error" not in out
    assert out["targets"][0]["state"] in {"failed", "not_connected"}
    assert out["targets"][0]["detail"] == "denied"


def test_continue_during_a_connected_read_keeps_the_settled_result():
    """Settling while an account read is in flight must not let that read's `active` raise into
    tool_error: the Continue landed first, so its frozen result stands and the read is dropped."""
    gw = GatewayFake()
    settled = threading.Event()
    original = gw.account_status

    def settle_mid_read(connection_id, **kwargs):
        row = original(connection_id, **kwargs)
        live_op = live.get("s1", op_id["v"])
        live_op.settle(c.SettleReason.continue_)
        settled.set()
        return dict(row, status="active", active=True)

    gw.account_status = settle_mid_read
    op_id = {}

    def cb(payload):
        op_id["v"] = payload["op_id"]

    out = _run({"action": "connect", "connectors": ["gmail"]}, gw, callback=cb, tick=0.01)
    assert settled.is_set()
    assert "error" not in out
    assert out["settled_by"] == "continue"
    assert out["targets"][0]["state"] == "not_connected"




def test_interrupt_wakes_the_loop_and_settles_before_the_next_tick():
    from tools.context import set_interrupt

    gw = GatewayFake()
    worker = {}

    def cb(payload):
        worker["tid"] = threading.current_thread().ident
        def stop():
            set_interrupt(True, worker["tid"])
        threading.Timer(0.02, stop).start()

    import time
    started = time.monotonic()
    try:
        with patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 10):
            out = _run({"action": "connect", "connectors": ["gmail"]}, gw, callback=cb, tick=5.0)
    finally:
        set_interrupt(False, worker.get("tid"))
    assert out["settled_by"] == "interrupt"
    assert time.monotonic() - started < 2.0  # woke on the interrupt, not on the 5 s tick


# ---------------------------------------------------------------------------
# the reconnect repair check and the status action are deadline-bounded (review)
# ---------------------------------------------------------------------------


def _stalling_client(calls):
    """A real ConnectorClient whose transport stalls for the full requested timeout, then fails.
    Records (url, timeout) per transport call in ``calls``."""
    from tools.connectors.gateway.client import ConnectorClient

    class FakeResponse:
        def __init__(self, status_code, body):
            self.status_code = status_code
            self._body = body
            self.text = json.dumps(body)

        def json(self):
            return self._body

    class StalledTransport:
        def request(self, method, url, *, headers=None, json=None, timeout=None):
            calls.append((url, timeout))
            threading.Event().wait(timeout or 0)  # health: allow HX013 -- the stalled read consuming its full timeout IS the behaviour under test
            raise TimeoutError("stalled")

    return ConnectorClient(
        transport=StalledTransport(),
        endpoint_resolver=lambda: "https://tool-gateway.test",
        header_provider=lambda url: {"Authorization": "Bearer t"},
    )


def test_reconnect_repair_check_cannot_block_past_the_operation_deadline():
    """The reconnect repair check read the connector list with the module default timeout=30 and
    one retry, unbounded by the deadline: with a stalled gateway and a 1.5s deadline, prepare
    blocked ~61s (two list requests at 30s each) before the watch loop ever checked the clock.
    Through the real client the check now takes at most the operation's remaining deadline,
    never retried."""
    from tools.connectors import operation as op_module
    from tools.connectors.gateway.errors import ToolGatewayError
    from tools.connectors.managed import _prepare

    calls = []
    client = _stalling_client(calls)
    with patch.object(op_module, "OPERATION_DEADLINE_SECONDS", 1.5):
        operation = op_module.ConnectionOperation(
            [op_module.Target("gmail", "connector", "reconnect")], session_key="s1")
        started = time.monotonic()
        with pytest.raises(ToolGatewayError):
            _prepare(client, "reconnect", False)(operation)
        elapsed = time.monotonic() - started

    assert len(calls) == 1  # the stalled page was not retried
    assert 0 < calls[0][1] <= 1.5  # bounded by the remaining deadline, not the 30s default
    assert elapsed < 2.5  # pre-fix: ~61s


def test_status_action_list_read_is_capped_and_never_retried():
    """The status action has no operation, so its list read also used the 30s default with one
    retry and held the call ~61s on a stalled gateway. It now takes the same read cap the
    watcher uses and is never retried; the stalled read surfaces as a tool error, not a hang."""
    from tools.connectors.managed import _MAX_READ_SECONDS, run_managed_action

    calls = []
    client = _stalling_client(calls)
    started = time.monotonic()
    out = json.loads(run_managed_action("status", [], {}, client_factory=lambda: client))
    elapsed = time.monotonic() - started

    assert "error" in out
    assert len(calls) == 1
    assert calls[0][1] == _MAX_READ_SECONDS
    assert elapsed < _MAX_READ_SECONDS + 2.0  # pre-fix: ~61s


def test_reconnect_repair_check_honors_the_remaining_deadline_through_the_fake():
    """The repair check wires the operation's remaining time (capped) into the list read and
    disables retries; the account route's bound is the mirror."""
    from tools.connectors import operation as op_module
    from tools.connectors.managed import _MAX_READ_SECONDS, _prepare

    gw = GatewayFake(connected={"gmail"})
    with patch.object(op_module, "OPERATION_DEADLINE_SECONDS", 1.5):
        operation = op_module.ConnectionOperation(
            [op_module.Target("gmail", "connector", "reconnect")], session_key="s1")
        _prepare(gw, "reconnect", False)(operation)

    (timeout,) = gw.list_timeouts
    (retries,) = gw.list_retries
    assert 0 < timeout <= min(_MAX_READ_SECONDS, 1.5)
    assert retries == 0
    assert operation.target("gmail").state == c.TargetState.connected
