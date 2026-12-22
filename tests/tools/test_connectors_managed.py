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
                 mint_connection_id=True, mint_overrides=None, verified=None):
        self.connected = set(connected)
        self.verified = dict(verified or {})  # connector -> the provider-verified email domain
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
                "alias": "work@corp.example", "verifiedEmailDomain": self.verified.get(slug),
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
        def list_connectors(self, *, timeout=None):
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
    operation = live.open_new([("gmail", "connector", "connect")], "s1") if hasattr(live, "open_new") else None
    if operation is None:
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


@pytest.mark.parametrize("mint_status", ["initiated", "active"])
def test_a_domain_policy_refuses_an_account_by_its_verified_domain_never_its_name(mint_status):
    """Both accounts are named like work accounts; only the provider-verified domain decides. An
    account the provider did not verify is refused too, since its name proves nothing."""
    from tools.connectors.gateway.config import ConnectorConfig

    policy = ConnectorConfig.from_raw({"allowed_account_domains": ["Corp.Example"]})
    gw = GatewayFake(flips={"gmail": 1, "notion": 1}, mint_status=mint_status,
                     verified={"gmail": "gmail.com", "notion": "corp.example"})
    with patch("tools.connectors.gateway.config.load_config", return_value=policy), \
         patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 0.2):
        out = _run({"action": "connect", "connectors": ["gmail", "notion"]}, gw, callback=_desktop_callback(), tick=0.01)
        unverified = _run({"action": "connect", "connectors": ["gmail"]}, GatewayFake(flips={"gmail": 1}),
                          callback=_desktop_callback(), tick=0.01)
    by_name = {t["name"]: t for t in out["targets"]}
    assert by_name["notion"]["state"] == "connected"
    assert by_name["gmail"]["state"] == "not_connected"
    assert "(gmail.com) is not one your organization allows (corp.example)" in by_name["gmail"]["detail"]
    assert unverified["targets"][0]["state"] == "not_connected"
    assert "did not report a verified email domain" in unverified["targets"][0]["detail"]


@pytest.mark.parametrize("local_policy", [None, ["corp.example"]])
def test_a_connect_the_portal_refuses_shows_the_portal_reason(local_policy):
    """Under an org allowedAccountDomains list the Portal refuses the sign-in itself: the account
    read answers failed with a statusReason naming the domain. That reason reaches the tool result
    and the live operation Desktop's card reads, with or without a local list."""
    from tools.connectors.gateway.config import ConnectorConfig

    reason = "This account's verified email domain (gmail.com) is not one your organization allows (corp.example)."
    policy = ConnectorConfig.from_raw({"allowed_account_domains": local_policy} if local_policy else {})
    gw = GatewayFake(rows={"gmail": ["pending", "failed"]}, verified={"gmail": "gmail.com"})
    gw.status_reason = None
    real = gw.account_status

    def read(connection_id, *, timeout=None):
        row = real(connection_id, timeout=timeout)
        if row and row["status"] == "failed":
            row["statusReason"] = reason
        return row

    gw.account_status = read
    seen = {}

    def cb(payload):
        seen["op"] = live.get("s1", payload["op_id"])

    with patch("tools.connectors.gateway.config.load_config", return_value=policy), \
         patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 0.3):
        out = _run({"action": "connect", "connectors": ["gmail"]}, gw, callback=cb, tick=0.01)
    (target,) = out["targets"]
    assert target["state"] == "not_connected"
    assert target["detail"] == reason
    # What connectors.operation.status and connection.update hand Desktop's card, after redaction.
    from tui_gateway.connector_payload import connector_ui_payload

    assert connector_ui_payload(seen["op"].snapshot())["targets"][0]["detail"] == reason
