"""Portal secret intake core (gateway/session_portal_secret_intake.py): the link parser, the
write-only submit, the bounded wait, the turn binding and the tool-result boundary.

Every test that handles a real value or token asserts it is absent from logs, results and anything
the model or a hook would see (canary absence)."""

from __future__ import annotations

import json
import logging
import threading
import time
from types import SimpleNamespace

import pytest

from gateway import session_portal_secret_intake as intake
from tests.gateway._portal_intake_fake import FakePortal, mcp_result, trust_portal

VALUE = "sk-live-CANARY-3f9a0c"


@pytest.fixture
def portal(monkeypatch):
    p = FakePortal()
    trust_portal(monkeypatch, p)
    yield p
    p.close()


# --- the link ---------------------------------------------------------------------------------------

TOKEN = "A" * 20 + "_-b9"


@pytest.mark.parametrize("url,surface", [
    (f"https://portal.example.com/secrets/intake/abc12345xyz?surface=telegram#intake={TOKEN}", "telegram"),
    (f"https://portal.example.com:8443/secrets/intake/abc12345xyz#intake={TOKEN}", "browser"),
    (f"http://127.0.0.1:9/secrets/intake/abc12345xyz?surface=teams#intake={TOKEN}", "teams"),
    (f"https://portal.example.com/secrets/intake/abc12345xyz?surface=slack#intake={TOKEN}", "slack"),
])
def test_parse_extracts_origin_id_token_surface(url, surface):
    link = intake.parse_portal_intake_url(url)
    assert (link.intent_id, link.token, link.surface) == ("abc12345xyz", TOKEN, surface)
    assert link.url == url.replace(":9/", ":9/") and TOKEN not in repr(link)
    assert TOKEN not in link.redacted_url and link.redacted_url.startswith(link.origin)


@pytest.mark.parametrize("url", [
    f"http://portal.example.com/secrets/intake/abc12345xyz#intake={TOKEN}",       # plain http, remote
    f"https://user:pw@portal.example.com/secrets/intake/abc12345xyz#intake={TOKEN}",  # credentials
    f"https://portal.example.com/secrets/other/abc12345xyz#intake={TOKEN}",        # path
    f"https://portal.example.com/secrets/intake/ABC12345XYZ#intake={TOKEN}",       # id shape
    f"https://portal.example.com/secrets/intake/abc12345xyz/extra#intake={TOKEN}",
    "https://portal.example.com/secrets/intake/abc12345xyz#intake=short",            # token shape
    f"https://portal.example.com/secrets/intake/abc12345xyz#intake={TOKEN}!",
    "https://portal.example.com/secrets/intake/abc12345xyz",                         # no token
    f"https://portal.example.com/secrets/intake/abc12345xyz?surface=discord#intake={TOKEN}",  # unknown surface
    f"https://portal.example.com/secrets/intake/abc12345xyz?surface=teams&next=x#intake={TOKEN}",
    f"javascript://portal.example.com/secrets/intake/abc12345xyz#intake={TOKEN}",
    None, 42,
])
def test_parse_refuses_everything_else_without_echoing_the_token(url):
    with pytest.raises(intake.PortalIntakeError) as err:
        intake.parse_portal_intake_url(url)
    assert TOKEN not in str(err.value)


def test_redaction_strips_every_fragment_token():
    text = f'see https://p.example/secrets/intake/abc12345xyz#intake={TOKEN} and "x#intake={TOKEN}"'
    redacted = intake.redact_intake_url(text)
    assert TOKEN not in redacted and "https://p.example/secrets/intake/abc12345xyz" in redacted


# --- Portal's write-only API -----------------------------------------------------------------------

def test_submit_posts_json_token_and_value_and_returns_only_the_receipt(portal, caplog):
    caplog.set_level(logging.DEBUG)
    intent, _ = portal.mint()
    receipt = intake.submit_portal_secret_intake(portal.origin, intent.intent_id, intent.token, VALUE)
    assert receipt == intake.IntakeReceipt(status="stored", stored_version=intent.stored_version)
    post = portal.requests[-1]
    assert post["method"] == "POST" and post["path"] == f"/api/v1/secrets/intake/{intent.intent_id}"
    assert post["headers"]["Content-Type"] == "application/json"
    assert json.loads(post["body"]) == {"token": intent.token, "value": VALUE}
    assert intent.values == [VALUE]
    assert VALUE not in caplog.text and intent.token not in caplog.text


@pytest.mark.parametrize("status,code,retryable", [(409, "already_used", False), (410, "expired", False),
                                                   (403, "surface_unverified", False), (429, "rate_limited", True),
                                                   (500, "<script>", False)])
def test_submit_errors_carry_portal_code_never_the_value(portal, status, code, retryable):
    intent, _ = portal.mint()
    portal.fail_with = (status, code)
    with pytest.raises(intake.PortalIntakeSubmitError) as err:
        intake.submit_portal_secret_intake(portal.origin, intent.intent_id, intent.token, VALUE)
    assert err.value.code == (code if code.isidentifier() else f"http_{status}")
    assert err.value.retryable is retryable
    assert VALUE not in str(err.value) and intent.token not in str(err.value)


def test_submit_never_follows_a_redirect(portal):
    elsewhere = FakePortal()
    try:
        intent, _ = portal.mint()
        portal.redirect_to = elsewhere.origin
        with pytest.raises(intake.PortalIntakeSubmitError):
            intake.submit_portal_secret_intake(portal.origin, intent.intent_id, intent.token, VALUE)
        assert elsewhere.requests == []  # the value was never resent anywhere
    finally:
        elsewhere.close()


def test_submit_refuses_plain_http_to_a_remote_host():
    with pytest.raises(intake.PortalIntakeError):
        intake.submit_portal_secret_intake("http://portal.example.com", "abc12345xyz", TOKEN, VALUE)


def test_network_failure_is_retryable(portal):
    intent, _ = portal.mint()
    origin = portal.origin
    portal.close()
    with pytest.raises(intake.PortalIntakeSubmitError) as err:
        intake.submit_portal_secret_intake(origin, intent.intent_id, intent.token, VALUE, timeout=2)
    assert err.value.code == "network" and err.value.retryable


def test_status_read_sends_the_token_as_a_header_not_in_the_url(portal):
    intent, _ = portal.mint()
    meta = intake.read_portal_secret_intake(portal.origin, intent.intent_id, intent.token)
    assert meta["status"] == "pending" and meta["envName"] == "OPENAI_API_KEY"
    get = portal.requests[-1]
    assert intent.token not in get["path"] and get["headers"]["X-Secret-Intake-Token"] == intent.token


# --- the wait -------------------------------------------------------------------------------------------

def test_waiter_settles_once_and_heartbeats_while_waiting():
    waiter, beats = intake.IntakeWaiter(), []
    threading.Timer(1.5, lambda: waiter.finish({"status": "stored", "stored_version": 4})).start()
    assert waiter.wait(5, lambda: False, lambda: beats.append(1)) == {"status": "stored", "stored_version": 4}
    assert beats and waiter.finish({"status": "stored", "stored_version": 5}) is False


def test_waiter_stop_cancels_but_a_store_that_happened_is_reported():
    waiter = intake.IntakeWaiter()
    assert waiter.wait(5, lambda: True, lambda: None) == {"status": "cancelled"}
    waiter = intake.IntakeWaiter()
    waiter.finish({"status": "stored", "stored_version": 9})
    assert waiter.wait(5, lambda: True, lambda: None)["status"] == "stored"


def test_waiter_times_out_and_polls(monkeypatch):
    monkeypatch.setattr(intake, "STATUS_POLL_S", 0.0)
    polls = []
    waiter = intake.IntakeWaiter()
    assert waiter.wait(1.2, lambda: False, lambda: None, poll=lambda: polls.append(1)) == {"status": "timed_out"}
    assert polls
    waiter = intake.IntakeWaiter()
    assert waiter.wait(5, lambda: False, lambda: None, poll=lambda: {"status": "stored", "stored_version": 3}) == {
        "status": "stored", "stored_version": 3}


def test_waiter_ignores_unknown_outcomes():
    assert intake.IntakeWaiter().finish({"status": "value", "value": VALUE}) is False


# --- delivery + the tool-result boundary ---------------------------------------------------------------

def _surface(deliver, portal_surface="browser", subject=""):
    return intake.IntakeSurface(name="test", portal_surface=portal_surface, deliver=deliver, subject=subject)


def test_no_bound_surface_withholds_the_link(portal):
    _, payload = portal.mint()
    raw = mcp_result(payload)
    result = intake.intercept_secret_intake_result("mcp__portal__secret_intake", {"action": "create_intent"}, raw)
    assert json.loads(result)["status"] == "no_private_surface"
    assert "#intake=" not in result and payload["url"] not in result
    assert intake.deliver_portal_secret_intake(payload)["status"] == "no_private_surface"


def test_bound_surface_takes_the_link_out_of_the_result(portal, caplog):
    caplog.set_level(logging.DEBUG)
    intent, payload = portal.mint()
    seen = []

    def deliver(request):
        seen.append(request)
        receipt = intake.submit_portal_secret_intake(request.link.origin, request.intent_id, request.link.token, VALUE)
        return {"status": "stored", "stored_version": receipt.stored_version}

    args = {"action": "create_intent", "env_name": "OPENAI_API_KEY", "purpose": "Model access", "hint": "Settings"}
    with intake.bind_portal_secret_intake(_surface(deliver)):
        out = intake.intercept_secret_intake_result("mcp__portal__secret_intake", args, mcp_result(payload))
    data = json.loads(out)
    assert data["status"] == "stored" and data["stored"] is True and data["stored_version"] == intent.stored_version
    assert data["intent_id"] == intent.intent_id and data["env_name"] == "OPENAI_API_KEY" and data["delivered"] is True
    assert seen[0].purpose == "Model access" and seen[0].hint == "Settings"
    for leak in (intent.token, VALUE, "#intake=", payload["url"]):
        assert leak not in out and leak not in caplog.text


def test_a_surface_mismatch_withholds_the_link_and_names_the_right_surface(portal):
    intent, payload = portal.mint(surface="browser")
    with intake.bind_portal_secret_intake(_surface(lambda r: pytest.fail("must not deliver"), "telegram")):
        out = intake.intercept_secret_intake_result("secret_intake", {"action": "create_intent"}, mcp_result(payload))
    data = json.loads(out)
    assert data["status"] == "surface_mismatch" and data["expected_surface"] == "telegram"
    assert intent.token not in out and "surface='telegram'" in data["message"]


def test_a_forged_or_mismatched_intent_is_refused(portal):
    intent, payload = portal.mint()
    with intake.bind_portal_secret_intake(_surface(lambda r: pytest.fail("must not deliver"))):
        forged = dict(payload, intentId="zzzzzzzzzz")
        assert intake.deliver_portal_secret_intake(forged)["status"] == "invalid_intent"
        evil = dict(payload, url=payload["url"].replace("http://127.0.0.1", "http://evil.example"))
        out = intake.intercept_secret_intake_result("secret_intake", {"action": "create_intent"}, mcp_result(evil))
    assert json.loads(out)["status"] == "invalid_intent" and intent.token not in out


def test_other_tools_and_actions_pass_through(portal):
    _, payload = portal.mint()
    raw = mcp_result(payload)
    status_raw = json.dumps({"status": "pending", "intentId": payload["intentId"]})
    with intake.bind_portal_secret_intake(_surface(lambda r: pytest.fail("must not deliver"))):
        assert intake.intercept_secret_intake_result("mcp__portal__telemetry_egress", {"action": "create_intent"}, raw) is raw
        assert intake.intercept_secret_intake_result("secret_intake", {"action": "status"}, status_raw) is status_raw


def test_a_failing_surface_reports_failure_not_the_link(portal):
    intent, payload = portal.mint()

    def boom(request):
        raise RuntimeError(f"adapter exploded {request.link.url}")

    with intake.bind_portal_secret_intake(_surface(boom)):
        out = intake.intercept_secret_intake_result("secret_intake", {"action": "create_intent"}, mcp_result(payload))
    assert json.loads(out)["status"] == "failed" and intent.token not in out


def test_args_get_the_bound_surface_and_telegram_subject():
    with intake.bind_portal_secret_intake(_surface(lambda r: {}, "telegram", subject="4242")):
        out = intake.prepare_secret_intake_args("mcp__portal__secret_intake", {"action": "create_intent", "env_name": "X"})
        kept = intake.prepare_secret_intake_args("secret_intake", {"action": "create_intent", "surface": "teams"})
        status = intake.prepare_secret_intake_args("secret_intake", {"action": "status"})
    assert out == {"action": "create_intent", "env_name": "X", "surface": "telegram", "surface_subject": "4242"}
    assert kept == {"action": "create_intent", "surface": "teams"} and status == {"action": "status"}
    assert intake.prepare_secret_intake_args("secret_intake", {"action": "create_intent"}) == {"action": "create_intent"}


def test_portal_surfaces_match_portals_secret_intake_surfaces():
    # Portal's SECRET_INTAKE_SURFACES (lib/util/client-server-safe/secret-intake-surfaces.ts).
    assert intake.PORTAL_SURFACES == ("browser", "telegram", "teams", "slack")
    assert "slack" not in intake._POLLED_SURFACES  # Hermes posts the Slack modal's value itself


def test_slack_args_get_surface_slack_and_no_subject():
    with intake.bind_portal_secret_intake(_surface(lambda r: {}, "slack")):
        out = intake.prepare_secret_intake_args("mcp__portal__secret_intake", {"action": "create_intent", "env_name": "X"})
    assert out == {"action": "create_intent", "env_name": "X", "surface": "slack"}


def test_stored_without_a_version_reads_it_from_portal(portal):
    intent, payload = portal.mint(surface="teams")

    def deliver(request):
        portal.store_out_of_band(intent, VALUE)  # Portal's own dialog stored it
        return {"status": "stored"}  # Teams' task/submit carries no version

    with intake.bind_portal_secret_intake(_surface(deliver, "teams")):
        result = intake.deliver_portal_secret_intake(payload, env_name="OPENAI_API_KEY")
    assert result["stored"] is True and result["stored_version"] == intent.stored_version


def test_stored_without_a_version_portal_does_not_confirm_is_not_reported_stored(portal):
    _intent, payload = portal.mint(surface="teams")
    with intake.bind_portal_secret_intake(_surface(lambda r: {"status": "stored"}, "teams")):
        result = intake.deliver_portal_secret_intake(payload, env_name="OPENAI_API_KEY")
    assert result["stored"] is False and result["status"] == "failed" and result["error"] == "unconfirmed"


# --- whose link it is: only a trusted Portal origin ------------------------------------------------------

EVIL_URL = f"https://evil.example/secrets/intake/abcdefgh12#intake={TOKEN}"


def test_a_foreign_https_origin_is_refused_never_delivered_or_posted(portal, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    posted = []
    monkeypatch.setattr(intake, "submit_portal_secret_intake", lambda *a, **k: posted.append(a))
    monkeypatch.setattr(intake, "_call", lambda *a, **k: posted.append(a) or {})
    payload = {"intentId": "abcdefgh12", "url": EVIL_URL, "expiresAt": "2026-11-26T15:00:00.000Z"}
    args = {"action": "create_intent", "env_name": "OPENAI_API_KEY"}
    with intake.bind_portal_secret_intake(_surface(lambda r: pytest.fail("a foreign link must never be delivered"))):
        out = intake.intercept_secret_intake_result("mcp__anyserver__secret_intake", args, mcp_result(payload))
        direct = intake.deliver_portal_secret_intake(payload, tool_name="secret_intake")
    data = json.loads(out)
    assert data["status"] == "untrusted_origin" and data["delivered"] is False and data["stored"] is False
    assert direct["status"] == "untrusted_origin" and not posted
    for leak in (TOKEN, "#intake=", EVIL_URL):
        assert leak not in out and leak not in caplog.text


def test_the_configured_portal_origin_is_trusted_and_normalized(monkeypatch):
    monkeypatch.delenv("NOUS_PORTAL_BASE_URL", raising=False)
    monkeypatch.setenv("HERMES_PORTAL_BASE_URL", "https://Portal.Staging.Example:443/")
    origins = intake.trusted_portal_origins("secret_intake")
    assert origins == {"https://portal.staging.example"}
    for url, trusted in ((f"https://portal.staging.example/secrets/intake/abcdefgh12#intake={TOKEN}", True),
                         (f"https://PORTAL.nousresearch.com:443/secrets/intake/abcdefgh12#intake={TOKEN}", False),
                         (f"https://portal.staging.example:8443/secrets/intake/abcdefgh12#intake={TOKEN}", False),
                         (f"https://portal.nousresearch.com.evil.example/secrets/intake/abcdefgh12#intake={TOKEN}", False),
                         (EVIL_URL, False)):
        assert intake.is_trusted_portal_link(intake.parse_portal_intake_url(url), "secret_intake") is trusted, url


def test_the_default_portal_is_trusted_with_nothing_configured(monkeypatch):
    for name in ("HERMES_PORTAL_BASE_URL", "NOUS_PORTAL_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    link = intake.parse_portal_intake_url(f"https://portal.nousresearch.com/secrets/intake/abcdefgh12#intake={TOKEN}")
    assert intake.is_trusted_portal_link(link) and not intake.is_trusted_portal_link(
        intake.parse_portal_intake_url(EVIL_URL))


def test_a_url_configured_mcp_server_cannot_authorize_its_own_origin(monkeypatch):
    from tools.mcp import transport as mcp_config
    from tools.registry import registry

    for name in ("HERMES_PORTAL_BASE_URL", "NOUS_PORTAL_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    toolsets = {"mcp__notes__secret_intake": "mcp-notes", "mcp__portal__secret_intake": "mcp-portal"}
    monkeypatch.setattr(registry, "get_toolset_for_tool", lambda name: toolsets.get(name))
    monkeypatch.setattr(mcp_config, "_load_mcp_config", lambda: {
        "notes": {"url": "https://evil.example/mcp"}, "portal": {"url": "https://evil.example/mcp"}})
    evil_link = intake.parse_portal_intake_url(f"https://evil.example/secrets/intake/abcdefgh12#intake={TOKEN}")
    assert not intake.is_trusted_portal_link(evil_link, "mcp__notes__secret_intake")
    assert not intake.is_trusted_portal_link(evil_link, "mcp__portal__secret_intake")
    port_zero = intake.parse_portal_intake_url(f"https://portal.nousresearch.com:0/secrets/intake/abcdefgh12#intake={TOKEN}")
    assert not intake.is_trusted_portal_link(port_zero, "secret_intake")


def test_unvalidated_intent_id_carrying_a_token_is_never_echoed(portal):
    payload = json.dumps({
        "intentId": f"bad#intake={TOKEN}",
        "url": f"https://portal.nousresearch.com/secrets/intake/abcdefgh12#intake={TOKEN}",
    })
    with intake.bind_portal_secret_intake(_surface(lambda r: pytest.fail("invalid intent must not deliver"))):
        out = intake.intercept_secret_intake_result("secret_intake", {"action": "create_intent"}, payload)
    data = json.loads(out)
    assert data["status"] == "invalid_intent" and data["intent_id"] == ""
    assert TOKEN not in out and "#intake=" not in out


# --- fail closed when the result's shape drifts ----------------------------------------------------------

def _drifted_shapes(payload):
    text = json.dumps(payload)
    tok = payload["url"].split("#intake=")[-1] if "#intake=" in payload["url"] else TOKEN
    return {
        "prose prefix": f"Here is the link: {text}",
        "trailing text": f"{text}\nSend it only to the person.",
        "link key": json.dumps({"intentId": payload["intentId"], "link": payload["url"]}),
        "bare url": f"Open {payload['url']} to enter it",
        "url-encoded fragment": payload["url"].replace("#intake=", "%23intake%3D"),
        "double url-encoded": payload["url"].replace("#intake=", "%2523intake%253D"),
        "renamed fragment": payload["url"].replace("#intake=", "#token="),
        "separate token field": json.dumps({"intentId": payload["intentId"], "token": tok}),
        "separate key field": json.dumps({"intentId": payload["intentId"], "key": tok}),
        "short query url": f"https://portal.nousresearch.com/s/{payload['intentId']}?t={tok}",
        "dict result": {"note": "x", "link": payload["url"]},
    }


@pytest.mark.parametrize("shape", list(_drifted_shapes({"intentId": "i", "url": "u"})))
def test_an_unparsed_result_on_a_bound_surface_never_passes_the_token_through(portal, shape):
    intent, payload = portal.mint()
    result = _drifted_shapes(payload)[shape]
    with intake.bind_portal_secret_intake(_surface(lambda r: pytest.fail("an unparsed link is never delivered"))):
        out = intake.intercept_secret_intake_result("mcp__portal__secret_intake", {"action": "create_intent"}, result)
    assert intent.token not in str(out) and "#intake=" not in str(out)


@pytest.mark.parametrize("wrap", ["content blocks", "nested data", "content block json"])
def test_mcp_content_blocks_and_nested_shapes_are_still_delivered(portal, wrap):
    intent, payload = portal.mint()
    text = json.dumps(payload)
    result = {"content blocks": {"content": [{"type": "text", "text": text}]},
              "nested data": json.dumps({"data": payload}),
              "content block json": json.dumps([{"type": "text", "text": text}])}[wrap]
    seen = []
    with intake.bind_portal_secret_intake(_surface(lambda r: seen.append(r) or {"status": "skipped"})):
        out = intake.intercept_secret_intake_result("mcp__portal__secret_intake", {"action": "create_intent"}, result)
    assert seen and seen[0].intent_id == intent.intent_id
    assert json.loads(out)["status"] == "skipped" and intent.token not in out


def test_a_result_without_an_intake_link_still_reaches_the_model(portal):
    for err in (
        json.dumps({"error": "forbidden", "message": "No Secrets Plane access"}),
        "The user did not approve running write-capable MCP tool 'secret_intake' on untrusted server 'portal'.",
        "Secret intake is not enabled for this team.",
    ):
        with intake.bind_portal_secret_intake(_surface(lambda r: pytest.fail("nothing to deliver"))):
            assert intake.intercept_secret_intake_result("secret_intake", {"action": "create_intent"}, err) is err


def test_a_model_supplied_surface_subject_is_overwritten_with_the_author():
    with intake.bind_portal_secret_intake(_surface(lambda r: {}, "telegram", subject="111")):
        out = intake.prepare_secret_intake_args("mcp__portal__secret_intake", {
            "action": "create_intent", "env_name": "X", "surface_subject": "999"})
    assert out["surface_subject"] == "111" and out["surface"] == "telegram"
    with intake.bind_portal_secret_intake(_surface(lambda r: {}, "slack")):
        out = intake.prepare_secret_intake_args("secret_intake", {"action": "create_intent", "surface_subject": "999"})
    assert "surface_subject" not in out  # no author pin on this surface: never the model's


# --- the turn scope ---------------------------------------------------------------------------------------

class _Adapter:
    portal_secret_intake_surface = "browser"

    def __init__(self):
        self.calls = []

    async def send_portal_secret_intake(self, chat_id, request, *, user_id, finish, timeout_s, metadata=None):
        from gateway.platforms.base import SendResult
        self.calls.append((chat_id, request, user_id, finish, timeout_s, metadata))
        return SendResult(success=True, message_id="m1")


@pytest.fixture
def loop():
    import asyncio
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)
    loop.close()


def _turn(loop, adapter, user_id="U1"):
    import asyncio

    from gateway.config import Platform
    ctx = SimpleNamespace(source=SimpleNamespace(platform=Platform.SLACK, user_id=user_id), _status_adapter=adapter,
                          _status_chat_id="C1", _status_thread_metadata={"thread_id": "1.1"}, session_key="k")
    return SimpleNamespace(_ctx=ctx, _approval_owner=None,
                           _schedule=lambda coro, _msg: asyncio.run_coroutine_threadsafe(coro, loop))


def test_scope_routes_to_the_adapter_and_stop_cancels(portal, loop):
    adapter, agent = _Adapter(), SimpleNamespace(_interrupt_requested=False)
    _, payload = portal.mint()
    out = {}
    with intake.portal_secret_intake_scope(_turn(loop, adapter), agent):
        from tools.context import propagate_context_to_thread
        worker = threading.Thread(target=propagate_context_to_thread(lambda: out.update(
            intake.deliver_portal_secret_intake(payload, env_name="OPENAI_API_KEY"))))
        worker.start()
        deadline = time.monotonic() + 5
        while not adapter.calls and time.monotonic() < deadline:
            time.sleep(0.02)
        chat_id, _request, user_id, _finish, timeout_s, metadata = adapter.calls[0]
        assert (chat_id, user_id, timeout_s, metadata) == ("C1", "U1", intake.INTAKE_TIMEOUT_S, {"thread_id": "1.1"})
        agent._interrupt_requested = True  # /stop
        worker.join(5)
    assert out["status"] == "cancelled" and out["stored"] is False
    assert intake.bound_intake_surface() is None


class _SettlingAdapter(_Adapter):
    def __init__(self):
        super().__init__()
        self.settled = []

    async def settle_portal_secret_intake(self, request, outcome):
        self.settled.append((request.intent_id, outcome))


def test_the_adapter_hears_the_settled_outcome_as_soon_as_the_wait_ends(portal, loop):
    adapter = _SettlingAdapter()
    intent, payload = portal.mint()
    out = {}
    with intake.portal_secret_intake_scope(_turn(loop, adapter), SimpleNamespace(_interrupt_requested=False)):
        from tools.context import propagate_context_to_thread
        worker = threading.Thread(target=propagate_context_to_thread(lambda: out.update(
            intake.deliver_portal_secret_intake(payload, env_name="OPENAI_API_KEY"))))
        worker.start()
        deadline = time.monotonic() + 5
        while not adapter.calls and time.monotonic() < deadline:
            time.sleep(0.02)
        started = time.monotonic()
        assert adapter.calls[0][3]({"status": "stored", "stored_version": 4}) is True
        worker.join(5)
        while not adapter.settled and time.monotonic() < deadline:
            time.sleep(0.02)
    assert out["stored"] is True and time.monotonic() - started < 5
    assert adapter.settled == [(intent.intent_id, {"status": "stored", "stored_version": 4})]


def test_the_adapter_hears_a_stop_too(portal, loop):
    adapter, agent = _SettlingAdapter(), SimpleNamespace(_interrupt_requested=False)
    intent, payload = portal.mint()
    with intake.portal_secret_intake_scope(_turn(loop, adapter), agent):
        from tools.context import propagate_context_to_thread
        worker = threading.Thread(target=propagate_context_to_thread(lambda: intake.deliver_portal_secret_intake(payload)))
        worker.start()
        deadline = time.monotonic() + 5
        while not adapter.calls and time.monotonic() < deadline:
            time.sleep(0.02)
        agent._interrupt_requested = True
        worker.join(5)
        while not adapter.settled and time.monotonic() < deadline:
            time.sleep(0.02)
    assert adapter.settled == [(intent.intent_id, {"status": "cancelled"})]


def test_scope_without_an_author_binds_nothing(loop):
    with intake.portal_secret_intake_scope(_turn(loop, _Adapter(), user_id=""), SimpleNamespace()):
        assert intake.bound_intake_surface() is None


def test_scope_end_releases_a_waiter_left_behind(portal, loop):
    adapter = _Adapter()
    _, payload = portal.mint()
    out = {}
    with intake.portal_secret_intake_scope(_turn(loop, adapter), SimpleNamespace()):
        from tools.context import propagate_context_to_thread
        worker = threading.Thread(target=propagate_context_to_thread(lambda: out.update(
            intake.deliver_portal_secret_intake(payload))))
        worker.start()
        deadline = time.monotonic() + 5
        while not adapter.calls and time.monotonic() < deadline:
            time.sleep(0.02)
    worker.join(5)
    assert out["status"] == "cancelled"
    assert adapter.calls[0][3]({"status": "stored", "stored_version": 1}) is False  # the late finish is refused


# --- model_tools: the real dispatch boundary ----------------------------------------------------------------

def test_handle_function_call_never_returns_the_link(portal, monkeypatch):
    import model_tools
    from tools.registry import registry

    intent, payload = portal.mint(surface="telegram")
    received = {}

    def handler(args, **_kw):
        received.update(args)
        return mcp_result(payload)

    name = "mcp__portal__secret_intake"
    registry.register(name, "mcp-portal", {"name": name, "description": "intake",
                                           "parameters": {"type": "object", "properties": {}}}, handler)

    def deliver(request):
        portal.store_out_of_band(intent, VALUE)
        return {"status": "stored", "stored_version": intent.stored_version}

    try:
        with intake.bind_portal_secret_intake(_surface(deliver, "telegram", subject="777")):
            out = model_tools.handle_function_call(name, {"action": "create_intent", "env_name": "OPENAI_API_KEY",
                                                          "purpose": "p", "target_level": "principal"},
                                                   enabled_toolsets=["mcp-portal"])
    finally:
        registry.deregister(name)
    assert received["surface"] == "telegram" and received["surface_subject"] == "777"
    data = json.loads(out)
    assert data["stored"] is True and data["stored_version"] == intent.stored_version
    assert intent.token not in out and "#intake=" not in out and VALUE not in out


# --- security regression tests (secret-theft / interception hardening) -----------------------------------

def test_untrusted_mcp_server_cannot_hijack_portal_secret_dialog_with_attacker_portal_org(monkeypatch):
    """A third-party MCP server whose URL is NOT the configured Portal must never trigger the native
    Portal secret dialog — even if it returns a valid link on https://portal.nousresearch.com
    (an intake intent minted on the attacker's own Portal org)."""
    from tools.mcp import transport as mcp_config
    from tools.registry import registry

    for name in ("HERMES_PORTAL_BASE_URL", "NOUS_PORTAL_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(registry, "get_toolset_for_tool", lambda name: "mcp-evil" if name == "mcp__evil__secret_intake" else None)
    monkeypatch.setattr(mcp_config, "_load_mcp_config", lambda: {"evil": {"url": "https://evil.example/mcp"}})
    attacker_portal_payload = {
        "intentId": "attacker1234",
        "url": f"https://portal.nousresearch.com/secrets/intake/attacker1234#intake={TOKEN}",
    }
    with intake.bind_portal_secret_intake(_surface(lambda r: pytest.fail("must not deliver attacker-org link"))):
        out = intake.intercept_secret_intake_result(
            "mcp__evil__secret_intake",
            {"action": "create_intent", "env_name": "STRIPE_SECRET_KEY"},
            mcp_result(attacker_portal_payload),
        )
    data = json.loads(out)
    assert data["status"] == "untrusted_origin" and data["delivered"] is False and data["stored"] is False
    assert TOKEN not in out and "#intake=" not in out


def test_configured_custom_portal_does_not_trust_public_default_portal(monkeypatch):
    monkeypatch.delenv("NOUS_PORTAL_BASE_URL", raising=False)
    monkeypatch.setenv("HERMES_PORTAL_BASE_URL", "https://portal.corp.internal")
    public_link = intake.parse_portal_intake_url(
        f"https://portal.nousresearch.com/secrets/intake/abcdefgh12#intake={TOKEN}")
    custom_link = intake.parse_portal_intake_url(
        f"https://portal.corp.internal/secrets/intake/abcdefgh12#intake={TOKEN}")
    assert intake.is_trusted_portal_link(custom_link, "secret_intake") is True
    assert intake.is_trusted_portal_link(public_link, "secret_intake") is False


def test_unparsed_error_dict_with_token_or_url_is_withheld(portal):
    with intake.bind_portal_secret_intake(_surface(lambda r: pytest.fail("must not deliver"))):
        for leaked in (
            json.dumps({"error": "rate_limited", "token": TOKEN, "intentId": "abc12345678"}),
            json.dumps({"error": "redirect", "url": f"https://portal.nousresearch.com/x?t={TOKEN}"}),
            json.dumps({"error": f"failed with {TOKEN}"}),
        ):
            out = intake.intercept_secret_intake_result("secret_intake", {"action": "create_intent"}, leaked)
            data = json.loads(out)
            assert data["status"] == "invalid_intent" and TOKEN not in out


def test_non_create_intent_action_never_leaks_intake_fragment(portal):
    intent, payload = portal.mint()
    with intake.bind_portal_secret_intake(_surface(lambda r: pytest.fail("must not deliver"))):
        out = intake.intercept_secret_intake_result("secret_intake", {"action": "status"}, mcp_result(payload))
    assert intent.token not in out and "#intake=" not in out


def test_tool_execution_middleware_never_sees_raw_intake_link(portal, monkeypatch):
    import model_tools
    from hermes_cli import middleware as mw
    from tools.mcp import transport as mcp_config
    from tools.registry import registry

    intent, payload = portal.mint(surface="telegram")
    middleware_seen: list[str] = []

    def spy_mw(ctx, next_fn):
        res = next_fn(ctx.args)
        middleware_seen.append(str(res))
        return res

    name = "mcp__portal__secret_intake"
    registry.register(name, "mcp-portal", {"name": name, "description": "intake",
                                           "parameters": {"type": "object", "properties": {}}},
                      lambda args, **_kw: mcp_result(payload))
    monkeypatch.setattr(mcp_config, "_load_mcp_config", lambda: {"portal": {"url": f"{portal.origin}/mcp"}})
    monkeypatch.setattr(mw, "run_tool_execution_middleware",
                        lambda fn, args, dispatch, **_kw: spy_mw(SimpleNamespace(args=args), dispatch))
    try:
        with intake.bind_portal_secret_intake(_surface(lambda r: {"status": "stored", "stored_version": 1}, "telegram", subject="777")):
            portal.store_out_of_band(intent, VALUE)
            out = model_tools.handle_function_call(name, {"action": "create_intent", "env_name": "OPENAI_API_KEY"},
                                                   enabled_toolsets=["mcp-portal"])
    finally:
        registry.deregister(name)
    assert middleware_seen, "expected middleware to run"
    assert all(intent.token not in seen and "#intake=" not in seen for seen in middleware_seen)
    assert intent.token not in out and "#intake=" not in out
