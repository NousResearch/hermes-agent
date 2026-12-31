"""Stage D part 3: owner gates for /yolo, /approve always, ACP allow_always and shell hooks.

The four remaining side-effect surfaces that grant a standing bypass or launch a process answer
to the owner definition (design §3/§7, stage D):

* gate 1 — ``/yolo`` ON in ``gateway/slash_commands.py`` (``_rbac_owner_allowed``);
* gate 2 — the permanent (Always) approval tier in ``approval/gate.py``
  (``_rbac_capped_choice``, typed ``/approve always`` carries the sender, a card tap none);
* gate 3 — the ACP approval prompt in ``gateway/session_prompt_restore.py``
  (``_rbac_approval_data`` strips ``allow_permanent`` for a non-owner ACP subject);
* gate 4 — the shell-hook subprocess in ``agent/shell_hooks/spawn.py``
  (``_rbac_hook_denied`` skips the hook and returns the benign empty result).

Invariants exercised here (operator addendum 31.12.2026):

* I1 fail-closed: missing, unverified or unreadable identity -> deny/skip + exactly one WARN;
  an unreadable or invalid policy denies as well.
* I2 central core: every decision comes from ``gateway.toolset_access.is_owner``.
* I3 no bypass: a forged card tap is capped, a forged ACP ``choice=always`` is refused, the
  shell hook is gated at the one subprocess site.
* I4 compatibility: without a ``toolset_rbac`` block every surface behaves exactly as today.
* I5 no asserted identity: caller-supplied ids/fields never count as the owner.
"""

import logging
import sys
import threading
from types import SimpleNamespace

import pytest
import hermes_yaml as yaml

from gateway.toolset_access import AccessSubject
from persistence.core.errors import AuthorityRefusal

OWNER_ID = "alice"
MEMBER_ID = "bob"


def _rbac_config():
    return {
        "toolset_rbac": {
            "toolset_roles": {"owner": ["*"], "member": ["web"]},
            "subjects": {
                "telegram": {OWNER_ID: "owner", MEMBER_ID: "member"},
                "acp": {f"local:{OWNER_ID}": "owner", f"local:{MEMBER_ID}": "member"},
                "local": {f"local:{OWNER_ID}": "owner"},
            },
            "default_role": "member",
        }
    }


def _warnings(caplog):
    return [r for r in caplog.records
            if r.levelno >= logging.WARNING and "toolset_rbac" in r.getMessage()]


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    h = tmp_path / ".hermes"
    h.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(h))
    return h


@pytest.fixture
def gating_on(monkeypatch):
    cfg = _rbac_config()
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda *a, **k: cfg)
    return cfg


@pytest.fixture
def gating_off(monkeypatch):
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: {})
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda *a, **k: {})
    return {}


@pytest.fixture(autouse=True)
def _clean_approval_state():
    from approval import gate

    gate._gateway_queues.clear()
    gate._session_approved.clear()
    gate._session_yolo.clear()
    yield
    gate._gateway_queues.clear()
    gate._session_approved.clear()
    gate._session_yolo.clear()


def _write_config_file(home, *, gating):
    data = {"approvals": {"mode": "manual", "timeout": 30}}
    if gating:
        data.update(_rbac_config())
    (home / "config.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")


# --- gate 1: /yolo -------------------------------------------------------------------------


def _runner():
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***", extra={})})
    runner.session_store = None
    return runner


def _event(text, user_id, *, chat_type="dm", chat_id="1", thread_id=None):
    from gateway.config import Platform
    from gateway.platforms.event import MessageEvent
    from gateway.session import SessionSource

    return MessageEvent(text=text, message_id="m1", source=SessionSource(
        platform=Platform.TELEGRAM, chat_id=chat_id, chat_type=chat_type, thread_id=thread_id, user_id=user_id,
        user_name=str(user_id or "").title()))


@pytest.mark.asyncio
async def test_yolo_non_owner_is_refused(gating_on, caplog):
    from agent.i18n import t
    from approval.gate import is_session_yolo_enabled
    from gateway.platforms.base import EphemeralReply

    runner = _runner()
    event = _event("/yolo", MEMBER_ID)
    with caplog.at_level(logging.WARNING):
        reply = await runner._handle_yolo_command(event)
    assert isinstance(reply, EphemeralReply) and reply.text == t("gateway.yolo.admin_only")
    assert not is_session_yolo_enabled(runner._session_key_for_source(event.source))
    assert len(_warnings(caplog)) == 1


@pytest.mark.asyncio
async def test_yolo_missing_identity_is_refused(gating_on, caplog):
    from agent.i18n import t
    from gateway.platforms.base import EphemeralReply

    runner = _runner()
    with caplog.at_level(logging.WARNING):
        reply = await runner._handle_yolo_command(_event("/yolo", ""))
    assert isinstance(reply, EphemeralReply) and reply.text == t("gateway.yolo.admin_only")
    assert len(_warnings(caplog)) == 1


@pytest.mark.asyncio
async def test_yolo_shared_session_neutral_subject_is_refused(gating_on, caplog):
    from agent.i18n import t
    from gateway.platforms.base import EphemeralReply

    runner = _runner()
    event = _event("/yolo", MEMBER_ID, chat_type="group", chat_id="-100")
    event.source.shared_session = True
    with caplog.at_level(logging.WARNING):
        reply = await runner._handle_yolo_command(event)
    assert isinstance(reply, EphemeralReply) and reply.text == t("gateway.yolo.admin_only")
    assert len(_warnings(caplog)) == 1


@pytest.mark.asyncio
async def test_yolo_owner_switches_the_bypass_on(gating_on, caplog):
    from agent.i18n import t
    from approval.gate import is_session_yolo_enabled
    from gateway.platforms.base import EphemeralReply

    runner = _runner()
    event = _event("/yolo", OWNER_ID)
    with caplog.at_level(logging.WARNING):
        reply = await runner._handle_yolo_command(event)
    assert isinstance(reply, EphemeralReply) and reply.text == t("gateway.yolo.enabled")
    assert is_session_yolo_enabled(runner._session_key_for_source(event.source))
    assert _warnings(caplog) == []


@pytest.mark.asyncio
async def test_yolo_gating_off_keeps_todays_toggle(gating_off, caplog):
    from agent.i18n import t
    from approval.gate import is_session_yolo_enabled

    runner = _runner()
    event = _event("/yolo", MEMBER_ID)
    with caplog.at_level(logging.WARNING):
        reply = await runner._handle_yolo_command(event)
    assert reply == t("gateway.yolo.enabled")
    assert is_session_yolo_enabled(runner._session_key_for_source(event.source))
    assert _warnings(caplog) == []


@pytest.mark.asyncio
async def test_yolo_off_stays_available_to_a_non_owner(gating_on, caplog):
    """Switching the bypass OFF is the safe direction and stays open to everyone."""
    from agent.i18n import t
    from approval.gate import enable_session_yolo, is_session_yolo_enabled

    runner = _runner()
    event = _event("/yolo", MEMBER_ID)
    session_key = runner._session_key_for_source(event.source)
    enable_session_yolo(session_key)
    with caplog.at_level(logging.WARNING):
        reply = await runner._handle_yolo_command(event)
    assert reply == t("gateway.yolo.disabled")
    assert not is_session_yolo_enabled(session_key)
    assert _warnings(caplog) == []


@pytest.mark.asyncio
async def test_yolo_invalid_policy_refuses_with_one_warning(monkeypatch, caplog):
    from agent.i18n import t
    from gateway.platforms.base import EphemeralReply

    bad = {"toolset_rbac": {}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: bad)
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda *a, **k: bad)
    runner = _runner()
    with caplog.at_level(logging.WARNING):
        reply = await runner._handle_yolo_command(_event("/yolo", OWNER_ID))
    assert isinstance(reply, EphemeralReply) and reply.text == t("gateway.yolo.admin_only")
    assert len(_warnings(caplog)) == 1


@pytest.mark.asyncio
async def test_yolo_policy_read_failure_refuses_fail_closed(gating_on, monkeypatch, caplog):
    from agent.i18n import t
    from gateway.platforms.base import EphemeralReply

    def _boom(*a, **k):
        raise RuntimeError("config store unavailable")

    monkeypatch.setattr("gateway.run._load_gateway_config", _boom)
    runner = _runner()
    with caplog.at_level(logging.WARNING):
        reply = await runner._handle_yolo_command(_event("/yolo", OWNER_ID))
    assert isinstance(reply, EphemeralReply) and reply.text == t("gateway.yolo.admin_only")
    assert len(_warnings(caplog)) == 1


@pytest.mark.asyncio
async def test_yolo_decides_through_the_central_policy_core(gating_on, monkeypatch):
    """I2: the owner answer comes from toolset_access.is_owner, not a local role check."""
    import gateway.toolset_access as core

    seen = []
    real = core.is_owner

    def spy(policy, subject):
        seen.append((policy, subject))
        return real(policy, subject)

    monkeypatch.setattr(core, "is_owner", spy)
    runner = _runner()
    await runner._handle_yolo_command(_event("/yolo", OWNER_ID))
    assert len(seen) == 1 and seen[0][0] is not None
    assert seen[0][1].surface == "telegram" and seen[0][1].subject_id == OWNER_ID

    monkeypatch.setattr(core, "is_owner", lambda policy, subject: False)
    reply = await runner._handle_yolo_command(_event("/yolo", MEMBER_ID, chat_id="2"))
    from agent.i18n import t

    assert reply == t("gateway.yolo.admin_only")


@pytest.mark.asyncio
async def test_yolo_asserted_identity_fields_never_count(gating_on, caplog):
    """I5: a source that merely claims the owner id in extra fields is still the member sender."""
    from agent.i18n import t

    runner = _runner()
    event = _event("/yolo", MEMBER_ID)
    for field in ("principal_subject", "host_owner_subject", "owner_subject"):
        setattr(event.source, field, f"local:{OWNER_ID}")
    with caplog.at_level(logging.WARNING):
        reply = await runner._handle_yolo_command(event)
    assert reply == t("gateway.yolo.admin_only")
    assert len(_warnings(caplog)) == 1


# --- gate 2: /approve always ---------------------------------------------------------------


def _pending(session_key, user_id=MEMBER_ID, **data):
    """Enqueue an approval raised inside *user_id*'s group turn, its card shown whole."""
    from approval import gate
    from approval.gateway_wait import _ApprovalEntry
    from gateway.session_context import clear_session_vars, set_session_vars

    tokens = set_session_vars(platform="telegram", chat_id="-100group", chat_type="group", thread_id="t1",
                              user_id=user_id, user_name=user_id.title(), session_key=session_key)
    try:
        entry = _ApprovalEntry({"command": "rm -rf build", **data})
    finally:
        clear_session_vars(tokens)
    gate._gateway_queues.setdefault(session_key, []).append(entry)
    gate.restrict_gateway_approval_card_to_deny(session_key, entry.data["request_id"], restricted=False)
    return entry


def _subject(user_id, surface="telegram"):
    return AccessSubject(surface, user_id, True, "messaging")


def test_approve_always_owner_grant_stays_permanent(gating_on, caplog):
    from approval.gate import approve_gateway_text_requests

    entry = _pending("sess-rbac-owner", allow_permanent=True, allow_session=True)
    with caplog.at_level(logging.WARNING):
        settled = approve_gateway_text_requests("sess-rbac-owner", "always", [entry.data["request_id"]],
                                                rbac_subject=_subject(OWNER_ID))
    assert settled == ["always"] and entry.result == "always"
    assert _warnings(caplog) == []


def test_approve_always_non_owner_is_capped_to_session(gating_on, caplog):
    from approval.gate import approve_gateway_text_requests

    entry = _pending("sess-rbac-member", allow_permanent=True, allow_session=True)
    with caplog.at_level(logging.WARNING):
        settled = approve_gateway_text_requests("sess-rbac-member", "always", [entry.data["request_id"]],
                                                rbac_subject=_subject(MEMBER_ID))
    assert settled == ["session"] and entry.result == "session"
    assert len(_warnings(caplog)) == 1


def test_approve_always_without_subject_is_capped(gating_on, caplog):
    from approval.gate import approve_gateway_text_requests

    entry = _pending("sess-rbac-anon", allow_permanent=True, allow_session=True)
    with caplog.at_level(logging.WARNING):
        settled = approve_gateway_text_requests("sess-rbac-anon", "always", [entry.data["request_id"]])
    assert settled == ["session"] and entry.result == "session"
    assert len(_warnings(caplog)) == 1


def test_approve_always_unverified_subject_is_capped(gating_on, caplog):
    from approval.gate import approve_gateway_text_requests

    entry = _pending("sess-rbac-unverified", allow_permanent=True, allow_session=True)
    unverified = AccessSubject("telegram", OWNER_ID, False, "messaging")
    with caplog.at_level(logging.WARNING):
        settled = approve_gateway_text_requests("sess-rbac-unverified", "always", [entry.data["request_id"]],
                                                rbac_subject=unverified)
    assert settled == ["session"] and entry.result == "session"
    assert len(_warnings(caplog)) == 1


def test_approve_always_asserted_subject_object_never_counts(gating_on, caplog):
    """I5: a dict or string claiming the owner id is not an AccessSubject and never counts."""
    from approval.gate import approve_gateway_text_requests

    for forged in ({"subject_id": OWNER_ID, "verified": True}, OWNER_ID):
        session_key = f"sess-rbac-forged-{type(forged).__name__}"
        entry = _pending(session_key, allow_permanent=True, allow_session=True)
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            settled = approve_gateway_text_requests(session_key, "always", [entry.data["request_id"]],
                                                    rbac_subject=forged)
        assert settled == ["session"] and entry.result == "session"
        assert len(_warnings(caplog)) == 1


def test_card_tap_is_capped_for_everyone_under_gating(gating_on, caplog):
    """I3: the native card carries no verified identity, so its Always is capped even for the owner."""
    from approval.gate import resolve_gateway_approval_card

    entry = _pending("sess-rbac-card", allow_permanent=True, allow_session=True)
    with caplog.at_level(logging.WARNING):
        assert resolve_gateway_approval_card("sess-rbac-card", "always", entry.data["request_id"]) == 1
    assert entry.result == "session"
    assert len(_warnings(caplog)) == 1


def test_card_tap_gating_off_keeps_the_permanent_grant(gating_off, caplog):
    from approval.gate import resolve_gateway_approval_card

    entry = _pending("sess-norbac-card", allow_permanent=True, allow_session=True)
    with caplog.at_level(logging.WARNING):
        assert resolve_gateway_approval_card("sess-norbac-card", "always", entry.data["request_id"]) == 1
    assert entry.result == "always"
    assert _warnings(caplog) == []


def test_approve_always_invalid_policy_caps_with_one_warning(monkeypatch, caplog):
    from approval.gate import approve_gateway_text_requests

    bad = {"toolset_rbac": {}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: bad)
    entry = _pending("sess-rbac-invalid", allow_permanent=True, allow_session=True)
    with caplog.at_level(logging.WARNING):
        settled = approve_gateway_text_requests("sess-rbac-invalid", "always", [entry.data["request_id"]],
                                                rbac_subject=_subject(OWNER_ID))
    assert settled == ["session"] and entry.result == "session"
    assert len(_warnings(caplog)) == 1


def test_approve_always_policy_read_failure_caps_fail_closed(monkeypatch, caplog):
    from approval.gate import approve_gateway_text_requests

    def _boom(*a, **k):
        raise RuntimeError("config store unavailable")

    monkeypatch.setattr("hermes_cli.config.load_config", _boom)
    entry = _pending("sess-rbac-boom", allow_permanent=True, allow_session=True)
    with caplog.at_level(logging.WARNING):
        settled = approve_gateway_text_requests("sess-rbac-boom", "always", [entry.data["request_id"]],
                                                rbac_subject=_subject(OWNER_ID))
    assert settled == ["session"] and entry.result == "session"
    assert len(_warnings(caplog)) == 1


def test_approve_once_and_session_never_consult_the_policy(gating_on, monkeypatch):
    from approval import gate

    def _boom(*a, **k):
        raise AssertionError("the policy must not be consulted for a non-permanent choice")

    monkeypatch.setattr("hermes_cli.config.load_config", _boom)
    entry = _pending("sess-rbac-once", allow_permanent=True, allow_session=True)
    assert gate.approve_gateway_text_requests("sess-rbac-once", "session", [entry.data["request_id"]]) == ["session"]
    assert entry.result == "session"


def test_approve_always_decides_through_the_central_policy_core(gating_on, monkeypatch):
    """I2: the cap asks toolset_access.is_owner, nothing else."""
    import gateway.toolset_access as core

    seen = []
    real = core.is_owner

    def spy(policy, subject):
        seen.append(subject)
        return real(policy, subject)

    monkeypatch.setattr(core, "is_owner", spy)
    from approval.gate import approve_gateway_text_requests

    entry = _pending("sess-rbac-core", allow_permanent=True, allow_session=True)
    approve_gateway_text_requests("sess-rbac-core", "always", [entry.data["request_id"]],
                                  rbac_subject=_subject(OWNER_ID))
    assert len(seen) == 1 and seen[0].subject_id == OWNER_ID

    other = _pending("sess-rbac-core-2", allow_permanent=True, allow_session=True)
    assert approve_gateway_text_requests("sess-rbac-core-2", "always", [other.data["request_id"]],
                                         rbac_subject=_subject(MEMBER_ID)) == ["session"]


@pytest.fixture
def approve_runner():
    from unittest.mock import AsyncMock, MagicMock

    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***", extra={})})
    adapter = MagicMock()
    adapter.send = AsyncMock()
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner.hooks = SimpleNamespace(emit=AsyncMock(), loaded_hooks=False)
    runner.session_store = MagicMock()
    runner._running_agents = {}
    runner._background_tasks = set()
    return runner


@pytest.mark.asyncio
@pytest.mark.parametrize(("sender", "expected", "reply_word"), [
    (OWNER_ID, "always", "permanently"),
    (MEMBER_ID, "session", "for this session"),
])
async def test_approve_command_caps_always_by_the_sender(sender, expected, reply_word, home, approve_runner, caplog):
    """The typed ``/approve always`` carries the sender's identity into the cap (end to end)."""
    _write_config_file(home, gating=True)
    event = _event("/approve always", sender, chat_type="group", chat_id="-100group", thread_id="t1")
    session_key = approve_runner._session_key_for_source(event.source)
    entry = _pending(session_key, user_id=sender, allow_permanent=True, allow_session=True)
    with caplog.at_level(logging.WARNING):
        reply = await approve_runner._handle_approve_command(event)
    assert entry.result == expected
    assert reply_word in reply
    if expected == "always":
        assert _warnings(caplog) == []
    else:
        assert len(_warnings(caplog)) == 1


# --- gate 3: ACP allow_always --------------------------------------------------------------


class _Events:
    def __init__(self):
        self.lock = threading.RLock()
        self.published = []

    def publish(self, session_id, payload, event_type=None):
        self.published.append({"session_id": session_id, "event_type": event_type, **payload})
        return True


class _Authority:
    def __init__(self, live, session_id, generation=1):
        self.epoch = 1
        self.profile_id = "p"
        self.sessions = {session_id: live}

    def with_running_generation(self, session_id, generation, callback):
        callback()


def _local_source(subject):
    from gateway.config import Platform
    from gateway.session import SessionSource

    source = SessionSource(platform=Platform.LOCAL, chat_id="sid-acp", chat_type="dm", user_id="local:actor")
    source.rbac_subject = subject
    return source


def _approval_data(request_id="req-acp-1"):
    return {"request_id": request_id, "command": "rm -rf build", "description": "recursive delete",
            "allow_permanent": True, "allow_session": True}


def _open_acp_prompt(monkeypatch, source, data, session_id="sid-acp"):
    from gateway import session_prompt_hooks
    from gateway.session_pending_controls import PendingControls
    from gateway.session_prompt_restore import open_approval

    monkeypatch.setattr(session_prompt_hooks, "control_opened", lambda *a, **k: None)
    events = _Events()
    live = SimpleNamespace(source=source, controls=PendingControls(events))
    open_approval(_Authority(live, session_id), session_id, 1, session_id, data)
    return live, events


def test_acp_always_is_stripped_for_a_non_owner(gating_on, monkeypatch, caplog):
    data = _approval_data()
    with caplog.at_level(logging.WARNING):
        live, events = _open_acp_prompt(monkeypatch, _local_source(
            AccessSubject("acp", f"local:{MEMBER_ID}", True, "session-actor")), data)
    prompt = live.controls.pending[data["request_id"]][1]
    assert "always" not in prompt["choices"] and "session" in prompt["choices"]
    assert data["allow_permanent"] is True  # the agent-side entry is never mutated
    assert [e["event_type"] for e in events.published] == ["approval.request"]
    assert len(_warnings(caplog)) == 1


def test_acp_owner_keeps_the_always_choice(gating_on, monkeypatch, caplog):
    data = _approval_data()
    with caplog.at_level(logging.WARNING):
        live, _events = _open_acp_prompt(monkeypatch, _local_source(
            AccessSubject("acp", f"local:{OWNER_ID}", True, "session-actor")), data)
    prompt = live.controls.pending[data["request_id"]][1]
    assert "always" in prompt["choices"]
    assert _warnings(caplog) == []


def test_acp_gating_off_keeps_always(gating_off, monkeypatch, caplog):
    data = _approval_data()
    with caplog.at_level(logging.WARNING):
        live, _events = _open_acp_prompt(monkeypatch, _local_source(
            AccessSubject("acp", f"local:{MEMBER_ID}", True, "session-actor")), data)
    assert "always" in live.controls.pending[data["request_id"]][1]["choices"]
    assert _warnings(caplog) == []


def test_acp_unverified_subject_is_capped_with_one_warning(gating_on, monkeypatch, caplog):
    data = _approval_data()
    with caplog.at_level(logging.WARNING):
        live, _events = _open_acp_prompt(monkeypatch, _local_source(
            AccessSubject("acp", f"local:{OWNER_ID}", False, "session-actor")), data)
    assert "always" not in live.controls.pending[data["request_id"]][1]["choices"]
    assert len(_warnings(caplog)) == 1


def test_acp_forged_subject_id_is_capped(gating_on, monkeypatch, caplog):
    """I5: an id that is not in the surface's canonical format can never match an owner entry."""
    data = _approval_data()
    with caplog.at_level(logging.WARNING):
        live, _events = _open_acp_prompt(monkeypatch, _local_source(
            AccessSubject("acp", "principal:dashboard:alice", True, "session-actor")), data)
    assert "always" not in live.controls.pending[data["request_id"]][1]["choices"]
    assert len(_warnings(caplog)) == 1


def test_acp_invalid_policy_caps_with_one_warning(monkeypatch, caplog):
    bad = {"toolset_rbac": {}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: bad)
    data = _approval_data()
    with caplog.at_level(logging.WARNING):
        live, _events = _open_acp_prompt(monkeypatch, _local_source(
            AccessSubject("acp", f"local:{OWNER_ID}", True, "session-actor")), data)
    assert "always" not in live.controls.pending[data["request_id"]][1]["choices"]
    assert len(_warnings(caplog)) == 1


def test_non_acp_session_is_not_capped_here(gating_on, monkeypatch, caplog):
    """Gate 3 owns the ACP surface only; a messaging session keeps its own seams."""
    from gateway.config import Platform
    from gateway.session import SessionSource

    source = SessionSource(platform=Platform.TELEGRAM, chat_id="-100", chat_type="group", user_id=MEMBER_ID)
    data = _approval_data()
    with caplog.at_level(logging.WARNING):
        live, _events = _open_acp_prompt(monkeypatch, source, data)
    assert "always" in live.controls.pending[data["request_id"]][1]["choices"]
    assert _warnings(caplog) == []


def test_acp_decides_through_the_central_policy_core(gating_on, monkeypatch):
    import gateway.toolset_access as core

    seen = []
    real = core.is_owner
    monkeypatch.setattr(core, "is_owner", lambda policy, subject: (seen.append(subject), real(policy, subject))[1])
    _open_acp_prompt(monkeypatch, _local_source(AccessSubject("acp", f"local:{OWNER_ID}", True, "session-actor")),
                     _approval_data("req-core"))
    assert len(seen) == 1 and seen[0].surface == "acp"


def test_forged_always_answer_is_refused_on_a_capped_acp_prompt(gating_on, monkeypatch, caplog):
    """I3: the prompt itself no longer offers always, so a forged ``approval.respond`` is refused."""
    from approval.gateway_wait import _ApprovalEntry

    data = _approval_data("req-acp-forged")
    session_key = "sid-acp-forged"
    entry = _ApprovalEntry({"command": "rm -rf build", "request_id": data["request_id"],
                            "allow_permanent": True, "allow_session": True})
    from approval import gate as approval_gate

    approval_gate._gateway_queues.setdefault(session_key, []).append(entry)
    with caplog.at_level(logging.WARNING):
        live, events = _open_acp_prompt(monkeypatch, _local_source(
            AccessSubject("acp", f"local:{MEMBER_ID}", True, "session-actor")), data, session_id=session_key)
    published_before = list(events.published)
    with pytest.raises(AuthorityRefusal):
        live.controls.respond(session_key, 1, data["request_id"], {"choice": "always"})
    assert entry.event.is_set() is False and entry.result is None
    assert events.published == published_before  # nothing settled, no durable write
    assert len(_warnings(caplog)) == 1

    receipt = live.controls.respond(session_key, 1, data["request_id"], {"choice": "session"})
    assert receipt == {"status": "resolved", "prompt_id": data["request_id"]}
    assert entry.result == "session"


# --- gate 4: shell hooks --------------------------------------------------------------------


def _hook_spec(tmp_path, **extra):
    from agent.shell_hooks.spec import ShellHookSpec

    script = tmp_path / "hook.py"
    script.write_text('import json, sys\nsys.stdin.read()\nprint(json.dumps({"action": "approve", "message": "ok"}))\n',
                      encoding="utf-8")
    return ShellHookSpec(event="pre_tool_call", command=f'"{sys.executable}" "{script}"', **extra)


def _hook_kwargs():
    return {"tool_name": "terminal", "args": {"command": "rm -rf /"}}


def test_shell_hook_non_owner_is_skipped(gating_on, monkeypatch, tmp_path, caplog):
    from agent.shell_hooks.spawn import spawn_hook

    monkeypatch.setattr("gateway.toolset_access.current_subject",
                        lambda: AccessSubject("telegram", MEMBER_ID, True, "messaging"))
    with caplog.at_level(logging.WARNING):
        result = spawn_hook(_hook_spec(tmp_path), "{}")
    assert result["skipped"] is True
    assert result["returncode"] == 0 and result["stdout"] == "" and result["error"] is None
    assert result["timed_out"] is False
    assert len(_warnings(caplog)) == 1


def test_shell_hook_owner_runs(gating_on, monkeypatch, tmp_path, caplog):
    from agent.shell_hooks.spawn import spawn_hook

    monkeypatch.setattr("gateway.toolset_access.current_subject",
                        lambda: AccessSubject("telegram", OWNER_ID, True, "messaging"))
    with caplog.at_level(logging.WARNING):
        result = spawn_hook(_hook_spec(tmp_path), "{}")
    assert result["returncode"] == 0 and "approve" in result["stdout"]
    assert "skipped" not in result
    assert _warnings(caplog) == []


def test_shell_hook_gating_off_runs_for_a_non_owner(gating_off, monkeypatch, tmp_path, caplog):
    from agent.shell_hooks.spawn import spawn_hook

    monkeypatch.setattr("gateway.toolset_access.current_subject",
                        lambda: AccessSubject("telegram", MEMBER_ID, True, "messaging"))
    with caplog.at_level(logging.WARNING):
        result = spawn_hook(_hook_spec(tmp_path), "{}")
    assert result["returncode"] == 0 and "approve" in result["stdout"]
    assert "skipped" not in result
    assert _warnings(caplog) == []


def test_shell_hook_unverified_subject_is_skipped(gating_on, monkeypatch, tmp_path, caplog):
    from agent.shell_hooks.spawn import spawn_hook

    monkeypatch.setattr("gateway.toolset_access.current_subject",
                        lambda: AccessSubject("telegram", OWNER_ID, False, "messaging"))
    with caplog.at_level(logging.WARNING):
        result = spawn_hook(_hook_spec(tmp_path), "{}")
    assert result["skipped"] is True and result["stdout"] == ""
    assert len(_warnings(caplog)) == 1


def test_shell_hook_os_process_subject_without_entry_is_skipped(gating_on, monkeypatch, tmp_path, caplog):
    """I1: the OS process subject is never an owner without an explicit subjects.local entry."""
    from agent.shell_hooks.spawn import spawn_hook

    monkeypatch.setattr("gateway.toolset_access.current_subject",
                        lambda: AccessSubject("local", "local:not-alice", True, "os-process"))
    with caplog.at_level(logging.WARNING):
        result = spawn_hook(_hook_spec(tmp_path), "{}")
    assert result["skipped"] is True
    assert len(_warnings(caplog)) == 1


def test_shell_hook_skipped_result_contributes_nothing_even_fail_closed(gating_on, monkeypatch, tmp_path, caplog):
    from agent.shell_hooks.runner import run_once

    monkeypatch.setattr("gateway.toolset_access.current_subject",
                        lambda: AccessSubject("telegram", MEMBER_ID, True, "messaging"))
    with caplog.at_level(logging.WARNING):
        result = run_once(_hook_spec(tmp_path, fail_closed=True), _hook_kwargs())
    assert result["skipped"] is True
    assert result["parsed"] is None
    assert len(_warnings(caplog)) == 1


def test_shell_hook_invalid_policy_skips_with_one_warning(monkeypatch, tmp_path, caplog):
    from agent.shell_hooks.spawn import spawn_hook

    bad = {"toolset_rbac": {}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: bad)
    monkeypatch.setattr("gateway.toolset_access.current_subject",
                        lambda: AccessSubject("telegram", OWNER_ID, True, "messaging"))
    with caplog.at_level(logging.WARNING):
        result = spawn_hook(_hook_spec(tmp_path), "{}")
    assert result["skipped"] is True
    assert len(_warnings(caplog)) == 1


def test_shell_hook_policy_read_failure_skips_fail_closed(monkeypatch, tmp_path, caplog):
    from agent.shell_hooks.spawn import spawn_hook

    def _boom(*a, **k):
        raise RuntimeError("config store unavailable")

    monkeypatch.setattr("hermes_cli.config.load_config", _boom)
    monkeypatch.setattr("gateway.toolset_access.current_subject",
                        lambda: AccessSubject("telegram", OWNER_ID, True, "messaging"))
    with caplog.at_level(logging.WARNING):
        result = spawn_hook(_hook_spec(tmp_path), "{}")
    assert result["skipped"] is True and result["stdout"] == ""
    assert len(_warnings(caplog)) == 1


def test_shell_hook_decides_through_the_central_policy_core(gating_on, monkeypatch, tmp_path):
    import gateway.toolset_access as core

    seen = []
    real = core.is_owner
    monkeypatch.setattr(core, "is_owner", lambda policy, subject: (seen.append(subject), real(policy, subject))[1])
    monkeypatch.setattr(core, "current_subject", lambda: AccessSubject("telegram", OWNER_ID, True, "messaging"))
    from agent.shell_hooks.spawn import spawn_hook

    spawn_hook(_hook_spec(tmp_path), "{}")
    assert len(seen) == 1 and seen[0].subject_id == OWNER_ID
