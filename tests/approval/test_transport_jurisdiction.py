"""Behaviour tests for ``security.approval.transport_patterns`` jurisdiction.

Opt-in delta: when a non-builtin approval transport is selected AND a
finding's pattern key is listed in ``transport_patterns``, a smart-guardian
APPROVE no longer ends the gate — the request escalates to the selected
transport (the external authority). Smart DENY behaviour is unchanged, and an
empty/unset pattern list is stock behaviour everywhere. The guardian verdict
is stubbed (the subject is routing, not guardian judgment); detection,
presence, the gate, the transport validator and the config readers are real.
"""
import hermes_yaml as yaml
import pytest

import hermes_cli.config as hc
from approval import context as approval_context
from approval import gate as approval
from approval import prompt as approval_prompt
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

COMMAND = "rm -rf /tmp/hermes-jurisdiction-fixture"
PATTERN_KEY = "delete in root path"  # first-match key for `rm -rf /<path>`

# Captured at import time, before any fixture patches the readers.
_REAL_GET_TRANSPORT_PATTERNS = approval_context._get_transport_patterns
_REAL_GET_TRANSPORT_SNAPSHOT = approval_context._get_transport_snapshot


def _snapshot(selected="external-http", fallback=None, patterns=(PATTERN_KEY,),
              patterns_valid=True, timeout=None):
    return approval_context._TransportConfigSnapshot(
        selected, fallback, tuple(patterns), patterns_valid, timeout
    )


def _context(manager):
    return PluginContext(
        PluginManifest(name="fixture", version="1.0.0", description="fixture"),
        manager,
    )


@pytest.fixture
def smart_gate(monkeypatch):
    """Interactive smart mode with a recording guardian and a recording
    ``external-http`` transport. Yields a state dict the test steers."""
    state = {"verdict": "approve", "transport_calls": [], "guardian_calls": []}
    session_key = "test-transport-jurisdiction"
    monkeypatch.setenv("HERMES_SESSION_KEY", session_key)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    for name in (
        "HERMES_EXEC_ASK",
        "HERMES_GATEWAY_SESSION",
        "HERMES_CRON_SESSION",
        "HERMES_YOLO_MODE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "smart")
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", False)

    def guardian(command, *_args, **_kwargs):
        state["guardian_calls"].append(command)
        return state["verdict"]

    monkeypatch.setattr(approval, "_smart_verdict", guardian)

    manager = PluginManager()

    def present(request):
        state["transport_calls"].append(request)
        return request.respond(state.get("transport_choice", "once"))

    _context(manager).register_approval_transport("external-http", present)
    monkeypatch.setattr(approval_prompt, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(
        approval_context, "_get_transport_snapshot", lambda: _snapshot()
    )
    approval.clear_session(session_key)
    approval._permanent_approved.clear()
    approval._denial_tally.clear()
    yield state
    approval.clear_session(session_key)
    approval._permanent_approved.clear()
    approval._denial_tally.clear()


def test_covered_pattern_guardian_approve_escalates_to_transport(smart_gate):
    result = approval.check_all_command_guards(COMMAND, "local")

    assert smart_gate["guardian_calls"] == [COMMAND]
    assert len(smart_gate["transport_calls"]) == 1
    assert result["approved"] is True
    assert not result.get("smart_approved")  # the transport decided, not the guardian


def test_covered_pattern_transport_deny_blocks(smart_gate):
    smart_gate["transport_choice"] = "deny"
    result = approval.check_all_command_guards(COMMAND, "local")

    assert len(smart_gate["transport_calls"]) == 1
    assert result["approved"] is False


def test_uncovered_pattern_guardian_approve_stays_final(smart_gate, monkeypatch):
    monkeypatch.setattr(
        approval_context,
        "_get_transport_snapshot",
        lambda: _snapshot(patterns=("some other class",)),
    )
    result = approval.check_all_command_guards(COMMAND, "local")

    assert smart_gate["transport_calls"] == []
    assert result["approved"] is True
    assert result.get("smart_approved") is True


def test_patterns_set_but_builtin_transport_stays_final(smart_gate, monkeypatch):
    monkeypatch.setattr(
        approval_context,
        "_get_transport_snapshot",
        lambda: _snapshot(selected="builtin"),
    )
    result = approval.check_all_command_guards(COMMAND, "local")

    assert smart_gate["transport_calls"] == []
    assert result["approved"] is True
    assert result.get("smart_approved") is True


def test_default_empty_patterns_stay_stock_with_transport_selected(
    smart_gate, monkeypatch
):
    # Restore the REAL readers: against the hermetic home (no config) the
    # snapshot selects the builtin transport with no patterns, so selecting
    # a transport alone must not change smart behaviour — the fixture's
    # transport stays uncalled.
    monkeypatch.setattr(
        approval_context, "_get_transport_patterns", _REAL_GET_TRANSPORT_PATTERNS
    )
    monkeypatch.setattr(
        approval_context, "_get_transport_snapshot", _REAL_GET_TRANSPORT_SNAPSHOT
    )
    assert approval_context._get_transport_patterns() == []

    result = approval.check_all_command_guards(COMMAND, "local")

    assert smart_gate["transport_calls"] == []
    assert result["approved"] is True
    assert result.get("smart_approved") is True


def test_guardian_deny_escalates_to_transport_as_one_shot_override(smart_gate):
    smart_gate["verdict"] = "deny"
    result = approval.check_all_command_guards(COMMAND, "local")

    assert len(smart_gate["transport_calls"]) == 1
    request = smart_gate["transport_calls"][0]
    # The owner override is one-shot only: no session/permanent choices.
    assert request.allowed_choices == ("once", "deny")
    assert result["approved"] is True  # transport said "once"


def test_guardian_deny_transport_deny_blocks(smart_gate):
    smart_gate["verdict"] = "deny"
    smart_gate["transport_choice"] = "deny"
    result = approval.check_all_command_guards(COMMAND, "local")

    assert len(smart_gate["transport_calls"]) == 1
    assert result["approved"] is False


def test_covered_pattern_transport_request_is_one_shot_only(smart_gate):
    # Under jurisdiction the external authority answers for THIS operation:
    # session/always choices are not offered, because the host would persist
    # them and reuse them later with the authority out of the loop.
    result = approval.check_all_command_guards(COMMAND, "local")

    assert len(smart_gate["transport_calls"]) == 1
    request = smart_gate["transport_calls"][0]
    assert request.allowed_choices == ("once", "deny")
    assert result["approved"] is True


def test_covered_pattern_persistent_choice_is_refused(smart_gate):
    smart_gate["transport_choice"] = "always"
    result = approval.check_all_command_guards(COMMAND, "local")

    assert len(smart_gate["transport_calls"]) == 1
    assert result["approved"] is False


# --- Config readers through the real loader ---------------------------------


@pytest.fixture
def config_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    hc._LOAD_CONFIG_CACHE.clear()
    yield home
    hc._LOAD_CONFIG_CACHE.clear()


def _write_config(home, text):
    (home / "config.yaml").write_text(text)
    hc._LOAD_CONFIG_CACHE.clear()


def test_readers_parse_transport_patterns_and_timeout(config_home):
    _write_config(
        config_home,
        "security:\n  approval:\n    transport: external-http\n"
        "    transport_patterns: ['Delete In Root Path', ' recursive delete ']\n"
        "    transport_timeout: 1800\n",
    )
    assert approval_context._get_transport_patterns() == [
        "delete in root path",
        "recursive delete",
    ]
    assert approval_context._get_transport_timeout() == 1800
    assert approval_context._transport_has_jurisdiction([PATTERN_KEY]) is True
    assert approval_context._transport_has_jurisdiction(["unrelated"]) is False


def test_jurisdiction_requires_non_builtin_transport(config_home):
    _write_config(
        config_home,
        "security:\n  approval:\n    transport: builtin\n"
        f"    transport_patterns: ['{PATTERN_KEY}']\n",
    )
    assert approval_context._transport_has_jurisdiction([PATTERN_KEY]) is False


def test_timeout_reader_rejects_invalid_values(config_home):
    _write_config(
        config_home,
        "security:\n  approval:\n    transport_timeout: 'soon'\n",
    )
    assert approval_context._get_transport_timeout() is None
    _write_config(
        config_home,
        "security:\n  approval:\n    transport_timeout: 0\n",
    )
    assert approval_context._get_transport_timeout() is None


def test_transport_timeout_extends_the_transport_deadline(config_home, monkeypatch):
    _write_config(
        config_home,
        "approvals:\n  timeout: 60\n"
        "security:\n  approval:\n    transport: external-http\n"
        "    transport_timeout: 1800\n",
    )
    seen = []
    manager = PluginManager()
    _context(manager).register_approval_transport(
        "external-http",
        lambda request: seen.append(request) or request.respond("once"),
    )
    monkeypatch.setattr(approval_prompt, "get_plugin_manager", lambda: manager)

    result = approval_prompt._present_with_selected_transport(
        command=COMMAND,
        description="recursive delete",
        pattern_key=PATTERN_KEY,
        pattern_keys=[PATTERN_KEY],
        session_key="session-a",
        surface="cli",
        allow_session=True,
        allow_permanent=True,
    )

    assert result["choice"] == "once"
    assert seen[0].timeout_seconds == 1800


def test_without_transport_timeout_the_approval_timeout_governs(
    config_home, monkeypatch
):
    _write_config(
        config_home,
        "approvals:\n  timeout: 60\n"
        "security:\n  approval:\n    transport: external-http\n",
    )
    seen = []
    manager = PluginManager()
    _context(manager).register_approval_transport(
        "external-http",
        lambda request: seen.append(request) or request.respond("once"),
    )
    monkeypatch.setattr(approval_prompt, "get_plugin_manager", lambda: manager)

    result = approval_prompt._present_with_selected_transport(
        command=COMMAND,
        description="recursive delete",
        pattern_key=PATTERN_KEY,
        pattern_keys=[PATTERN_KEY],
        session_key="session-a",
        surface="cli",
        allow_session=True,
        allow_permanent=True,
    )

    assert result["choice"] == "once"
    assert seen[0].timeout_seconds == 60


def test_transport_decision_carries_decided_by_vocabulary(config_home, monkeypatch):
    _write_config(
        config_home,
        "security:\n  approval:\n    transport: external-http\n",
    )
    manager = PluginManager()
    _context(manager).register_approval_transport(
        "external-http", lambda request: request.respond("once")
    )
    monkeypatch.setattr(approval_prompt, "get_plugin_manager", lambda: manager)

    import hermes_cli.lifecycle

    fired = []
    monkeypatch.setattr(
        hermes_cli.lifecycle,
        "invoke_hook",
        lambda hook_name, **kwargs: fired.append((hook_name, kwargs)),
    )

    result = approval_prompt._present_with_selected_transport(
        command=COMMAND,
        description="recursive delete",
        pattern_key=PATTERN_KEY,
        pattern_keys=[PATTERN_KEY],
        session_key="session-a",
        surface="cli",
        allow_session=True,
        allow_permanent=True,
    )

    assert result["choice"] == "once"
    post = [kwargs for name, kwargs in fired if name == "post_approval_response"]
    assert len(post) == 1
    assert post[0]["choice"] == "once"
    assert post[0]["decided_by"] == "transport:external-http"


# --- Configuration failures (a malformed section is not "unset") ------------
#
# Three cases are distinct: a section that cannot be READ, a section whose
# transport_patterns are MALFORMED, and an intentionally EMPTY pattern list.
# The first two are configuration failures: the gate refuses before any
# dispatch. The third is the default and changes nothing.


def test_malformed_patterns_are_a_config_failure_not_jurisdiction(config_home):
    _write_config(
        config_home,
        "security:\n  approval:\n    transport: external-http\n"
        "    transport_patterns:\n      delete in root path: true\n",
    )
    # A mapping is not a list of pattern keys: the operator's routing intent
    # cannot be recovered from it. That is a configuration failure — NOT
    # jurisdiction over everything: routing every class to the transport
    # would let a healthy transport approve under a configuration nobody
    # intended, so the gate refuses on the failure itself (see the
    # gate-level tests below) and jurisdiction answers False.
    assert approval_context._get_transport_patterns() == []
    failure = approval_context._transport_config_failure()
    assert failure is not None and "malformed" in failure
    assert approval_context._transport_has_jurisdiction([PATTERN_KEY]) is False
    assert approval_context._transport_has_jurisdiction(["unrelated"]) is False


def test_unreadable_config_is_a_config_failure(config_home, monkeypatch):
    def _boom():
        raise RuntimeError("config unreadable")

    monkeypatch.setattr(hc, "load_config_readonly", _boom)
    assert approval_context._get_approval_transport_config() == (
        "config-error",
        None,
    )
    failure = approval_context._transport_config_failure()
    assert failure is not None and "could not be read" in failure
    assert approval_context._transport_has_jurisdiction([PATTERN_KEY]) is False


def test_intentional_empty_patterns_are_not_a_config_failure(config_home):
    _write_config(
        config_home,
        "security:\n  approval:\n    transport: external-http\n"
        "    transport_patterns: []\n",
    )
    # The operator selected a transport and routed nothing to it: the
    # guardian keeps the last word, exactly as stock. No failure, no
    # jurisdiction.
    assert approval_context._transport_config_failure() is None
    assert approval_context._transport_has_jurisdiction([PATTERN_KEY]) is False


def test_malformed_patterns_are_inert_under_the_builtin_transport(config_home):
    _write_config(
        config_home,
        "security:\n  approval:\n    transport: builtin\n"
        "    transport_patterns:\n      delete in root path: true\n",
    )
    # Nothing was delegated to an external authority, so a malformed
    # patterns value misroutes nothing: no failure, stock behaviour.
    assert approval_context._transport_config_failure() is None
    assert approval_context._transport_has_jurisdiction([PATTERN_KEY]) is False


# --- Gate-level configuration failure: the refusal is the gate's own result --
#
# The reader tests above stop at the predicates. The tests below drive the
# real gate (real config readers, real detection, stubbed guardian only)
# with a transport stub that WOULD approve, so the refusal is observed
# where it matters: the gate's result, with the transport never called.
# Post-deadline invalidation of a transport decision is NOT re-tested here —
# it is covered by the host's existing
# tests/hermes_cli/test_approval_transport.py::
# test_host_rejects_decision_completed_after_deadline.


def _gate_rig(monkeypatch, present):
    """Interactive smart-mode gate rig over the real config readers.

    Only the guardian verdict (stubbed to APPROVE) and the transport's
    answer are fake; config, detection, the snapshot, the gate and the
    transport validator are real. Yields the recorded transport requests.
    """
    session_key = "test-transport-jurisdiction-gate-level"
    monkeypatch.setenv("HERMES_SESSION_KEY", session_key)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    for name in (
        "HERMES_EXEC_ASK",
        "HERMES_GATEWAY_SESSION",
        "HERMES_CRON_SESSION",
        "HERMES_YOLO_MODE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "smart")
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval, "_smart_verdict", lambda *_a, **_k: "approve")
    calls = []

    def recording_present(request):
        calls.append(request)
        return present(request)

    manager = PluginManager()
    _context(manager).register_approval_transport("external-http", recording_present)
    monkeypatch.setattr(approval_prompt, "get_plugin_manager", lambda: manager)
    approval.clear_session(session_key)
    approval._permanent_approved.clear()
    approval._denial_tally.clear()
    return calls, session_key


def _run_gate(session_key):
    try:
        return approval.check_all_command_guards(COMMAND, "local")
    finally:
        approval.clear_session(session_key)
        approval._permanent_approved.clear()
        approval._denial_tally.clear()


def test_malformed_patterns_refuse_at_the_gate(config_home, monkeypatch):
    _write_config(
        config_home,
        "security:\n  approval:\n    transport: external-http\n"
        "    transport_fallback: builtin\n"
        "    transport_patterns:\n      delete in root path: true\n",
    )
    # The transport stub WOULD approve ("once") and a builtin fallback is
    # configured: under the old semantics the malformed list routed the
    # class to that transport and its approval stood. A configuration
    # failure refuses BEFORE any dispatch — neither the transport nor the
    # fallback surface is consulted, and the guardian's APPROVE (stubbed
    # to approve in the rig) does not stand either.
    calls, session_key = _gate_rig(
        monkeypatch, lambda request: request.respond("once")
    )
    result = _run_gate(session_key)

    assert calls == []
    assert result["approved"] is False
    assert result.get("outcome") == "transport_config_error"
    assert not result.get("smart_approved")


def test_unreadable_config_refuses_at_the_gate(config_home, monkeypatch):
    def _boom():
        raise RuntimeError("config unreadable")

    monkeypatch.setattr(hc, "load_config_readonly", _boom)
    calls, session_key = _gate_rig(
        monkeypatch, lambda request: request.respond("once")
    )
    result = _run_gate(session_key)

    # The registered transport is never invoked, and the guardian's
    # APPROVE — which would have been final over a merely-unset section —
    # is refused as the configuration failure it is.
    assert calls == []
    assert result["approved"] is False
    assert result.get("outcome") == "transport_config_error"
    assert not result.get("smart_approved")


def test_config_failure_attempt_never_reaches_the_transport(config_home, monkeypatch):
    """Dispatch-level guard, behind the gate's own refusal: even called
    directly, a malformed section with an explicit builtin fallback
    configured produces a config_error attempt with NO fallback and never
    invokes the registered (approving) transport."""
    _write_config(
        config_home,
        "security:\n  approval:\n    transport: external-http\n"
        "    transport_fallback: builtin\n"
        "    transport_patterns:\n      delete in root path: true\n",
    )
    calls = []
    manager = PluginManager()

    def present(request):
        calls.append(request)
        return request.respond("once")

    _context(manager).register_approval_transport("external-http", present)
    monkeypatch.setattr(approval_prompt, "get_plugin_manager", lambda: manager)

    attempt = approval_prompt._present_with_selected_transport(
        command=COMMAND,
        description="recursive delete",
        pattern_key=PATTERN_KEY,
        pattern_keys=[PATTERN_KEY],
        session_key="session-a",
        surface="cli",
        allow_session=True,
        allow_permanent=True,
    )

    assert calls == []
    assert attempt["failure"] == "config_error"
    assert attempt["fallback"] is None  # no fallback surface may run either
    _choice, denied = approval_prompt._transport_choice(
        attempt, pattern_key=PATTERN_KEY, description="recursive delete"
    )
    assert denied is not None and denied["approved"] is False


def test_transport_failure_payload_separates_failure_from_decider(
    config_home, monkeypatch
):
    _write_config(
        config_home,
        "security:\n  approval:\n    transport: external-http\n",
    )
    manager = PluginManager()

    def _failing_present(request):
        raise RuntimeError("authority unreachable")

    _context(manager).register_approval_transport("external-http", _failing_present)
    monkeypatch.setattr(approval_prompt, "get_plugin_manager", lambda: manager)

    import hermes_cli.lifecycle

    fired = []
    monkeypatch.setattr(
        hermes_cli.lifecycle,
        "invoke_hook",
        lambda hook_name, **kwargs: fired.append((hook_name, kwargs)),
    )

    result = approval_prompt._present_with_selected_transport(
        command=COMMAND,
        description="recursive delete",
        pattern_key=PATTERN_KEY,
        pattern_keys=[PATTERN_KEY],
        session_key="session-a",
        surface="cli",
        allow_session=True,
        allow_permanent=True,
    )

    assert result["failure"] == "error"
    post = [kwargs for name, kwargs in fired if name == "post_approval_response"]
    assert len(post) == 1
    assert post[0]["choice"] == "transport_error"
    # A failure is not a decision: no decider is attributed, and the failure
    # travels under its own key.
    assert "decided_by" not in post[0]
    assert post[0]["transport_failure"] == "error"


def test_real_config_drives_gate_end_to_end(config_home, monkeypatch):
    """No transport-reader patches: the real config file alone routes a
    covered smart APPROVE to the transport, one-shot only."""
    _write_config(
        config_home,
        "security:\n  approval:\n    transport: external-http\n"
        f"    transport_patterns: ['{PATTERN_KEY}']\n",
    )
    session_key = "test-transport-jurisdiction-real-config"
    monkeypatch.setenv("HERMES_SESSION_KEY", session_key)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    for name in (
        "HERMES_EXEC_ASK",
        "HERMES_GATEWAY_SESSION",
        "HERMES_CRON_SESSION",
        "HERMES_YOLO_MODE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "smart")
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval, "_smart_verdict", lambda *_a, **_k: "approve")

    calls = []
    manager = PluginManager()

    def present(request):
        calls.append(request)
        return request.respond("once")

    _context(manager).register_approval_transport("external-http", present)
    monkeypatch.setattr(approval_prompt, "get_plugin_manager", lambda: manager)
    approval.clear_session(session_key)
    approval._permanent_approved.clear()
    approval._denial_tally.clear()
    try:
        result = approval.check_all_command_guards(COMMAND, "local")
    finally:
        approval.clear_session(session_key)
        approval._permanent_approved.clear()
        approval._denial_tally.clear()

    assert len(calls) == 1
    assert calls[0].allowed_choices == ("once", "deny")
    assert result["approved"] is True
    assert not result.get("smart_approved")


def test_post_approval_payload_tolerates_narrow_signature_observers():
    """Pre-existing observers that declare only the kwargs they consume must
    keep working when the payload gains transport keys: hook dispatch
    narrows the payload to each callback's declared signature."""
    manager = PluginManager()
    seen = []

    def legacy_observer(choice):
        seen.append(choice)

    _context(manager).register_hook("post_approval_response", legacy_observer)
    manager.invoke_hook(
        "post_approval_response",
        command=COMMAND,
        description="recursive delete",
        pattern_key=PATTERN_KEY,
        pattern_keys=[PATTERN_KEY],
        session_key="session-a",
        surface="transport:external-http",
        request_id="req-1",
        request_digest="digest-1",
        choice="transport_error",
        transport_failure="error",
        turn_id="",
        tool_call_id="",
    )
    assert seen == ["transport_error"]
