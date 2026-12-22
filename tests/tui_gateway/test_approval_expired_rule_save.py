"""An expired approval can still become a rule for next time, without running the expired action.

The approval wait times out unanswered and the command is refused. Saving the rule it proposed
(``approval.save_rule``) writes this profile's ``command_allowlist`` entry and nothing else: the old
tool result stays a refusal, a late answer to the old request is still rejected, the record cannot
be spent twice, and the next matching command runs under the new rule without a prompt.
"""
import contextlib
import sys
import threading
from collections import OrderedDict

import pytest

from approval import context as approval_context
from approval import expired_rules, gate
from tui_gateway import server

SESSION_KEY = "expired-rule-fixture"
SID = "sid-expired-rule"


@pytest.fixture
def gateway_session(monkeypatch):
    gate._gateway_queues.clear()
    gate._gateway_notify_cbs.clear()
    gate._session_approved.clear()
    gate.clear_session(SESSION_KEY)
    for k in ("HERMES_CRON_SESSION", "HERMES_YOLO_MODE", "HERMES_INTERACTIVE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", SESSION_KEY)
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "manual", "timeout": 1})
    ready = threading.Event()
    ready.set()
    with server._sessions_lock:
        server._sessions[SID] = {"agent": object(), "agent_ready": ready, "session_key": SESSION_KEY,
                                 "history": []}
    gate.load_permanent_allowlist()
    yield
    with server._sessions_lock:
        server._sessions.pop(SID, None)
    gate.clear_session(SESSION_KEY)
    gate._gateway_queues.clear()
    gate._gateway_notify_cbs.clear()
    gate._permanent_approved.clear()
    gate._permanent_baseline_by_home.clear()
    markers = sys.modules.get("approval.unverified_grants")  # absent before it existed (baseline runs)
    if markers is not None:
        markers.pending.clear()
        markers.stale.clear()


def _rpc(method, **params):
    return server.handle_request({"id": "t", "method": method, "params": {"session_id": SID, **params}})


def _expire(command):
    prompts = []
    gate.register_gateway_notify(SESSION_KEY, prompts.append)
    result = gate.check_all_command_guards(command, "local")  # nobody answers: times out
    assert result["approved"] is False and result["outcome"] == "timeout"
    assert len(prompts) == 1
    return prompts[0], result


def _saved_rules():
    from hermes_cli.config import load_config
    return set(load_config().get("command_allowlist") or [])


def test_expired_card_saves_its_rule_without_reviving_the_action(gateway_session):
    prompt, refused = _expire("rm -rf build/")
    proposal = prompt["rule_proposal"]
    assert proposal == {"kind": "command_patterns", "scope": "profile", "pattern_keys": prompt["pattern_keys"]}
    request_id = prompt["request_id"]

    # A late answer to the expired request is refused and saves nothing.
    assert _rpc("approval.respond", choice="always", request_id=request_id)["result"] == {"resolved": 0}
    assert not _saved_rules() & set(proposal["pattern_keys"])

    saved = _rpc("approval.save_rule", request_id=request_id)["result"]
    assert saved == {"status": "saved", "pattern_keys": proposal["pattern_keys"]}
    assert set(proposal["pattern_keys"]) <= _saved_rules()
    assert refused["approved"] is False  # the expired call stays refused
    assert _rpc("approval.save_rule", request_id=request_id)["result"]["status"] == "already_saved"

    # The next matching request resolves under the new rule: no prompt.
    gate.register_gateway_notify(SESSION_KEY, lambda data: pytest.fail("prompted again"))
    assert gate.check_all_command_guards("rm -rf dist/", "local")["approved"] is True


def test_no_rule_offered_for_a_one_run_class_or_from_another_session(gateway_session):
    prompt, _ = _expire("rm -rf build/")
    other = "sid-other-session"
    with server._sessions_lock:
        server._sessions[other] = dict(server._sessions[SID], session_key="another-chat")
    try:
        result = server.handle_request({"id": "t", "method": "approval.save_rule",
                                        "params": {"session_id": other, "request_id": prompt["request_id"]}})
    finally:
        with server._sessions_lock:
            server._sessions.pop(other, None)
    assert result["result"]["status"] == "unknown"

    # A command the scanner could not read to the end is one run only: nothing to save.
    from approval.detection.patterns import _SCAN_INCOMPLETE_DESCRIPTION
    from approval.expired_rules import rule_proposal
    assert rule_proposal(["recursive delete", _SCAN_INCOMPLETE_DESCRIPTION], allow_permanent=True) is None
    assert rule_proposal(["recursive delete"], allow_permanent=False) is None
    assert _rpc("approval.save_rule", request_id="never-issued")["result"]["status"] == "unknown"


def _keys_active(keys):
    return all(gate._is_permanently_approved(k) for k in keys)


def test_failed_write_saves_nothing_and_can_be_retried(gateway_session, monkeypatch):
    from hermes_cli import config
    prompt, _ = _expire("rm -rf build/")
    keys, request_id = prompt["pattern_keys"], prompt["request_id"]

    def broken_save(*_a, **_k):
        raise OSError("disk full")
    real_save = config.save_config
    monkeypatch.setattr(config, "save_config", broken_save)
    assert _rpc("approval.save_rule", request_id=request_id)["result"] == {"status": "not_saved"}
    assert not _keys_active(keys)  # the failed write activated nothing in memory
    monkeypatch.setattr(config, "save_config", real_save)

    monkeypatch.setattr(config, "is_managed", lambda: True)
    assert _rpc("approval.save_rule", request_id=request_id)["result"] == {"status": "not_saved"}
    assert not _keys_active(keys)
    monkeypatch.setattr(config, "is_managed", lambda: False)

    # Neither refusal spent the record: the retry saves it.
    assert _rpc("approval.save_rule", request_id=request_id)["result"]["status"] == "saved"
    assert _keys_active(keys) and set(keys) <= _saved_rules()


def test_an_exception_mid_save_releases_the_claim(gateway_session, monkeypatch):
    prompt, _ = _expire("rm -rf build/")
    real = expired_rules._save_keys

    def boom(_record):
        raise RuntimeError("bind failed")
    monkeypatch.setattr(expired_rules, "_save_keys", boom)
    with pytest.raises(RuntimeError):
        expired_rules.save_rule(SESSION_KEY, prompt["request_id"])
    monkeypatch.setattr(expired_rules, "_save_keys", real)
    assert expired_rules.save_rule(SESSION_KEY, prompt["request_id"])["status"] == "saved"


def _record(session_key, request_id, *, allow_permanent=True, authority=None):
    data = {"request_id": request_id, "allow_permanent": allow_permanent,
            "rule_proposal": {"kind": "command_patterns", "scope": "profile", "pattern_keys": ["recursive delete"]}}
    expired_rules.record_expired(session_key, data, authority=authority)


def test_records_expire_and_sessions_are_bounded(monkeypatch):
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    clock = [1000.0]
    monkeypatch.setattr(expired_rules.time, "monotonic", lambda: clock[0])
    _record("old-chat", "r-old")
    clock[0] += expired_rules._TTL_S + 1
    _record("new-chat", "r-new")  # recording prunes the aged record and its now-empty session
    assert list(expired_rules._expired) == ["new-chat"]
    clock[0] += expired_rules._TTL_S + 1
    assert expired_rules.save_rule("new-chat", "r-new") == {"status": "unknown"}
    assert not expired_rules._expired  # reading prunes too

    for n in range(expired_rules._MAX_SESSIONS + 10):
        _record(f"chat-{n}", "r")
    assert len(expired_rules._expired) == expired_rules._MAX_SESSIONS
    assert "chat-0" not in expired_rules._expired and f"chat-{expired_rules._MAX_SESSIONS + 9}" in expired_rules._expired


def test_save_needs_the_authority_always_needed(gateway_session, monkeypatch):
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    _record(SESSION_KEY, "no-always", allow_permanent=False)
    assert expired_rules.save_rule(SESSION_KEY, "no-always") == {"status": "not_allowed"}

    _record(SESSION_KEY, "approvers-only", authority={"approvers_only": True, "approvers": ["alice"]})
    assert expired_rules.save_rule(SESSION_KEY, "approvers-only") == {"status": "not_allowed"}
    assert expired_rules.save_rule(SESSION_KEY, "approvers-only", actor_id="mallory")["status"] == "not_allowed"
    assert not _keys_active(["recursive delete"])
    # A refusal leaves the record for the person who may save it.
    assert expired_rules.save_rule(SESSION_KEY, "approvers-only", actor_id="alice")["status"] == "saved"


@pytest.mark.parametrize("where", ["recorded", "current"])
@pytest.mark.parametrize("approvers", [["u1"], []])
def test_unidentified_save_refused_under_a_narrowed_approvers_list(gateway_session, monkeypatch, where, approvers):
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    if where == "current":
        monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "manual", "approvers": approvers})
        _record(SESSION_KEY, "narrowed", authority={"approvers": ["*"]})
    else:
        _record(SESSION_KEY, "narrowed", authority={"approvers": approvers})
    assert expired_rules.save_rule(SESSION_KEY, "narrowed", actor_id=None) == {"status": "not_allowed"}
    assert not _keys_active(["recursive delete"])


def test_unidentified_save_allowed_under_the_wildcard_default(gateway_session, monkeypatch):
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    _record(SESSION_KEY, "anyone", authority={"approvers": ["*"]})
    assert expired_rules.save_rule(SESSION_KEY, "anyone")["status"] == "saved"


def test_unidentified_save_refused_while_the_approval_policy_is_unreadable(gateway_session, monkeypatch):
    """An approvals block that could not be read is not an unrestricted one: nothing is saved."""
    from hermes_cli.config_read_errors import FailedConfigRead
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    _record(SESSION_KEY, "unreadable", authority={"approvers": ["*"]})
    monkeypatch.setattr(approval_context, "_get_approval_config",
                        lambda: FailedConfigRead(error=OSError("config unreadable")))
    assert expired_rules.save_rule(SESSION_KEY, "unreadable") == {"status": "not_saved"}
    assert not _keys_active(["recursive delete"]) and "recursive delete" not in _saved_rules()
    assert expired_rules._expired[SESSION_KEY]["unreadable"]["state"] == "expired"  # retryable


def test_pending_request_is_answered_not_saved(gateway_session):
    prompts, seen = [], threading.Event()

    def notify(data):
        prompts.append(data)
        seen.set()
    gate.register_gateway_notify(SESSION_KEY, notify)
    worker = threading.Thread(target=gate.check_all_command_guards, args=("rm -rf build/", "local"))
    worker.start()
    try:
        assert seen.wait(5)
        assert expired_rules.save_rule(SESSION_KEY, prompts[0]["request_id"]) == {"status": "pending"}
    finally:
        gate.resolve_gateway_approval(SESSION_KEY, "deny")
        worker.join(5)
    assert not _keys_active(prompts[0]["pattern_keys"])


def test_deleted_profile_is_reported_and_nothing_saved(gateway_session, monkeypatch):
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    monkeypatch.setattr(expired_rules, "_home_override", lambda: "/nonexistent/profiles/gone")
    _record(SESSION_KEY, "gone")
    monkeypatch.setattr(expired_rules, "named_profile_is_deleted", lambda home: home == "/nonexistent/profiles/gone")
    assert expired_rules.save_rule(SESSION_KEY, "gone") == {"status": "profile_gone"}
    assert not _keys_active(["recursive delete"])


def test_rule_the_profile_already_allows_is_already_covered(gateway_session, monkeypatch):
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    assert gate.save_permanent_grants(["recursive delete"])
    _record(SESSION_KEY, "covered")
    assert expired_rules.save_rule(SESSION_KEY, "covered") == {"status": "already_covered",
                                                              "pattern_keys": ["recursive delete"]}


def test_save_under_another_home_is_refused(gateway_session, monkeypatch):
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    _record(SESSION_KEY, "elsewhere")
    expired_rules._expired[SESSION_KEY]["elsewhere"]["home_key"] = "some-other-home"
    assert expired_rules.save_rule(SESSION_KEY, "elsewhere") == {"status": "not_allowed"}
    assert not _keys_active(["recursive delete"])


def test_record_bounds_fields_and_session_end(gateway_session, monkeypatch):
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    for missing in ("request_id", "rule_proposal"):
        data = {"request_id": "r", "allow_permanent": True, "rule_proposal": {"pattern_keys": ["recursive delete"]}}
        del data[missing]
        expired_rules.record_expired(SESSION_KEY, data)
    expired_rules.record_expired("", {"request_id": "r", "rule_proposal": {"pattern_keys": ["recursive delete"]}})
    assert not expired_rules._expired

    for n in range(expired_rules._PER_SESSION + 2):
        _record(SESSION_KEY, f"r{n}")
    assert expired_rules.save_rule(SESSION_KEY, "r0") == {"status": "unknown"}
    assert expired_rules.save_rule(SESSION_KEY, "r1") == {"status": "unknown"}
    assert next(iter(expired_rules._expired[SESSION_KEY])) == "r2"

    gate.clear_session(SESSION_KEY)
    assert expired_rules.save_rule(SESSION_KEY, f"r{expired_rules._PER_SESSION + 1}") == {"status": "unknown"}


def test_concurrent_saves_from_two_sessions_keep_both_rules(gateway_session, monkeypatch):
    from hermes_cli import config
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    cfg = config.load_config()
    cfg["command_allowlist"] = ["test"]
    config.save_config(cfg)
    gate.load_permanent_allowlist()
    key_a, key_b = sorted(expired_rules._known_keys() - {"recursive delete"})[:2]
    for session, key in (("chat-a", key_a), ("chat-b", key_b)):
        expired_rules.record_expired(session, {"request_id": "r", "allow_permanent": True, "rule_proposal": {
            "kind": "command_patterns", "scope": "profile", "pattern_keys": [key]}})

    # Save A pauses after reading the config; save B runs meanwhile.
    real_load, a_read, release = config.load_config, threading.Event(), threading.Event()

    def load_config(*args, **kwargs):
        loaded = real_load(*args, **kwargs)
        if threading.current_thread().name == "save-a":
            a_read.set()
            release.wait(5)
        return loaded
    monkeypatch.setattr(config, "load_config", load_config)
    results = {}
    save_a = threading.Thread(name="save-a", target=lambda: results.update(a=expired_rules.save_rule("chat-a", "r")))
    save_b = threading.Thread(target=lambda: results.update(b=expired_rules.save_rule("chat-b", "r")))
    save_a.start()
    assert a_read.wait(5)
    save_b.start()
    save_b.join(0.3)
    release.set()
    save_a.join(5)
    save_b.join(5)
    monkeypatch.setattr(config, "load_config", real_load)

    assert results["a"]["status"] == results["b"]["status"] == "saved"
    assert {"test", key_a, key_b} <= _saved_rules()
    assert gate.permanently_covers([key_a, key_b])
    assert expired_rules.save_rule("chat-b", "r") == {"status": "already_saved"}


def test_already_saved_rule_that_left_the_allowlist_is_saved_again(gateway_session, monkeypatch):
    from hermes_cli import config
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    _record(SESSION_KEY, "lost")
    assert expired_rules.save_rule(SESSION_KEY, "lost")["status"] == "saved"
    cfg = config.load_config()
    cfg["command_allowlist"] = [k for k in cfg.get("command_allowlist") or [] if k != "recursive delete"]
    config.save_config(cfg)
    assert not _keys_active(["recursive delete"])

    assert expired_rules.save_rule(SESSION_KEY, "lost")["status"] == "saved"
    assert _keys_active(["recursive delete"]) and "recursive delete" in _saved_rules()
    assert expired_rules.save_rule(SESSION_KEY, "lost") == {"status": "already_saved"}


def test_second_save_of_one_request_waits_for_the_first_outcome(gateway_session, monkeypatch):
    """A save still writing is not a saved rule: the competing save waits, and when the first write
    fails it saves the rule itself rather than having reported ``already_saved``."""
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    _record(SESSION_KEY, "twice")
    real, first_in, release = gate.save_permanent_grants, threading.Event(), threading.Event()

    def save(keys):
        if threading.current_thread().name == "first":
            first_in.set()
            release.wait(5)
            return False  # the first write fails
        return real(keys)
    monkeypatch.setattr(gate, "save_permanent_grants", save)
    results = {}
    first = threading.Thread(name="first", target=lambda: results.update(a=expired_rules.save_rule(SESSION_KEY, "twice")))
    second = threading.Thread(target=lambda: results.update(b=expired_rules.save_rule(SESSION_KEY, "twice")))
    first.start()
    assert first_in.wait(5)
    second.start()
    second.join(0.3)
    assert second.is_alive()  # waiting for the first save's outcome, not answering already_saved
    release.set()
    first.join(5)
    second.join(5)

    assert results["a"] == {"status": "not_saved"}
    assert results["b"]["status"] == "saved"
    assert _keys_active(["recursive delete"]) and "recursive delete" in _saved_rules()


def test_second_save_still_blocked_reports_not_saved(gateway_session, monkeypatch):
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    monkeypatch.setattr(expired_rules, "_SAVE_WAIT_S", 0.05)
    _record(SESSION_KEY, "busy")
    expired_rules._expired[SESSION_KEY]["busy"]["state"] = "saving"  # another save holds it
    assert expired_rules.save_rule(SESSION_KEY, "busy") == {"status": "not_saved"}


def test_write_that_does_not_land_on_disk_activates_nothing(gateway_session, monkeypatch):
    """save_config may return without writing the key (a managed-layer pin such as
    ``command_allowlist: []`` on an install is_managed() does not report): the re-read decides."""
    from hermes_cli import config
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    _record(SESSION_KEY, "pinned")
    monkeypatch.setattr(config, "save_config", lambda *_a, **_k: None)
    assert expired_rules.save_rule(SESSION_KEY, "pinned") == {"status": "not_saved"}
    assert not _keys_active(["recursive delete"])
    assert expired_rules._expired[SESSION_KEY]["pinned"]["state"] == "expired"  # retryable


def _after(n):
    return lambda call: call > n


def _nth(n):
    return lambda call: call == n


class _ConfigFaults:
    """``config.load_config`` and ``save_config`` (with *readonly_fails*, ``load_config_readonly`` too) wrapped
    with call counters and scheduled faults. Only *thread*'s calls are counted and faulted (None: every
    thread's). *load_fails* / *save_fails* take the 1-based call number (:func:`_after`, :func:`_nth`): a
    failing load raises ``OSError("config unreadable")``, a failing save raises ``OSError("disk full")``
    before it writes. *on_load(call, loaded)* may replace what a counted load returns; *after_save(cfg)*
    runs after every real write, in any thread. :meth:`restore` puts the real functions back."""

    def __init__(self, monkeypatch, *, thread=None, load_fails=None, save_fails=None, readonly_fails=False,
                 on_load=None, after_save=None):
        from hermes_cli import config
        self._monkeypatch, self._config, self.loads, self.saved = monkeypatch, config, 0, []
        self.real_load, self.real_save = config.load_config, config.save_config
        self.real_readonly = config.load_config_readonly

        def counted():
            return thread is None or threading.current_thread() is thread

        def load_config(*args, **kwargs):
            if not counted():
                return self.real_load(*args, **kwargs)
            self.loads += 1
            call = self.loads
            if load_fails is not None and load_fails(call):
                raise OSError("config unreadable")
            loaded = self.real_load(*args, **kwargs)
            return loaded if on_load is None else on_load(call, loaded)

        def save_config(cfg, *args, **kwargs):
            if counted():
                self.saved.append(dict(cfg))
                if save_fails is not None and save_fails(len(self.saved)):
                    raise OSError("disk full")
            result = self.real_save(cfg, *args, **kwargs)
            if after_save is not None:
                after_save(cfg)
            return result

        def readonly(*args, **kwargs):
            if counted():
                raise OSError("config unreadable")
            return self.real_readonly(*args, **kwargs)
        monkeypatch.setattr(config, "load_config", load_config)
        monkeypatch.setattr(config, "save_config", save_config)
        if readonly_fails:
            monkeypatch.setattr(config, "load_config_readonly", readonly)

    @property
    def saves(self):
        return len(self.saved)

    def restore(self):
        self._monkeypatch.setattr(self._config, "load_config", self.real_load)
        self._monkeypatch.setattr(self._config, "save_config", self.real_save)
        self._monkeypatch.setattr(self._config, "load_config_readonly", self.real_readonly)


def test_write_whose_read_back_fails_activates_nothing(gateway_session, monkeypatch):
    """save_config returns but the effective-config re-read raises: nothing is reported saved, no
    grant governs from memory, and the write is rolled back so the next command check still asks."""
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    _record(SESSION_KEY, "unverified")
    faults = _ConfigFaults(monkeypatch, load_fails=_after(1))  # the read-back after the write
    assert expired_rules.save_rule(SESSION_KEY, "unverified") == {"status": "not_saved"}
    assert faults.loads == 2
    with gate._lock:
        governing, key = gate._governing_set()
        assert "recursive delete" not in governing
        assert "recursive delete" not in gate._permanent_baseline_by_home.get(key, set())
    assert expired_rules._expired[SESSION_KEY]["unverified"]["state"] == "expired"  # retryable

    # The config is readable again: ``not_saved`` held, so the rolled-back file grants nothing.
    faults.restore()
    assert "recursive delete" not in _saved_rules()
    prompt, _ = _expire("rm -rf build/")
    assert "recursive delete" in prompt["pattern_keys"]


def test_rollback_of_a_config_without_the_key_removes_it(gateway_session, monkeypatch):
    """No ``command_allowlist`` before the save: the rollback deletes the key rather than writing a
    copied absent-marker back as if it were the prior list."""
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    _record(SESSION_KEY, "absent")

    def without_the_key(_call, loaded):
        loaded.pop("command_allowlist", None)
        return loaded
    faults = _ConfigFaults(monkeypatch, load_fails=_after(1), on_load=without_the_key)
    assert expired_rules.save_rule(SESSION_KEY, "absent") == {"status": "not_saved"}
    assert faults.saves == 2  # the write, then its rollback
    assert "command_allowlist" not in faults.saved[1]
    faults.restore()
    assert not _keys_active(["recursive delete"]) and "recursive delete" not in _saved_rules()


def test_fallback_read_back_is_not_a_verified_write(gateway_session, monkeypatch):
    """The read-back serves a last-known-good fallback (``FailedConfigRead``) that holds the grant:
    that is not the file, so nothing is reported saved and the write is rolled back."""
    from hermes_cli.config_read_errors import FailedConfigRead
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    _record(SESSION_KEY, "fallback")

    def fallback_after_the_first(call, loaded):
        if call > 1:
            return FailedConfigRead({**loaded, "command_allowlist": ["recursive delete"]},
                                    error=OSError("config unreadable"))
        return loaded
    faults = _ConfigFaults(monkeypatch, on_load=fallback_after_the_first)
    assert expired_rules.save_rule(SESSION_KEY, "fallback") == {"status": "not_saved"}
    faults.restore()
    assert not _keys_active(["recursive delete"])
    assert "recursive delete" not in _saved_rules()
    assert expired_rules._expired[SESSION_KEY]["fallback"]["state"] == "expired"  # retryable


def _approval_check():
    return gate._is_permanently_approved("recursive delete"), gate.is_approved("other-chat", "recursive delete")


def _bulk_reload():
    loaded = gate.load_permanent_allowlist()
    with gate._lock:
        return "recursive delete" in loaded, "recursive delete" in gate._governing_set()[0]


@pytest.mark.parametrize("check", [_approval_check, _bulk_reload], ids=["approval-check", "bulk-reload"])
@pytest.mark.parametrize("read_back_fails", [True, False], ids=["read-back-fails", "verified"])
def test_unverified_write_does_not_govern_a_concurrent_check(gateway_session, monkeypatch, read_back_fails, check):
    """A command checked (or the allowlist bulk-reloaded) while the rule is on disk but not yet re-read
    still asks: the grant governs only once the read-back holds it, and never after a failed one."""
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    _record(SESSION_KEY, "window")
    during = []

    def after_save(cfg):
        if not during and "recursive delete" in (cfg.get("command_allowlist") or []):
            # Written, not yet verified: an approval check in another thread runs now.
            reader = threading.Thread(target=lambda: during.append(check()))
            reader.start()
            reader.join(5)
    faults = _ConfigFaults(monkeypatch, thread=threading.main_thread(), after_save=after_save,
                           load_fails=_after(1) if read_back_fails else None)  # the save's read-back
    status = expired_rules.save_rule(SESSION_KEY, "window")["status"]
    faults.restore()
    assert during == [(False, False)]
    assert not any(gate.unverified.pending.values())  # nothing stays hidden once the save settles
    assert status == ("not_saved" if read_back_fails else "saved")
    with gate._lock:  # the verified save publishes the grant itself, before any later check syncs
        governing, key = gate._governing_set()
        assert ("recursive delete" in governing) is (not read_back_fails)
        assert ("recursive delete" in gate._permanent_baseline_by_home.get(key, set())) is (not read_back_fails)
    assert _keys_active(["recursive delete"]) is (not read_back_fails)
    assert ("recursive delete" in _saved_rules()) is (not read_back_fails)


def test_overlapping_retry_keeps_its_unverified_marker(gateway_session, monkeypatch):
    """Save A writes a rule, fails its read-back and rolls back; save B of the same rule starts as soon
    as A lets go. A's cleanup must not drop B's marker: a check between B's write and B's read-back
    still asks, and the rule governs once B has verified it."""
    real_lock, a_thread = gate._lock, threading.current_thread()
    b_written, b_release, b_result, b_start = threading.Event(), threading.Event(), [], []

    def after_save(cfg):
        if threading.current_thread() is not a_thread and "recursive delete" in (cfg.get("command_allowlist") or []):
            b_written.set()  # B's write landed; hold B before its read-back
            assert b_release.wait(10)

    def save_b():
        b_result.append(gate.save_permanent_grants(["recursive delete"]))

    class CleanupStartsB:
        """``gate._lock``; A's first take of it after its rollback (its marker cleanup) starts B first,
        and lets B get as far as the save serialisation allows before A's cleanup runs."""
        def __enter__(self):
            if threading.current_thread() is a_thread and faults.saves == 2 and not b_start:  # A's rollback
                b_start.append(threading.Thread(target=save_b))
                b_start[0].start()
                if not gate._allowlist_write_lock._is_owned():  # B is not held off: let it write first
                    assert b_written.wait(10)
            return real_lock.__enter__()

        def __exit__(self, *exc):
            return real_lock.__exit__(*exc)
    faults = _ConfigFaults(monkeypatch, thread=a_thread, load_fails=_nth(2), after_save=after_save)  # A's read-back
    monkeypatch.setattr(gate, "_lock", CleanupStartsB())
    try:
        assert gate.save_permanent_grants(["recursive delete"]) is False  # A
        assert b_start and b_written.wait(10)
        assert "recursive delete" in _saved_rules()  # B's write is on disk, not yet verified
        assert _approval_check() == (False, False)
        assert _bulk_reload() == (False, False)
    finally:
        b_release.set()
        if b_start:
            b_start[0].join(10)
    assert b_result == [True]
    assert not any(gate.unverified.pending.values())
    assert _keys_active(["recursive delete"]) and "recursive delete" in _saved_rules()


@pytest.mark.parametrize("previously_saved", [False, True], ids=["initial", "previously-saved"])
def test_a_fallback_read_holding_the_rule_is_not_a_saved_rule(gateway_session, monkeypatch, previously_saved):
    """An unreadable config served as a fail-open fallback (``FailedConfigRead``, e.g. last-known-good)
    that still holds the key is no proof it is saved: neither ``already_covered`` nor ``already_saved``
    stands on it, and the save reports ``not_saved`` without writing. Ordinary checks keep honouring the
    fallback, as before."""
    from hermes_cli import config
    from hermes_cli.config_read_errors import FailedConfigRead
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    _record(SESSION_KEY, "stale")
    if previously_saved:
        assert expired_rules.save_rule(SESSION_KEY, "stale")["status"] == "saved"
        _set_rules(sorted(_saved_rules() - {"recursive delete"}))  # the operator removes it by hand ...
    assert "recursive delete" not in _saved_rules()
    real_load, real_readonly = config.load_config, config.load_config_readonly

    def stale(real):  # ... and the file then fails to read: the fallback still holds the rule
        def read(*args, **kwargs):
            return FailedConfigRead({**real(*args, **kwargs), "command_allowlist": ["recursive delete"]},
                                    error=OSError("config unreadable"), fallback="last-known-good")
        return read
    monkeypatch.setattr(config, "load_config", stale(real_load))
    monkeypatch.setattr(config, "load_config_readonly", stale(real_readonly))
    assert _keys_active(["recursive delete"])  # the governing fallback for ordinary checks is unchanged
    assert gate.permanently_covers(["recursive delete"]) is False
    assert gate.save_permanent_grants(["recursive delete"]) is False
    assert expired_rules.save_rule(SESSION_KEY, "stale") == {"status": "not_saved"}
    monkeypatch.setattr(config, "load_config", real_load)
    monkeypatch.setattr(config, "load_config_readonly", real_readonly)
    assert "recursive delete" not in _saved_rules()
    assert expired_rules.save_rule(SESSION_KEY, "stale") == {"status": "saved", "pattern_keys": ["recursive delete"]}
    assert expired_rules.save_rule(SESSION_KEY, "stale") == {"status": "already_saved"}


@pytest.mark.parametrize("managed", [False, True], ids=["write-failed", "managed"])
def test_memory_only_always_is_not_reported_as_a_saved_rule(gateway_session, monkeypatch, managed):
    """A live Always whose save failed (or a managed install refused) governs this process only. An
    expired card's save for the same key must write it, not report it covered, and ``already_saved``
    must not stand on that memory-only grant either."""
    from hermes_cli import config
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    monkeypatch.setattr(gate, "_unsaved_permanent_by_home", {})
    _record(SESSION_KEY, "memory")

    def broken_save(*_a, **_k):
        raise OSError("disk full")
    real_save = config.save_config
    if managed:
        monkeypatch.setattr(config, "is_managed", lambda: True)
    else:
        monkeypatch.setattr(config, "save_config", broken_save)
    gate._persist_choice("chat-b", "always", ["recursive delete"])
    assert _keys_active(["recursive delete"])  # the live answer still governs this process
    assert "recursive delete" not in _saved_rules()
    assert gate.permanently_covers(["recursive delete"]) is False

    if managed:  # still managed: nothing can be saved, and nothing is reported saved
        assert expired_rules.save_rule(SESSION_KEY, "memory") == {"status": "not_saved"}
        assert _keys_active(["recursive delete"]) and "recursive delete" not in _saved_rules()
        return
    monkeypatch.setattr(config, "save_config", real_save)  # storage recovers
    assert expired_rules.save_rule(SESSION_KEY, "memory") == {"status": "saved", "pattern_keys": ["recursive delete"]}
    assert "recursive delete" in _saved_rules() and gate.permanently_covers(["recursive delete"])
    assert expired_rules.save_rule(SESSION_KEY, "memory") == {"status": "already_saved"}

    # The operator removes the saved rule; a later live Always fails to save: ``already_saved``
    # must not lean on that memory-only grant, the record saves it again.
    _set_rules(sorted(_saved_rules() - {"recursive delete"}))
    assert not _keys_active(["recursive delete"])
    monkeypatch.setattr(config, "save_config", broken_save)
    gate._persist_choice("chat-b", "always", ["recursive delete"])
    assert _keys_active(["recursive delete"]) and "recursive delete" not in _saved_rules()
    monkeypatch.setattr(config, "save_config", real_save)
    assert expired_rules.save_rule(SESSION_KEY, "memory")["status"] == "saved"
    assert "recursive delete" in _saved_rules()


def test_second_save_is_not_blocked_by_a_stalled_write(gateway_session, monkeypatch):
    """A first save stuck inside save_config holds no approval-state lock: the second save of the
    same request returns ``not_saved`` within its wait budget."""
    from hermes_cli import config
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    monkeypatch.setattr(expired_rules, "_SAVE_WAIT_S", 0.2)
    _record(SESSION_KEY, "stalled")
    real_save, in_save, release = config.save_config, threading.Event(), threading.Event()

    def save_config(*args, **kwargs):
        if threading.current_thread().name == "first":
            in_save.set()
            release.wait(10)
        return real_save(*args, **kwargs)
    monkeypatch.setattr(config, "save_config", save_config)
    results = {}
    first = threading.Thread(name="first", target=lambda: results.update(a=expired_rules.save_rule(SESSION_KEY, "stalled")))
    second = threading.Thread(target=lambda: results.update(b=expired_rules.save_rule(SESSION_KEY, "stalled")))
    first.start()
    try:
        assert in_save.wait(5)
        second.start()
        second.join(3)
        assert not second.is_alive()
        assert results["b"] == {"status": "not_saved"}
    finally:
        release.set()
        first.join(5)
        second.join(5)
    assert results["a"]["status"] == "saved"


def test_stalled_allowlist_read_does_not_block_a_second_save(gateway_session, monkeypatch):
    """A first save stuck reading ``command_allowlist`` (its already-covered check) holds no
    approval-state lock: the second save's pending-request lookup and bounded wait still run, and it
    returns ``not_saved`` within its budget."""
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    monkeypatch.setattr(expired_rules, "_SAVE_WAIT_S", 0.2)
    _record(SESSION_KEY, "stalled-read")
    real_read, in_read, release = gate._read_permanent_allowlist, threading.Event(), threading.Event()

    def read(*args, **kwargs):
        if threading.current_thread().name == "first":
            in_read.set()
            release.wait(10)
        return real_read(*args, **kwargs)
    monkeypatch.setattr(gate, "_read_permanent_allowlist", read)
    results = {}
    first = threading.Thread(name="first",
                             target=lambda: results.update(a=expired_rules.save_rule(SESSION_KEY, "stalled-read")))
    second = threading.Thread(target=lambda: results.update(b=expired_rules.save_rule(SESSION_KEY, "stalled-read")))
    first.start()
    try:
        assert in_read.wait(5)
        second.start()
        second.join(3)
        assert not second.is_alive()
        assert results["b"] == {"status": "not_saved"}
    finally:
        release.set()
        first.join(5)
        second.join(5)
    assert results["a"]["status"] == "saved"


def test_live_always_and_expired_save_keep_both_rules(gateway_session, monkeypatch):
    from hermes_cli import config
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    key_a, key_b = sorted(expired_rules._known_keys() - {"recursive delete"})[:2]
    expired_rules.record_expired("chat-a", {"request_id": "r", "allow_permanent": True, "rule_proposal": {
        "kind": "command_patterns", "scope": "profile", "pattern_keys": [key_a]}})

    # The expired save pauses after reading the config; a live Always in another chat runs meanwhile.
    real_load, a_read, release = config.load_config, threading.Event(), threading.Event()

    def load_config(*args, **kwargs):
        loaded = real_load(*args, **kwargs)
        if threading.current_thread().name == "save-a":
            a_read.set()
            release.wait(5)
        return loaded
    monkeypatch.setattr(config, "load_config", load_config)
    results = {}
    save_a = threading.Thread(name="save-a", target=lambda: results.update(a=expired_rules.save_rule("chat-a", "r")))
    live = threading.Thread(target=gate._persist_choice, args=("chat-b", "always", [key_b]))
    save_a.start()
    assert a_read.wait(5)
    live.start()
    live.join(0.3)
    release.set()
    save_a.join(5)
    live.join(5)
    monkeypatch.setattr(config, "load_config", real_load)

    assert results["a"]["status"] == "saved"
    assert {key_a, key_b} <= _saved_rules()
    assert gate.permanently_covers([key_a, key_b])


def _set_rules(rules):
    from hermes_cli import config
    cfg = config.load_config()
    cfg["command_allowlist"] = list(rules)
    config.save_config(cfg)


@pytest.mark.parametrize("confirm_read_fails", [False, True], ids=["file-readable", "file-unreadable"])
@pytest.mark.parametrize("then", ["retry", "hand-removal"])
def test_unconfirmed_rollback_keeps_the_rule_hidden_until_resolved(gateway_session, monkeypatch, then,
                                                                   confirm_read_fails):
    """The rule is written, its read-back fails and so does the rollback: the key stays on disk. Once the
    config reads again, no check, bulk reload or coverage in this process honours that ``not_saved`` key
    until a retry verifies it, or a read shows it removed (after which a hand-added entry counts again).
    A grant active before, and one revoked before, keep their state."""
    monkeypatch.setattr(expired_rules, "_expired", OrderedDict())
    _set_rules(["kept *", "revoked *"])
    gate.load_permanent_allowlist()
    _set_rules(["kept *"])  # revoked by hand
    assert gate._is_permanently_approved("kept *") and not gate._is_permanently_approved("revoked *")
    _record(SESSION_KEY, "stuck")
    faults = _fail_read_back_and_rollback(monkeypatch, readonly_fails=confirm_read_fails)
    assert expired_rules.save_rule(SESSION_KEY, "stuck") == {"status": "not_saved"}
    assert (faults.loads, faults.saves) == (2, 2)  # the write landed, its read-back and rollback failed
    faults.restore()

    assert "recursive delete" in _saved_rules()  # still on disk ...
    assert _approval_check() == (False, False)  # ... and the recovered checks do not import it
    assert _bulk_reload() == (False, False)
    assert gate.permanently_covers(["recursive delete"]) is False
    assert gate._is_permanently_approved("kept *") and not gate._is_permanently_approved("revoked *")
    if then == "retry":
        assert expired_rules.save_rule(SESSION_KEY, "stuck") == {"status": "saved", "pattern_keys": ["recursive delete"]}
        assert _keys_active(["recursive delete"]) and gate.permanently_covers(["recursive delete"])
        assert expired_rules.save_rule(SESSION_KEY, "stuck") == {"status": "already_saved"}
    else:
        _set_rules(["kept *"])  # the operator removes it: a confirmed read retires the marker
        assert not _keys_active(["recursive delete"])
        _set_rules(["kept *", "recursive delete"])  # a later hand edit is honoured, not poisoned
        assert _keys_active(["recursive delete"]) and gate.permanently_covers(["recursive delete"])
    assert not any(gate.unverified.pending.values()) and not any(gate.unverified.stale.values())
    assert gate._is_permanently_approved("kept *") and not gate._is_permanently_approved("revoked *")


def test_partly_saved_rule_governs_nothing_until_a_retry_saves_it(gateway_session, monkeypatch):
    """The re-read holds only some of the keys written (``save_config`` dropped one): the save is
    ``False`` and none of them governs, the one that did land included, until a retry writes them all."""
    from hermes_cli import config
    _set_rules(["kept *"])
    gate.load_permanent_allowlist()
    keys = ["recursive delete", "world writable"]
    real_save = config.save_config

    def drops_one(cfg, *args, **kwargs):
        cfg = dict(cfg, command_allowlist=[k for k in cfg.get("command_allowlist") or [] if k != "world writable"])
        return real_save(cfg, *args, **kwargs)
    monkeypatch.setattr(config, "save_config", drops_one)
    assert gate.save_permanent_grants(keys) is False
    monkeypatch.setattr(config, "save_config", real_save)
    assert "recursive delete" in _saved_rules()
    assert _approval_check() == (False, False) and _bulk_reload() == (False, False)
    assert gate.permanently_covers(["recursive delete"]) is False
    assert gate._is_permanently_approved("kept *")
    assert gate.save_permanent_grants(keys) is True
    assert _keys_active(keys) and gate.permanently_covers(keys) and gate._is_permanently_approved("kept *")
    assert not any(gate.unverified.stale.values())


def _bound_to_launch_home():
    import hermes_scope
    from hermes_constants import get_hermes_home
    return hermes_scope.push_state(home=str(get_hermes_home()))


@pytest.mark.parametrize("check", [_approval_check, _bulk_reload], ids=["approval-check", "bulk-reload"])
@pytest.mark.parametrize("writer_bound", [False, True], ids=["unscoped-writer", "explicit-writer"])
def test_unverified_write_is_hidden_from_the_same_file_under_another_scope(gateway_session, monkeypatch,
                                                                            writer_bound, check):
    """The launch profile reached unscoped and the same home bound explicitly read one config file: a key
    written but not verified under one is hidden from the other too, in both directions."""
    during = []

    def read_in_the_other_scope():
        if writer_bound:
            during.append(check())
        else:
            with _bound_to_launch_home():
                during.append(check())

    def after_save(cfg):
        if not during and "recursive delete" in (cfg.get("command_allowlist") or []):
            reader = threading.Thread(target=read_in_the_other_scope)
            reader.start()
            reader.join(5)
    faults = _ConfigFaults(monkeypatch, thread=threading.current_thread(), load_fails=_after(1), after_save=after_save)
    if writer_bound:
        with _bound_to_launch_home():
            assert gate.save_permanent_grants(["recursive delete"]) is False
    else:
        assert gate.save_permanent_grants(["recursive delete"]) is False
    faults.restore()
    assert during == [(False, False)]
    assert "recursive delete" not in _saved_rules()
    with _bound_to_launch_home():
        assert not _keys_active(["recursive delete"])
    assert not _keys_active(["recursive delete"])


@pytest.mark.parametrize("read_back_fails", [True, False], ids=["rolled-back", "verified"])
def test_bulk_reload_straddling_the_save_cleanup_publishes_only_its_outcome(gateway_session, monkeypatch,
                                                                            read_back_fails):
    """A bulk reload reads the written, unverified key and pauses; the save then fails its read-back, rolls
    back and clears its marker; the reload resumes. It must not publish (or return) that key. Ordinary
    checks run while it is paused. Control: after a verified save the resumed reload keeps the key."""
    real_read, read_done, release, result = gate._read_permanent_allowlist, threading.Event(), threading.Event(), []

    def read(*args, **kwargs):
        got = real_read(*args, **kwargs)
        if threading.current_thread().name == "reload":
            read_done.set()
            assert release.wait(10)
        return got

    def after_save(cfg):
        if not result and "recursive delete" in (cfg.get("command_allowlist") or []):
            result.append(threading.Thread(name="reload", target=lambda: result.append(_bulk_reload())))
            result[0].start()
            assert read_done.wait(10)  # the reload holds the written key, not yet published
    faults = _ConfigFaults(monkeypatch, thread=threading.main_thread(), after_save=after_save,
                           load_fails=_after(1) if read_back_fails else None)
    monkeypatch.setattr(gate, "_read_permanent_allowlist", read)
    try:
        assert gate.save_permanent_grants(["recursive delete"]) is (not read_back_fails)
        faults.restore()
        assert _approval_check() == (not read_back_fails,) * 2  # not blocked behind the paused reload
    finally:
        release.set()
        if result:
            result[0].join(10)
    assert result[1] == (not read_back_fails,) * 2
    with gate._lock:
        governing, key = gate._governing_set()
        assert ("recursive delete" in governing) is (not read_back_fails)
        assert ("recursive delete" in gate._permanent_baseline_by_home.get(key, set())) is (not read_back_fails)
    assert ("recursive delete" in _saved_rules()) is (not read_back_fails)
    assert _keys_active(["recursive delete"]) is (not read_back_fails)


def _fail_read_back_and_rollback(monkeypatch, *, readonly_fails=False):
    """The calling thread's next require_written save writes, then its read-back and its rollback both fail
    (*readonly_fails*: and so does the confirming read). Returns the :class:`_ConfigFaults`."""
    return _ConfigFaults(monkeypatch, thread=threading.current_thread(), load_fails=_nth(2), save_fails=_nth(2),
                         readonly_fails=readonly_fails)


def test_a_read_from_before_the_failed_save_does_not_confirm_its_removal(gateway_session, monkeypatch):
    """A bulk reload reads the file before the save writes and pauses; the save then leaves its key on disk
    unconfirmed. The reload's older read lacks the key, but it predates the write: it must not retire the
    marker, so the next check still asks."""
    real_read, read_done, release, result = gate._read_permanent_allowlist, threading.Event(), threading.Event(), []

    def read(*args, **kwargs):
        got = real_read(*args, **kwargs)
        if threading.current_thread().name == "reload":
            read_done.set()
            assert release.wait(10)
        return got
    monkeypatch.setattr(gate, "_read_permanent_allowlist", read)
    reload = threading.Thread(name="reload", target=lambda: result.append(_bulk_reload()))
    reload.start()
    try:
        assert read_done.wait(10)
        faults = _fail_read_back_and_rollback(monkeypatch)
        assert gate.save_permanent_grants(["recursive delete"]) is False
        faults.restore()
    finally:
        release.set()
        reload.join(10)
    assert result == [(False, False)]
    assert "recursive delete" in _saved_rules()
    assert _approval_check() == (False, False) and _bulk_reload() == (False, False)


def test_a_live_always_for_an_unconfirmed_key_saves_it_and_a_hand_removal_revokes_it(gateway_session, monkeypatch):
    """A failed save left its key on disk, hidden. A person then answers Always for that key: that is a saved
    rule now (already on disk), not a poisoned one, and it stays a file grant, so removing it by hand revokes it."""
    faults = _fail_read_back_and_rollback(monkeypatch)
    assert gate.save_permanent_grants(["recursive delete"]) is False
    faults.restore()
    assert "recursive delete" in _saved_rules() and _approval_check() == (False, False)
    gate._persist_choice("chat-b", "always", ["recursive delete"])
    assert _keys_active(["recursive delete"]) and gate.permanently_covers(["recursive delete"])
    assert not any(gate.unverified.stale.values())
    _set_rules([k for k in _saved_rules() if k != "recursive delete"])
    assert not _keys_active(["recursive delete"])


def _reload_spanning(monkeypatch, *, scope=contextlib.nullcontext, write_raises=False, **faults):
    """Run a require_written save of ``recursive delete`` (with *faults*, see :class:`_ConfigFaults`) across one
    bulk reload's whole read window. The reload (under *scope*) takes its marker snapshot and pauses before it
    reads; the save's first write of the key lets it read (*write_raises*: ``save_config`` then raises, the
    write landed) and the reload pauses again until the save has settled and an ordinary check has run.
    Returns ``(save result, check during the pause, reload result, reload reads)``."""
    real_read = gate._read_permanent_allowlist
    entered, may_read, did_read, may_publish = (threading.Event() for _ in range(4))
    reads, result = [], []

    def read(*args, **kwargs):
        if threading.current_thread().name != "reload":
            return real_read(*args, **kwargs)
        reads.append(1)
        first = len(reads) == 1
        if first:
            entered.set()  # the snapshot is taken: no marker yet
            assert may_read.wait(10)
        got = real_read(*args, **kwargs)
        if first:
            did_read.set()
            assert may_publish.wait(10)
        return got

    def let_it_read(cfg):
        if not may_read.is_set() and "recursive delete" in (cfg.get("command_allowlist") or []):
            may_read.set()
            assert did_read.wait(10)  # the reload's read holds the written, unverified key
            if write_raises:
                raise OSError("disk full after the write")

    def reload():
        with scope():
            result.append(_bulk_reload())
    monkeypatch.setattr(gate, "_read_permanent_allowlist", read)
    thread = threading.Thread(name="reload", target=reload)
    thread.start()
    try:
        assert entered.wait(10)
        shims = _ConfigFaults(monkeypatch, thread=threading.current_thread(), after_save=let_it_read, **faults)
        saved = gate.save_permanent_grants(["recursive delete"])
        shims.restore()
        during = _approval_check()  # not blocked behind the paused reload
    finally:
        may_read.set()
        may_publish.set()
        thread.join(10)
    monkeypatch.setattr(gate, "_read_permanent_allowlist", real_read)
    return saved, during, result, len(reads)


@pytest.mark.parametrize("read_back_fails", [True, False], ids=["rolled-back", "verified"])
def test_bulk_reload_spanning_a_whole_save_publishes_only_a_fresh_read(gateway_session, read_back_fails, monkeypatch):
    """The reload's snapshot predates the save's marker and its publication follows the rollback that cleared
    it: no marker is visible at either end, yet its read held the unverified write. It must not publish (or
    return) the key; it reads again with saves held off. Control: after a verified save the key is published."""
    published = not read_back_fails
    saved, during, result, _ = _reload_spanning(monkeypatch, load_fails=_after(1) if read_back_fails else None)
    assert saved is published and during == (published,) * 2
    assert result == [(published,) * 2]
    with gate._lock:
        governing, key = gate._governing_set()
        assert ("recursive delete" in governing) is published
        assert ("recursive delete" in gate._permanent_baseline_by_home.get(key, set())) is published
    assert ("recursive delete" in _saved_rules()) is published
    assert _keys_active(["recursive delete"]) is published
    assert not any(gate.unverified.pending.values()) and not any(gate.unverified.stale.values())


def test_a_write_that_lands_then_raises_stays_hidden_from_a_spanning_reload(gateway_session, monkeypatch):
    """``save_config`` writes the key and then raises: the confirming read finds it on disk, so it stays hidden
    from a reload spanning the save, from checks and from coverage, until a retry verifies it."""
    saved, during, result, _ = _reload_spanning(monkeypatch, write_raises=True)
    assert saved is False and during == (False, False) and result == [(False, False)]
    assert "recursive delete" in _saved_rules()
    assert _approval_check() == (False, False) and _bulk_reload() == (False, False)
    assert gate.permanently_covers(["recursive delete"]) is False
    assert gate.save_permanent_grants(["recursive delete"]) is True
    assert _keys_active(["recursive delete"]) and gate.permanently_covers(["recursive delete"])


@pytest.mark.parametrize("read_back_fails", [True, False], ids=["rolled-back", "verified"])
def test_reload_in_another_scope_with_an_older_baseline_publishes_only_the_outcome(gateway_session, monkeypatch,
                                                                                    read_back_fails):
    """The bound-scope bucket last synced while the key was on disk (its baseline still holds it); the operator
    then removed it, seen only unscoped. An unscoped save writes it again and a bound-scope reload reads the
    unverified write and pauses; the save rolls back. That older baseline is no evidence of the save's outcome:
    the reload must not publish the key. Control: a verified save is published in the bound bucket too."""
    published = not read_back_fails
    _set_rules(["recursive delete"])
    with _bound_to_launch_home():
        assert _keys_active(["recursive delete"])
    _set_rules([])
    assert not _keys_active(["recursive delete"])
    real_read, read_done, release, result = gate._read_permanent_allowlist, threading.Event(), threading.Event(), []

    def read(*args, **kwargs):
        got = real_read(*args, **kwargs)
        if threading.current_thread().name == "reload" and not read_done.is_set():
            read_done.set()
            assert release.wait(10)
        return got

    def bound_reload():
        with _bound_to_launch_home():
            result.append(_bulk_reload())

    def after_save(cfg):
        if not result and "recursive delete" in (cfg.get("command_allowlist") or []):
            result.append(threading.Thread(name="reload", target=bound_reload))
            result[0].start()
            assert read_done.wait(10)
    faults = _ConfigFaults(monkeypatch, thread=threading.current_thread(), after_save=after_save,
                           load_fails=_after(1) if read_back_fails else None)
    monkeypatch.setattr(gate, "_read_permanent_allowlist", read)
    try:
        assert gate.save_permanent_grants(["recursive delete"]) is published
        faults.restore()
    finally:
        release.set()
        if result:
            result[0].join(10)
    assert result[1] == (published,) * 2
    with _bound_to_launch_home(), gate._lock:
        governing, key = gate._governing_set()
        assert key and ("recursive delete" in governing) is published
        assert ("recursive delete" in gate._permanent_baseline_by_home.get(key, set())) is published
    with _bound_to_launch_home():
        assert _keys_active(["recursive delete"]) is published


def test_a_malformed_allowlist_does_not_confirm_a_stale_key_removed(gateway_session, monkeypatch):
    """A failed save and rollback left the key on disk, stale. An unrelated malformed edit (a non-string item)
    keeps the key in the list: ordinary checks read the value as empty, as before, but that is no removal. After
    the repair the key is still hidden; a genuine removal retires it, and a later hand re-add is honoured."""
    _set_rules(["kept *"])
    gate.load_permanent_allowlist()
    faults = _fail_read_back_and_rollback(monkeypatch)
    assert gate.save_permanent_grants(["recursive delete"]) is False
    faults.restore()
    assert _saved_rules() == {"kept *", "recursive delete"} and _approval_check() == (False, False)
    _set_rules(["kept *", "recursive delete", 7])
    assert _approval_check() == (False, False) and _bulk_reload() == (False, False)
    assert not gate._is_permanently_approved("kept *")  # a malformed value still governs as empty
    _set_rules(["kept *", "recursive delete"])  # repaired; the key was never removed
    assert gate._is_permanently_approved("kept *")
    assert _approval_check() == (False, False) and _bulk_reload() == (False, False)
    assert gate.permanently_covers(["recursive delete"]) is False
    _set_rules(["kept *"])  # genuinely removed: the marker retires
    assert not _keys_active(["recursive delete"]) and not any(gate.unverified.stale.values())
    _set_rules(["kept *", "recursive delete"])  # a later hand re-add is honoured
    assert _keys_active(["recursive delete"]) and gate.permanently_covers(["recursive delete"])
    assert gate._is_permanently_approved("kept *")


def test_a_malformed_confirming_read_keeps_the_failed_save_hidden(gateway_session, monkeypatch):
    """The write lands and its read-back and rollback fail; the confirming read then finds the list malformed
    (an unrelated edit). That shows nothing about the written key: it stays hidden once the file reads clean."""
    from hermes_cli import config
    _set_rules(["kept *"])
    gate.load_permanent_allowlist()
    faults = _fail_read_back_and_rollback(monkeypatch)
    real_readonly = faults.real_readonly

    def malformed(*args, **kwargs):
        return {**real_readonly(*args, **kwargs), "command_allowlist": ["kept *", "recursive delete", 7]}
    monkeypatch.setattr(config, "load_config_readonly", malformed)
    assert gate.save_permanent_grants(["recursive delete"]) is False
    faults.restore()
    assert _saved_rules() == {"kept *", "recursive delete"}
    assert _approval_check() == (False, False) and _bulk_reload() == (False, False)
    assert gate.permanently_covers(["recursive delete"]) is False
    assert gate._is_permanently_approved("kept *")
