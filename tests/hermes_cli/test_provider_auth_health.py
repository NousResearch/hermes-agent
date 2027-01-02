"""Property-based & invariant tests for OAuth provider auth health, monitor, and CLI notice tracker."""

from __future__ import annotations

import json
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from hypothesis import given, settings, strategies as st

from hermes_cli import provider_auth_monitor as mon
from hermes_cli.provider_auth_health import (
    AuthHealthStatus,
    StaleReason,
    TransientAuthEvalError,
    _load_anthropic_owned_state,
    _refresh_hermes_anthropic_pkce,
    evaluate_provider_auth_health,
    make_health,
    verify_and_restore_provider_auth,
)
from hermes_cli.provider_auth_monitor import (
    notify_auth_surface_failure,
    register_health_listener,
    report_provider_auth_failure,
    report_provider_auth_restored,
    reset_monitor_state_for_tests,
    snapshot_provider_auth_health,
)
from hermes_cli.provider_auth_notice import (
    ProviderAuthNoticeTrack,
    apply_provider_auth_event,
    format_restored_cli_notice,
    format_stale_cli_notice,
)


@pytest.fixture(autouse=True)
def _clean_monitor():
    reset_monitor_state_for_tests()
    yield
    reset_monitor_state_for_tests()


@settings(max_examples=40, deadline=None)
@given(
    ops=st.lists(
        st.sampled_from([
            "live_401",
            "timer_healthy",
            "timer_absent",
            "timer_transient",
            "concurrent_401_eval",
            "concurrent_401_refresh",
            "manual_refresh_ok",
            "changed_healthy",
        ]),
        min_size=1,
        max_size=18,
    )
)
def test_property_monitor_state_machine_invariants(tmp_path_factory, ops):
    """Proves 4 monitor invariants over arbitrary action sequences:
    1. Timer ticks (healthy/absent/transient) NEVER clear an active live 401.
    2. In-flight eval or Refresh interrupted by a concurrent 401 NEVER overwrites the 401,
       and ``report_provider_auth_restored`` returns the committed STALE record.
    3. Only a clean manual Refresh or post-rejection file-change eval clears a live 401.
    4. Non-401 states transition normally without dangling stale reasons.
    """
    reset_monitor_state_for_tests()
    home = tmp_path_factory.mktemp("home")
    provider, expected_is_401 = "anthropic", False

    with patch("hermes_cli.provider_auth_monitor._current_home_path", return_value=home):
        def _run_eval_401(p, **_kw):
            report_provider_auth_failure(p, "HTTP 401")
            return make_health(p, AuthHealthStatus.HEALTHY)

        def _timer(status: AuthHealthStatus):
            with patch("hermes_cli.provider_auth_monitor.evaluate_provider_auth_health", return_value=make_health(provider, status)):
                mon._evaluate_home_once(home, attempt_refresh=True, changed_providers=None)
            return expected_is_401

        def _timer_transient():
            with patch("hermes_cli.provider_auth_monitor.evaluate_provider_auth_health", side_effect=TransientAuthEvalError("offline")):
                mon._evaluate_home_once(home, attempt_refresh=True, changed_providers=None)
            return expected_is_401

        def _concurrent_eval():
            with patch("hermes_cli.provider_auth_monitor.evaluate_provider_auth_health", side_effect=_run_eval_401):
                mon._evaluate_home_once(home, attempt_refresh=False, changed_providers={provider})
            return True

        def _concurrent_refresh():
            with patch("hermes_cli.provider_auth_monitor.verify_and_restore_provider_auth", side_effect=_run_eval_401):
                returned = report_provider_auth_restored(provider)
            assert returned.status is AuthHealthStatus.STALE and returned.reason is StaleReason.API_REJECTED_401
            return True

        def _manual_ok():
            with patch("hermes_cli.provider_auth_monitor.verify_and_restore_provider_auth", return_value=make_health(provider, AuthHealthStatus.HEALTHY)):
                assert report_provider_auth_restored(provider).status is AuthHealthStatus.HEALTHY
            return False

        def _changed_ok():
            with patch("hermes_cli.provider_auth_monitor.evaluate_provider_auth_health", return_value=make_health(provider, AuthHealthStatus.HEALTHY)):
                mon._evaluate_home_once(home, attempt_refresh=False, changed_providers={provider})
            return False

        dispatch = {
            "live_401": lambda: (report_provider_auth_failure(provider, "HTTP 401"), True)[1],
            "timer_healthy": lambda: _timer(AuthHealthStatus.HEALTHY),
            "timer_absent": lambda: _timer(AuthHealthStatus.ABSENT),
            "timer_transient": _timer_transient,
            "concurrent_401_eval": _concurrent_eval,
            "concurrent_401_refresh": _concurrent_refresh,
            "manual_refresh_ok": _manual_ok,
            "changed_healthy": _changed_ok,
        }
        for op in ops:
            expected_is_401 = dispatch[op]()
            snap = {h.provider: h for h in snapshot_provider_auth_health()}
            if expected_is_401:
                assert snap[provider].status is AuthHealthStatus.STALE and snap[provider].reason is StaleReason.API_REJECTED_401
            elif provider in snap:
                assert snap[provider].status is AuthHealthStatus.HEALTHY


@settings(max_examples=40, deadline=None)
@given(
    events=st.lists(
        st.tuples(
            st.sampled_from(["openai-codex", "anthropic"]),
            st.sampled_from([None, "work"]),
            st.sampled_from(["stale", "healthy", "absent"]),
            st.integers(min_value=1, max_value=500),
        ),
        min_size=1,
        max_size=25,
    )
)
def test_property_cli_notice_freshness_and_profile_isolation(events):
    """Proves older checked_at NEVER overwrites newer state and (profile, provider) keys never collide."""
    track = ProviderAuthNoticeTrack()
    oracle_ts: dict[tuple[str, str], int] = {}
    oracle_status: dict[tuple[str, str], str] = {}

    for provider, profile, status, ts in events:
        payload = {
            "provider": provider,
            "provider_label": provider,
            "profile": profile,
            "status": status,
            "reason": "api_rejected_401" if status == "stale" else None,
            "detail": "expired" if status == "stale" else "",
            "cli_command": f"hermes auth add {provider}",
            "checked_at": float(ts),
        }
        changed, restored = apply_provider_auth_event(track, payload)
        key = (profile or "", provider)
        if ts < oracle_ts.get(key, 0):
            assert not changed and restored is None
        else:
            prev_status = oracle_status.get(key)
            oracle_ts[key] = ts
            if status == "absent":
                oracle_status.pop(key, None)
                assert restored is None
            else:
                oracle_status[key] = status
                if prev_status == "stale" and status == "healthy":
                    assert restored is not None and "reconnected" in format_restored_cli_notice(restored)
        if status == "stale":
            assert provider in format_stale_cli_notice(payload) or "hermes auth add" in format_stale_cli_notice(payload)


@pytest.mark.parametrize(
    ("probe_result", "resolve_error", "expected_status", "expected_reason"),
    [
        (("accepted", ""), None, AuthHealthStatus.HEALTHY, None),
        (("rejected", "HTTP 401"), None, AuthHealthStatus.STALE, StaleReason.API_REJECTED_401),
        (("unknown", "HTTP 503"), None, AuthHealthStatus.STALE, StaleReason.PROBE_UNREACHABLE),
        (None, httpx.ConnectError("offline"), AuthHealthStatus.STALE, StaleReason.PROBE_UNREACHABLE),
    ],
)
def test_codex_manual_refresh_uses_real_signature_and_classifies_outcomes(
    probe_result, resolve_error, expected_status, expected_reason
):
    def _fake_resolve(*, force_refresh=False, refresh_if_expiring=True, refresh_skew_seconds=0, read_only=False, expected_access_token=None):
        if resolve_error is not None and not read_only:
            raise resolve_error
        return {"api_key": "tok-1", "base_url": "https://chatgpt.com/backend-api/codex"}

    with patch("hermes_cli.auth.get_provider_auth_state", return_value={"tokens": {"access_token": "tok-1"}}), \
         patch("hermes_cli.auth_codex.resolve_codex_runtime_credentials", autospec=True, side_effect=_fake_resolve) as resolve, \
         patch("hermes_cli.provider_auth_health._probe_codex_active", return_value=probe_result or ("accepted", "")):
        health = verify_and_restore_provider_auth("openai-codex")
    assert health.status is expected_status and health.reason is expected_reason
    assert any(call.kwargs.get("refresh_if_expiring") is True for call in resolve.call_args_list)
    with patch("hermes_cli.auth.get_provider_auth_state", return_value=None), \
         patch("hermes_cli.auth.read_credential_pool", return_value=[]):
        assert verify_and_restore_provider_auth("openai-codex").status is AuthHealthStatus.ABSENT


def test_anthropic_spec_dead_row_transient_none_and_post_commit_rotation(tmp_path):
    future_ms = int((time.time() + 3600) * 1000)
    dead = SimpleNamespace(id="r0", auth_type="oauth", source="manual:hermes_pkce", access_token="revoked", refresh_token="rt0", expires_at_ms=future_ms, last_status="dead")
    live = SimpleNamespace(id="r1", auth_type="oauth", source="manual:hermes_pkce", access_token="good", refresh_token="rt1", expires_at_ms=future_ms, last_status="ok")
    probed: list[str] = []
    with patch("agent.anthropic_credentials.read_hermes_oauth_credentials", return_value=None), \
         patch("agent.credential_pool.load_pool", return_value=SimpleNamespace(entries=lambda: [dead, live])), \
         patch("hermes_cli.provider_auth_health._probe_anthropic_active", side_effect=lambda t: (probed.append(t) or ("accepted", ""))):
        assert verify_and_restore_provider_auth("anthropic").status is AuthHealthStatus.HEALTHY
    assert probed == ["good"]

    exp = SimpleNamespace(id="r2", auth_type="oauth", source="manual:hermes_pkce", access_token="exp", refresh_token="rt2", expires_at_ms=1, last_status="ok")

    class _TransientPool:
        entries = staticmethod(lambda: [exp])
        def _refresh_entry(self, entry, *, force=False):
            entry.last_status = "exhausted"

    with patch("agent.anthropic_credentials.read_hermes_oauth_credentials", return_value=None), \
         patch("agent.credential_pool.load_pool", return_value=_TransientPool()):
        with pytest.raises(TransientAuthEvalError):
            evaluate_provider_auth_health("anthropic", attempt_refresh=True, raise_on_transient=True)
        assert verify_and_restore_provider_auth("anthropic").reason is StaleReason.PROBE_UNREACHABLE

    oauth_file = tmp_path / ".anthropic_oauth.json"
    oauth_file.write_text(json.dumps({"accessToken": "old", "refreshToken": "OLD_RT", "expiresAt": 1}), encoding="utf-8")

    class _RotateFailPool:
        entries = staticmethod(lambda: [exp])
        def _refresh_entry(self, _entry, *, force=False):
            oauth_file.write_text(json.dumps({"accessToken": "rotated", "refreshToken": "NEW_RT", "expiresAt": future_ms}), encoding="utf-8")
            raise RuntimeError("post-commit error")

    with patch("agent.credential_pool.load_pool", return_value=_RotateFailPool()), \
         patch("agent.anthropic_credentials._get_hermes_oauth_file", return_value=oauth_file):
        assert _refresh_hermes_anthropic_pkce({"accessToken": "old", "refreshToken": "OLD_RT", "expiresAt": 1}) == "rotated"

    with patch("agent.anthropic_credentials.read_hermes_oauth_credentials", return_value=None), \
         patch("agent.credential_pool.load_pool", side_effect=OSError("disk error")):
        with pytest.raises(TransientAuthEvalError):
            _load_anthropic_owned_state()


def test_late_rejection_and_inconclusive_retry_preserve_verified_and_401_state(tmp_path):
    """Mark M1 + Bear transient recovery:
    1. A late 401 from an older Refresh cannot undo a newer verified HEALTHY replacement (while fresh turn 401s still apply).
    2. live 401 -> manual HTTP 503 (PROBE_UNREACHABLE) -> timer tick must NOT clear back to HEALTHY.
    """
    provider = "openai-codex"
    seen: list[AuthHealthStatus] = []
    unsub = register_health_listener(lambda h: seen.append(h.status))
    try:
        def probe(token, _base):
            if token == "old":
                assert report_provider_auth_restored(provider).status is AuthHealthStatus.HEALTHY
                return "rejected", "HTTP 401"
            return "accepted", ""

        grants = iter([{"api_key": key, "base_url": "https://example.test"} for key in ("old", "new")])

        def _fake_resolve(*, read_only=False, **_kw):
            return {"api_key": "old", "base_url": "https://example.test"} if read_only else next(grants)

        with (
            patch.object(mon, "_current_home_path", return_value=tmp_path),
            patch("hermes_cli.auth.get_provider_auth_state", return_value={"tokens": {"access_token": "old"}}),
            patch("hermes_cli.auth_codex.resolve_codex_runtime_credentials", side_effect=_fake_resolve),
            patch("hermes_cli.provider_auth_health._probe_codex_active", side_effect=probe),
        ):
            report_provider_auth_failure(provider)
            assert report_provider_auth_restored(provider).status is AuthHealthStatus.HEALTHY
            assert seen == [AuthHealthStatus.STALE, AuthHealthStatus.HEALTHY]
            # Fresh turn failure after recovery still marks STALE.
            report_provider_auth_failure(provider)
            assert seen[-1] is AuthHealthStatus.STALE

        # Bear transient recovery: live 401 -> manual 503 (PROBE_UNREACHABLE) -> timer tick stays STALE.
        with (
            patch.object(mon, "_current_home_path", return_value=tmp_path),
            patch("hermes_cli.provider_auth_monitor.verify_and_restore_provider_auth", return_value=make_health(provider, AuthHealthStatus.STALE, reason=StaleReason.PROBE_UNREACHABLE)),
            patch("hermes_cli.provider_auth_monitor.evaluate_provider_auth_health", side_effect=lambda p, **kw: make_health(p, AuthHealthStatus.HEALTHY)),
        ):
            assert report_provider_auth_restored(provider).reason is StaleReason.PROBE_UNREACHABLE
            mon._evaluate_home_once(tmp_path, attempt_refresh=True, changed_providers=None)
            snap = {h.provider: h for h in snapshot_provider_auth_health()}
            assert snap[provider].status is AuthHealthStatus.STALE

        # Greptile P1: two concurrent threads calling Refresh serialize via verify_lock so a later 401
        # after an earlier HEALTHY is recorded instead of discarded by verified_rev.
        first_entered, release_first = threading.Event(), threading.Event()
        outcomes = iter([
            make_health(provider, AuthHealthStatus.HEALTHY),
            make_health(provider, AuthHealthStatus.STALE, reason=StaleReason.API_REJECTED_401),
        ])

        def _serialized_verify(_slug: str, **_kw):
            res = next(outcomes)
            if res.status is AuthHealthStatus.HEALTHY:
                first_entered.set()
                release_first.wait(timeout=5.0)
            return res

        results: list[AuthHealthStatus | None] = [None, None]
        with patch.object(mon, "_current_home_path", return_value=tmp_path), \
             patch("hermes_cli.provider_auth_monitor.verify_and_restore_provider_auth", side_effect=_serialized_verify):
            t1 = threading.Thread(target=lambda: results.__setitem__(0, report_provider_auth_restored(provider).status))
            t2 = threading.Thread(target=lambda: results.__setitem__(1, report_provider_auth_restored(provider).status))
            t1.start()
            assert first_entered.wait(timeout=5.0)
            t2.start()
            release_first.set()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)
            assert results == [AuthHealthStatus.HEALTHY, AuthHealthStatus.STALE]
            assert {h.provider: h for h in snapshot_provider_auth_health()}[provider].status is AuthHealthStatus.STALE
    finally:
        unsub()


def test_surface_filter_file_watch_rotation_and_multiprofile_queue(tmp_path):
    from hermes_constants import get_hermes_home
    from tests.waiting import wait_until

    seen = []
    unsub = register_health_listener(seen.append)
    try:
        for bad in (
            {"layer": "auth", "auth_kind": "api_key", "provider": "anthropic"},
            {"layer": "network", "auth_kind": "oauth", "provider": "openai-codex"},
            {"layer": "auth", "auth_kind": "oauth", "provider": "openrouter"},
        ):
            notify_auth_surface_failure(bad)
        assert seen == []
    finally:
        unsub()

    home = tmp_path / "home"
    home.mkdir()
    auth_file = home / "auth.json"
    doc = {
        "providers": {"openai-codex": {"tokens": {"access_token": "tok-1", "refresh_token": "rt-1"}}},
        "credential_pool": {"anthropic": [{"id": "a1", "auth_type": "oauth", "source": "manual:hermes_pkce", "access_token": "anth-1", "refresh_token": "art-1", "last_status": "ok"}]},
    }
    auth_file.write_text(json.dumps(doc), encoding="utf-8")
    with patch("hermes_cli.provider_auth_monitor._current_home_path", return_value=home):
        report_provider_auth_failure("openai-codex", "HTTP 401")
        report_provider_auth_failure("anthropic", "HTTP 401")
        stop_event, tick = threading.Event(), 0

        def _fake_wait(_t: float) -> bool:
            nonlocal tick
            tick += 1
            if tick == 1:
                doc["credential_pool"]["anthropic"][0]["last_status"] = "exhausted"
                doc["providers"]["openai-codex"]["tokens"]["access_token"] = "tok-rejected"
                auth_file.write_text(json.dumps(doc), encoding="utf-8")
                st_res = os.stat(auth_file)
                os.utime(auth_file, (st_res.st_atime, st_res.st_mtime + 10.0))
                report_provider_auth_failure("openai-codex", "HTTP 401")
                return False
            if tick == 2:
                doc["credential_pool"]["anthropic"][0]["access_token"] = "anth-2"
                auth_file.write_text(json.dumps(doc), encoding="utf-8")
                st_res = os.stat(auth_file)
                os.utime(auth_file, (st_res.st_atime, st_res.st_mtime + 20.0))
                return False
            stop_event.set()
            return True

        with patch.object(stop_event, "wait", side_effect=_fake_wait), \
             patch("hermes_cli.provider_auth_monitor.evaluate_provider_auth_health", side_effect=lambda p, **kw: make_health(p, AuthHealthStatus.HEALTHY)):
            mon._monitor_loop(stop_event)
        snap = {h.provider: h for h in snapshot_provider_auth_health()}
        assert snap["openai-codex"].status is AuthHealthStatus.STALE
        assert snap["anthropic"].status is AuthHealthStatus.HEALTHY

    reset_monitor_state_for_tests()
    home_a, home_b = (tmp_path / "pa").resolve(), (tmp_path / "pb").resolve()
    home_a.mkdir()
    home_b.mkdir()
    observed, entered_a, release_a = [], threading.Event(), threading.Event()

    def _listener(health):
        observed.append((health.detail, str(get_hermes_home().resolve())))
        if health.detail == "from-A":
            entered_a.set()
            release_a.wait(timeout=5.0)

    unsub = register_health_listener(_listener)
    try:
        key_a, _ = mon._register_watched_home(home_a)
        key_b, _ = mon._register_watched_home(home_b)
        t_a = threading.Thread(target=mon._publish_if_changed, args=(key_a, make_health("openai-codex", AuthHealthStatus.STALE, detail="from-A")), kwargs={"owner_home": home_a})
        t_b = threading.Thread(target=mon._publish_if_changed, args=(key_b, make_health("openai-codex", AuthHealthStatus.STALE, detail="from-B")), kwargs={"owner_home": home_b})
        t_a.start()
        assert entered_a.wait(timeout=5.0)
        t_b.start()
        wait_until(lambda: len(mon._notify_queue) == 1, timeout=5.0)
        release_a.set()
        t_a.join(timeout=5.0)
        t_b.join(timeout=5.0)
        assert observed == [("from-A", str(home_a)), ("from-B", str(home_b))]
    finally:
        unsub()


def test_root_borrowed_login_publishes_once_under_root(tmp_path, monkeypatch):
    """A profile that only borrows root's login reports it under root, not once per profile."""
    from agent.runtime_scope import bind_profile_scope

    root = tmp_path / "root"
    profile = root / "profiles" / "coder"
    profile.mkdir(parents=True)
    (root / "auth.json").write_text(
        json.dumps({"providers": {"nous": {"tokens": {"access_token": "a", "refresh_token": "r"}}}}), encoding="utf-8"
    )
    monkeypatch.setenv("HERMES_HOME", str(root))
    root_key = mon._home_key_and_profile(root)[0]

    with bind_profile_scope(profile, hydrate_secrets=False):
        borrowed = report_provider_auth_failure("nous", "HTTP 401")
        assert borrowed.profile is None
        assert (root_key, "nous") in mon._slots
        assert {key[0] for key in mon._slots if key[1] == "nous"} == {root_key}
        assert {h.provider: h.profile for h in snapshot_provider_auth_health()}["nous"] is None

        evaluated = []

        def _evaluate(provider, **kwargs):
            evaluated.append(kwargs["profile"])
            return make_health(provider, AuthHealthStatus.HEALTHY, profile=kwargs["profile"])

        with patch("hermes_cli.provider_auth_monitor.evaluate_provider_auth_health", side_effect=_evaluate):
            mon._evaluate_home_once(profile, attempt_refresh=False, changed_providers={"nous"})
        assert evaluated == [None]

    # A provider with the profile's own login keeps its profile-scoped payload.
    (profile / "auth.json").write_text(
        json.dumps({"providers": {"anthropic": {"tokens": {"access_token": "p", "refresh_token": "r"}}}}),
        encoding="utf-8",
    )
    with bind_profile_scope(profile, hydrate_secrets=False):
        own = report_provider_auth_failure("anthropic", "HTTP 401")
        assert own.profile == "coder"
        assert (mon._home_key_and_profile(profile)[0], "anthropic") in mon._slots


def test_borrowed_login_identity_runs_under_root_scope(tmp_path, monkeypatch):
    """A borrowed login is evaluated and verified with root bound, not the borrowing profile."""
    from agent.runtime_scope import bind_profile_scope
    from hermes_constants import get_hermes_home

    root = tmp_path / "root"
    profile = root / "profiles" / "coder"
    profile.mkdir(parents=True)
    (root / "auth.json").write_text(
        json.dumps({"providers": {"nous": {"tokens": {"access_token": "a", "refresh_token": "r"}}}}), encoding="utf-8"
    )
    monkeypatch.setenv("HERMES_HOME", str(root))

    seen = []

    def _evaluate(provider, **kwargs):
        seen.append((provider, get_hermes_home().resolve()))
        return make_health(provider, AuthHealthStatus.HEALTHY, profile=kwargs["profile"])

    with bind_profile_scope(profile, hydrate_secrets=False):
        with patch("hermes_cli.provider_auth_monitor.evaluate_provider_auth_health", side_effect=_evaluate):
            snapshot_provider_auth_health()
            mon._evaluate_home_once(profile, attempt_refresh=False, changed_providers={"nous"})
        assert [home for provider, home in seen if provider == "nous"] == [root.resolve(), root.resolve()]

        verified = []

        def _verify(slug, **kwargs):
            verified.append(get_hermes_home().resolve())
            return make_health(slug, AuthHealthStatus.HEALTHY, profile=kwargs["profile"])

        with patch("hermes_cli.provider_auth_monitor.verify_and_restore_provider_auth", side_effect=_verify):
            assert report_provider_auth_restored("nous").profile is None
        assert verified == [root.resolve()]


def test_own_login_becoming_borrowed_retires_profile_slot(tmp_path, monkeypatch):
    """The profile's own stale payload is withdrawn once its login becomes root's."""
    from agent.runtime_scope import bind_profile_scope

    root = tmp_path / "root"
    profile = root / "profiles" / "coder"
    profile.mkdir(parents=True)
    (root / "auth.json").write_text(
        json.dumps({"providers": {"nous": {"tokens": {"access_token": "root", "refresh_token": "r1"}}}}),
        encoding="utf-8",
    )
    profile_auth = profile / "auth.json"
    profile_auth.write_text(
        json.dumps({"providers": {"nous": {"tokens": {"access_token": "own", "refresh_token": "r2"}}}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(root))
    profile_key = mon._home_key_and_profile(profile)[0]

    with bind_profile_scope(profile, hydrate_secrets=False):
        assert report_provider_auth_failure("nous", "HTTP 401").profile == "coder"
        assert mon._slots[(profile_key, "nous")].health.status is AuthHealthStatus.STALE

        profile_auth.unlink()
        assert report_provider_auth_failure("nous", "HTTP 401").profile is None
        retired = mon._slots[(profile_key, "nous")].health
        assert retired.status is AuthHealthStatus.ABSENT
        assert retired.profile == "coder"


def test_profile_anthropic_oauth_file_keeps_login_profile_owned(tmp_path, monkeypatch):
    """A profile's own .anthropic_oauth.json means the login is not root-inherited."""
    from agent.runtime_scope import bind_profile_scope

    root = tmp_path / "root"
    profile = root / "profiles" / "coder"
    profile.mkdir(parents=True)
    (root / "auth.json").write_text(
        json.dumps({"providers": {"anthropic": {"tokens": {"access_token": "root", "refresh_token": "r"}}}}),
        encoding="utf-8",
    )
    (profile / ".anthropic_oauth.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    profile_key = mon._home_key_and_profile(profile)[0]
    root_key = mon._home_key_and_profile(root)[0]

    with bind_profile_scope(profile, hydrate_secrets=False):
        assert report_provider_auth_failure("anthropic", "HTTP 401").profile == "coder"
        assert (profile_key, "anthropic") in mon._slots
        assert (root_key, "anthropic") not in mon._slots


def test_profile_inherits_login_honors_own_anthropic_login(tmp_path, monkeypatch):
    from hermes_cli.login_inheritance import profile_inherits_login

    root = tmp_path / "root"
    profile = root / "profiles" / "coder"
    profile.mkdir(parents=True)
    (root / "auth.json").write_text(
        json.dumps({"providers": {"anthropic": {"tokens": {"access_token": "root", "refresh_token": "r"}}}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(root))

    assert profile_inherits_login(profile, "anthropic") is True
    (profile / ".anthropic_oauth.json").write_text("{}", encoding="utf-8")
    assert profile_inherits_login(profile, "anthropic") is False


def test_borrowed_profile_file_change_keeps_root_active_401(tmp_path, monkeypatch):
    from agent.runtime_scope import bind_profile_scope

    root = tmp_path / "root"
    profile = root / "profiles" / "coder"
    profile.mkdir(parents=True)
    (root / "auth.json").write_text(
        json.dumps({"providers": {"nous": {"tokens": {"access_token": "a", "refresh_token": "r"}}}}), encoding="utf-8"
    )
    monkeypatch.setenv("HERMES_HOME", str(root))

    with bind_profile_scope(profile, hydrate_secrets=False):
        assert report_provider_auth_failure("nous", "HTTP 401").profile is None
    root_key = mon._home_key_and_profile(root)[0]

    with patch(
        "hermes_cli.provider_auth_monitor.evaluate_provider_auth_health",
        return_value=make_health("nous", AuthHealthStatus.HEALTHY),
    ):
        mon._evaluate_home_once(profile, attempt_refresh=False, changed_providers={"nous"})

    health = mon._slots[(root_key, "nous")].health
    assert health.status is AuthHealthStatus.STALE
    assert health.reason is StaleReason.API_REJECTED_401


def test_profile_inherits_login_survives_config_backend_unavailable(tmp_path, monkeypatch):
    from hermes_cli import login_inheritance
    from hermes_cli.config_backend import ConfigBackendUnavailable

    root = tmp_path / "root"
    profile = root / "profiles" / "coder"
    profile.mkdir(parents=True)
    (root / "auth.json").write_text('{"providers": {}}', encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))

    def _unavailable(_provider):
        raise ConfigBackendUnavailable("config backend unavailable")

    monkeypatch.setattr(login_inheritance, "login_inherited_from_root", _unavailable)
    assert login_inheritance.profile_inherits_login(profile, "nous") is False


def test_evaluate_home_once_skips_config_backend_unavailable(tmp_path):
    from hermes_cli.config_backend import ConfigBackendUnavailable

    home = tmp_path / "home"
    home.mkdir()

    def _unavailable(*_args, **_kwargs):
        raise ConfigBackendUnavailable("config backend unavailable")

    with patch("hermes_cli.provider_auth_monitor._health_owner", side_effect=_unavailable):
        mon._evaluate_home_once(home, attempt_refresh=False, changed_providers={"nous"})
    assert mon._slots == {}


def test_own_to_borrowed_reemits_cached_root_stale(tmp_path, monkeypatch):
    from agent.runtime_scope import bind_profile_scope

    root = tmp_path / "root"
    profile = root / "profiles" / "coder"
    profile.mkdir(parents=True)
    (root / "auth.json").write_text(
        json.dumps({"providers": {"nous": {"tokens": {"access_token": "root", "refresh_token": "r1"}}}}),
        encoding="utf-8",
    )
    profile_auth = profile / "auth.json"
    profile_auth.write_text(
        json.dumps({"providers": {"nous": {"tokens": {"access_token": "own", "refresh_token": "r2"}}}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(root))

    seen = []
    unsub = register_health_listener(seen.append)
    try:
        with bind_profile_scope(root, hydrate_secrets=False):
            report_provider_auth_failure("nous", "HTTP 401")
        with bind_profile_scope(profile, hydrate_secrets=False):
            report_provider_auth_failure("nous", "HTTP 401")
        seen.clear()

        profile_auth.unlink()
        with bind_profile_scope(profile, hydrate_secrets=False):
            report_provider_auth_failure("nous", "HTTP 401")
    finally:
        unsub()

    assert [(h.profile, h.status) for h in seen] == [("coder", AuthHealthStatus.ABSENT), (None, AuthHealthStatus.STALE)]


def test_evaluate_home_once_skips_config_unavailable_home_scope(tmp_path):
    from contextlib import contextmanager

    from hermes_cli.config_backend import ConfigBackendUnavailable

    home = tmp_path / "home"
    home.mkdir()

    @contextmanager
    def _unavailable(_home):
        raise ConfigBackendUnavailable("config backend unavailable")
        yield

    with patch("agent.runtime_scope.bind_profile_scope", _unavailable):
        mon._evaluate_home_once(home, attempt_refresh=False, changed_providers={"nous"})
    assert mon._slots == {}


def test_anthropic_env_login_uses_the_profiles_own_health_and_refresh(tmp_path, monkeypatch):
    from agent.credential_pool import load_pool
    from agent.runtime_scope import bind_profile_scope
    from hermes_cli.login_inheritance import profile_inherits_login

    root = tmp_path / "root"
    profile = root / "profiles" / "coder"
    profile.mkdir(parents=True)
    (root / ".env").write_text("ANTHROPIC_TOKEN=sk-ant-oat01-root\n", encoding="utf-8")
    (profile / ".env").write_text("ANTHROPIC_TOKEN=sk-ant-oat01-profile\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))

    with bind_profile_scope(root):
        load_pool("anthropic").select()
    with bind_profile_scope(profile):
        load_pool("anthropic").select()

        assert not profile_inherits_login(profile, "anthropic")
        assert report_provider_auth_failure("anthropic", "HTTP 401").profile == "coder"

        probed: list[str] = []

        def _probe(token: str, _base_url: str = "") -> tuple[str, str]:
            probed.append(token)
            return "accepted", ""

        with patch("hermes_cli.provider_auth_health._probe_anthropic_active", side_effect=_probe):
            assert report_provider_auth_restored("anthropic").profile == "coder"
        assert probed == ["sk-ant-oat01-profile"]
