"""Tests for live OAuth provider auth health, monitor transitions, and CLI notice twin."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from hermes_cli.provider_auth_health import (
    AuthHealthStatus,
    StaleReason,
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
    dismiss_provider_auth_banner,
    format_restored_cli_notice,
    format_stale_cli_notice,
    provider_auth_banner_key,
    visible_stale_providers,
)


@pytest.fixture(autouse=True)
def _clean_monitor():
    reset_monitor_state_for_tests()
    yield
    reset_monitor_state_for_tests()


def test_evaluate_absent_for_unconfigured_providers():
    with patch("hermes_cli.auth._load_auth_store", return_value={}), \
         patch("hermes_cli.auth._load_provider_state", return_value=None), \
         patch("hermes_cli.auth.read_credential_pool", return_value=[]):
        health = evaluate_provider_auth_health("openai-codex", attempt_refresh=False)
    assert health.status is AuthHealthStatus.ABSENT


def test_hybrid_verify_newly_minted_returns_healthy_without_probe():
    with patch("hermes_cli.provider_auth_health._probe_codex_active") as probe:
        health = verify_and_restore_provider_auth("openai-codex", newly_minted=True)
    assert health.status is AuthHealthStatus.HEALTHY
    probe.assert_not_called()


def test_codex_checks_use_real_runtime_resolver_signature():
    with patch(
        "hermes_cli.auth_codex.resolve_codex_runtime_credentials",
        autospec=True,
        return_value={"api_key": "test", "base_url": "https://chatgpt.com/backend-api/codex"},
    ) as resolve, patch(
        "hermes_cli.provider_auth_health._probe_codex_active",
        return_value=("accepted", ""),
    ), patch("hermes_cli.auth._load_auth_store", return_value={}), \
         patch("hermes_cli.auth._load_provider_state", return_value={"tokens": {}}), \
         patch("hermes_cli.auth.read_credential_pool", return_value=[]):
        assert verify_and_restore_provider_auth("openai-codex").status is AuthHealthStatus.HEALTHY
        assert evaluate_provider_auth_health("openai-codex").status is AuthHealthStatus.HEALTHY
        assert resolve.call_count >= 2


def test_hybrid_verify_manual_refresh_catches_server_revoked_401():
    def _strict_codex_resolve(*, force_refresh: bool = False, refresh_if_expiring: bool = True,
                              refresh_skew_seconds: int = 300, read_only: bool = False):
        return {"api_key": "tok-revoked", "base_url": "https://chatgpt.com/backend-api/codex"}

    with patch("hermes_cli.auth_codex.resolve_codex_runtime_credentials", side_effect=_strict_codex_resolve), \
         patch(
             "hermes_cli.provider_auth_health._probe_codex_active",
             return_value=("rejected", "Codex rejected the token (HTTP 401). Sign in again."),
         ):
        health = verify_and_restore_provider_auth("openai-codex", newly_minted=False)
    assert health.status is AuthHealthStatus.STALE
    assert health.reason is StaleReason.API_REJECTED_401
    assert "401" in health.detail


def test_hybrid_verify_manual_refresh_does_not_false_green_on_5xx_or_timeout():
    def _strict_codex_resolve(*, force_refresh: bool = False, refresh_if_expiring: bool = True,
                              refresh_skew_seconds: int = 300, read_only: bool = False):
        return {"api_key": "tok-live", "base_url": "https://chatgpt.com/backend-api/codex"}

    with patch("hermes_cli.auth_codex.resolve_codex_runtime_credentials", side_effect=_strict_codex_resolve), \
         patch(
             "hermes_cli.provider_auth_health._probe_codex_active",
             return_value=("unknown", "Could not verify Codex token (HTTP 503). Click Refresh to retry."),
         ):
        health = verify_and_restore_provider_auth("openai-codex", newly_minted=False)
    assert health.status is AuthHealthStatus.STALE
    assert health.reason is StaleReason.PROBE_UNREACHABLE


def test_codex_manual_refresh_classifies_raw_transport_error_as_probe_unreachable():
    import httpx

    with patch(
        "hermes_cli.auth_codex.resolve_codex_runtime_credentials",
        side_effect=httpx.ConnectError("production-path connect failure"),
    ):
        health = verify_and_restore_provider_auth("openai-codex", newly_minted=False)
    assert health.status is AuthHealthStatus.STALE
    assert health.reason is StaleReason.PROBE_UNREACHABLE


def test_hermes_pkce_refresh_uses_pool_lock_for_pool_only_and_never_runs_unlocked_fallback():
    """Issues 3 & 4: pool-only Anthropic refreshes via pool._refresh_entry; no unlocked fallback when pool is absent."""
    from types import SimpleNamespace
    from hermes_cli.provider_auth_health import _refresh_hermes_anthropic_pkce, _resolve_anthropic_oauth_bearer_only

    with patch("agent.credential_pool.load_pool", return_value=None), \
         patch("agent.anthropic_credentials.refresh_anthropic_oauth_pure") as pure_post:
        assert _refresh_hermes_anthropic_pkce({"accessToken": "old", "refreshToken": "rt", "expiresAt": 1}) is None
    pure_post.assert_not_called()

    expired_entry = SimpleNamespace(
        auth_type="oauth",
        source="manual:hermes_pkce",
        access_token="expired-tok",
        refresh_token="pool-rt",
        expires_at_ms=1,
        last_status="ok",
    )

    class _FakePool:
        def __init__(self):
            self.calls = 0

        def entries(self):
            return [expired_entry]

        def _refresh_entry(self, entry, *, force=False):
            self.calls += 1
            assert force is True
            return SimpleNamespace(access_token="fresh-pool-tok")

    fake_pool = _FakePool()
    with patch("agent.anthropic_credentials.read_hermes_oauth_credentials", return_value=None), \
         patch("agent.credential_pool.load_pool", return_value=fake_pool):
        tok = _resolve_anthropic_oauth_bearer_only(allow_refresh=True)
    assert tok == "fresh-pool-tok"
    assert fake_pool.calls == 1


def test_anthropic_refresh_skips_dead_unexpired_row_and_probes_usable_account():
    """Greptile R5 Issue 3: dead unexpired row 0 must not shadow usable row 1 during Refresh."""
    import time
    from types import SimpleNamespace

    future_ms = int((time.time() + 3600) * 1000)
    dead_row = SimpleNamespace(
        auth_type="oauth",
        source="manual:hermes_pkce",
        access_token="revoked-tok",
        refresh_token="revoked-rt",
        expires_at_ms=future_ms,
        last_status="dead",
    )
    live_row = SimpleNamespace(
        auth_type="oauth",
        source="manual:hermes_pkce",
        access_token="working-tok",
        refresh_token="working-rt",
        expires_at_ms=future_ms,
        last_status="ok",
    )
    fake_pool = SimpleNamespace(entries=lambda: [dead_row, live_row])
    probed: list[str] = []

    def _probe(tok: str, **_kw):
        probed.append(tok)
        return "accepted", ""

    with patch("agent.anthropic_credentials.read_hermes_oauth_credentials", return_value=None), \
         patch("agent.credential_pool.load_pool", return_value=fake_pool), \
         patch("hermes_cli.provider_auth_health._probe_anthropic_active", side_effect=_probe):
        health = verify_and_restore_provider_auth("anthropic")

    assert health.status is AuthHealthStatus.HEALTHY
    assert probed == ["working-tok"]


def test_monitor_emits_once_per_transition_and_clears_on_restore():
    seen = []
    unsub = register_health_listener(seen.append)
    try:
        report_provider_auth_failure("openai-codex", "HTTP 401")
        report_provider_auth_failure("openai-codex", "HTTP 401")  # duplicate suppressed
        assert len(seen) == 1
        assert seen[0].status is AuthHealthStatus.STALE

        report_provider_auth_restored("openai-codex", newly_minted=True)
        assert len(seen) == 2
        assert seen[1].status is AuthHealthStatus.HEALTHY

        # Routine token save while already healthy must not re-broadcast.
        report_provider_auth_restored("openai-codex", newly_minted=True)
        assert len(seen) == 2
    finally:
        unsub()


def test_notify_auth_surface_failure_ignores_api_key_providers():
    seen = []
    unsub = register_health_listener(seen.append)
    try:
        notify_auth_surface_failure({"layer": "auth", "auth_kind": "api_key", "provider": "anthropic"}, "bad key")
        assert seen == []
        notify_auth_surface_failure({"layer": "auth", "auth_kind": "oauth", "provider": "anthropic"}, "expired")
        assert len(seen) == 1
        assert seen[0].provider == "anthropic"
        assert seen[0].status is AuthHealthStatus.STALE
    finally:
        unsub()


def test_cli_notice_twin_dismissal_profile_isolation_and_restore():
    track = ProviderAuthNoticeTrack()
    stale_a = {
        "provider": "openai-codex",
        "provider_label": "OpenAI Codex",
        "profile": "work",
        "status": "stale",
        "reason": "api_rejected_401",
        "detail": "Token expired",
        "flow": "device_code",
        "cli_command": "hermes auth add openai-codex",
        "checked_at": 100.0,
    }
    stale_b = {**stale_a, "profile": "personal"}
    changed, restored = apply_provider_auth_event(track, stale_a)
    assert changed and restored is None
    apply_provider_auth_event(track, stale_b)
    assert len(visible_stale_providers(track)) == 2
    assert "hermes auth add openai-codex" in format_stale_cli_notice(stale_a)
    assert "/auth refresh" not in format_stale_cli_notice(stale_a)

    # Restoring personal profile must NOT clear work profile's stale banner.
    healthy_b = {**stale_b, "status": "healthy", "reason": None, "detail": ""}
    changed, restored = apply_provider_auth_event(track, healthy_b)
    assert changed and restored is not None
    assert len(visible_stale_providers(track)) == 1
    assert visible_stale_providers(track)[0]["profile"] == "work"

    assert provider_auth_banner_key(stale_a) is not None
    assert dismiss_provider_auth_banner(track, stale_a) is True
    assert visible_stale_providers(track) == []

    # A different failure detail changes the banner key and resurfaces.
    stale_a2 = {**stale_a, "detail": "Refresh token revoked"}
    apply_provider_auth_event(track, stale_a2)
    assert len(visible_stale_providers(track)) == 1

    # Restoring to healthy clears dismissals and reports restored.
    healthy_a = {**stale_a2, "status": "healthy", "reason": None, "detail": ""}
    changed, restored = apply_provider_auth_event(track, healthy_a)
    assert changed and restored is not None
    assert visible_stale_providers(track) == []
    assert "reconnected" in format_restored_cli_notice(restored)


def test_timer_tick_does_not_overwrite_concurrent_live_401(tmp_path):
    """P1: a concurrent live 401 landing during a timer evaluation must not be overwritten by HEALTHY."""
    import threading
    from hermes_cli import provider_auth_monitor as mon

    home = tmp_path / "home"
    home.mkdir()
    events: list[tuple[str, object]] = []
    unsub = register_health_listener(
        lambda h: events.append((h.status.value, h.reason)) if h.provider == "openai-codex" else None
    )
    gate = threading.Event()
    reached = threading.Event()

    def _slow_eval(provider: str, *, attempt_refresh: bool = True, profile=None, **_kw):
        if provider == "openai-codex":
            reached.set()
            gate.wait(timeout=5.0)
            return make_health("openai-codex", AuthHealthStatus.HEALTHY, profile=profile)
        return make_health(provider, AuthHealthStatus.ABSENT, profile=profile)

    try:
        with patch("hermes_cli.provider_auth_monitor.evaluate_provider_auth_health", side_effect=_slow_eval):
            t = threading.Thread(target=mon._evaluate_home_once, args=(home,), kwargs={"attempt_refresh": True})
            t.start()
            assert reached.wait(timeout=5.0)
            with patch("hermes_cli.provider_auth_monitor._current_home_path", return_value=home):
                report_provider_auth_failure("openai-codex", "HTTP 401")
            gate.set()
            t.join(timeout=5.0)
        with patch("hermes_cli.provider_auth_monitor._current_home_path", return_value=home):
            snap = {h.provider: h for h in snapshot_provider_auth_health()}
        assert snap["openai-codex"].status is AuthHealthStatus.STALE
        assert snap["openai-codex"].reason is StaleReason.API_REJECTED_401
        assert events == [("stale", StaleReason.API_REJECTED_401)]
    finally:
        unsub()


def test_pool_only_anthropic_relogin_fingerprints_credential_pool_and_clears_401(tmp_path):
    """P1: writing manual:hermes_pkce to credential_pool.anthropic in auth.json clears sticky 401."""
    import json
    from hermes_cli import provider_auth_monitor as mon

    home = tmp_path / "home"
    home.mkdir()
    auth_file = home / "auth.json"
    auth_file.write_text(json.dumps({"providers": {}, "credential_pool": {}}), encoding="utf-8")

    fp_before = mon._provider_auth_json_fingerprint(home, "anthropic")
    auth_file.write_text(
        json.dumps({
            "providers": {},
            "credential_pool": {
                "anthropic": [{"id": "acc1", "auth_type": "oauth", "source": "manual:hermes_pkce", "access_token": "tok-1"}]
            },
        }),
        encoding="utf-8",
    )
    fp_after = mon._provider_auth_json_fingerprint(home, "anthropic")
    assert fp_after != fp_before

    with patch("hermes_cli.provider_auth_monitor._current_home_path", return_value=home):
        report_provider_auth_failure("anthropic", "HTTP 401")
        with patch(
            "hermes_cli.provider_auth_monitor.evaluate_provider_auth_health",
            side_effect=lambda p, **kw: make_health(
                p, AuthHealthStatus.HEALTHY if p == "anthropic" else AuthHealthStatus.ABSENT
            ),
        ):
            # Timer tick preserves 401; provider-specific changed_providers clears it.
            mon._evaluate_home_once(home, attempt_refresh=True, changed_providers=None)
            assert {h.provider: h for h in snapshot_provider_auth_health()}["anthropic"].status is AuthHealthStatus.STALE
            mon._evaluate_home_once(home, attempt_refresh=False, changed_providers={"anthropic"})
            assert {h.provider: h for h in snapshot_provider_auth_health()}["anthropic"].status is AuthHealthStatus.HEALTHY


def test_probe_unreachable_self_clears_on_timer_and_avoids_expired_wording(tmp_path):
    """P2: PROBE_UNREACHABLE uses non-expired wording and clears on timer ticks when healthy."""
    from hermes_cli import provider_auth_monitor as mon

    home = tmp_path / "home"
    home.mkdir()
    notice = format_stale_cli_notice({
        "provider": "openai-codex",
        "provider_label": "OpenAI Codex",
        "status": "stale",
        "reason": "probe_unreachable",
        "detail": "Could not reach Codex to verify token. Click Refresh to retry.",
        "cli_command": "hermes auth add openai-codex",
    })
    assert "OAuth expired" not in notice
    assert "verification unavailable" in notice

    with patch("hermes_cli.provider_auth_monitor._current_home_path", return_value=home):
        report_provider_auth_failure("openai-codex", "unreachable", reason=StaleReason.PROBE_UNREACHABLE)
        with patch(
            "hermes_cli.provider_auth_monitor.evaluate_provider_auth_health",
            return_value=make_health("openai-codex", AuthHealthStatus.HEALTHY),
        ):
            mon._evaluate_home_once(home, attempt_refresh=True, changed_providers=None)
        snap = {h.provider: h for h in snapshot_provider_auth_health()}
        assert snap["openai-codex"].status is AuthHealthStatus.HEALTHY


def test_anthropic_pkce_pool_refresh_error_never_replays_old_refresh_token(tmp_path):
    """P2: if pool._refresh_entry rotates and raises, never replay pre-call refreshToken."""
    import json
    import time
    from types import SimpleNamespace
    from hermes_cli.provider_auth_health import _refresh_hermes_anthropic_pkce

    oauth_file = tmp_path / ".anthropic_oauth.json"
    oauth_file.write_text(
        json.dumps({"accessToken": "old-tok", "refreshToken": "OLD_RT", "expiresAt": 1}),
        encoding="utf-8",
    )
    entry = SimpleNamespace(auth_type="oauth", source="manual:hermes_pkce", refresh_token="OLD_RT")

    class _RotatingFailPool:
        def entries(self):
            return [entry]

        def _refresh_entry(self, _entry, *, force=False):
            oauth_file.write_text(
                json.dumps({
                    "accessToken": "rotated-acc",
                    "refreshToken": "ROTATED_NEW_RT",
                    "expiresAt": int((time.time() + 3600) * 1000),
                }),
                encoding="utf-8",
            )
            raise RuntimeError("post-commit error")

    with patch("agent.credential_pool.load_pool", return_value=_RotatingFailPool()), \
         patch("agent.anthropic_credentials._get_hermes_oauth_file", return_value=oauth_file), \
         patch("agent.anthropic_credentials.refresh_anthropic_oauth_pure") as pure_post:
        tok = _refresh_hermes_anthropic_pkce({"accessToken": "old-tok", "refreshToken": "OLD_RT", "expiresAt": 1})
    assert tok == "rotated-acc"
    pure_post.assert_not_called()


def test_notify_auth_surface_failure_guards_layer_and_watched_providers():
    seen = []
    unsub = register_health_listener(seen.append)
    try:
        notify_auth_surface_failure({"layer": "network", "auth_kind": "oauth", "provider": "openai-codex"}, "err")
        notify_auth_surface_failure({"layer": "auth", "auth_kind": "oauth", "provider": "openrouter"}, "err")
        assert seen == []
    finally:
        unsub()


def test_monitor_loop_bookkeeping_write_does_not_clear_active_401(tmp_path):
    """P1: changing only credential_pool[*].last_status across _monitor_loop polls must keep 401 STALE."""
    import json
    import os
    import threading
    from hermes_cli import provider_auth_monitor as mon

    home = tmp_path / "home"
    home.mkdir()
    auth_file = home / "auth.json"
    base_doc = {
        "providers": {},
        "credential_pool": {
            "openai-codex": [{
                "id": "c1", "auth_type": "oauth", "source": "codex",
                "access_token": "tok-codex", "refresh_token": "rt-codex", "last_status": "ok",
            }],
            "anthropic": [{
                "id": "a1", "auth_type": "oauth", "source": "manual:hermes_pkce",
                "access_token": "tok-anth", "refresh_token": "rt-anth", "last_status": "ok",
            }],
        },
    }
    auth_file.write_text(json.dumps(base_doc), encoding="utf-8")

    with patch("hermes_cli.provider_auth_monitor._current_home_path", return_value=home):
        report_provider_auth_failure("openai-codex", "HTTP 401")
        report_provider_auth_failure("anthropic", "HTTP 401")

        stop_event = threading.Event()
        waits = 0

        def _fake_wait(_timeout: float) -> bool:
            nonlocal waits
            waits += 1
            if waits == 1:
                updated = json.loads(auth_file.read_text(encoding="utf-8"))
                updated["credential_pool"]["openai-codex"][0]["last_status"] = "exhausted"
                updated["credential_pool"]["anthropic"][0]["last_status"] = "exhausted"
                auth_file.write_text(json.dumps(updated), encoding="utf-8")
                st = os.stat(auth_file)
                os.utime(auth_file, (st.st_atime, st.st_mtime + 10.0))
                return False
            stop_event.set()
            return True

        with patch.object(stop_event, "wait", side_effect=_fake_wait), \
             patch(
                 "hermes_cli.provider_auth_monitor.evaluate_provider_auth_health",
                 side_effect=lambda p, **kw: make_health(p, AuthHealthStatus.HEALTHY),
             ):
            mon._monitor_loop(stop_event)

        snap = {h.provider: h for h in snapshot_provider_auth_health()}
        assert snap["openai-codex"].status is AuthHealthStatus.STALE
        assert snap["openai-codex"].reason is StaleReason.API_REJECTED_401
        assert snap["anthropic"].status is AuthHealthStatus.STALE
        assert snap["anthropic"].reason is StaleReason.API_REJECTED_401


def test_manual_refresh_rejected_probe_is_not_overridden_by_token_write_hook(tmp_path):
    """P1: token refresh inside manual Refresh must not spawn a newly_minted=True thread overriding a 401 probe."""
    import threading
    from hermes_cli.auth_codex import _save_codex_tokens

    home = tmp_path / "home"
    home.mkdir()
    events: list[tuple[str, object]] = []
    unsub = register_health_listener(lambda h: events.append((h.status.value, h.reason)))

    def _refresh_that_writes(**_kw):
        with patch("hermes_cli.auth._auth_file_path", return_value=home / "auth.json"):
            _save_codex_tokens({"access_token": "tok-new", "refresh_token": "rt-new"})
        return {"api_key": "tok-new", "base_url": "https://chatgpt.com/backend-api/codex"}

    try:
        with patch("hermes_cli.provider_auth_monitor._current_home_path", return_value=home), \
             patch("hermes_cli.auth_codex.resolve_codex_runtime_credentials", side_effect=_refresh_that_writes), \
             patch("hermes_cli.provider_auth_health._probe_codex_active", return_value=("rejected", "HTTP 401")):
            health = report_provider_auth_restored("openai-codex", newly_minted=False)
        for t in list(threading.enumerate()):
            if t.name.startswith("hermes-auth-restored-"):
                t.join(timeout=2.0)
        with patch("hermes_cli.provider_auth_monitor._current_home_path", return_value=home):
            snap = {h.provider: h for h in snapshot_provider_auth_health()}
        assert health.status is AuthHealthStatus.STALE
        assert snap["openai-codex"].status is AuthHealthStatus.STALE
        assert snap["openai-codex"].reason is StaleReason.API_REJECTED_401
        assert events == [("stale", StaleReason.API_REJECTED_401)]
    finally:
        unsub()


def test_timer_tick_preserves_401_on_absent_and_pool_load_error(tmp_path):
    """P2: ABSENT (e.g. borrowed-only Anthropic) and load_pool exceptions must not clear active 401 on timer ticks."""
    from hermes_cli import provider_auth_monitor as mon
    from hermes_cli.provider_auth_health import TransientAuthEvalError, _anthropic_hermes_oauth_state

    home = tmp_path / "home"
    home.mkdir()
    with patch("agent.anthropic_credentials.read_hermes_oauth_credentials", return_value=None), \
         patch("agent.credential_pool.load_pool", side_effect=OSError("disk error")):
        with pytest.raises(TransientAuthEvalError):
            _anthropic_hermes_oauth_state()

    with patch("hermes_cli.provider_auth_monitor._current_home_path", return_value=home):
        report_provider_auth_failure("anthropic", "HTTP 401")
        with patch(
            "hermes_cli.provider_auth_monitor.evaluate_provider_auth_health",
            side_effect=lambda p, **kw: make_health(p, AuthHealthStatus.ABSENT),
        ):
            mon._evaluate_home_once(home, attempt_refresh=True, changed_providers=None)
        snap = {h.provider: h for h in snapshot_provider_auth_health()}
        assert snap["anthropic"].status is AuthHealthStatus.STALE
        assert snap["anthropic"].reason is StaleReason.API_REJECTED_401


def test_completion_payload_has_no_auth_health_side_effect_on_deferred_replay():
    """P2: replaying completion_payload after re-login must not flip HEALTHY back to STALE."""
    from gateway.session_settlement_recovery import completion_payload

    report_provider_auth_restored("openai-codex", newly_minted=True)
    row = {"admission_id": "adm-1", "session_id": "s-1", "payload": {}}
    settled = {"outcome": "failed"}
    captured = {
        "result": {
            "failed": True,
            "error_surface": {"layer": "auth", "auth_kind": "oauth", "provider": "openai-codex"},
        }
    }
    completion_payload(row, settled, "", captured)
    snap = {h.provider: h for h in snapshot_provider_auth_health()}
    assert snap["openai-codex"].status is AuthHealthStatus.HEALTHY


def test_rejected_refresh_write_is_not_cleared_by_next_file_watch_poll(tmp_path):
    """Issue 9: write -> rejected probe -> next poll keeps API_REJECTED_401 until a LATER credential change."""
    import json
    import os
    import threading
    from hermes_cli import provider_auth_monitor as mon

    home = tmp_path / "home"
    home.mkdir()
    auth_file = home / "auth.json"
    auth_file.write_text(
        json.dumps({"providers": {"openai-codex": {"tokens": {"access_token": "tok-1", "refresh_token": "rt-1"}}}}),
        encoding="utf-8",
    )

    with patch("hermes_cli.provider_auth_monitor._current_home_path", return_value=home):
        stop_event = threading.Event()
        waits = 0

        def _fake_wait(_timeout: float) -> bool:
            nonlocal waits
            waits += 1
            if waits == 1:
                # Simulate manual Refresh rotating auth.json, then active probe rejecting tok-2.
                auth_file.write_text(
                    json.dumps({
                        "providers": {"openai-codex": {"tokens": {"access_token": "tok-2", "refresh_token": "rt-2"}}}
                    }),
                    encoding="utf-8",
                )
                st = os.stat(auth_file)
                os.utime(auth_file, (st.st_atime, st.st_mtime + 10.0))
                report_provider_auth_failure("openai-codex", "HTTP 401")
                return False
            stop_event.set()
            return True

        with patch.object(stop_event, "wait", side_effect=_fake_wait), \
             patch(
                 "hermes_cli.provider_auth_monitor.evaluate_provider_auth_health",
                 side_effect=lambda p, **kw: make_health(p, AuthHealthStatus.HEALTHY),
             ):
            mon._monitor_loop(stop_event)

        snap = {h.provider: h for h in snapshot_provider_auth_health()}
        assert snap["openai-codex"].status is AuthHealthStatus.STALE
        assert snap["openai-codex"].reason is StaleReason.API_REJECTED_401


def test_notify_queue_binds_each_events_owning_profile_home(tmp_path):
    """Issue 5: when profile B publishes while profile A is draining, B's callback runs under B's home."""
    import threading
    from hermes_constants import get_hermes_home
    from hermes_cli import provider_auth_monitor as mon

    home_a = (tmp_path / "profile-a").resolve()
    home_b = (tmp_path / "profile-b").resolve()
    home_a.mkdir()
    home_b.mkdir()
    observed: list[tuple[str, str]] = []
    entered_a = threading.Event()
    release_a = threading.Event()

    def _listener(health):
        cur = str(get_hermes_home().resolve())
        observed.append((health.detail, cur))
        if health.detail == "from-A":
            entered_a.set()
            release_a.wait(timeout=5.0)

    unsub = register_health_listener(_listener)
    try:
        key_a, _ = mon._register_watched_home(home_a)
        key_b, _ = mon._register_watched_home(home_b)
        t_a = threading.Thread(
            target=mon._publish_if_changed,
            args=(key_a, make_health("openai-codex", AuthHealthStatus.STALE, detail="from-A")),
            kwargs={"owner_home": home_a},
        )
        t_a.start()
        assert entered_a.wait(timeout=5.0)
        t_b = threading.Thread(
            target=mon._publish_if_changed,
            args=(key_b, make_health("openai-codex", AuthHealthStatus.STALE, detail="from-B")),
            kwargs={"owner_home": home_b},
        )
        t_b.start()
        from tests.waiting import wait_until
        wait_until(lambda: len(mon._notify_queue) == 1, timeout=5.0)
        release_a.set()
        t_a.join(timeout=5.0)
        t_b.join(timeout=5.0)
        assert observed == [("from-A", str(home_a)), ("from-B", str(home_b))]
    finally:
        unsub()
