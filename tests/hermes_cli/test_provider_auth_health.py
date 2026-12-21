"""Tests for live OAuth provider auth health, monitor transitions, and CLI notice tracker."""

from __future__ import annotations

import json
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from hermes_cli import provider_auth_monitor as mon
from hermes_cli.provider_auth_health import (
    AuthHealthStatus,
    StaleReason,
    TransientAuthEvalError,
    _load_anthropic_owned_state,
    _refresh_hermes_anthropic_pkce,
    _resolve_anthropic_oauth_bearer_only,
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


def test_evaluate_absent_for_unconfigured_codex():
    with patch("hermes_cli.auth.get_provider_auth_state", return_value=None), \
         patch("hermes_cli.auth.read_credential_pool", return_value=[]):
        assert evaluate_provider_auth_health("openai-codex", attempt_refresh=False).status is AuthHealthStatus.ABSENT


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
    resolve_kw = (
        {"side_effect": resolve_error}
        if resolve_error is not None
        else {"return_value": {"api_key": "tok-1", "base_url": "https://chatgpt.com/backend-api/codex"}}
    )
    with patch("hermes_cli.auth_codex.resolve_codex_runtime_credentials", autospec=True, **resolve_kw) as resolve, \
         patch("hermes_cli.provider_auth_health._probe_codex_active", return_value=probe_result or ("accepted", "")):
        health = verify_and_restore_provider_auth("openai-codex")
    assert health.status is expected_status
    assert health.reason is expected_reason
    assert resolve.call_count == 1


def test_anthropic_pool_refresh_skips_dead_rows_and_classifies_network_none_as_transient(tmp_path):
    """Covers dead-row skip, pool-only refresh, post-commit rotation safety, and Astra #5 / 2b F1 transient None."""
    future_ms = int((time.time() + 3600) * 1000)

    # 1. Dead unexpired row 0 must not shadow usable row 1 on Refresh.
    dead_row = SimpleNamespace(
        id="r0", auth_type="oauth", source="manual:hermes_pkce",
        access_token="revoked-tok", refresh_token="rt-0", expires_at_ms=future_ms, last_status="dead",
    )
    live_row = SimpleNamespace(
        id="r1", auth_type="oauth", source="manual:hermes_pkce",
        access_token="working-tok", refresh_token="rt-1", expires_at_ms=future_ms, last_status="ok",
    )
    probed: list[str] = []
    with patch("agent.anthropic_credentials.read_hermes_oauth_credentials", return_value=None), \
         patch("agent.credential_pool.load_pool", return_value=SimpleNamespace(entries=lambda: [dead_row, live_row])), \
         patch("hermes_cli.provider_auth_health._probe_anthropic_active", side_effect=lambda t: (probed.append(t) or ("accepted", ""))):
        assert verify_and_restore_provider_auth("anthropic").status is AuthHealthStatus.HEALTHY
    assert probed == ["working-tok"]

    # 2. Pool-only expired entry refreshes through pool._refresh_entry; returning None while exhausted -> transient.
    expired_row = SimpleNamespace(
        id="r2", auth_type="oauth", source="manual:hermes_pkce",
        access_token="exp-tok", refresh_token="rt-2", expires_at_ms=1, last_status="ok",
    )

    class _TransientNonePool:
        def entries(self):
            return [expired_row]

        def _refresh_entry(self, entry, *, force=False):
            assert force is True
            entry.last_status = "exhausted"

    with patch("agent.anthropic_credentials.read_hermes_oauth_credentials", return_value=None), \
         patch("agent.credential_pool.load_pool", return_value=_TransientNonePool()):
        with pytest.raises(TransientAuthEvalError):
            evaluate_provider_auth_health("anthropic", attempt_refresh=True, raise_on_transient=True)
        manual = verify_and_restore_provider_auth("anthropic")
        assert manual.status is AuthHealthStatus.STALE
        assert manual.reason is StaleReason.PROBE_UNREACHABLE

    # 3. Post-commit pool error adopts rotated file token instead of failing or replaying old RT.
    oauth_file = tmp_path / ".anthropic_oauth.json"
    oauth_file.write_text(json.dumps({"accessToken": "old", "refreshToken": "OLD_RT", "expiresAt": 1}), encoding="utf-8")

    class _RotatingFailPool:
        def entries(self):
            return [expired_row]

        def _refresh_entry(self, _entry, *, force=False):
            oauth_file.write_text(
                json.dumps({"accessToken": "rotated-acc", "refreshToken": "NEW_RT", "expiresAt": future_ms}),
                encoding="utf-8",
            )
            raise RuntimeError("post-commit error")

    with patch("agent.credential_pool.load_pool", return_value=_RotatingFailPool()), \
         patch("agent.anthropic_credentials._get_hermes_oauth_file", return_value=oauth_file):
        assert _refresh_hermes_anthropic_pkce({"accessToken": "old", "refreshToken": "OLD_RT", "expiresAt": 1}) == "rotated-acc"

    # 4. Pool load failure without hermes creds raises TransientAuthEvalError.
    with patch("agent.anthropic_credentials.read_hermes_oauth_credentials", return_value=None), \
         patch("agent.credential_pool.load_pool", side_effect=OSError("disk error")):
        with pytest.raises(TransientAuthEvalError):
            _load_anthropic_owned_state()


def test_monitor_transitions_and_surface_failure_filtering():
    seen = []
    unsub = register_health_listener(seen.append)
    try:
        # Non-oauth, non-auth layer, and unwatched providers are ignored.
        for bad in (
            {"layer": "auth", "auth_kind": "api_key", "provider": "anthropic"},
            {"layer": "network", "auth_kind": "oauth", "provider": "openai-codex"},
            {"layer": "auth", "auth_kind": "oauth", "provider": "openrouter"},
        ):
            notify_auth_surface_failure(bad)
        assert seen == []

        notify_auth_surface_failure({"layer": "auth", "auth_kind": "oauth", "provider": "anthropic"})
        notify_auth_surface_failure({"layer": "auth", "auth_kind": "oauth", "provider": "anthropic"})  # deduped
        assert len(seen) == 1 and seen[0].status is AuthHealthStatus.STALE

        with patch(
            "hermes_cli.provider_auth_monitor.verify_and_restore_provider_auth",
            return_value=make_health("anthropic", AuthHealthStatus.HEALTHY),
        ):
            report_provider_auth_restored("anthropic")
        assert len(seen) == 2 and seen[1].status is AuthHealthStatus.HEALTHY

        # Greptile P1: if a live 401 lands mid-probe, report_provider_auth_restored must return the committed STALE record.
        def _probe_with_concurrent_401(slug: str, **_kw):
            report_provider_auth_failure(slug, "HTTP 401")
            return make_health(slug, AuthHealthStatus.HEALTHY)

        with patch("hermes_cli.provider_auth_monitor.verify_and_restore_provider_auth", side_effect=_probe_with_concurrent_401):
            returned = report_provider_auth_restored("anthropic")
        assert returned.status is AuthHealthStatus.STALE
        assert returned.reason is StaleReason.API_REJECTED_401
    finally:
        unsub()


@pytest.mark.parametrize(
    ("initial_reason", "eval_status", "expected_after"),
    [
        (StaleReason.API_REJECTED_401, AuthHealthStatus.HEALTHY, AuthHealthStatus.STALE),
        (StaleReason.API_REJECTED_401, AuthHealthStatus.ABSENT, AuthHealthStatus.STALE),
        (StaleReason.PROBE_UNREACHABLE, AuthHealthStatus.HEALTHY, AuthHealthStatus.HEALTHY),
    ],
)
def test_timer_tick_preservation_matrix(tmp_path, initial_reason, eval_status, expected_after):
    home = tmp_path / "home"
    home.mkdir()
    with patch("hermes_cli.provider_auth_monitor._current_home_path", return_value=home):
        report_provider_auth_failure("anthropic", "err", reason=initial_reason)
        with patch(
            "hermes_cli.provider_auth_monitor.evaluate_provider_auth_health",
            side_effect=lambda p, **kw: make_health(p, eval_status),
        ):
            mon._evaluate_home_once(home, attempt_refresh=True, changed_providers=None)
        snap = {h.provider: h for h in snapshot_provider_auth_health()}
        assert snap["anthropic"].status is expected_after


def test_in_flight_changed_provider_eval_does_not_erase_concurrent_401(tmp_path):
    """Astra #4: a live 401 landing during a changed-provider evaluation must not be overwritten by HEALTHY."""
    home = tmp_path / "home"
    home.mkdir()
    with patch("hermes_cli.provider_auth_monitor._current_home_path", return_value=home):
        def _eval_with_concurrent_401(provider: str, **_kw):
            report_provider_auth_failure(provider, "HTTP 401")
            return make_health(provider, AuthHealthStatus.HEALTHY)

        with patch("hermes_cli.provider_auth_monitor.evaluate_provider_auth_health", side_effect=_eval_with_concurrent_401):
            mon._evaluate_home_once(home, attempt_refresh=False, changed_providers={"openai-codex"})
        snap = {h.provider: h for h in snapshot_provider_auth_health()}
        assert snap["openai-codex"].status is AuthHealthStatus.STALE
        assert snap["openai-codex"].reason is StaleReason.API_REJECTED_401


def test_monitor_loop_file_watch_bookkeeping_rejected_and_real_rotation(tmp_path):
    """Bookkeeping writes and rejected writes keep 401 STALE; only a genuine post-rejection rotation clears it."""
    home = tmp_path / "home"
    home.mkdir()
    auth_file = home / "auth.json"
    doc = {
        "providers": {"openai-codex": {"tokens": {"access_token": "tok-1", "refresh_token": "rt-1"}}},
        "credential_pool": {
            "anthropic": [{
                "id": "a1", "auth_type": "oauth", "source": "manual:hermes_pkce",
                "access_token": "anth-1", "refresh_token": "art-1", "last_status": "ok",
            }],
        },
    }
    auth_file.write_text(json.dumps(doc), encoding="utf-8")

    with patch("hermes_cli.provider_auth_monitor._current_home_path", return_value=home):
        report_provider_auth_failure("openai-codex", "HTTP 401")
        report_provider_auth_failure("anthropic", "HTTP 401")

        stop_event = threading.Event()
        tick = 0

        def _fake_wait(_timeout: float) -> bool:
            nonlocal tick
            tick += 1
            if tick == 1:
                # Bookkeeping write on anthropic + rejected token write on codex -> both stay STALE.
                doc["credential_pool"]["anthropic"][0]["last_status"] = "exhausted"
                doc["providers"]["openai-codex"]["tokens"]["access_token"] = "tok-rejected"
                auth_file.write_text(json.dumps(doc), encoding="utf-8")
                st = os.stat(auth_file)
                os.utime(auth_file, (st.st_atime, st.st_mtime + 10.0))
                report_provider_auth_failure("openai-codex", "HTTP 401")
                return False
            if tick == 2:
                # Genuine post-rejection rotation on anthropic -> clears anthropic while codex stays STALE.
                doc["credential_pool"]["anthropic"][0]["access_token"] = "anth-2"
                auth_file.write_text(json.dumps(doc), encoding="utf-8")
                st = os.stat(auth_file)
                os.utime(auth_file, (st.st_atime, st.st_mtime + 20.0))
                return False
            stop_event.set()
            return True

        with patch.object(stop_event, "wait", side_effect=_fake_wait), \
             patch("hermes_cli.provider_auth_monitor.evaluate_provider_auth_health", side_effect=lambda p, **kw: make_health(p, AuthHealthStatus.HEALTHY)):
            mon._monitor_loop(stop_event)

        snap = {h.provider: h for h in snapshot_provider_auth_health()}
        assert snap["openai-codex"].status is AuthHealthStatus.STALE
        assert snap["anthropic"].status is AuthHealthStatus.HEALTHY


def test_notify_queue_binds_each_events_owning_profile_home(tmp_path):
    """When profile B publishes while profile A is draining, B's callback runs under B's home."""
    from hermes_constants import get_hermes_home
    from tests.waiting import wait_until

    home_a = (tmp_path / "profile-a").resolve()
    home_b = (tmp_path / "profile-b").resolve()
    home_a.mkdir()
    home_b.mkdir()
    observed: list[tuple[str, str]] = []
    entered_a = threading.Event()
    release_a = threading.Event()

    def _listener(health):
        observed.append((health.detail, str(get_hermes_home().resolve())))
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
        wait_until(lambda: len(mon._notify_queue) == 1, timeout=5.0)
        release_a.set()
        t_a.join(timeout=5.0)
        t_b.join(timeout=5.0)
        assert observed == [("from-A", str(home_a)), ("from-B", str(home_b))]
    finally:
        unsub()


def test_cli_notice_tracker_freshness_profile_isolation_and_formatting():
    track = ProviderAuthNoticeTrack()
    stale = {
        "provider": "openai-codex",
        "provider_label": "OpenAI Codex",
        "profile": "work",
        "status": "stale",
        "reason": "api_rejected_401",
        "detail": "Token expired",
        "cli_command": "hermes auth add openai-codex",
        "checked_at": 200.0,
    }
    assert apply_provider_auth_event(track, stale) == (True, None)
    assert apply_provider_auth_event(track, stale) == (False, None)  # duplicate suppressed
    # Delayed older healthy snapshot must not clear newer live stale.
    assert apply_provider_auth_event(track, {**stale, "status": "healthy", "checked_at": 100.0}) == (False, None)
    assert "hermes auth add openai-codex" in format_stale_cli_notice(stale)
    assert "verification unavailable" in format_stale_cli_notice({**stale, "reason": "probe_unreachable"})

    # Newer healthy restores; absent clears.
    changed, restored = apply_provider_auth_event(track, {**stale, "status": "healthy", "checked_at": 210.0})
    assert changed and restored is not None and "reconnected" in format_restored_cli_notice(restored)
    assert apply_provider_auth_event(track, {**stale, "status": "absent", "checked_at": 220.0}) == (True, None)
