"""Tests for live OAuth provider auth health, monitor transitions, and CLI notice twin."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from hermes_cli.provider_auth_health import (
    AuthHealthStatus,
    StaleReason,
    evaluate_provider_auth_health,
    verify_and_restore_provider_auth,
)
from hermes_cli.provider_auth_monitor import (
    notify_auth_surface_failure,
    register_health_listener,
    report_provider_auth_failure,
    report_provider_auth_restored,
    reset_monitor_state_for_tests,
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
    with patch("hermes_cli.provider_auth_health._probe_codex_active") as probe, \
         patch("hermes_cli.provider_auth_health._clear_dead_pool_rows", return_value=1) as clear_pool:
        health = verify_and_restore_provider_auth("openai-codex", newly_minted=True)
    assert health.status is AuthHealthStatus.HEALTHY
    probe.assert_not_called()
    clear_pool.assert_called_once_with("openai-codex")


def test_hybrid_verify_manual_refresh_catches_server_revoked_401():
    with patch(
        "hermes_cli.auth_codex.resolve_codex_runtime_credentials",
        return_value={"api_key": "tok-revoked", "base_url": "https://chatgpt.com/backend-api/codex"},
    ), patch(
        "hermes_cli.provider_auth_health._probe_codex_active",
        return_value=(False, "Codex rejected the token (HTTP 401). Sign in again."),
    ):
        health = verify_and_restore_provider_auth("openai-codex", newly_minted=False)
    assert health.status is AuthHealthStatus.STALE
    assert health.reason is StaleReason.API_REJECTED_401
    assert "401" in health.detail


def test_monitor_emits_once_per_transition_and_clears_on_restore():
    seen = []
    unsub = register_health_listener(seen.append)
    try:
        report_provider_auth_failure("openai-codex", "HTTP 401")
        report_provider_auth_failure("openai-codex", "HTTP 401")  # duplicate suppressed
        assert len(seen) == 1
        assert seen[0].status is AuthHealthStatus.STALE

        with patch("hermes_cli.provider_auth_health._clear_dead_pool_rows", return_value=0):
            report_provider_auth_restored("openai-codex", newly_minted=True)
        assert len(seen) == 2
        assert seen[1].status is AuthHealthStatus.HEALTHY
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


def test_cli_notice_twin_dismissal_and_restore():
    track = ProviderAuthNoticeTrack()
    stale = {
        "provider": "openai-codex",
        "provider_label": "OpenAI Codex",
        "status": "stale",
        "reason": "api_rejected_401",
        "detail": "Token expired",
        "flow": "device_code",
        "cli_command": "hermes auth add openai-codex",
        "checked_at": 100.0,
    }
    changed, restored = apply_provider_auth_event(track, stale)
    assert changed and restored is None
    assert len(visible_stale_providers(track)) == 1
    assert "hermes auth add openai-codex" in format_stale_cli_notice(stale)

    assert provider_auth_banner_key(stale) is not None
    assert dismiss_provider_auth_banner(track, stale) is True
    assert visible_stale_providers(track) == []

    # A different failure detail changes the banner key and resurfaces.
    stale2 = {**stale, "detail": "Refresh token revoked"}
    apply_provider_auth_event(track, stale2)
    assert len(visible_stale_providers(track)) == 1

    # Restoring to healthy clears dismissals and reports restored.
    healthy = {**stale2, "status": "healthy", "reason": None, "detail": ""}
    changed, restored = apply_provider_auth_event(track, healthy)
    assert changed and restored is not None
    assert visible_stale_providers(track) == []
    assert "reconnected" in format_restored_cli_notice(restored)
