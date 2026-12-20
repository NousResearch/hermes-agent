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


def test_hermes_pkce_refresh_persists_rotated_snake_case_tokens(tmp_path):
    import json
    from hermes_cli.provider_auth_health import _refresh_hermes_anthropic_pkce

    oauth_file = tmp_path / ".anthropic_oauth.json"
    oauth_file.write_text(
        json.dumps({"accessToken": "old-tok", "refreshToken": "old-ref", "expiresAt": 1}),
        encoding="utf-8",
    )
    fake_oauth_response = {
        "access_token": "new-access-tok",
        "refresh_token": "new-refresh-tok",
        "expires_in": 3600,
    }
    with patch("agent.credential_pool.load_pool", return_value=None), \
         patch("agent.anthropic_credentials._post_oauth_token", return_value=fake_oauth_response), \
         patch("agent.anthropic_credentials._get_hermes_oauth_file", return_value=oauth_file):
        token = _refresh_hermes_anthropic_pkce({"accessToken": "old-tok", "refreshToken": "old-ref", "expiresAt": 1})
    assert token == "new-access-tok"
    saved = json.loads(oauth_file.read_text(encoding="utf-8"))
    assert saved["accessToken"] == "new-access-tok"
    assert saved["refreshToken"] == "new-refresh-tok"
    assert saved["expiresAt"] > 1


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
