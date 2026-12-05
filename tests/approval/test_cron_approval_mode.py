"""Tests for approvals.cron_mode — configurable approval behavior for cron jobs."""

import pytest

import approval.gate as approval_module
from approval import context as approval_context
from gateway.session_context import clear_session_vars, reset_session_vars, set_session_vars
from approval.gate import check_all_command_guards, check_dangerous_command
from approval.context import _get_cron_approval_mode


@pytest.fixture(autouse=True)
def _clear_approval_state():
    approval_module._permanent_approved.clear()
    # The consecutive-denial tally is process-local session state; leaking it between tests
    # makes a breaker test inherit another test's streak (same session key).
    approval_module._denial_tally.clear()
    approval_module.clear_session("default")
    approval_module.clear_session("test-session")
    reset_session_vars()
    yield
    approval_module._permanent_approved.clear()
    approval_module._denial_tally.clear()
    approval_module.clear_session("default")
    approval_module.clear_session("test-session")
    reset_session_vars()


# ---------------------------------------------------------------------------
# _get_cron_approval_mode() config parsing
# ---------------------------------------------------------------------------

class TestCronApprovalModeParsing:
    def test_default_is_deny(self):
        """When no config is set, cron_mode defaults to 'deny'."""
        from unittest.mock import patch as mock_patch
        with mock_patch("hermes_cli.config.load_config_readonly", return_value={"approvals": {}}):
            assert _get_cron_approval_mode() == "deny"


    def test_explicit_approve(self):
        from unittest.mock import patch as mock_patch
        with mock_patch("hermes_cli.config.load_config_readonly", return_value={"approvals": {"cron_mode": "approve"}}):
            assert _get_cron_approval_mode() == "approve"

    def test_off_maps_to_approve(self):
        """'off' is an alias for 'approve' (matches --yolo semantics)."""
        from unittest.mock import patch as mock_patch
        with mock_patch("hermes_cli.config.load_config_readonly", return_value={"approvals": {"cron_mode": "off"}}):
            assert _get_cron_approval_mode() == "approve"



    def test_case_insensitive(self):
        from unittest.mock import patch as mock_patch
        with mock_patch("hermes_cli.config.load_config_readonly", return_value={"approvals": {"cron_mode": "APPROVE"}}):
            assert _get_cron_approval_mode() == "approve"

    def test_unknown_value_defaults_to_deny(self):
        from unittest.mock import patch as mock_patch
        with mock_patch("hermes_cli.config.load_config_readonly", return_value={"approvals": {"cron_mode": "maybe"}}):
            assert _get_cron_approval_mode() == "deny"

    def test_config_load_failure_defaults_to_deny(self):
        """If config loading fails entirely, default to deny (safe)."""
        from unittest.mock import patch as mock_patch
        with mock_patch("hermes_cli.config.load_config_readonly", side_effect=RuntimeError("config broken")):
            assert _get_cron_approval_mode() == "deny"

    def test_yaml_boolean_false_maps_to_deny(self):
        """YAML 1.1 parses bare 'off' as False. Ensure it maps to deny."""
        from unittest.mock import patch as mock_patch
        with mock_patch("hermes_cli.config.load_config_readonly", return_value={"approvals": {"cron_mode": False}}):
            # str(False) = "False", which is not in the approve set, so deny
            assert _get_cron_approval_mode() == "deny"


# ---------------------------------------------------------------------------
# ContextVar cron detection
# ---------------------------------------------------------------------------

class TestCronContextVarDetection:
    def test_legacy_env_fallback_still_marks_cron(self, monkeypatch):
        monkeypatch.setenv("HERMES_CRON_SESSION", "1")
        assert approval_module._is_cron_approval_context() is True

    def test_explicit_blank_masks_leaked_cron_env_for_gateway_classification(self, monkeypatch):
        monkeypatch.setenv("HERMES_CRON_SESSION", "1")
        monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
        # A chat platform: unattended programmatic platforms (webhook,
        # msgraph_webhook, api_server) are intentionally NOT gateway
        # approval contexts anymore (#37284/#87509) — this test's subject
        # is the blank-cron-ContextVar masking, not platform policy.
        tokens = set_session_vars(platform="telegram", cron_session="")
        try:
            assert approval_module._is_cron_approval_context() is False
            assert approval_module._is_gateway_approval_context() is True
        finally:
            clear_session_vars(tokens)

    def test_scoped_cron_deny_for_dangerous_all_and_execute_code(self, monkeypatch):
        monkeypatch.delenv("HERMES_CRON_SESSION", raising=False)
        monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
        monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
        monkeypatch.delenv("HERMES_EXEC_ASK", raising=False)
        monkeypatch.setattr(approval_module, "_YOLO_MODE_FROZEN", False)
        monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
        monkeypatch.setattr(approval_context, "_get_cron_approval_mode", lambda: "deny")

        tokens = set_session_vars(cron_session="1")
        try:
            dangerous = check_dangerous_command("rm -rf /tmp/stuff", "local")
            combined = check_all_command_guards("rm -rf /tmp/stuff", "local")
            code = approval_module.check_execute_code_guard("import os", "local")
        finally:
            clear_session_vars(tokens)

        assert dangerous["approved"] is False
        assert combined["approved"] is False
        assert code["approved"] is False
        assert code["outcome"] == "blocked"

    def test_non_cron_blank_context_keeps_headless_execute_code_legacy_approved(self, monkeypatch):
        monkeypatch.setenv("HERMES_CRON_SESSION", "1")
        monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
        monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
        monkeypatch.delenv("HERMES_EXEC_ASK", raising=False)
        monkeypatch.setattr(approval_module, "_YOLO_MODE_FROZEN", False)
        monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
        monkeypatch.setattr(approval_context, "_get_cron_approval_mode", lambda: "deny")

        tokens = set_session_vars(cron_session="")
        try:
            result = approval_module.check_execute_code_guard("import os", "local")
        finally:
            clear_session_vars(tokens)

        assert result["approved"] is True


# ---------------------------------------------------------------------------
# check_dangerous_command() with cron session
# ---------------------------------------------------------------------------

class TestCronDenyMode:
    """When HERMES_CRON_SESSION is set and cron_mode=deny, dangerous commands are blocked."""

    def test_dangerous_command_blocked_in_cron_deny_mode(self, monkeypatch):
        monkeypatch.setenv("HERMES_CRON_SESSION", "1")
        monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
        monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
        monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)

        from unittest.mock import patch as mock_patch
        with mock_patch("approval.context._get_cron_approval_mode", return_value="deny"):
            result = check_dangerous_command("rm -rf /tmp/stuff", "local")
            assert not result["approved"]
            assert "BLOCKED" in result["message"]
            assert "cron_mode" in result["message"]

    def test_safe_command_allowed_in_cron_deny_mode(self, monkeypatch):
        """Non-dangerous commands still work even with cron_mode=deny."""
        monkeypatch.setenv("HERMES_CRON_SESSION", "1")
        monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
        monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
        monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)

        from unittest.mock import patch as mock_patch
        with mock_patch("approval.context._get_cron_approval_mode", return_value="deny"):
            result = check_dangerous_command("ls -la", "local")
            assert result["approved"]




class TestCronApproveMode:
    """When HERMES_CRON_SESSION is set and cron_mode=approve, dangerous commands pass through."""

    def test_dangerous_command_allowed_in_cron_approve_mode(self, monkeypatch):
        monkeypatch.setenv("HERMES_CRON_SESSION", "1")
        monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
        monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
        monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)

        from unittest.mock import patch as mock_patch
        with mock_patch("approval.context._get_cron_approval_mode", return_value="approve"):
            result = check_dangerous_command("rm -rf /tmp/stuff", "local")
            assert result["approved"]


# ---------------------------------------------------------------------------
# check_all_command_guards() with cron session
# ---------------------------------------------------------------------------

class TestCronDenyModeAllGuards:
    """The combined guard function also respects cron_mode."""

    def test_dangerous_command_blocked_in_combined_guard(self, monkeypatch):
        monkeypatch.setenv("HERMES_CRON_SESSION", "1")
        monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
        monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
        monkeypatch.delenv("HERMES_EXEC_ASK", raising=False)
        monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)

        from unittest.mock import patch as mock_patch
        with mock_patch("approval.context._get_cron_approval_mode", return_value="deny"):
            result = check_all_command_guards("rm -rf /tmp/stuff", "local")
            assert not result["approved"]
            assert "BLOCKED" in result["message"]

    def test_safe_command_allowed_in_combined_guard(self, monkeypatch):
        monkeypatch.setenv("HERMES_CRON_SESSION", "1")
        monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
        monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
        monkeypatch.delenv("HERMES_EXEC_ASK", raising=False)
        monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)

        from unittest.mock import patch as mock_patch
        with mock_patch("approval.context._get_cron_approval_mode", return_value="deny"):
            result = check_all_command_guards("echo hello", "local")
            assert result["approved"]

    def test_permanent_pattern_key_allows_matching_command_in_cron_deny(self, monkeypatch):
        """A canonical dangerous-pattern key in command_allowlist applies in unattended mode."""
        monkeypatch.setenv("HERMES_CRON_SESSION", "1")
        monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
        monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
        monkeypatch.delenv("HERMES_EXEC_ASK", raising=False)
        monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)
        approval_module.load_permanent({"script execution via heredoc"})

        from unittest.mock import patch as mock_patch
        with mock_patch("approval.context._get_cron_approval_mode", return_value="deny"):
            result = check_all_command_guards("python3 - <<'PY'\nprint('ok')\nPY", "local")

        assert result["approved"] is True

    def test_combined_guard_approve_mode(self, monkeypatch):
        monkeypatch.setenv("HERMES_CRON_SESSION", "1")
        monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
        monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
        monkeypatch.delenv("HERMES_EXEC_ASK", raising=False)
        monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)

        from unittest.mock import patch as mock_patch
        with mock_patch("approval.context._get_cron_approval_mode", return_value="approve"):
            result = check_all_command_guards("rm -rf /tmp/stuff", "local")
            assert result["approved"]

# ---------------------------------------------------------------------------
# Edge cases: cron mode interaction with other approval mechanisms
# ---------------------------------------------------------------------------

class TestCronModeInteractions:
    """Cron mode should NOT interfere with other approval bypass mechanisms."""

    def test_container_env_still_auto_approves(self, monkeypatch):
        """Docker/sandbox environments bypass approvals regardless of cron_mode."""
        monkeypatch.setenv("HERMES_CRON_SESSION", "1")
        monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
        monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
        monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)

        from unittest.mock import patch as mock_patch
        with mock_patch("approval.context._get_cron_approval_mode", return_value="deny"):
            result = check_dangerous_command("rm -rf /", "docker")
            assert result["approved"]

    def test_yolo_overrides_cron_deny(self, monkeypatch):
        """--yolo still bypasses cron_mode=deny for dangerous (non-hardline) commands."""
        monkeypatch.setenv("HERMES_CRON_SESSION", "1")
        monkeypatch.setenv("HERMES_YOLO_MODE", "1")
        monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
        monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)

        # _YOLO_MODE_FROZEN is frozen at module import time (security: prevents
        # prompt injection from runtime-setting HERMES_YOLO_MODE). When the
        # test process imports approval.gate BEFORE this test sets the env,
        # the frozen value is False and yolo-bypass paths don't activate.
        # Patch the module attribute directly to simulate process-startup
        # with HERMES_YOLO_MODE=1.
        from unittest.mock import patch as mock_patch
        import approval.gate
        with (
            mock_patch.object(approval.gate, "_YOLO_MODE_FROZEN", True),
            mock_patch("approval.context._get_cron_approval_mode", return_value="deny"),
        ):
            # Use a dangerous-but-not-hardline command — `rm -rf /` is now
            # hardline-blocked regardless of yolo (see test_hardline_blocklist.py).
            result = check_dangerous_command("rm -rf /tmp/stuff", "local")
            assert result["approved"]

    def test_non_cron_non_interactive_still_auto_approves(self, monkeypatch):
        """Non-cron, non-interactive sessions (e.g. scripted usage) still auto-approve."""
        monkeypatch.delenv("HERMES_CRON_SESSION", raising=False)
        monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
        monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
        monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)

        result = check_dangerous_command("rm -rf /tmp/stuff", "local")
        assert result["approved"]


class TestCronWithGatewayOrigin:
    """Cron jobs originating from a gateway platform must NOT be treated as gateway.

    cron/scheduler.py binds HERMES_SESSION_PLATFORM via contextvars for
    delivery routing (so cron output lands back in the origin chat). The
    API-server approvals work (PR #20311) made check_dangerous_command treat
    any contextvar-bound platform as a gateway session. That would route
    cron-from-telegram/discord/etc. through the gateway pending path with no listener,
    hanging the job instead of respecting approvals.cron_mode.
    """

    def test_cron_with_telegram_origin_uses_cron_mode_not_gateway(self, monkeypatch):
        """Cron + contextvar platform=telegram + cron_mode=deny → BLOCKED, not pending."""
        monkeypatch.setenv("HERMES_CRON_SESSION", "1")
        monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
        monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
        monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)
        monkeypatch.delenv("HERMES_EXEC_ASK", raising=False)

        from gateway.session_context import set_session_vars, clear_session_vars
        tokens = set_session_vars(platform="telegram", chat_id="123")
        try:
            from unittest.mock import patch as mock_patch
            with mock_patch("approval.context._get_cron_approval_mode", return_value="deny"):
                result = check_dangerous_command("rm -rf /tmp/stuff", "local")
                # Cron-mode path: BLOCKED message, NOT pending/approval_required.
                assert not result["approved"]
                assert "BLOCKED" in result["message"]
                assert "cron_mode" in result["message"]
                assert result.get("status") != "approval_required"
        finally:
            clear_session_vars(tokens)

    def test_cron_with_telegram_origin_approve_mode_allows(self, monkeypatch):
        """Cron + contextvar platform=telegram + cron_mode=approve → allowed via cron path."""
        monkeypatch.setenv("HERMES_CRON_SESSION", "1")
        monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
        monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
        monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)
        monkeypatch.delenv("HERMES_EXEC_ASK", raising=False)

        from gateway.session_context import set_session_vars, clear_session_vars
        tokens = set_session_vars(platform="discord", chat_id="456")
        try:
            from unittest.mock import patch as mock_patch
            with mock_patch("approval.context._get_cron_approval_mode", return_value="approve"):
                result = check_dangerous_command("rm -rf /tmp/stuff", "local")
                assert result["approved"]
                # Should NOT be a gateway-approval response.
                assert result.get("status") != "approval_required"
        finally:
            clear_session_vars(tokens)

# ---------------------------------------------------------------------------
# Consecutive-denial breaker in unattended deny mode
# ---------------------------------------------------------------------------

class TestUnattendedDenialBreaker:
    """A refused command must count toward the denial breaker, or an unattended run has no
    stop signal and keeps retrying variations of the same operation.

    2026-12-01 incident: a cron review job whose only tool call was refused repeated the
    refusal 849 times in 14 minutes. Every repeat replayed the whole context, so each call
    grew by ~5,600 tokens, tripped the provider's long-context tier, and drained a fallback
    model's balance to zero before anything ended the run.
    """

    @staticmethod
    def _guarded(monkeypatch, command="rm -rf /tmp/stuff"):
        monkeypatch.setenv("HERMES_CRON_SESSION", "1")
        monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
        monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
        monkeypatch.delenv("HERMES_EXEC_ASK", raising=False)
        monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)
        from unittest.mock import patch as mock_patch
        with mock_patch("approval.context._get_cron_approval_mode", return_value="deny"):
            return check_all_command_guards(command, "local")

    def test_repeated_denials_trip_the_breaker(self, monkeypatch):
        """After denial_breaker_threshold consecutive refusals the message tells the agent to stop."""
        from unittest.mock import patch as mock_patch
        with mock_patch("approval.context._get_approval_config",
                        return_value={"denial_breaker_threshold": 3}):
            first = self._guarded(monkeypatch)
            second = self._guarded(monkeypatch)
            third = self._guarded(monkeypatch)

        for result in (first, second, third):
            assert result["approved"] is False
            assert "BLOCKED" in result["message"]
        assert "CIRCUIT BREAKER" not in first["message"]
        assert "CIRCUIT BREAKER" not in second["message"]
        assert "CIRCUIT BREAKER" in third["message"]
        assert "STOP attempting variations" in third["message"]

    def test_a_hardline_refusal_counts_too(self, monkeypatch):
        """The floor gate returns before _unattended_deny, so it must feed the breaker itself."""
        from unittest.mock import patch as mock_patch
        with mock_patch("approval.context._get_approval_config",
                        return_value={"denial_breaker_threshold": 2}):
            first = self._guarded(monkeypatch, command="rm -rf /")
            second = self._guarded(monkeypatch, command="rm -rf /")

        assert first["approved"] is False and second["approved"] is False
        assert "hardline" in first["message"].lower()
        assert "CIRCUIT BREAKER" not in first["message"]
        assert "CIRCUIT BREAKER" in second["message"]

    def test_an_unreadable_payload_counts_too(self, monkeypatch):
        """Same for the scan-incomplete gate: no human is present, so a retry loops identically."""
        from unittest.mock import patch as mock_patch
        from approval.detection.patterns import _PARSER_LIMIT_DESCRIPTION  # noqa: F401  (documents intent)
        oversized = "echo " + "a" * 600_000
        with mock_patch("approval.context._get_approval_config",
                        return_value={"denial_breaker_threshold": 2}):
            first = self._guarded(monkeypatch, command=oversized)
            second = self._guarded(monkeypatch, command=oversized)

        assert first["approved"] is False and second["approved"] is False
        assert "CIRCUIT BREAKER" not in first["message"]
        assert "CIRCUIT BREAKER" in second["message"]

    def test_breaker_text_names_no_unavailable_action(self, monkeypatch):
        """The smart-gate wording names a reviewer and /approve; a cron run has neither."""
        from unittest.mock import patch as mock_patch
        with mock_patch("approval.context._get_approval_config",
                        return_value={"denial_breaker_threshold": 1}):
            result = self._guarded(monkeypatch)

        assert "CIRCUIT BREAKER" in result["message"]
        assert "security reviewer" not in result["message"]
        assert "/approve" not in result["message"]
        assert "nobody is present to approve" in result["message"]

    def test_breaker_can_be_disabled(self, monkeypatch):
        """approvals.denial_breaker_threshold <= 0 keeps the old plain-block behavior."""
        from unittest.mock import patch as mock_patch
        with mock_patch("approval.context._get_approval_config",
                        return_value={"denial_breaker_threshold": 0}):
            for _ in range(5):
                result = self._guarded(monkeypatch)

        assert result["approved"] is False
        assert "CIRCUIT BREAKER" not in result["message"]

    def test_allowed_command_resets_the_streak(self, monkeypatch):
        """A command the guard lets through means progress, so the next refusal starts at one."""
        from unittest.mock import patch as mock_patch
        with mock_patch("approval.context._get_approval_config",
                        return_value={"denial_breaker_threshold": 2}):
            self._guarded(monkeypatch)
            safe = self._guarded(monkeypatch, command="echo hello")
            after = self._guarded(monkeypatch)

        assert safe["approved"] is True
        assert after["approved"] is False
        assert "CIRCUIT BREAKER" not in after["message"]

    def test_streak_is_per_session(self, monkeypatch):
        """One exhausted cron job must not trip the breaker for a different session key."""
        from unittest.mock import patch as mock_patch
        from approval.context import _approval_session_key
        with mock_patch("approval.context._get_approval_config",
                        return_value={"denial_breaker_threshold": 2}):
            token = _approval_session_key.set("cron-run-a")
            try:
                self._guarded(monkeypatch)
                tripped = self._guarded(monkeypatch)
            finally:
                _approval_session_key.reset(token)
            token = _approval_session_key.set("cron-run-b")
            try:
                other = self._guarded(monkeypatch)
            finally:
                _approval_session_key.reset(token)

        assert "CIRCUIT BREAKER" in tripped["message"]
        assert other["approved"] is False
        assert "CIRCUIT BREAKER" not in other["message"]
