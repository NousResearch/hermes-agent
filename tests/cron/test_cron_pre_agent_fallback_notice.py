"""A cron job whose primary provider failed credential resolution and ran on a fallback entry must say
so in the delivered report (#74349): the cron agent has no status rail, so the pre-agent switch would
otherwise live only in the scheduler log. Drives the real ``run_job`` path with AIAgent and
``resolve_runtime_provider`` mocked."""
from unittest.mock import MagicMock, patch

from hermes_cli.auth import AuthError
from tests.cron.test_scheduler import _run_owned_job, close_storage_handles

_JOB = {"id": "fb-test", "name": "fb test", "prompt": "hello", "model": None, "provider": None,
        "provider_snapshot": None, "base_url": None}


def _run(tmp_path, *, response: str, primary_fails: bool, target_platform: str | None = None,
         display: str = ""):
    (tmp_path / "config.yaml").write_text(
        "model:\n  default: gpt-5.6-sol\n  provider: openai-codex\n"
        "fallback_providers:\n  - provider: anthropic\n    model: claude-sonnet-5\n    api_key: fb-key\n"
        + display)

    fake_db = MagicMock()

    def _resolve(**kwargs):
        # An unpinned job resolves the primary with requested=None (persisted config); only the
        # fallback entry names its provider explicitly.
        if primary_fails and kwargs.get("requested") != "anthropic":
            raise AuthError("expired")
        return {"api_key": "k", "base_url": "https://example.invalid/v1",
                "provider": kwargs.get("requested") or "openai-codex", "api_mode": "chat_completions"}

    with patch("cron.scheduler._hermes_home", tmp_path), \
         patch("cron.scheduler._get_hermes_home", return_value=tmp_path), \
         patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
         patch("hermes_cli.env_loader.load_hermes_dotenv"), \
         patch("hermes_cli.env_loader.reset_secret_source_cache"), \
         patch("persistence_assembly.open_persistence", return_value=fake_db), \
         patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=_resolve), \
         patch("cron.scheduler._resolve_delivery_targets",
               return_value=[{"platform": target_platform, "chat_id": "c1"}] if target_platform else []), \
         patch("run_agent.AIAgent") as agent_cls:
        agent_cls.return_value.run_conversation.return_value = {"final_response": response}
        # Cron turns execute inside the gateway owner: drive the production owner bridge.
        success, output, final, error = _run_owned_job(dict(_JOB), tmp_path, fake_db)
    return success, final, error, agent_cls.call_args.kwargs, output


def test_fallback_run_prepends_the_switch_notice_to_the_delivered_report(tmp_path):
    success, final, error, agent_kwargs, _out = _run(tmp_path, response="Morning brief: all green.", primary_fails=True)
    assert (success, error) == (True, None)
    assert agent_kwargs["provider"] == "anthropic" and agent_kwargs["model"] == "claude-sonnet-5"
    assert "_fallback_notice" not in agent_kwargs
    first, _, rest = final.partition("\n\n")
    assert "openai-codex/gpt-5.6-sol" in first and "anthropic/claude-sonnet-5" in first
    assert rest == "Morning brief: all green."


def test_primary_run_and_silent_fallback_run_are_untouched(tmp_path):
    _s, final, _e, _k, _o = _run(tmp_path, response="Morning brief: all green.", primary_fails=False)
    assert final == "Morning brief: all green."
    # [SILENT] keeps its whole-response contract so the delivery stays suppressed.
    _s, final, _e, _k, _o = _run(tmp_path, response="[SILENT]", primary_fails=True)
    assert final == "[SILENT]"


_HIDES_WARNINGS = ("display:\n  platforms:\n    bluebubbles:\n"
                   "      suppress_warning_notifications: true\n")


def test_a_target_that_hides_warnings_gets_the_report_without_the_notice(tmp_path):
    # The switch is an engine diagnostic: a platform that hides warning notifications on gateway
    # turns must not get it glued onto a scheduled report either. The run document keeps it.
    success, final, error, _k, output = _run(
        tmp_path, response="Morning brief: all green.", primary_fails=True,
        target_platform="bluebubbles", display=_HIDES_WARNINGS)
    assert (success, error) == (True, None)
    assert final == "Morning brief: all green."
    assert "Provider fallback" in output and "Morning brief: all green." in output


def test_a_target_that_shows_warnings_still_gets_the_notice(tmp_path):
    _s, final, _e, _k, _o = _run(
        tmp_path, response="Morning brief: all green.", primary_fails=True,
        target_platform="telegram", display=_HIDES_WARNINGS)
    first, _, rest = final.partition("\n\n")
    assert "Provider fallback" in first and rest == "Morning brief: all green."
