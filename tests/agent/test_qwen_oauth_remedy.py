"""Qwen OAuth is discontinued upstream: every auth-failure surface names one remedy (#161244).

The rendered text of each surface is checked, not only the helper: a rejected or unusable Qwen
OAuth login is fixed by switching to an API-key Qwen provider in ``hermes model``, never by the
``hermes auth add qwen-oauth --type oauth`` re-login, which only re-reads the old token file.
"""

from types import SimpleNamespace
from unittest.mock import patch

import httpx
import openai
import pytest

from agent.error_classifier import classify_api_error
from agent.primary_auth_fallback import primary_auth_failure_from_exc, primary_auth_lead
from agent.turn_failure_copy import nonretryable_copy
from agent.turn_recovery import _print_nonretryable_auth_guidance
from cron.scheduler import _summarize_cron_failure_for_delivery
from hermes_constants import get_hermes_home
from hermes_cli import auth_qwen
from hermes_cli.web_routers.oauth import _build_oauth_catalog

REMEDY = "switch to an API-key Qwen provider with `hermes model`"


def _qwen_401() -> openai.AuthenticationError:
    body = {"message": "Invalid access token or token expired", "code": "invalid_api_key"}
    response = httpx.Response(401, request=httpx.Request("POST", "https://portal.qwen.ai/v1/chat/completions"),
                              json={"error": body})
    return openai.AuthenticationError("Error code: 401", response=response, body=body)


def _rendered_surfaces() -> dict[str, str]:
    error = _qwen_401()
    classified = classify_api_error(error, provider="qwen-oauth", model="qwen3-coder-plus")
    lines: list[str] = []
    agent = SimpleNamespace(log_prefix="", _vprint=lambda line, **_: lines.append(line))
    _print_nonretryable_auth_guidance(agent, classified, status_code=401, provider="qwen-oauth",
                                      base_url="https://portal.qwen.ai/v1", model="qwen3-coder-plus", api_error=error)
    return {
        "chat": nonretryable_copy(classified, provider="qwen-oauth", model="qwen3-coder-plus", summary="expired"),
        "cli": "\n".join(lines),
        # A job with no provider pin inherits the default the config names: the remedy follows it.
        "cron": _summarize_cron_failure_for_delivery({"id": "job1", "name": "daily"}, str(error)),
    }


def test_every_qwen_oauth_auth_surface_names_the_switch_provider_remedy():
    (get_hermes_home() / "config.yaml").write_text("model:\n  provider: qwen-oauth\n  default: qwen3-coder-plus\n")
    surfaces = _rendered_surfaces()
    for surface, text in surfaces.items():
        assert REMEDY in " ".join(text.split()), (surface, text)
        assert "auth add qwen-oauth" not in text and "sign in again:" not in text.lower(), (surface, text)
    # The dashboard / Desktop card's copy-paste command is the one the chat remedy names.
    card = next(row for row in _build_oauth_catalog() if row["id"] == "qwen-oauth")
    assert f"`{card['cli_command']}`" in surfaces["chat"]


def _refresh_error(kind: str, tmp_path) -> Exception:
    tokens = {"refresh_token": "fixture-refresh", "access_token": "fixture-access"}
    calls = {
        "rejected": lambda: patch.object(auth_qwen.httpx, "post", return_value=httpx.Response(
            400, json={"error": "invalid_grant"}, request=httpx.Request("POST", "https://chat.qwen.ai"))),
        "network": lambda: patch.object(auth_qwen.httpx, "post", side_effect=httpx.ConnectError("refused")),
        "missing file": lambda: patch("hermes_cli.auth._qwen_cli_auth_path", return_value=tmp_path / "none.json"),
    }
    with calls[kind](), pytest.raises(Exception) as excinfo:
        if kind == "missing file":
            auth_qwen._read_qwen_cli_tokens()
        else:
            auth_qwen._refresh_qwen_cli_tokens(tokens)
    return excinfo.value


@pytest.mark.parametrize(("kind", "rejected"), [("rejected", True), ("network", False), ("missing file", False)])
def test_backup_notice_tells_a_rejected_qwen_grant_from_a_local_or_network_failure(kind, rejected, tmp_path):
    failure = primary_auth_failure_from_exc(_refresh_error(kind, tmp_path), "qwen-oauth", backup="openrouter")
    lead = " ".join(primary_auth_lead(failure, backup="openrouter", failure_reason="billing", error=None).split())

    assert REMEDY in lead and "auth add qwen-oauth" not in lead
    assert ("rejected its saved sign-in" in lead) is rejected, lead
