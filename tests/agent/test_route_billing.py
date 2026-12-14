"""Route billing preview: which account pays for the primary, the delegation worker and each fallback."""

from __future__ import annotations

import argparse
import json

import pytest

from agent.route_billing import RouteBilling, build_route_preview, paid_crossing, preview_fingerprint, route_billing
from hermes_cli.config import load_config_readonly
from hermes_constants import get_hermes_home

_OAUTH = "sk-ant-oat01-test-not-a-real-token"
_API_KEY = "sk-ant-api03-test-not-a-real-key"
_OR_KEY = "sk-or-v1-test-not-a-real-key"
_CONFIG = """\
model:
  provider: anthropic
  default: claude-sonnet-4-6
delegation:
  provider: openrouter
  model: google/gemini-3-flash-preview
fallback_providers:
  - {provider: openai-codex, model: gpt-5.5}
  - {provider: openrouter, model: anthropic/claude-sonnet-4.6}
  - {provider: custom, model: qwen3-coder, base_url: "http://127.0.0.1:8099/v1"}
"""


def _write_home(env: dict[str, str]) -> None:
    home = get_hermes_home()
    (home / "config.yaml").write_text(_CONFIG, encoding="utf-8")
    (home / ".env").write_text("".join(f"{k}={v}\n" for k, v in env.items()), encoding="utf-8")


def _preview(capsys, expect: str = "") -> tuple[int, dict]:
    from hermes_cli.subcommands.usage import cmd_usage
    rc = cmd_usage(argparse.Namespace(routes=True, json=True, expect=expect, provider=None))
    return rc, json.loads(capsys.readouterr().out)


def test_preview_separates_who_pays_and_a_changed_account_invalidates_it(capsys):
    _write_home({"ANTHROPIC_TOKEN": _OAUTH, "OPENROUTER_API_KEY": _OR_KEY})
    rc, doc = _preview(capsys)
    routes = {r["role"]: r for r in doc["routes"]}
    assert rc == 0
    assert (routes["primary"]["billing"], routes["primary"]["available"]) == ("included", True)
    assert (routes["worker"]["billing"], routes["worker"]["available"]) == ("metered", True)
    assert (routes["fallback 1"]["provider"], routes["fallback 1"]["available"]) == ("openai-codex", False)
    assert routes["fallback 3"]["billing"] == "free"
    # A plan limit on the included primary lands on the first READY fallback, which bills per token.
    assert doc["paid_crossing"] == "fallback 2"
    text = json.dumps(doc)
    assert not any(secret in text for secret in (_OAUTH, _OR_KEY)), "the preview must never carry a credential"
    first = doc["fingerprint"]
    assert _preview(capsys, expect=first)[0] == 0

    # Same variable, another key: a different account under the same label.
    _write_home({"ANTHROPIC_TOKEN": _OAUTH, "OPENROUTER_API_KEY": _OR_KEY + "-other"})
    rc, doc = _preview(capsys, expect=first)
    assert rc == 3 and doc["fingerprint"] != first

    # The primary's account turns into an API key: it is metered now, and nothing crosses into paid usage.
    _write_home({"ANTHROPIC_API_KEY": _API_KEY, "OPENROUTER_API_KEY": _OR_KEY})
    rc, doc = _preview(capsys, expect=first)
    assert rc == 3
    assert doc["routes"][0]["billing"] == "metered" and doc["paid_crossing"] is None

    # A Nous primary never crosses on a plan limit: its usage-window limits do not fall back.
    rows = build_route_preview({**load_config_readonly(), "model": {"provider": "nous", "default": "hermes-4-405b"}})
    assert rows[0].billing is RouteBilling.INCLUDED and paid_crossing(rows) is None
    assert preview_fingerprint(rows) != first


@pytest.mark.parametrize(("provider", "model", "base_url", "expected"), [
    ("nous", "hermes-4-405b", "", RouteBilling.INCLUDED),
    ("openai-codex", "gpt-5.5", "", RouteBilling.INCLUDED),
    ("openrouter", "openai/gpt-5.5", "", RouteBilling.METERED),
    ("openrouter", "deepseek/deepseek-r1:free", "", RouteBilling.FREE),
    ("custom", "qwen3-coder", "http://127.0.0.1:8099/v1", RouteBilling.FREE),
    ("custom", "qwen3-coder", "https://llm.example.test/v1", RouteBilling.UNKNOWN),
])
def test_billing_class_never_claims_more_than_the_route_proves(provider, model, base_url, expected):
    assert route_billing(provider, model, base_url) is expected
