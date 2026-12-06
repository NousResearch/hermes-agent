"""``display.provider_labels``: a per-profile display name that wins over the built-in label on
every surface that names a provider (CLI label helpers, the model picker rows behind
``model.options``, the desktop/dashboard ``/api/env`` provider cards), and is reported by the
config check when unusable."""
import json
import os
from unittest.mock import patch

from hermes_cli.config import validate_config_structure
from hermes_cli.model_switch import list_authenticated_providers
from hermes_cli.models import provider_label
from hermes_cli.providers import get_label, parse_provider_labels
from hermes_cli.web_routers.config_env import _get_env_vars_sync
from hermes_constants import get_hermes_home


def _write_labels(labels) -> None:
    # JSON is valid YAML.
    (get_hermes_home() / "config.yaml").write_text(
        json.dumps({"display": {"provider_labels": labels}}), encoding="utf-8")


def test_user_label_wins_over_builtin_labels_and_unset_keeps_them():
    builtin = {pid: get_label(pid) for pid in ("openai-codex", "anthropic", "openrouter")}
    _write_labels({"openai-codex": "Codex Conta", "claude": "Claude API"})

    assert get_label("openai-codex") == "Codex Conta"
    assert provider_label("openai-codex") == "Codex Conta"
    # An alias key labels its canonical provider, looked up by id or alias.
    assert get_label("anthropic") == provider_label("claude") == "Claude API"
    assert get_label("openrouter") == builtin["openrouter"]

    _write_labels({})
    assert get_label("openai-codex") == builtin["openai-codex"]
    assert get_label("anthropic") == builtin["anthropic"]


def test_invalid_entries_are_skipped_and_reported():
    labels, problems = parse_provider_labels({"anthropic": "  ", "deepseek": 3, "openrouter": " OR API "})
    assert labels == {"openrouter": "OR API"}
    assert len(problems) == 2 and all("display.provider_labels." in p for p in problems)
    assert parse_provider_labels(["anthropic"])[1]

    _write_labels({"anthropic": "", "openrouter": "OR API"})
    assert get_label("openrouter") == "OR API"
    assert get_label("anthropic") != ""
    issues = [i for i in validate_config_structure() if "provider_labels" in i.message]
    assert [i.severity for i in issues] == ["warning"]
    assert "display.provider_labels.anthropic" in issues[0].message


@patch.dict(os.environ, {"DEEPSEEK_API_KEY": "sk-fake"}, clear=False)
def test_picker_rows_carry_the_user_label():
    _write_labels({"deepseek": "DeepSeek API (homelab)"})
    rows = {r["slug"]: r for r in list_authenticated_providers()}
    assert rows["deepseek"]["name"] == "DeepSeek API (homelab)"


def test_env_provider_cards_carry_the_user_label():
    _write_labels({"deepseek": "DeepSeek API (homelab)"})
    row = _get_env_vars_sync()["DEEPSEEK_API_KEY"]
    assert row["provider"] == "deepseek"
    assert row["provider_label"] == "DeepSeek API (homelab)"
