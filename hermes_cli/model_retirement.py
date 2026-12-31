"""Provider-scoped model retirements: picker filtering plus doctor/startup guidance.

Static on purpose: the guidance has to work when the configured model can no longer answer.
Nothing here edits config or picks a replacement for the user; a replacement is only suggested,
because availability depends on the account's plan and client.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import date

from hermes_cli.providers import normalize_provider

CODEX_MODELS_DOC_URL = "https://learn.chatgpt.com/docs/models#gpt-55-retirement"
_CODEX_SCOPE = "Codex with ChatGPT sign-in; OpenAI API keys are not affected"


@dataclass(frozen=True)
class ModelRetirement:
    provider: str
    model: str
    retired_on: date
    replacement: str  # suggestion from the vendor's notice; "" when it names none
    scope: str
    source_url: str


@dataclass(frozen=True)
class RetiredModelIssue:
    config_path: str
    configured_model: str
    retirement: ModelRetirement


def _codex(model: str, retired_on: date, replacement: str) -> ModelRetirement:
    return ModelRetirement("openai-codex", model, retired_on, replacement, _CODEX_SCOPE, CODEX_MODELS_DOC_URL)


# The ChatGPT Codex backend answers HTTP 400 "not supported when using Codex with a ChatGPT
# account" for these; dates and replacements are OpenAI's "Deprecated Codex models" notice.
_RETIREMENTS: dict[tuple[str, str], ModelRetirement] = {
    (r.provider, r.model): r for r in (
        _codex("gpt-5.5", date(2026, 10, 14), "gpt-6.1-sol, or gpt-6-luna on Free/Go plans"),
        _codex("gpt-5.3-codex-spark", date(2026, 9, 14), ""),
        _codex("gpt-5.4", date(2026, 8, 31), "gpt-6-sol"),
        _codex("gpt-5.4-mini", date(2026, 8, 31), "gpt-6-luna"),
    )
}
_PROVIDERS_WITH_RETIREMENTS = frozenset(provider for provider, _ in _RETIREMENTS)


def model_retirement(provider: str, model: str) -> ModelRetirement | None:
    """The retirement for ``model`` on ``provider`` (aliases accepted), else None.

    The model goes through the same normalizer the request path uses (``openai/x``, ``openai:x``
    reach the wire as ``x``), then loses the Hermes-only ``-900k`` picker suffix."""
    canonical = normalize_provider(str(provider or ""))
    # Model normalization can load the whole catalog before the first CLI prompt.
    if canonical not in _PROVIDERS_WITH_RETIREMENTS:
        return None

    from hermes_cli.model_normalize import normalize_model_for_provider

    wire = normalize_model_for_provider(str(model or ""), canonical)
    return _RETIREMENTS.get((canonical, wire.strip().lower().removesuffix("-900k")))


def find_retired_primary_model(config: object) -> RetiredModelIssue | None:
    """Retirement of the configured primary (``model.provider`` + ``model.default``) only."""
    model_cfg = config.get("model") if isinstance(config, dict) else None
    if not isinstance(model_cfg, dict):
        return None
    key = "default" if model_cfg.get("default") else "model"
    configured = str(model_cfg.get(key) or "").strip()
    retirement = model_retirement(str(model_cfg.get("provider") or ""), configured)
    return RetiredModelIssue(f"model.{key}", configured, retirement) if retirement else None


def format_retirement_notice(issue: RetiredModelIssue) -> str:
    r = issue.retirement
    when = f"{r.retired_on:%B} {r.retired_on.day}, {r.retired_on.year}"
    suggestion = f" (suggested: {r.replacement})" if r.replacement else ""
    return (
        f"Your configured model {r.provider}/{issue.configured_model} was retired on {when} "
        f"({r.scope}), so every request fails with HTTP 400. Run `hermes model` to pick "
        f"another model{suggestion}. Details: {r.source_url}"
    )


def warn_retired_models_at_startup(config: dict) -> None:
    """One-shot stderr notices for retired models in ``config``; never blocks startup."""
    from hermes_cli.xai_retirement import (
        MIGRATION_GUIDE_URL,
        RETIREMENT_DATE,
        find_retired_xai_refs,
        format_issue,
    )

    retired_xai_refs = find_retired_xai_refs(config)
    if retired_xai_refs:
        sys.stderr.write(f"\033[33m⚠ xAI retires {len(retired_xai_refs)} model(s) in your config on {RETIREMENT_DATE}:\033[0m\n")
        for ref in retired_xai_refs:
            sys.stderr.write(f"  \033[33m⚠\033[0m {format_issue(ref)}\n")
        sys.stderr.write(f"  \033[2mMigration guide: {MIGRATION_GUIDE_URL}\033[0m\n")
        sys.stderr.write("  \033[2mRun 'hermes doctor' for details.\033[0m\n\n")
    issue = find_retired_primary_model(config)
    if issue is not None:
        sys.stderr.write(f"\033[33m⚠ {format_retirement_notice(issue)}\033[0m\n\n")
