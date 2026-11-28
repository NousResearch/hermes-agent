"""Regression test for the Codex picker degrading to fallback models in silence.

Bug — an expired Codex OAuth token swapped the account's catalog for a guess
    ``_codex_catalog`` resolves credentials read-only on purpose (#68004): a
    picker never refreshes or persists a credential. When the stored access
    token has expired it therefore drops the token and
    ``get_codex_model_ids`` returns ``CuratedFallbackModels``
    (``DEFAULT_CODEX_MODELS``) instead of the live list.

    That part is intended; doing it without a word is not. The fallback both
    offers models the plan cannot run and hides ones it can, while
    ``hermes auth status`` still reports the provider as logged in — so the
    wrong list looks like a vendor catalog change rather than a stale token.
    The expiry now logs a warning naming the cause and the fix.
"""

from unittest.mock import patch

from hermes_cli import models as M


def _codex_catalog_with(expired: bool, caplog):
    creds = {"api_key": "token-value", "base_url": "https://chatgpt.com/backend-api/codex"}
    with patch("hermes_cli.auth.resolve_codex_runtime_credentials", return_value=creds), \
            patch("hermes_cli.auth._codex_access_token_is_expiring", return_value=expired), \
            patch("hermes_cli.codex_models.get_codex_model_ids",
                  side_effect=lambda access_token=None, base_url=None: ["live-model"] if access_token else ["fallback-model"]):
        with caplog.at_level("WARNING", logger=M.logger.name):
            return M._codex_catalog("openai-codex", True)


def test_expired_codex_token_warns_instead_of_degrading_silently(caplog):
    result = _codex_catalog_with(expired=True, caplog=caplog)

    assert result == ["fallback-model"], "expired token must not be sent upstream"
    warnings = " ".join(r.getMessage() for r in caplog.records if r.levelname == "WARNING")
    assert "expired" in warnings.lower(), f"no expiry warning emitted: {warnings!r}"
    # The message has to be actionable: name the fallback and how to recover.
    assert "fallback" in warnings.lower()
    assert "openai-codex" in warnings


def test_valid_codex_token_fetches_live_catalog_and_stays_quiet(caplog):
    result = _codex_catalog_with(expired=False, caplog=caplog)

    assert result == ["live-model"]
    assert [r for r in caplog.records if r.levelname == "WARNING"] == []
