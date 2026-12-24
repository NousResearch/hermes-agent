"""The auxiliary Codex client works with the canonical model name end to end.

A vendor-prefixed slug (``openai/<model>``) is normalised for the request in some paths but was
kept verbatim in the ``CodexAuxiliaryClient`` default, so a ``create()`` without ``model=`` sent
the prefixed slug to the Responses API, and pool selection could see a different name than the
one model cooldowns are keyed by.
"""
import json
import time

import pytest

TOKENS = ("tok-account-a", "tok-account-b")
OTHER = "gpt-test-other"  # a model the accounts are benched for
WANTED = "gpt-test-wanted"


@pytest.fixture
def codex_pool(tmp_path, monkeypatch):
    root = tmp_path / "hermes-root"
    root.mkdir()
    (tmp_path / "fakehome").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("HERMES_CODEX_BASE_URL", raising=False)
    import hermes_constants
    hermes_constants._default_hermes_root_memo = None  # type: ignore[attr-defined]

    def write(benched):
        """*benched*: {entry index: models benched on that entry}."""
        until = time.time() + 365 * 24 * 3600
        entries = [
            {"id": f"cred-{i}", "label": f"acct-{i}", "auth_type": "oauth", "priority": i,
             "source": "manual", "access_token": tok, "refresh_token": f"rt-{i}",
             "expires_at_ms": 4_000_000_000_000,
             "model_cooldowns": {model: until for model in benched.get(i, ())}}
            for i, tok in enumerate(TOKENS)
        ]
        (root / "auth.json").write_text(json.dumps({"credential_pool": {"openai-codex": entries}}))

    return write


def test_vendor_prefixed_model_is_canonical_in_the_adapter_default(codex_pool):
    """A create() without ``model=`` falls back to the adapter's stored model; it must be canonical."""
    codex_pool({0: (OTHER,), 1: (OTHER,)})
    from agent import auxiliary_client as aux

    wrapped, model = aux._build_codex_client(f"openai/{WANTED}")
    assert wrapped is not None and model == WANTED
    resp_kwargs, model, _ = wrapped.chat.completions._build_responses_kwargs(
        {"messages": [{"role": "user", "content": "hi"}]})
    assert model == WANTED and resp_kwargs["model"] == WANTED


@pytest.mark.parametrize("raw", [True, False])
def test_vendor_prefixed_model_cannot_bypass_its_own_bench(codex_pool, raw):
    """Cooldowns are keyed by the canonical name; selection must use it too."""
    codex_pool({0: (WANTED,), 1: (WANTED,)})
    from agent import auxiliary_client as aux

    for spelling in (WANTED, f"openai/{WANTED}"):
        client, _ = aux.resolve_provider_client("openai-codex", model=spelling, raw_codex=raw)
        assert client is None, spelling


@pytest.mark.parametrize("raw", [True, False])
def test_vendor_prefixed_model_selects_and_returns_the_canonical_name(codex_pool, raw):
    codex_pool({0: (OTHER,), 1: (OTHER,)})
    from agent import auxiliary_client as aux

    client, model = aux.resolve_provider_client("openai-codex", model=f"openai/{WANTED}", raw_codex=raw)
    assert client is not None and model == WANTED
