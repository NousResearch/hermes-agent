"""A second account on the same provider, model and URL is a second quota: it survives chain loading, is
tried after the first one fails, and stays available while the first is held (#151321, #154428, #91077)."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import auxiliary_client as aux
from agent import chat_completion_helpers as cch
from agent.backend_identity import credential_fingerprint, entry_credential
from hermes_cli.fallback_config import get_fallback_chain

URL = "https://relay.example.com/v1"
ROUTE = {"provider": "custom", "model": "shared-model", "base_url": URL}


@pytest.fixture(autouse=True)
def _accounts(monkeypatch):
    monkeypatch.setenv("ACCOUNT_B_KEY", "sk-account-b")
    monkeypatch.setenv("ACCOUNT_B_AGAIN", "sk-account-b")
    aux._reset_aux_unhealthy_cache()
    yield
    aux._reset_aux_unhealthy_cache()


def test_chain_keeps_distinct_accounts_and_drops_repeats_and_unknowns():
    """Inline and environment keys both count; the same key twice, or an entry whose key is unknown, is a repeat."""
    inline, env = {**ROUTE, "api_key": "sk-account-a"}, {**ROUTE, "key_env": "ACCOUNT_B_KEY"}
    chain = get_fallback_chain({"fallback_providers": [
        inline, env, {**ROUTE, "key_env": "ACCOUNT_B_AGAIN"}, dict(ROUTE), {**ROUTE, "key_env": "UNSET_KEY"}]})
    assert chain == [inline, env]


@pytest.mark.parametrize("entry, skipped", [
    ({"key_env": "ACCOUNT_B_KEY"}, False), ({"api_key": "sk-account-a"}, True), ({}, True),
    ({"api_key": "no-key-required"}, True),
], ids=["second-account", "same-account", "unknown-account", "placeholder"])
def test_only_a_known_second_account_is_tried_after_the_first_fails(entry, skipped):
    fb = {**ROUTE, **entry}
    agent = SimpleNamespace(**ROUTE, api_key="sk-account-a")
    assert cch._should_skip_fallback_candidate(
        agent, fb, cch._fallback_entry_key(fb), "custom", "shared-model", set()) is skipped


def test_a_hold_on_one_account_leaves_the_other_available():
    a, b = credential_fingerprint("sk-account-a"), credential_fingerprint("sk-account-b")
    aux._mark_provider_unhealthy("custom", base_url=URL, credential=a)
    assert aux._is_provider_unhealthy("custom", URL, "shared-model", a)
    assert aux._is_provider_unhealthy("custom", URL, "shared-model")  # unknown account: today's answer
    assert not aux._is_provider_unhealthy("custom", URL, "shared-model", b)
    aux._mark_provider_unhealthy("custom", base_url=URL, credential=b, ttl=0.0)  # a hold that is already over
    assert aux._is_provider_unhealthy("custom", URL, None, a) and not aux._is_provider_unhealthy("custom", URL, None, b)


def test_named_providers_are_told_apart_by_their_key_env(monkeypatch):
    """The older ``custom_providers:`` list hands the runtime a variable name, not its value."""
    monkeypatch.setenv("ACCOUNT_A_KEY", "sk-account-a")
    names = {"acct-a": "ACCOUNT_A_KEY", "acct-b": "ACCOUNT_B_KEY"}
    config = {"custom_providers": [{"name": n, "base_url": URL, "model": "shared-model", "key_env": e} for n, e in names.items()]}
    (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(json.dumps(config))
    assert [entry_credential({"provider": f"custom:{n}"}) for n in names] == [
        credential_fingerprint("sk-account-a"), credential_fingerprint("sk-account-b")]
