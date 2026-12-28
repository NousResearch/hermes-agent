"""Regression for #173167: a ``providers.<name>`` entry's ``api_mode`` selects the wire.

``resolve_user_provider`` built the ProviderDef from ``transport`` alone, so the documented
``api_mode`` key — already read by the custom-provider normalizer and the auxiliary paths — was a
silently ignored dead key on the main runtime path: a self-hosted Responses-only endpoint stayed
on ``chat_completions``. The declaration now resolves to the transport token
``determine_api_mode`` consumes (alias spellings canonicalize; ``auto``/empty keeps the default).
"""

import pytest

from hermes_cli import providers
from hermes_cli.providers import TRANSPORT_TO_API_MODE, resolve_user_provider


def _api_mode_of(transport: str) -> str:
    return TRANSPORT_TO_API_MODE.get(transport, transport)


def _entry(**extra) -> dict:
    return {"gpt120": {"base_url": "http://192.168.3.115:8001/v1", "model": "gpt-oss-120b", **extra}}


@pytest.mark.parametrize(
    "declared, expected",
    [
        ("codex_responses", "codex_responses"),
        ("chat_completions", "chat_completions"),
        ("anthropic_messages", "anthropic_messages"),
        ("responses", "codex_responses"),  # alias spelling (#66543 canonicalization)
        ("openai", "chat_completions"),
    ],
)
def test_providers_entry_api_mode_selects_transport(declared, expected):
    pdef = resolve_user_provider("gpt120", _entry(api_mode=declared))
    assert pdef is not None
    assert _api_mode_of(pdef.transport) == expected


def test_determine_api_mode_reads_the_entry_api_mode(monkeypatch):
    """The wire picked by the resolver, not just the transport token, follows ``api_mode``."""
    pdef = resolve_user_provider("gpt120", _entry(api_mode="codex_responses"))
    monkeypatch.setattr(providers, "get_provider",
                        lambda name, **kw: pdef if name == "gpt120" else None)
    assert providers.determine_api_mode("gpt120", "http://192.168.3.115:8001/v1") == "codex_responses"


def test_transport_key_is_still_honored():
    pdef = resolve_user_provider("gpt120", _entry(transport="codex_responses"))
    assert pdef is not None
    assert _api_mode_of(pdef.transport) == "codex_responses"


def test_api_mode_takes_precedence_over_transport_like_the_normalizer():
    pdef = resolve_user_provider(
        "gpt120", _entry(transport="openai_chat", api_mode="codex_responses"))
    assert pdef is not None
    assert _api_mode_of(pdef.transport) == "codex_responses"


@pytest.mark.parametrize("declared", ["", "auto", None])
def test_auto_or_empty_keeps_the_default_wire(declared):
    pdef = resolve_user_provider("gpt120", _entry(api_mode=declared))
    assert pdef is not None
    assert pdef.transport == "openai_chat"


def test_unknown_api_mode_falls_back_to_the_default_wire(monkeypatch):
    pdef = resolve_user_provider("gpt120", _entry(api_mode="bogus_mode"))
    assert pdef is not None
    monkeypatch.setattr(providers, "get_provider",
                        lambda name, **kw: pdef if name == "gpt120" else None)
    assert providers.determine_api_mode("gpt120", "http://192.168.3.115:8001/v1") == "chat_completions"
