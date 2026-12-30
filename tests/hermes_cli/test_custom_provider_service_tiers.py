"""Per-model ``service_tiers`` for custom providers: a gateway that serves Fast says so in config.yaml.

Hermes sends a speed tier only to endpoints it knows bill for one, so ``/fast`` is refused on every
proxy. The declaration is the user's own statement that this endpoint takes it for this model.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from hermes_cli.models import model_supports_fast_mode, resolve_fast_mode_overrides

HUB = "http://127.0.0.1:8317/v1"
MODEL = "gpt-6.2-sol"
FAST, ULTRAFAST = {"service_tier": "priority"}, {"service_tier": "ultrafast"}


def _config(text: str) -> None:
    home = Path(os.environ["HERMES_HOME"])
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(text)


def _hub(tiers: str, *, model: str = MODEL, extra: str = "") -> None:
    _config(f"providers:\n  hub:\n    base_url: {HUB}\n{extra}    models:\n      {model}:\n        {tiers}\n")


def _resolve(tier=None, *, model=MODEL, provider: str | None = "custom", base_url: str | None = HUB):
    return resolve_fast_mode_overrides(model, provider=provider, base_url=base_url, tier=tier)


# The runtime calls a named endpoint ``custom``; pickers and an unbuilt session still hold its name.
@pytest.mark.parametrize("provider,base_url", [("custom", HUB), ("custom:hub", HUB), ("hub", HUB), ("custom:hub", None)])
def test_a_declared_tier_is_sent_on_every_spelling_of_the_route(provider, base_url):
    _hub("service_tiers: [fast, ultrafast]")
    assert _resolve(provider=provider, base_url=base_url) == FAST
    assert _resolve("priority", provider=provider, base_url=base_url) == FAST
    assert _resolve("ultrafast", provider=provider, base_url=base_url) == ULTRAFAST


@pytest.mark.parametrize("tiers", [
    "context_length: 200000", "service_tiers: []", "service_tiers: fast", "service_tiers: [auto, cold, normal, turbo, 1]",
])
def test_nothing_is_sent_without_a_valid_declaration(tiers):
    _hub(tiers, model="house-model")
    assert _resolve(model="house-model") is None
    assert _resolve("ultrafast", model="house-model") is None
    assert not model_supports_fast_mode("house-model", provider="custom", base_url=HUB)


def test_ultrafast_never_becomes_fast_when_only_fast_is_declared():
    _hub("service_tiers: [fast]")
    assert _resolve() == FAST
    assert _resolve("ultrafast") is None


def test_the_declaration_covers_only_its_own_endpoint_and_model():
    _hub("service_tiers: [fast, ultrafast]")
    assert _resolve(base_url="http://127.0.0.1:8318/v1") is None
    assert _resolve(model="gpt-6.1-sol") is None
    # A bare ``custom`` with no URL names no endpoint, so it cannot borrow one's declaration.
    assert _resolve(provider="custom", base_url=None) is None
    assert _resolve(provider="openrouter", base_url="https://openrouter.ai/api/v1") is None


def test_a_model_outside_the_built_in_fast_families_can_be_declared():
    _hub("service_tiers: [fast]", model="house-model")
    assert _resolve(model="house-model") == FAST
    assert model_supports_fast_mode("house-model", provider="custom", base_url=HUB)
    assert not model_supports_fast_mode("house-model")


@pytest.mark.parametrize("extra,url", [("    api_mode: anthropic_messages\n", HUB), ("", "http://127.0.0.1:8317/anthropic")])
def test_an_anthropic_wire_endpoint_never_reports_a_tier_its_requests_cannot_carry(extra, url):
    _config(f"providers:\n  hub:\n    base_url: {url}\n{extra}    models:\n      {MODEL}:\n        service_tiers: [fast]\n")
    assert _resolve(base_url=url) is None


def test_a_tier_fixed_in_extra_body_leaves_no_choice_to_offer():
    """``extra_body`` wins on the wire, so offering Ultrafast here would send the fixed tier instead."""
    _hub("service_tiers: [fast, ultrafast]", extra="    extra_body: {service_tier: priority}\n")
    assert _resolve() is None
    assert _resolve("ultrafast") is None
    _hub("service_tiers: [fast, ultrafast]", extra="    extra_body: {store: false}\n")
    assert _resolve("ultrafast") == ULTRAFAST


# Every way the second account can leave the model undeclared; it can still serve the model in each.
@pytest.mark.parametrize("basic", [
    f"    models:\n      {MODEL}: {{}}\n", f"    models:\n      {MODEL}:\n", f"    models:\n      {MODEL}: null\n",
    f"    models:\n      {MODEL}: true\n", f"    models: [{MODEL}]\n", f"    model: {MODEL}\n",
    "    models:\n      house-model: {}\n", "",
], ids=["empty", "blank", "null", "scalar", "list", "default-only", "other-model", "no-models"])
def test_two_accounts_on_one_endpoint_keep_their_own_tiers(basic):
    paid = f"  paid:\n    base_url: {HUB}\n    models:\n      {MODEL}:\n        service_tiers: [fast, ultrafast]\n"
    other = f"  basic:\n    base_url: {HUB}\n{basic}"
    for blocks in (paid + other, other + paid):
        _config("providers:\n" + blocks)
        assert _resolve(provider="custom:paid") == FAST
        # The runtime name does not say which account answers, so the paid tier is not assumed.
        for provider in ("custom:basic", "custom"):
            assert _resolve("priority", provider=provider) is None
            assert _resolve("ultrafast", provider=provider) is None


def test_an_unnamed_route_gets_only_the_tiers_both_accounts_declare():
    _config("providers:\n" + "".join(
        f"  {name}:\n    base_url: {HUB}\n    models:\n      {MODEL}:\n        service_tiers: {tiers}\n"
        for name, tiers in (("paid", "[fast, ultrafast]"), ("basic", "[fast]"))))
    assert _resolve("priority") == FAST
    assert _resolve("ultrafast") is None
    assert _resolve("ultrafast", provider="custom:paid") == ULTRAFAST


def test_the_legacy_list_form_declares_tiers_too():
    _config(f"custom_providers:\n- name: hub\n  base_url: {HUB}\n  models:\n    {MODEL}:\n      service_tiers: [fast]\n")
    assert _resolve() == FAST


def test_legacy_rows_that_split_one_account_by_model_are_one_account():
    row = f"- name: hub\n  base_url: {HUB}\n  api_key: synthetic-a\n"
    declaring = row + f"  model: {MODEL}\n  models:\n    {MODEL}:\n      service_tiers: [fast]\n"
    _config("custom_providers:\n" + row + "  model: house-model\n" + declaring)
    assert _resolve() == _resolve(provider="custom:hub") == FAST
    # A row that lists the model without declaring a tier still counts, even within one account.
    _config("custom_providers:\n" + row + f"  model: {MODEL}\n  models:\n    {MODEL}:\n" + declaring.replace(f"  model: {MODEL}\n", "  model: house-model\n"))
    assert _resolve() is None
    # The same name with another key is another account.
    _config("custom_providers:\n" + row.replace("synthetic-a", "synthetic-b") + "  model: house-model\n" + declaring)
    assert _resolve() is None


def test_built_in_routes_are_unchanged_by_someone_elses_declaration():
    _hub("service_tiers: [fast, ultrafast]")
    assert _resolve(model="gpt-6.1-sol", provider="openai-api", base_url="https://api.openai.com/v1") == FAST
    assert _resolve("ultrafast", model="gpt-5.4", provider="openai-api", base_url="https://api.openai.com/v1") is None


def test_the_model_picker_offers_only_declared_tiers():
    from hermes_cli.inventory import _apply_capabilities

    config = {"providers": {"hub": {"base_url": HUB, "models": {
        MODEL: {"service_tiers": ["fast"]}, "house-model": {"service_tiers": ["fast", "ultrafast"]}, "gpt-6.1-sol": {}}}}}
    row = {"slug": "custom:hub", "api_url": HUB, "models": [MODEL, "house-model", "gpt-6.1-sol"]}
    _apply_capabilities([row], metadata_config=config)
    shown = {m: (caps["fast"], caps.get("ultrafast", False)) for m, caps in row["capabilities"].items()}
    assert shown == {MODEL: (True, False), "house-model": (True, True), "gpt-6.1-sol": (False, False)}
