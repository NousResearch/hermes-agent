"""A custom endpoint entry sends the key its own config declares, whatever it shares a name with (#148352).

Credential pools are shared by name (``providers.relay`` and ``providers["custom:relay"]`` both reach the pool
``custom:relay``; two entries with one display name share ``custom:<that name>``), and a key seeded from
config.yaml is labelled with the display name only. An entry therefore used to be handed the key another entry
declares. Which entry a shared name means still follows the order in the file: the first one wins.
"""

import json

import pytest

HOST_A, HOST_B = "https://relay-a.example.test", "https://relay-b.example.test"
KEY_A, KEY_B, MODEL_KEY = "tok-test-entry-a", "tok-test-entry-b", "tok-test-model-block"
ORDERS = pytest.mark.parametrize("swapped", [False, True], ids=["as-written", "swapped"])


def _write(rows, swapped=False, model=None):
    from hermes_constants import get_hermes_home
    config = {"model": model or {"provider": "openrouter", "default": "m"},
              "providers": dict(reversed(rows) if swapped else rows)}
    (get_hermes_home() / "config.yaml").write_text(json.dumps(config))


def _runtime(name):
    from hermes_cli.runtime_provider import resolve_runtime_provider
    return resolve_runtime_provider(requested=name)


def _sent(name):
    runtime = _runtime(name)
    return runtime["base_url"], runtime["api_key"]


def _aux_sent(name):
    from agent import auxiliary_client
    auxiliary_client._client_cache.clear()
    client, _model = auxiliary_client.resolve_provider_client(name, "m")
    return str(client.base_url).rstrip("/"), client.api_key


@ORDERS
@pytest.mark.parametrize("name", ["relay", "deepseek"])
def test_prefixed_and_plain_twins_on_one_origin_each_send_their_own_key(name, swapped):
    """Both names may mean either entry (the first in the file), but the address is used with that entry's key."""
    own = {f"{HOST_A}/one/v1": KEY_A, f"{HOST_A}/two/v1": KEY_B}
    _write([(f"custom:{name}", {"api": f"{HOST_A}/one/v1", "api_key": KEY_A}),
            (name, {"api": f"{HOST_A}/two/v1", "api_key": KEY_B})], swapped)

    for selector in (f"custom:{name}", name):
        for url, key in (_sent(selector), _aux_sent(selector)):
            assert key == own[url], selector


@ORDERS
def test_entries_sharing_a_display_name_on_two_hosts_each_send_their_own_key(swapped):
    _write([("one", {"name": "Shared", "api": f"{HOST_A}/v1", "api_key": KEY_A}),
            ("two", {"name": "Shared", "api": f"{HOST_B}/v1", "api_key": KEY_B})], swapped)

    assert _sent("one") == (f"{HOST_A}/v1", KEY_A)
    assert _sent("two") == (f"{HOST_B}/v1", KEY_B)


@ORDERS
def test_two_accounts_on_one_address_under_one_display_name_each_send_their_own_key(swapped):
    _write([("one", {"name": "Shared", "api": f"{HOST_A}/v1", "api_key": KEY_A}),
            ("two", {"name": "Shared", "api": f"{HOST_A}/v1", "api_key": KEY_B})], swapped)

    assert _sent("one")[1] == KEY_A
    assert _sent("two")[1] == KEY_B


@ORDERS
def test_a_keyless_entry_never_takes_a_same_named_entrys_key_to_another_host(swapped):
    _write([("one", {"name": "Shared", "api": f"{HOST_A}/v1", "api_key": KEY_A}),
            ("two", {"name": "Shared", "api": f"{HOST_B}/v1"})], swapped)

    assert _sent("one") == (f"{HOST_A}/v1", KEY_A)
    url, key = _sent("two")
    assert (url, key == KEY_A) == (f"{HOST_B}/v1", False)


@ORDERS
def test_the_model_blocks_key_stays_on_the_model_blocks_address(swapped):
    """``model.api_key`` of a ``provider: custom`` block is seeded into the pool of the entry on its address; an
    entry elsewhere that shares that pool by display name never sends it."""
    _write([("one", {"name": "Shared", "api": f"{HOST_A}/v1"}), ("two", {"name": "Shared", "api": f"{HOST_B}/v1"})],
           swapped, model={"provider": "custom", "base_url": f"{HOST_A}/v1", "api_key": MODEL_KEY, "default": "m"})

    assert _sent("one") == (f"{HOST_A}/v1", MODEL_KEY)
    url, key = _sent("two")
    assert (url, key == MODEL_KEY) == (f"{HOST_B}/v1", False)


@ORDERS
def test_one_account_listed_under_two_entries_keeps_its_pool(swapped):
    """The same key declared twice under one display name is one account: both entries still draw it from the
    shared pool, so rotation and cooldown state stay with them."""
    _write([("one", {"name": "Shared", "api": f"{HOST_A}/one/v1", "api_key": KEY_A}),
            ("two", {"name": "Shared", "api": f"{HOST_A}/two/v1", "api_key": KEY_A})], swapped)

    for selector in ("one", "two"):
        runtime = _runtime(selector)
        assert (runtime["api_key"], runtime["source"]) == (KEY_A, "pool:custom:shared"), selector


def test_a_keyless_entry_still_uses_a_same_named_entrys_key_on_that_keys_origin():
    """Unchanged: one gateway, one key, several paths listed under one display name."""
    _write([("one", {"name": "Shared", "api": f"{HOST_A}/one/v1", "api_key": KEY_A}),
            ("two", {"name": "Shared", "api": f"{HOST_A}/two/v1"})])

    assert _sent("two") == (f"{HOST_A}/two/v1", KEY_A)


@ORDERS
def test_the_pool_a_live_session_rotates_through_holds_no_other_entrys_key(swapped):
    """Twins on one address: both names mean the first entry, and the pool attached to the session for rotation
    holds that entry's key or nothing."""
    from agent.custom_entry_pool import load_runtime_pool

    _write([("custom:relay", {"api": f"{HOST_A}/v1", "api_key": KEY_A}),
            ("relay", {"api": f"{HOST_A}/v1", "api_key": KEY_B})], swapped)
    first = KEY_B if swapped else KEY_A

    for selector in ("custom:relay", "relay"):
        runtime = _runtime(selector)
        assert runtime["api_key"] == first, selector
        for pool in (runtime.get("credential_pool"), load_runtime_pool("custom", f"{HOST_A}/v1", selector)):
            assert pool is None or {row.access_token for row in pool.entries()} <= {first}, selector


@ORDERS
def test_legacy_list_entries_sharing_a_name_each_send_their_own_key(swapped):
    """``custom_providers:`` list entries have no config key: name and address tell them apart."""
    from hermes_constants import get_hermes_home
    rows = [{"name": "Shared", "base_url": f"{HOST_A}/one/v1", "api_key": KEY_A},
            {"name": "Shared", "base_url": f"{HOST_A}/two/v1", "api_key": KEY_B}]
    (get_hermes_home() / "config.yaml").write_text(json.dumps({
        "model": {"provider": "openrouter", "default": "m"}, "custom_providers": rows[::-1] if swapped else rows}))
    own = {f"{HOST_A}/one/v1": KEY_A, f"{HOST_A}/two/v1": KEY_B}

    from hermes_cli.runtime_provider import resolve_runtime_provider
    for url, key in own.items():
        runtime = resolve_runtime_provider(requested="custom", explicit_base_url=url)
        assert (runtime["base_url"], runtime["api_key"]) == (url, key)
