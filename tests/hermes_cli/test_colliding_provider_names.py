"""``providers.<x>`` and ``providers["custom:<x>"]`` accept each other's names (#148352).

Each name lookup used to take the first match in its own order, so the endpoint of one entry was paired
with the key of the other, and swapping the two entries in config.yaml changed which host was used.
"""

import json
from types import SimpleNamespace

import pytest

A_URL, B_URL = "https://relay-a.example.test/v1", "https://relay-b.example.test/v1"
KEYS = {A_URL: "tok-test-relay-a", B_URL: "tok-test-relay-b"}
ORDERS = pytest.mark.parametrize("prefixed_first", [True, False], ids=["prefixed-first", "plain-first"])
# A plain name, a direct-API alias and a built-in provider's id.
NAMES = pytest.mark.parametrize("name", ["relay", "openai", "deepseek"])


def _write(rows, prefixed_first=True, model=None):
    from hermes_constants import get_hermes_home
    config = {"model": model or {"provider": "openrouter", "default": "m"},
              "providers": dict(rows if prefixed_first else reversed(rows))}
    (get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    return config


def _rows(name, a_url=A_URL, b_url=B_URL, **extra):
    return [(f"custom:{name}", {"api": a_url, "api_key": KEYS[A_URL], "models": {"m": {}, "only-a": {}}, **extra.get("a", {})}),
            (name, {"api": b_url, "api_key": KEYS[B_URL], "models": {"m": {}, "only-b": {}}, **extra.get("b", {})})]


def _store(pools):
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "auth.json").write_text(json.dumps({"version": 1, "providers": {}, "credential_pool": pools}))


def _row(row_id, key, source="manual", **fields):
    return {"id": row_id, "label": row_id, "auth_type": "api_key", "priority": 0, "source": source,
            "access_token": key, **fields}


def _resolved(requested, **kwargs):
    from hermes_cli.runtime_provider import resolve_runtime_provider
    runtime = resolve_runtime_provider(requested=requested, **kwargs)
    return runtime["base_url"], runtime["api_key"]


@ORDERS
@NAMES
def test_each_selector_uses_one_entrys_endpoint_key_and_pool(name, prefixed_first, monkeypatch):
    from agent import auxiliary_client
    from agent.custom_entry_pool import load_runtime_pool, pool_matches_runtime
    from hermes_cli.runtime_provider import frozen_runtime_config, resolve_runtime_provider

    monkeypatch.setenv(f"{name.upper()}_API_KEY", "tok-test-ambient-builtin")
    config = _write(_rows(name), prefixed_first)

    for selector, url in ((f"custom:{name}", A_URL), (f"custom:custom:{name}", A_URL), (name, B_URL)):
        runtime = resolve_runtime_provider(requested=selector)
        assert (runtime["base_url"], runtime["api_key"]) == (url, KEYS[url]), selector
        for pool in (runtime.get("credential_pool"), load_runtime_pool("custom", url, selector)):
            assert pool is None or {row.access_token for row in pool.entries()} <= {KEYS[url]}, selector
        if (pool := runtime.get("credential_pool")) is not None:
            assert pool_matches_runtime(pool, "custom", selector, url), selector
        auxiliary_client._client_cache.clear()
        client, _model = auxiliary_client.resolve_provider_client(selector, "m")
        assert (str(client.base_url).rstrip("/"), client.api_key) == (url, KEYS[url]), selector
        with frozen_runtime_config(config):  # a gateway session's own copy
            assert _resolved(selector) == (url, KEYS[url]), selector
        # A model alias that carries its own URL.
        assert _resolved("custom", explicit_base_url=url) == (url, KEYS[url]), selector


@ORDERS
def test_a_stored_pool_stays_with_the_entry_keyed_like_it(prefixed_first):
    """``custom:relay`` is one entry's config key and the other's legacy pool name: the first owns it,
    including a row an older build seeded there from the other entry."""
    _write(_rows("relay"), prefixed_first)
    _store({"custom:relay": [_row("manual", "tok-test-added-for-a"),
                             _row("seeded", KEYS[B_URL], "config:relay", base_url=B_URL, priority=1)]})

    assert _resolved("custom:relay") == (A_URL, "tok-test-added-for-a")
    assert _resolved("relay") == (B_URL, KEYS[B_URL])


@ORDERS
def test_auth_add_does_not_move_the_other_entrys_pool(prefixed_first):
    from hermes_cli.auth import read_credential_pool
    from hermes_cli.auth_commands import auth_add_command

    _write(_rows("relay"), prefixed_first)
    _store({"custom:relay": [_row("manual", "tok-test-added-for-a")]})
    auth_add_command(SimpleNamespace(provider="relay", auth_type="api-key", api_key="tok-test-added-for-b", label="b"))

    assert [row["access_token"] for row in read_credential_pool("relay")] == ["tok-test-added-for-b"]
    assert _resolved("custom:relay") == (A_URL, "tok-test-added-for-a")
    assert _resolved("relay") == (B_URL, "tok-test-added-for-b")


@ORDERS
@NAMES
def test_a_saved_or_restored_pick_resolves_to_the_picked_entry(name, prefixed_first, monkeypatch):
    """The names a ``/model`` switch, ``hermes model`` and a session heal save read back as the same entry."""
    from hermes_cli.config import load_config
    from hermes_cli.main import _resolve_active_provider
    from hermes_cli.main_provider_setup import _named_custom_provider_map
    from hermes_cli.model_setup_flows_custom import _model_flow_named_custom
    from hermes_cli.model_switch import switch_model
    from hermes_cli.runtime_provider import canonical_custom_identity

    config = _write(_rows(name), prefixed_first)
    for picked, url in ((f"custom:{name}", A_URL), (name, B_URL)):
        switched = switch_model("m", "openrouter", "x", explicit_provider=picked, user_providers=config["providers"])
        assert switched.success, switched.error_message
        assert (switched.base_url, switched.api_key) == (url, KEYS[url])
        assert _resolved(switched.target_provider) == (url, KEYS[url])
        assert _resolved(canonical_custom_identity(base_url=url)) == (url, KEYS[url])
        assert _resolved(canonical_custom_identity(config_provider=picked)) == (url, KEYS[url])
    for model, url in (("only-a", A_URL), ("only-b", B_URL)):
        assert _resolved(canonical_custom_identity(model=model)) == (url, KEYS[url])

    menu = _named_custom_provider_map(config)
    assert {info["base_url"] for info in menu.values()} == {A_URL, B_URL}
    for saved, url in ((f"custom:{name}", A_URL), (name, B_URL)):  # the row preselected when the menu reopens
        assert menu[_resolve_active_provider(config, {}, saved, menu)]["base_url"] == url
    monkeypatch.setattr("hermes_cli.model_setup_flows_custom._pick_named_custom_model", lambda *a, **k: "m")
    for listed, info in menu.items():
        assert _resolved(listed) == (info["base_url"], KEYS[info["base_url"]])
        _model_flow_named_custom({}, {**info, "discover_models": False})
        assert _resolved(load_config()["model"]["provider"]) == (info["base_url"], KEYS[info["base_url"]])


@ORDERS
def test_same_url_entries_send_their_own_headers(prefixed_first):
    from agent.custom_entry_pool import custom_header_name
    from hermes_cli.config_providers import get_custom_provider_extra_headers

    config = _write(_rows("relay", b_url=A_URL, a={"extra_headers": {"X-Account": "a"}},
                          b={"extra_headers": {"X-Account": "b"}}), prefixed_first,
                    model={"provider": "custom", "base_url": A_URL, "api_key": KEYS[A_URL], "default": "m"})
    for selector, account in (("custom:relay", "a"), ("relay", "b")):
        assert get_custom_provider_extra_headers(A_URL, config=config, provider_name=selector) == {"X-Account": account}
    sibling = custom_header_name("custom", None, A_URL, KEYS[B_URL])
    assert get_custom_provider_extra_headers(A_URL, config=config, provider_name=sibling) == {"X-Account": "b"}


@ORDERS
def test_same_url_heal_names_the_entry_holding_the_bare_blocks_key(prefixed_first):
    from hermes_cli.runtime_provider import canonical_custom_identity

    _write(_rows("relay", b_url=A_URL), prefixed_first,
           model={"provider": "custom", "base_url": A_URL, "api_key": KEYS[B_URL], "default": "m"})
    assert _resolved(canonical_custom_identity(base_url=A_URL, model="m")) == (A_URL, KEYS[B_URL])


@ORDERS
def test_a_config_key_wins_over_another_entrys_display_name(prefixed_first):
    _write([("bar", {"name": "relay", "api": A_URL, "api_key": KEYS[A_URL]}),
            ("relay", {"api": B_URL, "api_key": KEYS[B_URL]})], prefixed_first)

    for selector, url in (("bar", A_URL), ("custom:bar", A_URL), ("relay", B_URL), ("custom:relay", B_URL)):
        assert _resolved(selector) == (url, KEYS[url]), selector


@ORDERS
@pytest.mark.parametrize("fields", [("baseUrl", "baseUrl"), ("api", "baseUrl"), ("baseUrl", "api")])
def test_entries_read_through_the_compatible_list_follow_the_same_order(fields, prefixed_first):
    """A ``baseUrl`` entry is only visible in the ``custom_providers`` view of the config."""
    from hermes_cli.config import get_compatible_custom_providers
    from hermes_cli.providers import resolve_provider_full
    from hermes_cli.runtime_provider import canonical_custom_identity

    config = _write([("custom:relay", {fields[0]: A_URL, "api_key": KEYS[A_URL]}),
                     ("relay", {fields[1]: B_URL, "api_key": KEYS[B_URL]})], prefixed_first)
    for selector, url in (("custom:relay", A_URL), ("relay", B_URL)):
        assert _resolved(selector) == (url, KEYS[url]), selector
        assert _resolved(canonical_custom_identity(config_provider=selector)) == (url, KEYS[url]), selector
        listed = resolve_provider_full(selector, config["providers"], get_compatible_custom_providers(config))
        assert listed is not None and listed.base_url == url, selector


def test_a_malformed_legacy_entry_does_not_hide_a_valid_one():
    from hermes_cli.providers import resolve_custom_provider

    entries = [None, {"name": "relay", "base_url": A_URL}, {"name": True, "base_url": B_URL}]
    for selector in ("relay", "custom:relay"):
        assert resolve_custom_provider(selector, entries).base_url == A_URL


def test_an_entry_without_a_collision_keeps_its_names_and_pools():
    """The prefixed entry alone (or beside a settings-only block) still answers to both spellings, and
    keys saved under either of its pools are still found."""
    for extra in ([], [("relay", {"models": {"m": {"stale_timeout_seconds": 60}}})]):
        _write([_rows("relay")[0], *extra])
        for pool_key in ("custom:relay", "custom:custom:relay"):
            _store({pool_key: [_row("manual", "tok-test-added", base_url=A_URL)]})
            for selector in ("relay", "custom:relay", "custom:custom:relay"):
                assert _resolved(selector) == (A_URL, "tok-test-added"), (extra, pool_key, selector)
