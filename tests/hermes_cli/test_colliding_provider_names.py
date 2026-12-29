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
    for info in menu.values():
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


@ORDERS
@pytest.mark.parametrize("held,pick,url", [
    ("relay", {"provider": "relay", "model": "only-b"}, B_URL),
    ("custom:relay", {"provider": "relay", "model": "m"}, B_URL),
    ("relay", {"provider": "custom:relay", "model": "m"}, A_URL),
    ("relay", {"provider": "custom", "model": "m"}, B_URL),  # both serve it: the profile's own entry
    ("custom:relay", {"provider": "custom", "model": "m"}, A_URL),
    ("relay", {"provider": "custom", "model": "unlisted"}, B_URL),
])
def test_a_gateway_launch_runs_the_picked_entry(held, pick, url, prefixed_first, tmp_path):
    from gateway.session_policy import build_policy

    config = _write(_rows("relay"), prefixed_first, model={"provider": held, "default": "x"})
    policy = build_policy({"source": "cli", "cwd": str(tmp_path), **pick}, config, private_secrets={})
    assert _resolved(json.loads(policy.config_json)["model"]["provider"]) == (url, KEYS[url])


@ORDERS
def test_a_saved_session_whose_entry_moved_rebinds_to_the_entry_serving_its_url(prefixed_first):
    from gateway.session_local_migration import _endpoint_owner

    config = _write([*_rows("relay"), ("moved", {"api": "https://moved.example.test/v1", "api_key": "tok-test-moved"})],
                    prefixed_first)
    for url in (A_URL, B_URL):
        assert _resolved(_endpoint_owner({"provider": "moved", "base_url": url}, config)) == (url, KEYS[url])


def test_a_key_bound_before_the_name_order_changed_still_matches_its_route():
    from gateway.session_policy_credentials import _endpoint_snapshot

    config = _write(_rows("relay"), False, model={"provider": "relay", "default": "m", "api_key": "tok-test-inline"})
    assert _endpoint_snapshot(config, ("model", "api_key"))[1]["resolved"] == ["custom:relay", B_URL]


def test_a_key_bound_while_the_name_still_meant_the_builtin_matches_an_entry_on_the_same_host():
    from gateway.session_policy_credentials import _pre_151775_route

    config = _write(_rows("deepseek", b_url="https://api.deepseek.com/v1"))
    assert _pre_151775_route({"provider": "deepseek"}, config, lambda name: "") == ("deepseek", "")


@ORDERS
def test_a_card_without_a_model_runs_the_held_entrys_own(prefixed_first):
    from hermes_cli.kanban_worker_preflight import task_model

    config = _write(_rows("relay", a={"default_model": "only-a"}, b={"default_model": "only-b"}), prefixed_first,
                    model={"provider": "relay"})
    assert task_model(SimpleNamespace(model_override=None), config) == ("only-b", False)


@ORDERS
@pytest.mark.parametrize("name", ["relay", "Relay", "My Relay"])
@pytest.mark.parametrize("prefix", ["", "custom:"])
def test_freezing_a_pick_keeps_the_other_entry(prefix, name, prefixed_first):
    from copy import deepcopy
    from gateway.session_mutation_model import _freeze_selected_provider

    config = _write(_rows(name), prefixed_first)
    frozen = {"providers": deepcopy(config["providers"])}
    _freeze_selected_provider(config, frozen, prefix + name.lower().replace(" ", "-"))
    assert {key: entry["api"] for key, entry in frozen["providers"].items()} == {f"custom:{name}": A_URL, name: B_URL}


@ORDERS
@pytest.mark.parametrize("name", ["relay", "openai", "deepseek", "ollama", "chatgpt", "relay:team", "My Relay"])
def test_editor_model_choices_name_the_entry_that_lists_them(name, prefixed_first):
    from acp_adapter.model_catalog import build_model_state
    from hermes_cli.model_switch import resolve_startup_model_route
    from hermes_cli.models import parse_model_input

    config = _write(_rows(name, a={"discover_models": False}, b={"discover_models": False}), prefixed_first)
    for current, url in ((f"custom:{name}", A_URL), (name, B_URL)):
        state = build_model_state("m", current, "")
        provider, model = parse_model_input(state.current_model_id, "")
        assert (_resolved(provider), model) == ((url, KEYS[url]), "m")
        choices = [parse_model_input(row.model_id, "") for row in state.available_models]
        assert not any(" " in row.model_id for row in state.available_models)  # a raw config key is no id
        offered = {(_resolved(provider)[0], model) for provider, model in choices
                   if provider != "custom" and "relay" in _resolved(provider)[0]}
        assert offered == {(A_URL, "m"), (A_URL, "only-a"), (B_URL, "m"), (B_URL, "only-b")}
    route = resolve_startup_model_route(f"{name.replace(' ', '-')}:only-b", user_providers=config["providers"])
    assert (_resolved(route.provider)[0], route.model) == (B_URL, "only-b")


@ORDERS
def test_a_main_model_assignment_keeps_the_picked_baseurl_entry(prefixed_first):
    from hermes_cli.model_assignment import normalize_main_model_assignment

    _write([("custom:relay", {"baseUrl": A_URL, "api_key": KEYS[A_URL]}),
            ("relay", {"baseUrl": B_URL, "api_key": KEYS[B_URL]})], prefixed_first)
    for picked, url in (("custom:relay", A_URL), ("relay", B_URL)):
        assert _resolved(normalize_main_model_assignment(picked, "m")[0]) == (url, KEYS[url])


@ORDERS
def test_doctor_does_not_recommend_the_other_entry(prefixed_first):
    from hermes_cli.doctor_config import _warn_builtin_name_owned_by_entry

    issues = []
    _warn_builtin_name_owned_by_entry("anthropic", _write(_rows("anthropic"), prefixed_first)["providers"], issues)
    assert len(issues) == 1 and B_URL in issues[0] and "custom:anthropic" not in issues[0]
    _warn_builtin_name_owned_by_entry("anthropic", _write(_rows("anthropic")[1:])["providers"], issues)
    assert "model.provider custom:anthropic" in issues[1]


@ORDERS
@pytest.mark.parametrize("name", ["relay", "openrouter", "anthropic"])
def test_a_saved_menu_row_opens_its_own_endpoint(name, prefixed_first, monkeypatch):
    from hermes_cli import main
    from hermes_cli.config import load_config

    monkeypatch.setattr("hermes_cli.model_setup_flows_custom._pick_named_custom_model", lambda *a, **k: "m")
    monkeypatch.setattr(main, "_offer_reasoning_after_pick", lambda *a, **k: None)
    for url in (A_URL, B_URL):
        config = _write(_rows(name, a={"discover_models": False}, b={"discover_models": False}), prefixed_first)
        saved = main._named_custom_provider_map(config)
        rows, _ = main._build_provider_picker_rows(config, "", {}, saved)
        assert sorted(row[0] for row in rows if row[0] in saved) == sorted(saved)  # none shares a built-in's id
        host = url.split("/")[2]
        monkeypatch.setattr("hermes_cli.main_provider_setup._prompt_provider_choice", lambda labels, **k: next(
            i for i, label in enumerate(labels) if host in label))
        monkeypatch.setattr(main, "_prompt_provider_choice", lambda labels, **k: next(
            i for i, label in enumerate(labels) if host in label))
        main.select_provider_and_model()
        assert _resolved(load_config()["model"]["provider"]) == (url, KEYS[url])


@ORDERS
@pytest.mark.parametrize("name,field", [("deepseek", "baseUrl"), ("auto", "api")])
def test_a_menu_pick_no_saved_name_can_reach_is_refused(name, field, prefixed_first, monkeypatch, capsys):
    from hermes_cli.config import load_config
    from hermes_cli.main_provider_setup import _named_custom_provider_map
    from hermes_cli.model_setup_flows_custom import _model_flow_named_custom

    monkeypatch.setattr("hermes_cli.model_setup_flows_custom._pick_named_custom_model", lambda *a, **k: "m")
    config = _write([(f"custom:{name}", {"api": A_URL, "api_key": KEYS[A_URL]}),
                     (name, {field: B_URL, "api_key": KEYS[B_URL]})], prefixed_first)
    picked = next(i for i in _named_custom_provider_map(config).values() if i["base_url"] == B_URL)
    _model_flow_named_custom({}, {**picked, "discover_models": False})
    assert load_config()["model"]["provider"] == "openrouter"
    assert f"providers.{name} cannot be selected" in capsys.readouterr().out


def _add_key(provider, key):
    from hermes_cli.auth_commands import auth_add_command
    auth_add_command(SimpleNamespace(provider=provider, auth_type="api-key", api_key=key, label=key))


def _stored(pool_key):
    from hermes_cli.auth import read_credential_pool
    return [row.get("access_token") for row in read_credential_pool(pool_key) or []]


NAMED_LIKE_A_KEY = [("bar", {"name": "relay", "api": A_URL, "api_key": KEYS[A_URL]}),
                    ("relay", {"api": B_URL, "api_key": KEYS[B_URL]})]


@ORDERS
@pytest.mark.parametrize("stored", [False, True])
def test_auth_add_stores_the_key_for_the_entry_the_name_runs_on(stored, prefixed_first):
    _write(NAMED_LIKE_A_KEY, prefixed_first)
    if stored:  # left by an older build: one row of each entry, and one that recorded no address
        _store({"custom:relay": [_row("a", "tok-test-old-a", base_url=A_URL), _row("b", "tok-test-old-b", base_url=B_URL),
                                 _row("none", "tok-test-old")]})
    _add_key("relay", "tok-test-added-for-b")

    assert "tok-test-added-for-b" in _stored("relay") and "tok-test-old-a" not in _stored("relay")
    assert _resolved("relay")[0] == B_URL and _resolved("relay")[1] in _stored("relay")
    assert _resolved("bar") == (A_URL, KEYS[A_URL])
    if stored:
        assert _stored("custom:relay") == ["tok-test-old-a"]
        assert {"tok-test-old-b", "tok-test-old"} <= set(_stored("relay"))


@ORDERS
def test_auth_add_recovers_its_own_rows_from_the_other_entrys_pool(prefixed_first):
    rows = {"custom:relay": [_row("a", "tok-test-old-a", base_url=A_URL), _row("b", "tok-test-old-b", base_url=B_URL),
                             _row("none", "tok-test-old")]}
    _write(_rows("relay"), prefixed_first)
    _store(rows)
    _add_key("relay", "tok-test-new-b")
    assert _stored("custom:relay") == ["tok-test-old-a", "tok-test-old"]
    assert {"tok-test-old-b", "tok-test-new-b"} <= set(_stored("relay"))

    _write(_rows("relay", b_url=A_URL), prefixed_first)  # one address: whose row it is cannot be told, so none moves
    _store(rows)
    _add_key("relay", "tok-test-new-b")
    assert "tok-test-old-a" in _stored("custom:relay") and "tok-test-old-a" not in _stored("relay")


@ORDERS
def test_a_prefixed_pool_belongs_to_the_entry_the_prefixed_name_runs_on(prefixed_first):
    _write([("bar", {"name": "relay", "api": A_URL, "api_key": KEYS[A_URL]}), ("relay", {"name": "foo", "api": B_URL})],
           prefixed_first)
    _add_key("custom:relay", "tok-test-added-for-b")
    assert _resolved("custom:relay") == _resolved("relay") == (B_URL, "tok-test-added-for-b")
    assert _resolved("bar") == (A_URL, KEYS[A_URL])


@ORDERS
def test_display_names_do_not_share_the_prefixed_entrys_pool(prefixed_first):
    _write([("custom:relay", {"name": "one", "api": A_URL}), ("relay", {"name": "two", "api": B_URL})],
           prefixed_first)
    _store({"custom:relay": [_row("manual", "tok-test-added-for-a")]})  # recorded no address
    assert _resolved("relay") == (B_URL, "no-key-required")
    assert _resolved("custom:relay") == (A_URL, "tok-test-added-for-a")


@ORDERS
def test_a_key_added_for_a_legacy_entrys_name_goes_where_that_name_runs(prefixed_first):
    """The keyed ``custom:relay`` entry answers ``relay`` at runtime too, so its pool takes the key."""
    from hermes_constants import get_hermes_home
    config = _write(_rows("relay")[:1])
    config["custom_providers"] = [{"name": "relay", "base_url": B_URL, "api_key": KEYS[B_URL]}]
    (get_hermes_home() / "config.yaml").write_text(json.dumps(config if prefixed_first else dict(reversed(config.items()))))
    _store({"custom:relay": [_row("manual", "tok-test-added-for-a", base_url=A_URL)]})
    _add_key("relay", "tok-test-second-for-a")
    assert _resolved("relay") == _resolved("custom:relay") == (A_URL, "tok-test-added-for-a")
    assert "tok-test-second-for-a" in _stored("custom:relay")


@ORDERS
def test_the_builtin_alias_hint_never_names_the_other_entry(prefixed_first, capsys):
    from hermes_cli.auth_commands import _typed_provider

    _write(_rows("or"), prefixed_first)
    assert _typed_provider("or") == "openrouter"
    hint = capsys.readouterr().err
    assert "custom:or" not in hint and "providers.or" in hint
    _write(_rows("or")[1:])
    _typed_provider("or")
    assert "use custom:or for" in capsys.readouterr().err


@ORDERS
def test_a_typed_model_goes_to_the_only_entry_that_declares_it(prefixed_first):
    from hermes_cli.config import get_compatible_custom_providers
    from hermes_cli.model_switch import switch_model

    config = _write(_rows("relay", a={"discover_models": False}, b={"discover_models": False}), prefixed_first)
    for current, model, url in (("custom:relay", "only-b", B_URL), ("relay", "only-a", A_URL), ("relay", "only-b", B_URL),
                                ("openai-codex", "only-b", B_URL), ("Relay", "m", B_URL), ("Custom:Relay", "m", A_URL)):
        result = switch_model(model, current, "m", user_providers=config["providers"],
                              custom_providers=get_compatible_custom_providers(config))
        assert result.success, result.error_message
        assert _resolved(result.target_provider) == (url, KEYS[url]), (current, model)


@ORDERS
def test_config_keys_with_spaces_match_their_dashed_ids(prefixed_first):
    """The running provider is stored as ``my-relay``; both entries declare ``m``."""
    config = _write(_rows("My Relay"), prefixed_first)
    for current, url in (("my-relay", B_URL), ("my relay", B_URL), ("custom:my-relay", A_URL), ("custom:My Relay", A_URL)):
        result = _switch(config, "m", current)
        assert (_resolved(result.target_provider), result.new_model) == ((url, KEYS[url]), "m"), current


def test_auth_add_prefers_a_keyed_entry_named_like_a_legacy_one():
    from hermes_constants import get_hermes_home
    config = _write([("bar", {"name": "relay", "api": A_URL})])
    config["custom_providers"] = [{"name": "relay", "base_url": B_URL, "api_key": KEYS[B_URL]}]
    (get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    _add_key("relay", "tok-test-added")
    assert _resolved("relay") == (A_URL, "tok-test-added")


def test_a_named_entry_alone_does_not_lend_its_key_to_the_vendor_it_is_keyed_like():
    from tools.tool_backend_helpers import resolve_provider_secret

    _write([("groq", {"name": "Proxy", "api": A_URL, "api_key": KEYS[A_URL]})])
    assert not resolve_provider_secret("GROQ_API_KEY", "groq")
    _store({"custom:groq": [_row("manual", "tok-test-leftover")]})
    assert _resolved("custom:groq") == (A_URL, KEYS[A_URL])


@pytest.mark.parametrize("block", [{"models": {"opus": {}}}, {"api": B_URL, "enabled": False}])
def test_a_block_that_routes_nowhere_does_not_take_a_builtin_alias(block):
    from hermes_cli.models import parse_model_input

    _write([("custom:claude", {"api": A_URL, "api_key": KEYS[A_URL]}), ("claude", block)])
    assert parse_model_input("claude:opus", "") == ("anthropic", "opus")


def test_a_builtin_alias_keeps_the_binding_of_the_builtin_route():
    from gateway.session_policy_credentials import _endpoint_snapshot

    config = _write(_rows("xai"), model={"provider": "grok", "default": "m", "api_key": "tok-test-inline"})
    assert _endpoint_snapshot(config, ("model", "api_key"))[1]["resolved"] == ["xai", ""]


@ORDERS
@pytest.mark.parametrize("empty,other", [("custom:relay", "relay"), ("relay", "custom:relay"),
                                         ("custom:ollama", "ollama"), ("ollama", "custom:ollama")])
def test_an_empty_catalog_hides_only_its_own_entrys_choices(empty, other, prefixed_first, monkeypatch):
    from acp_adapter import model_catalog

    _write(_rows(empty.removeprefix("custom:")), prefixed_first)
    monkeypatch.setattr(model_catalog, "_named_custom_provider_catalogs",
                        lambda: [(empty, "Empty", []), (other, "Other", [("m", "")])])
    state = model_catalog.build_model_state("m", other, "")
    assert state.current_model_id == f"{other}:m" and f"{other}:m" in {row.model_id for row in state.available_models}


@ORDERS
@pytest.mark.parametrize("name", ["relay", "ollama", "relay:team"])
def test_an_entry_that_lists_no_models_stays_the_current_choice(name, prefixed_first):
    from acp_adapter.model_catalog import build_model_state

    _write(_rows(name, a={"discover_models": False}, b={"discover_models": False, "models": {}}), prefixed_first)
    assert build_model_state("m", name, "").current_model_id == f"{name}:m"


def _switch(config, model, current, **kwargs):
    from hermes_cli.config import get_compatible_custom_providers
    from hermes_cli.model_switch import switch_model
    result = switch_model(model, current, "x", user_providers=config["providers"],
                          custom_providers=get_compatible_custom_providers(config), **kwargs)
    assert result.success, result.error_message
    return result


@ORDERS
@pytest.mark.parametrize("name", ["relay", "openai", "openrouter", "anthropic"])
def test_an_entry_saved_under_its_bare_key_stays_a_custom_endpoint(name, prefixed_first, monkeypatch):
    """An undeclared model never leaves it for a built-in, and its model ids are sent as written."""
    from hermes_cli.models import detect_provider_for_model, detect_static_provider_for_model

    monkeypatch.setenv("DEEPSEEK_API_KEY", "tok-test-ambient-builtin")
    config = _write(_rows(name, a={"name": "Side A"}, b={"name": "Side B"}), prefixed_first)
    for current, url, label in ((name, B_URL, "Side B"), (f"custom:{name}", A_URL, "Side A")):
        assert detect_provider_for_model("deepseek-chat", current) is None
        assert detect_static_provider_for_model("deepseek-chat", current) is None
        for typed, sent in (("deepseek-chat", "deepseek-chat"), ("gpt-4o", "gpt-4o"), ("claude-3.5-test", "claude-3.5-test")):
            result = _switch(config, typed, current)
            assert (_resolved(result.target_provider)[0], result.new_model, result.provider_label) == (url, sent, label)
        assert _switch(config, f"{name}/m", current, explicit_provider=current).new_model == "m"


@ORDERS
@pytest.mark.parametrize("b_url", [A_URL, B_URL], ids=["one-address", "two-addresses"])
@pytest.mark.parametrize("name", ["relay", "openrouter"])
def test_a_model_id_is_read_from_the_picked_entry(name, b_url, prefixed_first):
    """``<name>/m`` is one entry's own model id and, for the other, ``m`` behind the picker's prefix."""
    full = f"{name}/m"
    for a_models, b_models, a_sent, b_sent in (({"m": {}}, {full: {}}, "m", full), ({full: {}}, {"m": {}}, full, "m")):
        config = _write(_rows(name, b_url=b_url, a={"models": a_models}, b={"models": b_models}), prefixed_first)
        for picked, sent in ((f"custom:{name}", a_sent), (name, b_sent)):
            result = _switch(config, full, "openai-codex", explicit_provider=picked)
            assert (_resolved(result.target_provider), result.new_model) == (_resolved(picked), sent), (picked, a_models)


@ORDERS
def test_a_model_id_the_picked_entry_does_not_list_is_sent_as_typed(prefixed_first):
    config = _write(_rows("relay", a={"name": "Side A"}), prefixed_first)
    for picked, typed in (("relay", "relay/only-a"), ("relay", "side-a/only-a"), ("custom:relay", "relay/only-b")):
        assert _switch(config, typed, "openai-codex", explicit_provider=picked).new_model == typed


@ORDERS
def test_an_entrys_default_model_counts_as_its_own_id(prefixed_first):
    config = _write(_rows("relay", b_url=A_URL, b={"models": {}, "default_model": "relay/m"}), prefixed_first)
    assert _switch(config, "relay/m", "openai-codex", explicit_provider="relay").new_model == "relay/m"


def test_a_builtins_model_id_is_not_read_from_an_entry_named_like_it(monkeypatch):
    from hermes_cli.model_switch import switch_model

    monkeypatch.setenv("OPENROUTER_API_KEY", "tok-test-ambient-builtin")
    monkeypatch.setattr("hermes_cli.models_validate.validate_requested_model", lambda *a, **k: {
        "accepted": True, "persist": True, "recognized": True, "message": None})
    _write([])
    result = switch_model("openrouter/m", "openai-codex", "x", explicit_provider="openrouter", user_providers={},
                          custom_providers=[{"name": "openrouter", "base_url": A_URL, "models": {"m": {}}}])
    assert (result.target_provider, result.new_model) == ("openrouter", "openrouter/m"), result.error_message


@ORDERS
def test_a_prefixed_model_is_found_in_every_entry_of_one_endpoint(prefixed_first):
    """The v12 migration's ``shared`` and ``shared-1`` each hold some of one endpoint's models."""
    rows = [(key, {"name": "Shared", "api": A_URL, "api_key": KEYS[A_URL], "models": {model: {}}})
            for key, model in (("shared", "m"), ("shared-1", "n"))]
    config = _write(rows[::-1] if prefixed_first else rows)
    for picked, model in (("custom:shared", "m"), ("custom:shared", "n"), ("custom:shared-1", "n")):
        assert _switch(config, f"shared/{model}", "openai-codex", explicit_provider=picked).new_model == model


@pytest.mark.parametrize("name", ["openai", "deepseek"])
def test_a_settings_only_block_keeps_the_builtins_detection(name, monkeypatch):
    from hermes_cli.models_detect import custom_current

    _write([_rows(name)[0], (name, {"request_timeout_seconds": 300})])
    assert custom_current(name) == name


@pytest.mark.parametrize("block", [{"request_timeout_seconds": 300}, {"api": B_URL, "enabled": False}])
def test_a_block_that_routes_nowhere_does_not_claim_the_current_provider(block):
    config = _write([("custom:relay", {"api": A_URL, "api_key": KEYS[A_URL], "models": {"m": {}}}), ("relay", block),
                     ("other", {"api": B_URL, "api_key": KEYS[B_URL], "models": {"m": {}}})])
    assert _switch(config, "m", "relay").target_provider == "relay"


def test_a_current_provider_keyed_in_mixed_case_is_kept():
    config = _write([("Relay", {"api": A_URL, "api_key": KEYS[A_URL], "models": {"m": {}}}),
                     ("other", {"api": B_URL, "api_key": KEYS[B_URL], "models": {"m": {}}})])
    assert _switch(config, "m", "relay").base_url == A_URL


@pytest.mark.parametrize("block", [{"request_timeout_seconds": 300}, {"api": A_URL, "enabled": False}])
def test_freezing_a_pick_drops_an_entry_the_profile_turned_off(block):
    from gateway.session_mutation_model import _freeze_selected_provider

    frozen = {"providers": {"custom:relay": {"api": A_URL}}}
    _freeze_selected_provider(_write([("custom:relay", block), _rows("relay")[1]]), frozen, "relay")
    assert list(frozen["providers"]) == ["relay"]


@ORDERS
@pytest.mark.parametrize("keys", [("relay", "custom:relay"), ("one", "two")])
def test_two_accounts_on_one_endpoint_with_one_label_keep_their_own_keys(keys, prefixed_first):
    from hermes_cli.config import get_compatible_custom_providers, get_custom_provider_extra_headers
    from hermes_cli.providers import resolve_custom_provider

    def row(key):
        return key, {"name": "Shared", "api": A_URL, "api_key": f"tok-test-{key}", "default_model": "m",
                     "extra_headers": {"x-account": key}}

    config = _write([row(key) for key in (keys[::-1] if prefixed_first else keys)])
    entries = get_compatible_custom_providers(config)
    assert {e["provider_key"] for e in entries} == set(keys)
    for key in keys:
        assert _resolved(key) == (A_URL, f"tok-test-{key}")
        assert get_custom_provider_extra_headers(A_URL, entries, provider_name=key) == {"x-account": key}
    label = resolve_custom_provider("Shared", entries).id
    assert _resolved(label) == (A_URL, f"tok-test-{(keys[::-1] if prefixed_first else keys)[0]}")


@ORDERS
@pytest.mark.parametrize("extra", [{}, {"api_key": "tok-test-same"}])
@pytest.mark.parametrize("keys", [("one", "two"), ("shared", "shared-1")])
def test_entries_of_one_account_under_one_label_share_its_pool(keys, extra, prefixed_first):
    """The v12 migration writes ``shared`` and ``shared-1`` for a legacy endpoint listed once per model."""
    from hermes_cli.runtime_provider import resolve_runtime_provider

    rows = [(key, {"name": "Shared", "api": A_URL, "default_model": key, **extra}) for key in keys]
    _write(rows[::-1] if prefixed_first else rows)
    _store({"custom:shared": [_row("manual", "tok-test-shared") | {"base_url": A_URL}]})
    assert [_resolved(key) for key in keys] == [(A_URL, "tok-test-shared")] * 2
    for key in keys:  # the configured key stays in the rotation of both
        rows = resolve_runtime_provider(requested=key)["credential_pool"].entries()
        assert {row.access_token for row in rows} == {"tok-test-shared", *extra.values()}


@ORDERS
@pytest.mark.parametrize("own", [{}, {"api_key": KEYS[B_URL]}])
@pytest.mark.parametrize("key", ["shared", "one"])
def test_a_label_pool_never_lends_a_configured_key_to_another_address(key, own, prefixed_first):
    rows = [(key, {"name": "Shared", "api": A_URL, "api_key": KEYS[A_URL]}), ("two", {"name": "Shared", "api": B_URL, **own})]
    _write(rows[::-1] if prefixed_first else rows)
    assert _resolved(key) == (A_URL, KEYS[A_URL])
    assert _resolved("two") == (B_URL, own.get("api_key", "no-key-required"))


def test_a_session_snapshot_still_names_the_shared_pool_of_its_entry():
    from agent.credential_pool import _pool_keys_for_custom_entry

    _write([(key, {"name": "Shared", "api": A_URL, "default_model": key, "api_key": "tok-test-same"})
            for key in ("shared", "shared-1")])
    snapshot = {"name": "Shared", "provider_key": "shared-1", "base_url": A_URL, "declares_credential": True}
    assert "custom:shared" in _pool_keys_for_custom_entry("shared", snapshot)


@ORDERS
@pytest.mark.parametrize("name", ["nous", "opencode-go"])
def test_an_entry_keyed_like_a_builtin_keeps_its_declared_wire(name, prefixed_first):
    """Those built-ins pick the wire per model; an entry's wire is the one it declares, on a switch and on resume."""
    from hermes_cli.model_switch import model_derived_api_mode

    wire = {"transport": "anthropic_messages"}
    config = _write(_rows(name, a=wire, b=wire), prefixed_first)
    for picked, url in ((name, B_URL), (f"custom:{name}", A_URL)):
        result = _switch(config, "m", "openrouter", explicit_provider=picked)
        assert (result.target_provider, result.base_url, result.api_mode) == (picked, url, "anthropic_messages")
        assert model_derived_api_mode(picked, "m") is None


def test_a_builtins_name_keeps_its_wire_rule_beside_an_entry_it_does_not_reach():
    from hermes_cli.model_switch import model_derived_api_mode
    from hermes_cli.runtime_provider_custom import runtime_names

    (prefixed, a), (name, b) = _rows("nous")
    _write([(prefixed, a), (name, {"baseUrl": b["api"], "api_key": b["api_key"]})])
    assert model_derived_api_mode("nous", "m") == "chat_completions"
    _write(_rows("nous"))  # reached by name, but this agent runs on the built-in's own address
    assert runtime_names("nous", "https://inference-api.nousresearch.com/v1") == ("nous", "nous")


@ORDERS
@pytest.mark.parametrize("name", ["nous", "opencode-go", "chatgpt", "relay"])
def test_a_live_agent_on_an_entry_never_takes_the_builtins_sign_in(name, prefixed_first, monkeypatch):
    from run_agent import AIAgent
    from tui_gateway.model_switch import _current_model_runtime

    monkeypatch.setattr("hermes_cli.auth.resolve_nous_runtime_credentials", lambda **_: {
        "api_key": "tok-test-portal", "base_url": "https://portal.example.test/v1"})
    config = _write(_rows(name, b_url=A_URL), prefixed_first)  # two accounts on one address
    quiet = {"quiet_mode": True, "skip_context_files": True, "skip_memory": True}
    built = AIAgent(model="m", provider=name, base_url=A_URL, api_key=KEYS[B_URL], **quiet)
    moved = AIAgent(model="m", provider=f"custom:{name}", base_url=A_URL, api_key=KEYS[A_URL], **quiet)
    pick = _switch(config, "m", f"custom:{name}", explicit_provider=name)
    moved.switch_model(pick.new_model, pick.target_provider, api_key=pick.api_key, base_url=pick.base_url, api_mode=pick.api_mode)
    for agent in (built, moved):
        # Only a built-in's id needs another adapter; any other name also finds the entry's own timeouts.
        assert (agent.provider, agent.requested_provider) == ("custom" if name in {"nous", "opencode-go"} else name, name)
        assert not agent._try_refresh_nous_client_credentials(force=True)
        assert (agent.base_url, agent.api_key) == (A_URL, KEYS[B_URL])
        # A model both entries list stays on this one.
        assert _switch(config, "m", _current_model_runtime(agent, "")[0]).target_provider == name
    assert moved._credential_pool.provider == name


def test_a_live_agent_keeps_its_entry_when_the_wire_drops_v1(monkeypatch):
    """An ``opencode-*`` entry that declares no wire takes it from the model; the Messages one drops ``/v1``."""
    from run_agent import AIAgent

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "tok-test-ambient-builtin")
    config = _write(_rows("opencode-go", b={"models": {"claude-sonnet-4": {}}}))
    agent = AIAgent(model="m", provider="custom:opencode-go", base_url=A_URL, api_key=KEYS[A_URL],
                    quiet_mode=True, skip_context_files=True, skip_memory=True)
    pick = _switch(config, "claude-sonnet-4", "custom:opencode-go", explicit_provider="opencode-go")
    agent.switch_model(pick.new_model, pick.target_provider, api_key=pick.api_key, base_url=B_URL.removesuffix("/v1"),
                       api_mode="anthropic_messages")
    assert (agent.provider, agent.requested_provider) == ("custom", "opencode-go")
    assert not agent._credential_pool.entries()  # the built-in's own key is no key of this entry


def test_a_second_pick_on_an_entry_is_no_provider_change():
    from run_agent import AIAgent

    config = _write(_rows("nous"))
    _store({"nous": [_row("b", KEYS[B_URL], base_url=B_URL)]})
    agent = AIAgent(model="m", provider="nous", base_url=B_URL, api_key=KEYS[B_URL], quiet_mode=True,
                    skip_context_files=True, skip_memory=True)
    agent._fallback_chain = chain = [{"provider": "custom", "model": "f"}, {"provider": "deepseek", "model": "f"}]
    pick = _switch(config, "only-b", "nous")
    agent.switch_model(pick.new_model, pick.target_provider, api_key=pick.api_key, base_url=pick.base_url, api_mode=pick.api_mode)
    assert agent._fallback_chain == chain
    assert agent._credential_pool.provider == "nous"
    agent.switch_model("m", "custom", api_key="tok-test-bare", base_url="https://bare.example.test/v1", api_mode="chat_completions")
    assert getattr(agent._credential_pool, "provider", None) != "nous"  # a bare endpoint is another route


def test_a_picked_entrys_model_is_the_cached_agents_baseline():
    from gateway.run_agent_cache import GatewayAgentCacheMixin

    runner = SimpleNamespace(_session_model_override=lambda _key: {"model": "picked", "provider": "relay"})
    agent = SimpleNamespace(_primary_runtime={"provider": "custom", "requested_provider": "relay", "base_url": B_URL})
    assert GatewayAgentCacheMixin._fallback_baseline_model(runner, "s", None, agent, policy_model="default") == "picked"


@ORDERS
@pytest.mark.parametrize("own,sent", [({"api_key": KEYS[B_URL]}, KEYS[B_URL]), ({"key_env": "UNSET_TEST_KEY"}, "no-key-required")])
def test_a_label_pool_never_replaces_a_declared_key_on_another_path(own, sent, prefixed_first):
    a_url, b_url = "https://proxy.example.test/team-a/v1", "https://proxy.example.test/team-b/v1"
    rows = [("one", {"name": "Shared", "api": a_url, "api_key": KEYS[A_URL]}), ("two", {"name": "Shared", "api": b_url, **own})]
    _write(rows[::-1] if prefixed_first else rows)
    assert (_resolved("one"), _resolved("two")) == ((a_url, KEYS[A_URL]), (b_url, sent))


@pytest.mark.parametrize("own,sent", [({}, "no-key-required"), ({"api_key": KEYS[B_URL]}, KEYS[B_URL])])
def test_a_label_pool_never_lends_the_model_blocks_key_to_another_host(own, sent):
    _write([("two", {"name": "Shared", "api": B_URL, **own}), ("one", {"name": "Shared", "api": A_URL})], prefixed_first=False,
           model={"provider": "custom", "base_url": A_URL, "api_key": KEYS[A_URL], "default": "m"})
    assert _resolved("one") == (A_URL, KEYS[A_URL])
    assert _resolved("two") == (B_URL, sent)


@pytest.mark.parametrize("url", [B_URL, A_URL.replace("/v1", "/team-b/v1")], ids=["another-host", "another-path"])
def test_the_model_blocks_key_never_joins_the_pool_owners_rotation(url):
    _write([("one", {"name": "Shared", "api": A_URL, "api_key": KEYS[A_URL]}), ("two", {"name": "Shared", "api": url})],
           model={"provider": "custom", "base_url": url, "api_key": KEYS[B_URL], "default": "m"})
    from agent.credential_pool import load_pool
    from agent.custom_entry_pool import entry_scoped_pool
    from hermes_cli.config import get_compatible_custom_providers, load_config

    pool = load_pool("custom:shared")
    assert {row.source for row in pool.entries()} == {"config:Shared", "model_config"}
    entry = next(e for e in get_compatible_custom_providers(load_config()) if e["provider_key"] == "one")
    assert [row.access_token for row in entry_scoped_pool(pool, "custom:shared", entry).entries()] == [KEYS[A_URL]]


@pytest.mark.parametrize("name,builtin", [("chatgpt", "openai-codex"), ("grok", "xai")])
def test_an_empty_entry_named_like_a_builtins_alias_leaves_the_builtins_choices(name, builtin, monkeypatch):
    from acp_adapter import model_catalog

    _write(_rows(name))
    monkeypatch.setattr(model_catalog, "_named_custom_provider_catalogs", lambda: [(name, "Empty", [])])
    monkeypatch.setattr("hermes_cli.inventory.build_models_payload", lambda *a, **k: {
        "providers": [{"slug": builtin, "name": builtin, "models": ["builtin-m"]}]})
    state = model_catalog.build_model_state("builtin-m", builtin, "")
    assert state.current_model_id == f"{builtin}:builtin-m" and [row.model_id for row in state.available_models] == [state.current_model_id]
