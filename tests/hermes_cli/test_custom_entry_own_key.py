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


def _legacy_config(rows, model=None, providers=None):
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "config.yaml").write_text(json.dumps({
        "model": model or {"provider": "openrouter", "default": "m"}, "custom_providers": rows,
        **({"providers": providers} if providers else {})}))


def _probe_keys(name):
    """The key a metadata probe and the dashboard's saved-endpoint Test send for *name*."""
    from hermes_cli import runtime_provider as rp
    from hermes_cli.runtime_provider_custom import _named_entry_probe_key
    from hermes_cli.web_routers.config_env import _resolve_saved_custom_endpoint_key
    entry = rp._get_named_custom_provider(name)
    return _named_entry_probe_key(rp, entry, entry["base_url"]), _resolve_saved_custom_endpoint_key(name, entry["base_url"])[0]


def _later_pools(name, url):
    """The pools attached after resolution: a delegated child's, a route switch's, and the one a primary
    runtime is restored with after a fallback."""
    from types import SimpleNamespace

    from agent.custom_entry_pool import SNAPSHOT_OWNER_KEY, load_runtime_pool, runtime_entry_owner
    from agent.subagents.config import _resolve_child_credential_pool
    parent = SimpleNamespace(_credential_pool=None, provider="openrouter", base_url="", requested_provider="openrouter")
    snapshot = {SNAPSHOT_OWNER_KEY: runtime_entry_owner("custom", name, url)}
    return (_resolve_child_credential_pool("custom", parent, url, name), load_runtime_pool("custom", url, name),
            load_runtime_pool("custom", url, name, snapshot))


def _keys(pool):
    return set() if pool is None else {row.access_token for row in pool.entries()}


def _session_keeps_its_pool(name, url):
    """Whether a session accepts the pool its requests draw from, and the key selected from it: at start, after
    ``/model`` or a fallback (which run under the entry's name), and when restored. A refused pool or key leaves the
    session on one fixed key."""
    from agent.custom_entry_pool import SNAPSHOT_OWNER_KEY, pool_matches_runtime, runtime_entry_owner, snapshot_pool_matches
    pool = _runtime(name)["credential_pool"]
    snapshot = {SNAPSHOT_OWNER_KEY: runtime_entry_owner("custom", name, url), "provider": "custom",
                "requested_provider": name, "base_url": url}
    return all(pool_matches_runtime(held, provider, name, url) and snapshot_pool_matches(held, snapshot)
               for held in (pool, pool.select()) for provider in ("custom", name))


@ORDERS
@pytest.mark.parametrize("two", [{"api_key": KEY_B}, {"key_env": "RELAY_TEST_B"}], ids=["two-inline", "two-env"])
@pytest.mark.parametrize("one", [{}, {"api_key": MODEL_KEY}, {"key_env": "RELAY_TEST_M"}],
                         ids=["one-keyless", "one-inline", "one-env"])
def test_the_model_blocks_key_never_replaces_a_key_an_entry_declares(one, two, swapped, monkeypatch):
    """On the block's own address too: the entry that holds the block's key, or declares none, draws it from the
    pool; the entry declaring another key sends that one."""
    monkeypatch.setenv("RELAY_TEST_B", KEY_B)
    monkeypatch.setenv("RELAY_TEST_M", MODEL_KEY)
    url = f"{HOST_A}/v1"
    _write([("one", {"name": "Shared", "api": url, "default_model": "m1", **one}),
            ("two", {"name": "Shared", "api": url, "default_model": "m2", **two})],
           swapped, model={"provider": "custom", "base_url": url, "api_key": MODEL_KEY, "default": "m"})

    assert _sent("two") == _aux_sent("two") == (url, KEY_B)
    assert _probe_keys("two") == (KEY_B, KEY_B)
    for name in ("one", "custom"):
        assert _sent(name) == (url, MODEL_KEY), name
        assert _runtime(name)["source"] == "pool:custom:shared", name


@ORDERS
def test_legacy_entries_that_differ_only_by_model_keep_their_own_keys(swapped):
    """One relay, two accounts, one name: the bare route belongs to the entry holding the model block's key, and
    neither that route nor a restore after a fallback sees the other entry's."""
    from agent.custom_entry_pool import SNAPSHOT_OWNER_KEY, load_runtime_pool, runtime_entry_owner
    url = f"{HOST_A}/v1"
    rows = [{"name": "Shared", "base_url": url, "model": "m1", "api_key": KEY_A},
            {"name": "Shared", "base_url": url, "model": "m2", "api_key": KEY_B}]
    rows = rows[::-1] if swapped else rows
    for key in (KEY_A, KEY_B):
        _legacy_config(rows, {"provider": "custom", "base_url": url, "api_key": key, "default": "m"})
        assert _sent("custom") == _aux_sent("custom") == (url, key)
        for pool in _later_pools("custom", url):
            assert _keys(pool) <= {key}

    # The entry the pool is seeded from is recognised from its snapshot, which carries no key.
    _legacy_config(rows)
    snapshot = {SNAPSHOT_OWNER_KEY: runtime_entry_owner("custom", "shared", url)}
    assert _keys(load_runtime_pool("custom", url, "shared", snapshot)) == {rows[0]["api_key"]}


@ORDERS
def test_probes_send_the_key_the_entrys_requests_send(swapped):
    url = f"{HOST_A}/v1"
    _write([("one", {"name": "Shared", "api": url, "api_key": KEY_A}),
            ("two", {"name": "Shared", "api": url, "api_key": KEY_B})], swapped)

    assert _probe_keys("one") == (KEY_A, KEY_A)
    assert _probe_keys("two") == (KEY_B, KEY_B)


def _shadowed(url, **second):
    """``custom:shared`` is the first entry's name and the second one's config key: looking the second entry up
    again by its config key finds the first."""
    _write([("first", {"name": "Shared", "api": url, "api_key": KEY_A}),
            ("custom:shared", {"name": "Second", "api": url, **second})])


def test_a_probe_keeps_the_entry_it_was_asked_about_when_its_config_key_names_another():
    from hermes_cli import runtime_provider as rp
    from hermes_cli.runtime_provider_custom import _named_entry_probe_key
    url = f"{HOST_A}/v1"
    _shadowed(url, api_key=KEY_B)

    assert _sent("second") == (url, KEY_B)
    assert _named_entry_probe_key(rp, rp._get_named_custom_provider("second"), url) == KEY_B


def test_an_entry_the_merged_list_view_drops_keeps_its_own_added_keys():
    """The second of two entries with one name and address is still the one a session on it delegates from and is
    restored to, with the keys added for it."""
    from hermes_cli.auth import write_credential_pool
    url = f"{HOST_A}/v1"
    _write([("one", {"name": "Shared", "api": url, "api_key": KEY_A}), ("two", {"name": "Shared", "api": url, "api_key": KEY_B})])
    for name in ("one", "two"):
        write_credential_pool(name, [{"id": name, "label": name, "auth_type": "api_key", "priority": 0, "source": "manual",
                                      "access_token": f"tok-test-added-{name}", "base_url": url}])

    for name in ("one", "two"):
        assert [_keys(pool) for pool in _later_pools(name, url)] == [{f"tok-test-added-{name}"}] * 3, name


def test_an_entry_with_a_non_string_option_key_still_resolves_its_name():
    from agent.custom_entry_pool import custom_entry_for_identity, named_custom_entry
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "config.yaml").write_text(f"providers:\n  relay:\n    api: {HOST_A}/v1\n    api_key: {KEY_A}\n    42: x\n")

    assert _sent("relay") == (f"{HOST_A}/v1", KEY_A)
    assert named_custom_entry("relay") is None and custom_entry_for_identity("relay") is None


@pytest.mark.parametrize("key", ["relay", "custom:relay"])
def test_a_legacy_entry_never_lends_its_key_to_the_providers_entry_of_that_name(key):
    """``providers:`` wins a name over the legacy list, so everything a session on that name does afterwards
    (probe, delegate, restore after a fallback) stays on the ``providers:`` entry's key."""
    url = f"{HOST_A}/v1"
    _legacy_config([{"name": "relay", "base_url": url, "api_key": KEY_A}], providers={key: {"api": url, "api_key": KEY_B}})

    assert _probe_keys(key) == (KEY_B, KEY_B)
    for name in ("relay", "custom:relay"):
        assert _sent(name) == _aux_sent(name) == (url, KEY_B), name
        for pool in _later_pools(name, url):
            assert _keys(pool) <= {KEY_B}, name


def test_a_keyless_providers_entry_stays_on_the_model_blocks_key_after_resolution():
    """Beside a same-named legacy entry with a key: requests carry the block's key, so a delegated child and a
    restored session are not handed the legacy entry's."""
    url = f"{HOST_A}/v1"
    _legacy_config([{"name": "relay", "base_url": url, "api_key": KEY_A}], providers={"custom:relay": {"api": url}},
                   model={"provider": "custom", "base_url": url, "api_key": MODEL_KEY, "default": "m"})

    assert _sent("custom:relay") == _aux_sent("custom:relay") == (url, MODEL_KEY)
    assert _probe_keys("custom:relay") == (MODEL_KEY, MODEL_KEY)
    assert [_keys(pool) for pool in _later_pools("custom:relay", url)] == [{MODEL_KEY}] * 3
    assert _session_keeps_its_pool("custom:relay", url)


def test_a_delegated_child_keeps_the_pool_when_the_model_blocks_key_is_not_the_entrys():
    """Spelled ``relay`` the key-less entry is the legacy entry's twin: its requests draw from that pool, whatever
    key the block holds, and so does a child."""
    from hermes_cli.auth import write_credential_pool
    url = f"{HOST_A}/v1"
    _legacy_config([{"name": "relay", "base_url": url, "api_key": KEY_A}], providers={"relay": {"api": url}},
                   model={"provider": "custom", "base_url": url, "api_key": MODEL_KEY, "default": "m"})
    write_credential_pool("custom:relay", [{"id": "added", "label": "added", "auth_type": "api_key", "priority": 0,
                                            "source": "manual", "access_token": KEY_B, "base_url": url}])

    assert _keys(_runtime("relay")["credential_pool"]) == {KEY_A, KEY_B}
    assert _keys(_later_pools("relay", url)[0]) == {KEY_A, KEY_B}


@pytest.mark.parametrize("block, expected", [({"api_key": MODEL_KEY}, {MODEL_KEY}), ({"key_env": "RELAY_TEST_M"}, {KEY_A})],
                         ids=["inline", "env"])
def test_a_keyless_entry_with_its_own_model_delegates_from_the_pool_its_requests_use(block, expected, monkeypatch):
    """The entry's own pool (``relay``) is empty and its requests draw from ``custom:relay``: a delegated child and a
    reloaded or restored session draw from there too."""
    monkeypatch.setenv("RELAY_TEST_M", MODEL_KEY)
    url = f"{HOST_A}/v1"
    _legacy_config([{"name": "relay", "base_url": url, "api_key": KEY_A}],
                   providers={"relay": {"api": url, "default_model": "m2"}},
                   model={"provider": "custom", "base_url": url, "default": "m", **block})

    assert _keys(_runtime("relay")["credential_pool"]) == expected
    assert [_keys(pool) for pool in _later_pools("relay", url)] == [expected] * 3


def test_the_model_blocks_key_stays_off_another_path_of_its_host():
    url, other = f"{HOST_A}/v1", f"{HOST_A}/other/v1"
    _write([("one", {"name": "Shared", "api": url}), ("two", {"name": "Shared", "api": other})],
           model={"provider": "custom", "base_url": url, "api_key": MODEL_KEY, "default": "m"})

    assert _sent("one") == (url, MODEL_KEY)
    assert _sent("two")[0] == other and _sent("two")[1] != MODEL_KEY


@pytest.mark.parametrize("path, name", [("v1", "Shared"), ("two/v1", "Shared"), ("two/v1", "Sha red")],
                         ids=["same-address", "other-address", "space-for-hyphen"])
def test_a_delegated_child_shares_its_parents_pool_only_on_the_parents_own_entry(path, name):
    """Legacy entries with one name have one pool key. A parent on the second (bare ``custom``, the block holds its
    key) does not hand its pool to a child on the first; a child on the parent's entry still shares the pool object."""
    from types import SimpleNamespace

    from agent.subagents.config import _resolve_child_credential_pool
    first, second = f"{HOST_A}/v1", f"{HOST_A}/{path}"
    first_name = name.replace(" ", "-")
    _legacy_config([{"name": first_name, "base_url": first, "model": "m1", "api_key": KEY_A},
                    {"name": name, "base_url": second, "model": "m2", "api_key": KEY_B}],
                   {"provider": "custom", "base_url": second, "api_key": KEY_B, "default": "m2"})
    pool = _runtime("custom")["credential_pool"]
    parent = SimpleNamespace(_credential_pool=pool, provider="custom", base_url=second, requested_provider="custom")

    assert _keys(pool) == {KEY_B}
    assert _keys(_resolve_child_credential_pool("custom", parent, first, f"custom:{first_name.lower()}")) == {KEY_A}
    assert _resolve_child_credential_pool("custom", parent, second, "custom") is pool


@pytest.mark.parametrize("providers", [True, False], ids=["config-keys", "legacy-names"])
def test_a_child_on_an_entry_spelled_with_a_space_for_a_hyphen_gets_its_own_pool(providers):
    from types import SimpleNamespace

    from agent.subagents.config import _resolve_child_credential_pool
    first, second = f"{HOST_A}/v1", f"{HOST_B}/v1" if providers else f"{HOST_A}/v1"
    if providers:
        _write([("relay one", {"name": "Alpha", "api": first, "api_key": KEY_A}),
                ("relay-one", {"name": "Beta", "api": second, "api_key": KEY_B})])
    else:
        _legacy_config([{"name": "Shared Name", "base_url": first, "api_key": KEY_A},
                        {"name": "Shared-Name", "base_url": second, "api_key": KEY_B}],
                       {"provider": "custom", "base_url": second, "api_key": KEY_B, "default": "m"})
    name = "alpha" if providers else "custom:shared-name"
    pool = _runtime(name)["credential_pool"]
    parent = SimpleNamespace(_credential_pool=pool, provider="custom", base_url=first, requested_provider=name)

    assert _keys(pool) == {KEY_A}
    child = _resolve_child_credential_pool("custom", parent, second, "beta" if providers else "custom")
    assert child is not pool and _keys(child) <= {KEY_B}, _keys(child)


def test_a_restored_session_leaves_the_pool_of_a_fallback_that_shares_its_name():
    """``one`` and ``two`` hold one key and share a pool; ``two`` also has an added key, which its requests use. Back
    from a fallback onto ``one``, the session on ``two`` reloads its own pool instead of keeping the shared one."""
    from agent.custom_entry_pool import SNAPSHOT_OWNER_KEY, runtime_entry_owner, snapshot_pool_matches
    from hermes_cli.auth import write_credential_pool
    url = f"{HOST_A}/v1"
    _write([(name, {"name": "Shared", "api": url, "api_key": KEY_A}) for name in ("one", "two")])
    write_credential_pool("two", [{"id": "added", "label": "added", "auth_type": "api_key", "priority": 0,
                                   "source": "manual", "access_token": KEY_B, "base_url": url}])
    snapshot = {SNAPSHOT_OWNER_KEY: runtime_entry_owner("custom", "two", url), "provider": "custom",
                "requested_provider": "two", "base_url": url}
    left = _runtime("one")["credential_pool"]

    assert left.provider == "custom:shared"
    assert not snapshot_pool_matches(left, snapshot) and not snapshot_pool_matches(left.select(), snapshot)
    assert _session_keeps_its_pool("two", url)


def test_a_keyless_mirrored_entry_starts_while_the_key_store_is_unreadable(monkeypatch):
    from agent.custom_entry_pool import runtime_entry_owner
    url = f"{HOST_A}/v1"
    _legacy_config([{"name": "relay", "base_url": url}], providers={"relay": {"base_url": url}})

    def unreadable(*_args, **_kwargs):
        raise PermissionError("auth.json")
    monkeypatch.setattr("hermes_cli.auth.read_credential_pool", unreadable)
    assert runtime_entry_owner("custom", "relay", url)["name"] == "relay"


@pytest.mark.parametrize("new", [{"api_key": KEY_A}, {}], ids=["same-key", "keyless"])
@pytest.mark.parametrize("key, display", [("relay", "relay"), ("custom:relay", "relay"), ("relay", "Shared")])
def test_a_legacy_entry_mirrored_under_providers_keeps_its_pool(key, display, new):
    """The same account in both places is one entry: the pool, and what a delegated child leases, are unchanged."""
    url = f"{HOST_A}/v1"
    _legacy_config([{"name": display, "base_url": url, "api_key": KEY_A}],
                   providers={key: {"base_url": url, **({"name": display} if display != "relay" else {}), **new}})

    for name in ("relay", "custom:relay", display.lower()):
        assert _runtime(name)["source"] == f"pool:custom:{display.lower()}", name
        for pool in _later_pools(name, url):
            assert _keys(pool) == {KEY_A}, name
        assert _session_keeps_its_pool(name, url), name


@pytest.mark.parametrize("added", [False, True], ids=["shared-pool", "own-pool"])
def test_a_session_refuses_a_pool_that_holds_another_entrys_key(added):
    """Two accounts on one address under one display name: the pool of a fallback onto the first is not the second's."""
    from hermes_cli.auth import write_credential_pool
    from agent.custom_entry_pool import SNAPSHOT_OWNER_KEY, pool_matches_runtime, runtime_entry_owner, snapshot_pool_matches
    url = f"{HOST_A}/v1"
    _write([("one", {"name": "Shared", "api": url, "api_key": KEY_A}), ("two", {"name": "Shared", "api": url, "api_key": KEY_B})])
    if added:
        write_credential_pool("one", [{"id": "added", "label": "added", "auth_type": "api_key", "priority": 0,
                                       "source": "manual", "access_token": MODEL_KEY, "base_url": url}])
    pool = _runtime("one")["credential_pool"]
    snapshot = {SNAPSHOT_OWNER_KEY: runtime_entry_owner("custom", "two", url), "provider": "custom",
                "requested_provider": "two", "base_url": url}

    assert _keys(pool) == {MODEL_KEY if added else KEY_A} and _session_keeps_its_pool("one", url)
    assert not pool_matches_runtime(pool, "custom", "two", url) and not snapshot_pool_matches(pool, snapshot)
    # A name whose entry is gone owns no pool, though its address is still an entry's.
    assert not pool_matches_runtime(pool, "custom", "custom:gone", url)


def test_a_session_on_the_legacy_entrys_address_keeps_that_entrys_pool():
    """A ``providers:`` entry of the same name on another host does not take the session's pool away."""
    old, new = f"{HOST_A}/v1", f"{HOST_B}/v1"
    _legacy_config([{"name": "relay", "base_url": old, "api_key": KEY_A}], providers={"relay": {"base_url": new, "api_key": KEY_B}})

    assert [_keys(pool) for pool in _later_pools("relay", old)] == [{KEY_A}] * 3
    assert _sent("relay") == (new, KEY_B)


@pytest.mark.parametrize("block", [None, MODEL_KEY], ids=["no-block", "block"])
@pytest.mark.parametrize("legacy, new", [({"api_key": KEY_A}, {"api_key": KEY_A}),
                                         ({"key_env": "RELAY_TEST_A"}, {"key_env": "RELAY_TEST_A"}),
                                         ({"api_key": KEY_A}, {})], ids=["inline", "env", "keyless"])
def test_a_key_added_to_a_mirrored_entry_is_the_one_everything_after_resolution_uses(legacy, new, block, monkeypatch):
    """``hermes auth add relay`` stores under ``relay``, a pool the legacy twin does not have: requests take the added
    key, so a delegated child, a route switch and a restore must not fall back to the configured one."""
    from hermes_cli.auth import write_credential_pool
    monkeypatch.setenv("RELAY_TEST_A", KEY_A)
    url = f"{HOST_A}/v1"
    _legacy_config([{"name": "relay", "base_url": url, **legacy}], providers={"relay": {"base_url": url, **new}},
                   model=block and {"provider": "custom", "base_url": url, "api_key": block, "default": "m"})
    write_credential_pool("relay", [{"id": "added", "label": "added", "auth_type": "api_key", "priority": 0,
                                     "source": "manual", "access_token": KEY_B, "base_url": url}])

    for name in ("relay", "custom:relay"):
        assert _keys(_runtime(name)["credential_pool"]) == {KEY_B}, name
        assert [_keys(pool) for pool in _later_pools(name, url)] == [{KEY_B}] * 3, name
        assert _session_keeps_its_pool(name, url), name


@pytest.mark.parametrize("bound", [True, False], ids=["bound", "no-address"])
def test_the_saved_endpoint_test_draws_from_the_pool_of_a_raw_providers_block(bound):
    """A ``providers:`` block may set no ``name:`` and spell its address ``api:``. Its pool is then named after its
    config key, and an added key that recorded no address belongs to that address, also before the first request."""
    from hermes_cli.auth import write_credential_pool
    from hermes_cli.web_routers.config_env import _resolve_saved_custom_endpoint_key
    url = f"{HOST_A}/v1"
    _write([("relay", {"api": url, "key_env": "RELAY_TEST_UNSET"})])
    write_credential_pool("custom:relay", [{"id": "added", "label": "added", "auth_type": "api_key", "priority": 0,
                                            "source": "manual", "access_token": KEY_B, **({"base_url": url} if bound else {})}])

    assert _resolve_saved_custom_endpoint_key("relay", url) == (KEY_B, "saved")
    assert _sent("relay") == (url, KEY_B)


def test_the_startup_preview_gives_an_opencode_entry_the_wire_its_requests_use(monkeypatch):
    """A pooled entry skips the OpenCode wire rule, an entry sending its own key gets it: the preview must judge
    the pool of the entry it was asked about, not that of the first one on the address."""
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from hermes_cli.runtime_provider_custom import startup_provider_identity
    url, model = "https://opencode.ai/zen/v1", "gpt-5.2-codex"
    monkeypatch.setenv("RELAY_TEST_B", KEY_B)
    _shadowed(url, key_env="RELAY_TEST_B")

    modes = {}
    for name, key in (("first", "first"), ("second", "custom:shared")):
        modes[name] = resolve_runtime_provider(requested=name, target_model=model)["api_mode"]
        assert startup_provider_identity(name, url, model) == ("providers", key, modes[name]), name
    assert modes["first"] != modes["second"]
