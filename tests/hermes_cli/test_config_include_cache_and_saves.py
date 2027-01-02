"""Independent regression cases for config includes."""
import asyncio
import json
import os
from unittest.mock import patch

import pytest

from hermes_cli import config, config_includes
from hermes_cli.config_effective import load_user_config_effective


def test_atomic_replacement_same_size_and_mtime_invalidates_include(tmp_path):
    import hermes_cli.config as c
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
        inc = tmp_path / "included.yaml"
        inc.write_text("model:\n  default: old/model\n")
        (tmp_path / "config.yaml").write_text("include: included.yaml\n")
        c._LOAD_CONFIG_CACHE.clear()
        c._RAW_CONFIG_CACHE.clear()
        assert c.load_config()["model"]["default"] == "old/model"
        stat = inc.stat()
        replacement = tmp_path / "replacement.yaml"
        replacement.write_text("model:\n  default: new/model\n")
        os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        replacement.replace(inc)
        assert inc.stat().st_size == stat.st_size
        assert inc.stat().st_mtime_ns == stat.st_mtime_ns
        assert c.load_config()["model"]["default"] == "new/model"


def test_nested_relative_include_cycle_and_cache_hit(tmp_path, caplog):
    import hermes_cli.config as c
    from hermes_cli import config_includes
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
        sub = tmp_path / "sub"
        sub.mkdir()
        (tmp_path / "config.yaml").write_text("include: sub/child.yaml\nmodel:\n  max_tokens: 300\n")
        (sub / "child.yaml").write_text("include: ../leaf.yaml\nmodel:\n  default: child/model\n")
        (tmp_path / "leaf.yaml").write_text("include: sub/child.yaml\nmodel:\n  default: leaf/model\n  max_tokens: 100\n")
        c._LOAD_CONFIG_CACHE.clear()
        c._RAW_CONFIG_CACHE.clear()
        loaded = c.load_config()
        assert loaded["model"]["default"] == "child/model"
        assert loaded["model"]["max_tokens"] == 300
        assert "Skipping recursive config include" in caplog.text
        with patch.object(config_includes, "read_config_yaml", side_effect=AssertionError("unexpected reparse")):
            assert c.load_config() == loaded


@pytest.mark.parametrize("loader", [config.load_config, load_user_config_effective])
@pytest.mark.parametrize("change", ["missing", "nested"])
def test_stale_include_cannot_write_expanded_values(tmp_path, monkeypatch, loader, change):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TEST_INCLUDE_VALUE", "synthetic-expanded-value")
    root = tmp_path / "config.yaml"
    original = "# keep this\ninclude: child.yaml\ndisplay: {language: fr}\n"
    root.write_text(original)
    child = tmp_path / "child.yaml"
    leaf = tmp_path / "leaf.yaml" if change == "nested" else child
    if change == "nested":
        child.write_text("include: leaf.yaml\n")
    leaf.write_text("model:\n  api_key: ${TEST_INCLUDE_VALUE}\n")
    loader()  # Exercise the cached read, not just the initial parse.
    loaded = loader()
    assert loaded["model"]["api_key"] == "synthetic-expanded-value"
    loaded["display"]["language"] = "it"
    if change == "missing":
        leaf.unlink()
    else:
        leaf.write_text("model:\n  default: different/model\n")
        # Another reader refreshing the cache must not bless the stale snapshot.
        assert loader()["model"]["default"] == "different/model"

    with pytest.raises(config_includes.ConfigIncludeError, match="include"):
        try:
            config.save_config(loaded)
        finally:
            assert "synthetic-expanded-value" not in root.read_text()
            assert root.read_text() == original


def test_cold_root_recovery_resolves_backup_includes(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    root.write_text("include: policy.yaml\n")
    policy = tmp_path / "policy.yaml"
    policy.write_text("approvals:\n  deny: [guard]\n")
    assert config.load_config()["approvals"]["deny"] == ["guard"]
    config.ConfigStore.active().invalidate()  # Leave only the byte-exact root backup.
    root.write_text("model: [broken\n")

    recovered = config.load_config()
    assert isinstance(recovered, config.FailedConfigRead)
    assert recovered["approvals"]["deny"] == ["guard"]
    assert "include" not in recovered
    policy.write_text("approvals:\n  deny: [updated-guard]\n")
    assert config.load_config()["approvals"]["deny"] == ["updated-guard"]


def test_fallback_clear_masks_inherited_chain(tmp_path, monkeypatch):
    from hermes_cli.fallback_cmd import cmd_fallback_clear

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    root.write_text("# my settings\ninclude: routes.yaml\n")
    routes = tmp_path / "routes.yaml"
    source = "fallback_providers:\n  - {provider: openrouter, model: test/backup}\n"
    routes.write_text(source)
    monkeypatch.setattr("builtins.input", lambda _: "yes")
    cmd_fallback_clear(None)

    assert config.load_config()["fallback_providers"] == []
    assert load_user_config_effective()["fallback_providers"] == []
    assert config.read_raw_config()["include"] == "routes.yaml"
    assert "# my settings" in root.read_text()
    assert routes.read_text() == source


@pytest.mark.parametrize("ref", ["${TEST_POLICY_FILE}", "$TEST_POLICY_FILE", "${env:TEST_POLICY_FILE}"])
def test_include_path_respects_profile_scope_on_warm_reads(tmp_path, monkeypatch, ref):
    from agent import secret_scope as ss

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TEST_POLICY_FILE", "launch.yaml")
    (tmp_path / "config.yaml").write_text(f"include: {ref}\n")
    (tmp_path / "launch.yaml").write_text("approvals:\n  deny: [launch]\n")
    (tmp_path / "active.yaml").write_text("approvals:\n  deny: [active]\n")
    multiplex = ss.set_multiplex_context(True)
    try:
        for scope, expected in [({"TEST_POLICY_FILE": "active.yaml"}, ["active"]), ({}, [])]:
            token = ss.set_secret_scope(scope)
            try:
                for loader in (config.load_config, load_user_config_effective):
                    assert loader().get("approvals", {}).get("deny", []) == expected
            finally:
                ss.reset_secret_scope(token)
    finally:
        ss.reset_multiplex_context(multiplex)


@pytest.mark.parametrize("initial", ["pinned/model", "other/model"])
def test_root_model_alias_pins_canonical_included_default(tmp_path, monkeypatch, initial):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    root.write_text("include: models.yaml\nmodel:\n  name: pinned/model\n")
    models = tmp_path / "models.yaml"
    models.write_text(f"model:\n  default: {initial}\n  max_tokens: 512\n")
    loaded = config.load_config()
    assert loaded["model"]["default"] == "pinned/model"
    assert load_user_config_effective()["model"]["default"] == "pinned/model"
    loaded["display"]["language"] = "fr"
    config.save_config(loaded)
    assert config.read_raw_config()["model"] == {"default": "pinned/model"}
    models.write_text("model:\n  default: updated/model\n  max_tokens: 1024\n")
    assert config.load_config()["model"] == {"default": "pinned/model", "max_tokens": 1024}


def test_dashboard_edit_after_include_disappears_never_copies_expansions(tmp_path, monkeypatch):
    from hermes_cli.web_routers.config_env import ConfigUpdate, get_config, update_config

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TEST_INCLUDED_KEY", "synthetic-included-value")
    root = tmp_path / "config.yaml"
    root.write_text("includes: [child.yaml]\ndisplay: {language: fr}\n")
    child = tmp_path / "child.yaml"
    child.write_text("auxiliary:\n  vision:\n    api_key: ${TEST_INCLUDED_KEY}\n")
    assert config.load_config()["auxiliary"]["vision"]["api_key"] == "synthetic-included-value"
    payload = json.dumps(asyncio.run(get_config()))
    form = json.loads(payload)
    form["display"]["language"] = "it"
    child.unlink()
    asyncio.run(update_config(ConfigUpdate(config=form)))

    assert "synthetic-included-value" not in root.read_text()
    assert "synthetic-included-value" not in payload
    saved = config.read_raw_config()
    assert saved["includes"] == ["child.yaml"]
    assert saved["display"]["language"] == "it"
    assert "auxiliary" not in saved


def test_dashboard_model_edit_while_include_disappears(tmp_path, monkeypatch):
    from fastapi import HTTPException
    from hermes_cli.web_routers import config_env

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TEST_INCLUDED_KEY", "synthetic-included-value")
    root = tmp_path / "config.yaml"
    root.write_text("include: child.yaml\n")
    child = tmp_path / "child.yaml"
    child.write_text("model:\n  default: test-model\n  api_key: ${TEST_INCLUDED_KEY}\n")
    original = root.read_bytes()
    save = config_env.save_config

    def concurrent_save(*args, **kwargs):
        child.unlink()
        return save(*args, **kwargs)

    monkeypatch.setattr(config_env, "save_config", concurrent_save)
    body = config_env.ConfigUpdate(config={"model_context_length": 2048})
    try:
        asyncio.run(config_env.update_config(body))
    except HTTPException as exc:
        assert exc.status_code == 409
        assert root.read_bytes() == original
    else:
        assert config.read_raw_config()["model"] == {"context_length": 2048}
    assert "synthetic-included-value" not in root.read_text()


def test_dashboard_without_includes_still_defaults_and_accepts_partial_updates(tmp_path, monkeypatch):
    from hermes_cli.web_routers.config_env import ConfigUpdate, get_config, update_config

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("display: {language: fr}\n")
    assert asyncio.run(get_config())["agent"]["max_turns"] == config.DEFAULT_CONFIG["agent"]["max_turns"]
    assert "agent" not in asyncio.run(get_config(include_defaults=False))
    asyncio.run(update_config(ConfigUpdate(config={"agent": {"max_turns": 47}})))
    assert config.load_config()["agent"]["max_turns"] == 47
    assert config.load_config()["display"]["language"] == "fr"


@pytest.mark.parametrize("source_key", ["fallback_providers", "fallback_model"])
@pytest.mark.parametrize("named", [False, True])
def test_fallback_remove_preserves_shifted_route_template(tmp_path, monkeypatch, source_key, named):
    from hermes_cli.fallback_cmd import cmd_fallback_remove
    from hermes_cli.fallback_config import get_fallback_chain

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TEST_ROUTE_KEY", "synthetic-route-value")
    monkeypatch.setenv("TEST_ROUTE_URL", "https://second.invalid/")
    monkeypatch.setenv("TEST_ROUTE_ALIAS", "synthetic-alias")
    root = tmp_path / "config.yaml"
    root.write_text("include: routes.yaml\n")
    child = tmp_path / "routes.yaml"
    original = (
        f"{source_key}:\n"
        "  - {provider: custom, model: backup, base_url: 'https://first.invalid'}\n"
        "  - provider: custom\n    model: backup\n    base_url: ${TEST_ROUTE_URL}\n"
        "    api_key: ${env:TEST_ROUTE_KEY}\n"
    ) + ("    name: ${TEST_ROUTE_ALIAS}\n" if named else "")
    child.write_text(original)
    with patch("hermes_cli.setup._curses_prompt_choice", return_value=0):
        cmd_fallback_remove(None)

    assert "synthetic-route-value" not in root.read_text()
    saved, = config.read_raw_config()["fallback_providers"]
    if named:
        assert saved["name"] == "${TEST_ROUTE_ALIAS}"
    assert saved["api_key"] == "${env:TEST_ROUTE_KEY}"
    assert saved["base_url"] == "${TEST_ROUTE_URL}"
    monkeypatch.setenv("TEST_ROUTE_KEY", "rotated")
    for loader in (config.load_config, load_user_config_effective):
        route, = get_fallback_chain(loader())
        assert route["base_url"] == "https://second.invalid"
        assert route["api_key"] == "rotated"
    assert child.read_text() == original


def test_in_place_fallback_edit_keeps_unchanged_template(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TEST_ROUTE_KEY", "synthetic-route-value")
    (tmp_path / "config.yaml").write_text("include: routes.yaml\n")
    (tmp_path / "routes.yaml").write_text(
        "fallback_providers:\n  - provider: custom\n    model: old\n    api_key: ${TEST_ROUTE_KEY}\n"
    )
    loaded = config.load_config()
    loaded["fallback_providers"][0]["model"] = "new"
    config.save_config(loaded)
    saved, = config.read_raw_config()["fallback_providers"]
    assert saved == {"provider": "custom", "model": "new", "api_key": "${TEST_ROUTE_KEY}"}


@pytest.mark.parametrize("action", ["clear", "remove"])
@pytest.mark.parametrize("inherited", [True, False])
def test_fallback_edit_does_not_resurrect_legacy_route(tmp_path, monkeypatch, action, inherited):
    from hermes_cli.fallback_cmd import cmd_fallback_clear, cmd_fallback_remove
    from hermes_cli.fallback_config import get_fallback_chain

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    source = ("fallback_providers: [{provider: openrouter, model: first}]\n"
              "fallback_model: {provider: openrouter, model: legacy}\n")
    if inherited:
        root.write_text("include: routes.yaml\n")
        (tmp_path / "routes.yaml").write_text(source)
    else:
        root.write_text(source)
    if action == "clear":
        monkeypatch.setattr("builtins.input", lambda _: "yes")
        cmd_fallback_clear(None)
    else:
        with patch("hermes_cli.setup._curses_prompt_choice", return_value=1):
            cmd_fallback_remove(None)

    for loader in (config.load_config, load_user_config_effective):
        assert [r["model"] for r in get_fallback_chain(loader())] == ([] if action == "clear" else ["first"])
    if not inherited:
        assert "fallback_model" not in config.read_raw_config()


def test_plugin_partial_save_keeps_inherited_policy_for_recovery(tmp_path, monkeypatch):
    from hermes_cli.plugins_state import save_plugin_setting

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    root.write_text("include: policy.yaml\n")
    policy = tmp_path / "policy.yaml"
    policy.write_text("approvals: {deny: [guard]}\n")
    assert config.load_config()["approvals"]["deny"] == ["guard"]
    save_plugin_setting("demo", ("theme",), "dark")
    assert "approvals" not in root.read_text()
    policy.write_text("approvals: [broken\n")

    recovered = config.load_config()
    assert isinstance(recovered, config.FailedConfigRead)
    assert recovered["approvals"]["deny"] == ["guard"]
    assert recovered["plugins"]["entries"]["demo"]["settings"]["theme"] == "dark"
    assert "include" not in recovered


def test_preserving_a_parent_does_not_pin_inherited_children():
    included = {"providers": {"demo": {"api_key": "synthetic-local"}}}
    assert config_includes.strip_included_config_values(
        included, included, preserve_keys={("providers",)}
    ) == {"providers": {}}


def test_preserve_empty_section_does_not_materialize_credential(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    root.write_text("include: child.yaml\nproviders: {}\n")
    (tmp_path / "child.yaml").write_text("providers: {demo: {api_key: synthetic-local}}\n")
    loaded = config.load_config()
    assert loaded["providers"]["demo"]["api_key"] == "synthetic-local"
    loaded["display"]["language"] = "it"
    config.save_config(loaded, preserve_keys={("providers",)})
    assert "synthetic-local" not in root.read_text()
    assert config.read_raw_config().get("providers", {}) == {}


@pytest.mark.parametrize("source_key", ["fallback_providers", "fallback_model"])
def test_edit_rejects_copying_a_literal_route_key_from_an_include(tmp_path, monkeypatch, source_key):
    from hermes_cli.fallback_config import get_fallback_chain
    from hermes_cli.fallback_cmd import _write_chain

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    child = tmp_path / "child.yaml"
    root.write_text("include: child.yaml\n")
    child.write_text(f"{source_key}: [{{provider: custom, model: one, api_key: synthetic-local}}]\n")
    original = root.read_bytes(), child.read_bytes()
    loaded = config.load_config()
    chain = get_fallback_chain(loaded)
    assert chain[0]["api_key"] == "synthetic-local"
    _write_chain(loaded, [*chain, {"provider": "openrouter", "model": "two"}])
    with pytest.raises(config_includes.ConfigIncludeError, match="include") as caught:
        config.save_config(loaded)
    assert "synthetic-local" not in str(caught.value)
    assert (root.read_bytes(), child.read_bytes()) == original


@pytest.mark.parametrize("in_root", [True, False])
def test_route_save_allows_authored_key_or_env_reference(tmp_path, monkeypatch, in_root):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TEST_ROUTE_KEY", "synthetic-local")
    root = tmp_path / "config.yaml"
    route = "fallback_providers:\n  - provider: custom\n    model: one\n    api_key: "
    root.write_text("include: child.yaml\n" + (route + "synthetic-local\n" if in_root else ""))
    (tmp_path / "child.yaml").write_text(route + ("synthetic-local\n" if in_root else "${TEST_ROUTE_KEY}\n"))
    loaded = config.load_config()
    loaded["fallback_providers"].append({"provider": "openrouter", "model": "two"})
    config.save_config(loaded)
    assert config.read_raw_config()["fallback_providers"][0]["api_key"] == (
        "synthetic-local" if in_root else "${TEST_ROUTE_KEY}"
    )
    assert config.load_config()["fallback_providers"][1]["model"] == "two"


@pytest.mark.parametrize("loader", [config.load_config, load_user_config_effective])
def test_save_does_not_overwrite_a_new_include_after_an_ordinary_read(tmp_path, monkeypatch, loader):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    root.write_text("display: {language: fr}\n")
    previous = loader()
    previous["display"]["language"] = "it"
    root.write_text("include: child.yaml\ndisplay: {language: fr}\n")
    (tmp_path / "child.yaml").write_text("agent: {max_turns: 47}\n")
    original = root.read_bytes()
    assert config.load_config()["agent"]["max_turns"] == 47
    with pytest.raises(config_includes.ConfigIncludeError, match="include"):
        config.save_config(previous)
    assert root.read_bytes() == original


@pytest.mark.parametrize("before", [False, True])
def test_dashboard_rejects_changed_include_mode_on_form_save(tmp_path, monkeypatch, before):
    from fastapi import HTTPException
    from hermes_cli.web_routers.config_env import ConfigUpdate, get_config, update_config

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    child = tmp_path / "child.yaml"
    child.write_text("agent: {max_turns: 47}\n")
    own = "display: {language: fr}\n"
    combined = "include: child.yaml\n" + own
    root.write_text(combined if before else own)
    state = asyncio.run(get_config(for_edit=True))
    assert state["using_includes"] is before
    assert state["config"] == asyncio.run(get_config())
    form = json.loads(json.dumps(state["config"]))
    form["display"]["language"] = "it"
    root.write_text(own if before else combined)
    original = root.read_bytes()
    with pytest.raises(HTTPException) as exc:
        asyncio.run(update_config(ConfigUpdate(config=form), expect_includes=state["using_includes"]))
    assert exc.value.status_code == 409
    assert root.read_bytes() == original
    fresh = asyncio.run(get_config(for_edit=True))
    fresh["config"]["display"]["language"] = "it"
    asyncio.run(update_config(ConfigUpdate(config=fresh["config"]), expect_includes=fresh["using_includes"]))
    assert config.load_config()["display"]["language"] == "it"
    assert config.load_config()["agent"]["max_turns"] == (config.DEFAULT_CONFIG["agent"]["max_turns"] if before else 47)


def test_save_keeps_an_empty_model_declaration_outside_the_include(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    root.write_text("include: child.yaml\nproviders: {local: {models: {custom: {}}}}\n")
    (tmp_path / "child.yaml").write_text("display: {language: fr}\n")
    loaded = config.load_config()
    assert loaded["providers"]["local"]["models"] == {"custom": {}}
    loaded["agent"]["max_turns"] = 47
    config.save_config(loaded)
    assert config.read_raw_config()["providers"]["local"]["models"] == {"custom": {}}
    assert config.load_config()["providers"]["local"]["models"] == {"custom": {}}


def test_strip_distinguishes_authored_and_inherited_empty_mappings():
    assert config_includes.strip_included_config_values(
        {"models": {"mine": {}, "theirs": {}}}, {"models": {"theirs": {}}}
    ) == {"models": {"mine": {}}}


@pytest.mark.parametrize("rotate", [False, True])
def test_moving_and_renaming_a_route_cannot_serialize_its_expanded_key(tmp_path, monkeypatch, rotate):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TEST_FIRST_KEY", "first-value")
    monkeypatch.setenv("TEST_SECOND_KEY", "second-value")
    child = tmp_path / "child.yaml"
    child.write_text(
        "fallback_providers:\n"
        "  - {provider: custom, model: one, api_key: '${TEST_FIRST_KEY}'}\n"
        "  - {provider: custom, model: two, api_key: '${TEST_SECOND_KEY}'}\n"
    )
    root = tmp_path / "config.yaml"
    root.write_text("include: child.yaml\n")
    original = root.read_bytes(), child.read_bytes()
    loaded = config.load_config().copy()
    loaded["fallback_providers"].pop(0)
    route = loaded["fallback_providers"][0]
    assert route["api_key"] == "second-value"
    route["model"] = "three"
    if rotate:
        monkeypatch.setenv("TEST_SECOND_KEY", "rotated-value")
        assert config.load_config()["fallback_providers"][1]["api_key"] == "rotated-value"
    with pytest.raises(config_includes.ConfigIncludeError, match="credential"):
        config.save_config(loaded)
    assert (root.read_bytes(), child.read_bytes()) == original
