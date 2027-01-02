from pathlib import Path

import pytest

from hermes_cli import config, config_includes
from hermes_cli.config_effective import load_user_config_effective


@pytest.mark.parametrize("loader", [config.load_config, load_user_config_effective])
def test_cold_broken_include_refuses_defaults_and_recovers(tmp_path, monkeypatch, loader):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    root.write_text("include: policy.yaml\napprovals:\n  deny: [root-guard]\n")
    inc = tmp_path / "policy.yaml"
    inc.write_text("approvals: [broken\n")
    original = root.read_bytes()
    # No known complete policy exists: returning defaults/{} loses deny rules.
    with pytest.raises(ValueError, match="Invalid config include"):
        loader()
    inc.write_text("display:\n  language: fr\n")
    result = loader()
    assert result["approvals"]["deny"] == ["root-guard"]
    assert result["display"]["language"] == "fr"
    assert root.read_bytes() == original


@pytest.mark.parametrize("loader", [config.load_config, load_user_config_effective])
def test_warm_broken_include_keeps_policy_then_recovers(tmp_path, monkeypatch, loader):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("include: policy.yaml\n")
    inc = tmp_path / "policy.yaml"
    inc.write_text("approvals:\n  deny: [old-guard]\n")
    assert loader()["approvals"]["deny"] == ["old-guard"]
    inc.write_text("approvals: [broken\n")
    assert loader()["approvals"]["deny"] == ["old-guard"]
    inc.write_text("approvals:\n  deny: [repaired-guard]\n")
    assert loader()["approvals"]["deny"] == ["repaired-guard"]


@pytest.mark.parametrize("loader", [config.load_config, load_user_config_effective])
def test_new_broken_dependency_repair_invalidates_fallback(tmp_path, monkeypatch, loader):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    root.write_text("approvals:\n  deny: [original-guard]\n")
    assert loader()["approvals"]["deny"] == ["original-guard"]
    root.write_text("include: new.yaml\n")
    inc = tmp_path / "new.yaml"
    inc.write_text("approvals: [broken\n")
    assert loader()["approvals"]["deny"] == ["original-guard"]
    inc.write_text("approvals:\n  deny: [new-guard]\n")
    assert loader()["approvals"]["deny"] == ["new-guard"]


def _deny_stat(monkeypatch, target):
    real_stat = Path.stat

    def stat(path, *args, **kwargs):
        if path == target:
            raise PermissionError("include stat denied")
        return real_stat(path, *args, **kwargs)
    monkeypatch.setattr(Path, "stat", stat)


@pytest.mark.parametrize("loader", [config.load_config, load_user_config_effective])
def test_include_that_cannot_be_stated_is_not_a_missing_include(tmp_path, monkeypatch, loader):
    """Only absence is skipped: a denied stat may hide policy, cold or warm."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    root.write_text("include: policy.yaml\n")
    inc = tmp_path / "policy.yaml"
    inc.write_text("approvals:\n  deny: [included-guard]\n")
    original = root.read_bytes()
    with monkeypatch.context() as fault:
        _deny_stat(fault, inc)
        with pytest.raises(config_includes.ConfigIncludeError, match="Unreadable config include"):
            loader()
    assert loader()["approvals"]["deny"] == ["included-guard"]
    inc.write_text("approvals:\n  deny: [edited-guard]\n")
    with monkeypatch.context() as fault:
        _deny_stat(fault, inc)
        assert loader()["approvals"]["deny"] == ["included-guard"]
    assert loader()["approvals"]["deny"] == ["edited-guard"]
    assert root.read_bytes() == original


@pytest.mark.parametrize("loader", [config.load_config, load_user_config_effective])
@pytest.mark.parametrize("payload", ["- approvals\n", "7\n", "false\n"])
def test_non_mapping_include_is_refused_not_read_as_empty(tmp_path, monkeypatch, loader, payload):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("include: policy.yaml\napprovals:\n  deny: [root-guard]\n")
    inc = tmp_path / "policy.yaml"
    inc.write_text(payload)
    with pytest.raises(config_includes.ConfigIncludeError, match="Invalid config include"):
        loader()
    inc.write_text("approvals:\n  deny: [repaired-guard]\n")
    assert loader()["approvals"]["deny"] == ["root-guard"]
    inc.write_text("display:\n  language: fr\n")
    assert loader()["display"]["language"] == "fr"


@pytest.mark.parametrize("loader", [config.load_config, load_user_config_effective])
@pytest.mark.parametrize("payload", ["", "null\n", "# placeholder\n"])
def test_empty_include_declares_nothing(tmp_path, monkeypatch, loader, payload):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("include: policy.yaml\napprovals:\n  deny: [root-guard]\n")
    (tmp_path / "policy.yaml").write_text(payload)
    assert loader()["approvals"]["deny"] == ["root-guard"]

@pytest.mark.parametrize("child", [None, "", "# reserved\n", "{}\n"])
def test_include_alone_accepts_the_first_setting(tmp_path, monkeypatch, child):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    root.write_text("include: child.yaml\n")
    if child is not None:
        (tmp_path / "child.yaml").write_text(child)
    config.load_config()
    loaded = config.load_config().copy()
    loaded["display"]["language"] = "fr"
    config.save_config(loaded)
    assert config.read_raw_config()["include"] == "child.yaml"
    assert config.load_config()["display"]["language"] == "fr"


def test_include_alone_keeps_both_stale_write_guards(tmp_path, monkeypatch):
    from hermes_cli.config_backend import ConfigWriteError

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    root.write_text("include: child.yaml\n")
    loaded = config.load_config().copy()
    loaded["display"]["language"] = "fr"
    root.write_text("include: child.yaml\nagent: {max_turns: 47}\n")
    with pytest.raises(ConfigWriteError):
        config.save_config(loaded)
    assert config.read_raw_config()["agent"]["max_turns"] == 47
    (tmp_path / "child.yaml").write_text("display: {language: it}\n")
    with pytest.raises(config_includes.ConfigIncludeError, match="changed since load"):
        config.save_config(loaded)
    assert config.load_config()["display"]["language"] == "it"


def test_includes_do_not_copy_or_block_a_managed_credential(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    root.write_text("include: child.yaml\n")
    (tmp_path / "child.yaml").write_text("agent: {max_turns: 47}\n")
    overlay = {"providers": {"test": {"api_key": "managed-literal"}}}
    monkeypatch.setattr(config.managed_scope, "load_managed_config", lambda: overlay)
    loaded = config.load_config()
    assert loaded["providers"]["test"]["api_key"] == "managed-literal"
    loaded["display"]["language"] = "fr"
    config.save_config(loaded)
    assert "managed-literal" not in root.read_text()
    assert config.load_config()["display"]["language"] == "fr"


@pytest.mark.parametrize(("section", "explicit"), [("", False), ("model:\n", False), ("model: foo\n", True)])
@pytest.mark.parametrize("child_model", ["model: inherited\n", "model:\n  default: inherited\n"])
def test_web_context_change_keeps_model_name(tmp_path, monkeypatch, section, explicit, child_model):
    import asyncio

    from hermes_cli.web_routers.config_env import ConfigUpdate, get_config, update_config

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    root.write_text("include: child.yaml\n" + section)
    child = tmp_path / "child.yaml"
    child.write_text(child_model)
    original = child.read_bytes()
    if not explicit:
        original_model = config.load_config()["model"]
        assert (original_model if isinstance(original_model, str) else original_model["default"]) == "inherited"
    state = asyncio.run(get_config(for_edit=True))
    assert state["using_includes"]
    form = state["config"]
    form["model_context_length"] = 8192
    asyncio.run(update_config(ConfigUpdate(config=form), expect_includes=True))

    raw = config.read_raw_config()
    assert raw["include"] == "child.yaml" and child.read_bytes() == original
    effective = config.load_config()["model"]
    assert effective["default"] == ("foo" if explicit else "inherited")
    assert effective["context_length"] == raw["model"]["context_length"] == 8192
    if explicit:
        assert raw["model"]["default"] == "foo"
    else:
        assert "default" not in raw["model"]
        config.save_config(config.load_config())
        assert "default" not in config.read_raw_config()["model"]
        child.write_text(child_model.replace("inherited", "next_model"))
        assert config.load_config()["model"]["default"] == "next_model"


@pytest.mark.parametrize("section", ["model", "auxiliary.vision", "delegation"])
def test_form_refuses_carrying_included_credentials_to_another_route(tmp_path, monkeypatch, section):
    import asyncio
    import json

    from fastapi import HTTPException

    from hermes_cli.web_routers.config_env import ConfigUpdate, update_config

    def block(value):
        for part in reversed(section.split(".")):
            value = {part: value}
        return value

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    root.write_text("include: child.yaml\n")
    child = tmp_path / "child.yaml"
    child.write_text(json.dumps(block({"provider": "custom", "base_url": "https://first.invalid", "key_env": "EXAMPLE"})))
    source = child.read_bytes()
    with pytest.raises(HTTPException) as exc:
        asyncio.run(update_config(ConfigUpdate(config=block({"provider": "openrouter"})), expect_includes=True))
    assert exc.value.status_code == 409 and "included" in exc.value.detail
    assert root.read_text() == "include: child.yaml\n" and child.read_bytes() == source
    # Adjustment on the same route remains possible without copying URL/key.
    asyncio.run(update_config(ConfigUpdate(config=block({"context_length": 8192})), expect_includes=True))
    raw = config.read_raw_config()
    for part in section.split("."):
        raw = raw[part]
    assert raw["context_length"] == 8192 and "key_env" not in raw and "base_url" not in raw


@pytest.mark.parametrize("mode", ["form", "save", "cli"])
def test_context_does_not_revive_route_hidden_by_model_string(tmp_path, monkeypatch, mode):
    import asyncio

    from fastapi import HTTPException

    from hermes_cli.web_routers.config_env import ConfigUpdate, update_config

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    root.write_text("include: child.yaml\nmodel: foo\n")
    child = tmp_path / "child.yaml"
    child.write_text(
        "model: {default: inherited, provider: custom, base_url: 'https://first.invalid', key_env: EXAMPLE}\n"
    )
    original = root.read_bytes()
    untouched = child.read_bytes()

    def route():
        model = config.load_config()["model"]
        if isinstance(model, str):
            assert model == "foo"
            return {}
        assert model["default"] == "foo"
        return {k: model.get(k) for k in ("provider", "base_url", "key_env") if model.get(k)}

    before = route()
    assert before.get("base_url") != "https://first.invalid"
    if mode == "form":
        with pytest.raises(HTTPException) as exc:
            asyncio.run(update_config(ConfigUpdate(config={"model_context_length": 8192}), expect_includes=True))
        assert exc.value.status_code == 409 and root.read_bytes() == original
    elif mode == "cli":
        with pytest.raises(SystemExit) as error:
            config.set_config_value("model.context_length", "8192")
        assert error.value.code == 1 and root.read_bytes() == original
    else:
        config.save_config(config.load_config())
    assert child.read_bytes() == untouched
    assert route() == before


@pytest.mark.parametrize("mode", ["form", "save", "cli"])
def test_equal_model_string_remains_explicit(tmp_path, monkeypatch, mode):
    import asyncio

    from hermes_cli.web_routers.config_env import ConfigUpdate, update_config

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    root.write_text("include: child.yaml\nmodel: foo\n")
    child = tmp_path / "child.yaml"
    child.write_text("model: foo\n")
    if mode == "form":
        asyncio.run(update_config(ConfigUpdate(config={"model_context_length": 8192}), expect_includes=True))
    elif mode == "cli":
        config.set_config_value("model.context_length", "8192")
        assert config.read_raw_config()["model"]["context_length"] == 8192
    else:
        config.save_config(config.load_config())
    child.write_text("model: changed\n")
    model = config.load_config()["model"]
    assert (model if isinstance(model, str) else model["default"]) == "foo"


def test_exhausted_include_recursion_is_an_include_error(tmp_path, monkeypatch):
    root = tmp_path / "config.yaml"
    (tmp_path / "child.yaml").write_text("include: other.yaml\n")
    merge = config_includes.merge_config_includes

    def exhausted(*args, **kwargs):
        raise RecursionError

    monkeypatch.setattr(config_includes, "merge_config_includes", exhausted)
    with pytest.raises(config_includes.ConfigIncludeError):
        merge(root, {"include": "child.yaml"})


@pytest.mark.parametrize("before,after", [("a.yaml", None), ("a.yaml", "b.yaml"), (None, "b.yaml")])
def test_raw_editor_owns_include_declarations(tmp_path, monkeypatch, before, after):
    import asyncio

    from hermes_cli.web_routers.analytics import RawConfigUpdate, update_config_raw

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    files = {tmp_path / "a.yaml": "model: one\n", tmp_path / "b.yaml": "model: two\n"}
    for p, content in files.items():
        p.write_text(content)
    root.write_text((f"include: {before}\n" if before else "") + "agent: {max_turns: 42}\n")
    text = (f"include: {after}\n" if after else "") + "agent: {max_turns: 47}\n"
    assert asyncio.run(update_config_raw(RawConfigUpdate(yaml_text=text))) == {"ok": True}
    raw = config.read_raw_config()
    assert raw.get("include") == after and raw["agent"]["max_turns"] == 47
    assert "model" not in raw
    if after:
        assert config.load_config()["model"]["default"] == "two"
    assert all(p.read_text() == content for p, content in files.items())


def test_raw_editor_pins_new_equal_value_and_rejects_broken_include(tmp_path, monkeypatch):
    import asyncio

    from fastapi import HTTPException

    from hermes_cli.web_routers.analytics import RawConfigUpdate, update_config_raw

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    root.write_text("include: child.yaml\n")
    child = tmp_path / "child.yaml"
    child.write_text("agent: {max_turns: 47}\n")
    text = "include: child.yaml\nagent: {max_turns: 47}\n"
    assert asyncio.run(update_config_raw(RawConfigUpdate(yaml_text=text))) == {"ok": True}
    child.write_text("agent: {max_turns: 31}\n")
    assert config.load_config()["agent"]["max_turns"] == 47
    original = root.read_bytes()
    (tmp_path / "broken.yaml").write_text("[\n")
    with pytest.raises(HTTPException) as exc:
        asyncio.run(update_config_raw(RawConfigUpdate(yaml_text="include: broken.yaml\n")))
    assert exc.value.status_code == 409
    assert root.read_bytes() == original


@pytest.mark.parametrize("provider", ["custom", "openai"])
@pytest.mark.parametrize("existing_include", [False, True])
def test_raw_editor_can_return_to_an_inherited_route(tmp_path, monkeypatch, existing_include, provider):
    import asyncio

    from hermes_cli.web_routers.analytics import RawConfigUpdate, update_config_raw

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    directive = "include: child.yaml\n"
    root.write_text((directive if existing_include else "") + "model: {default: a, provider: openrouter}\n")
    child = tmp_path / "child.yaml"
    child.write_text(f"model: {{default: b, provider: {provider}, base_url: 'https://first.invalid', key_env: EXAMPLE}}\n")
    original = child.read_bytes()
    assert asyncio.run(update_config_raw(RawConfigUpdate(yaml_text=directive))) == {"ok": True}
    raw = config.read_raw_config()
    assert raw["include"] == "child.yaml" and "model" not in raw
    actual = config.load_config()["model"]
    assert (actual["default"], actual["provider"], actual["base_url"]) == ("b", provider, "https://first.invalid")
    assert actual["key_env"] == "EXAMPLE" and child.read_bytes() == original


def test_raw_provider_switch_cannot_carry_a_child_route(tmp_path, monkeypatch):
    import asyncio

    from fastapi import HTTPException

    from hermes_cli.web_routers.analytics import RawConfigUpdate, update_config_raw

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    directive = "include: child.yaml\n"
    root.write_text(directive)
    child = tmp_path / "child.yaml"
    child.write_text("model: {default: b, provider: custom, base_url: 'https://first.invalid', key_env: EXAMPLE}\n")
    original = child.read_bytes()
    with pytest.raises(HTTPException) as exc:
        asyncio.run(update_config_raw(RawConfigUpdate(yaml_text=directive + "model: {provider: openrouter}\n")))
    assert exc.value.status_code == 409 and root.read_text() == directive and child.read_bytes() == original


@pytest.mark.parametrize("repair", [False, True])
def test_cli_validates_the_includes_it_will_write(tmp_path, monkeypatch, repair):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    root.write_text("include: broken.yaml\n" if repair else "agent: {max_turns: 47}\n")
    original = root.read_bytes()
    (tmp_path / "broken.yaml").write_text("[\n")
    (tmp_path / "good.yaml").write_text("agent: {max_turns: 58}\n")
    if repair:
        config.set_config_value("include", "good.yaml")
        assert config.read_raw_config()["include"] == "good.yaml"
        assert config.load_config()["agent"]["max_turns"] == 58
    else:
        with pytest.raises(SystemExit) as error:
            config.set_config_value("include", "broken.yaml")
        assert error.value.code == 1 and root.read_bytes() == original


@pytest.mark.parametrize("section", ["model", "delegation", "auxiliary.title"])
@pytest.mark.parametrize("omit", [None, "key_env", "base_url"])
def test_raw_route_switch_must_explicitly_own_the_route(tmp_path, monkeypatch, section, omit):
    import asyncio
    import json

    from fastapi import HTTPException

    from hermes_cli.web_routers.analytics import RawConfigUpdate, update_config_raw

    def block(value):
        for part in reversed(section.split(".")):
            value = {part: value}
        return value

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    root.write_text("include: child.yaml\n")
    child = tmp_path / "child.yaml"
    route = {"base_url": "https://first.invalid", "key_env": "EXAMPLE"}
    child.write_text(json.dumps(block({"default": "b", "provider": "custom", **route})))
    source = child.read_bytes()
    candidate = {"provider": "openrouter", **route}
    if omit:
        del candidate[omit]
    update = RawConfigUpdate(yaml_text=json.dumps({"include": "child.yaml", **block(candidate)}))
    if omit:
        with pytest.raises(HTTPException) as exc:
            asyncio.run(update_config_raw(update))
        assert exc.value.status_code == 409 and root.read_text() == "include: child.yaml\n"
    else:
        assert asyncio.run(update_config_raw(update)) == {"ok": True}
        actual = config.read_raw_config()
        for part in section.split("."):
            actual = actual[part]
        assert actual == candidate
    assert child.read_bytes() == source


def test_unrelated_include_does_not_own_the_root_route(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "config.yaml"
    root.write_text("include: child.yaml\nmodel: {default: b, provider: custom, "
                    "base_url: 'https://first.invalid', key_env: EXAMPLE}\n")
    child = tmp_path / "child.yaml"
    child.write_text("model: {max_tokens: 8192}\n")
    current = config.load_config()
    current["model"]["provider"] = "openrouter"
    config.save_config(current)
    raw = config.read_raw_config()["model"]
    assert raw["provider"] == "openrouter" and "max_tokens" not in raw
    assert raw["key_env"] == "EXAMPLE" and raw["base_url"] == "https://first.invalid"
