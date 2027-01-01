"""``config set`` / ``config unset`` rewrite some keys before writing (``platforms.<p>.<display key>``
to ``display.platforms.<p>.<key>``, ``gateway.platforms.*`` to ``platforms.*``, bare ``model`` to
``model.default``). The managed-key and remote-lock check must see the key that is written, not
only the key the user typed."""

import pytest
from utils import load_yaml_file_readonly

MANAGED = """\
model:
  default: managed/model
  base_url: https://admin.example/v1
display:
  platforms:
    telegram:
      streaming: false
"""


@pytest.fixture
def homes(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    managed = tmp_path / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    (managed / "config.yaml").write_text(MANAGED, encoding="utf-8")
    (home / "config.yaml").write_text(
        "model:\n  provider: openrouter\ndisplay:\n  platforms:\n    telegram:\n      streaming: true\n",
        encoding="utf-8")
    import hermes_cli.config as cfg
    from hermes_cli import managed_scope

    cfg._LOAD_CONFIG_CACHE.clear()
    cfg._RAW_CONFIG_CACHE.clear()
    managed_scope.invalidate_managed_cache()
    return home


def _user_config(home):
    return load_yaml_file_readonly(home / "config.yaml")


@pytest.mark.parametrize("typed_key", ["platforms.telegram.streaming", "gateway.platforms.telegram.streaming"])
def test_set_refuses_a_key_that_is_rewritten_onto_a_managed_key(homes, capsys, typed_key):
    from hermes_cli.config import set_config_value

    with pytest.raises(SystemExit) as exc:
        set_config_value(typed_key, "false")
    assert exc.value.code != 0
    assert "managed by your administrator" in capsys.readouterr().err
    assert _user_config(homes)["display"]["platforms"]["telegram"]["streaming"] is True


def test_set_refuses_bare_model_when_model_default_is_managed(homes, capsys):
    from hermes_cli.config import set_config_value

    with pytest.raises(SystemExit) as exc:
        set_config_value("model", "user/override")
    assert exc.value.code != 0
    assert "managed by your administrator" in capsys.readouterr().err
    assert "default" not in _user_config(homes)["model"]


def test_unset_refuses_a_key_that_is_rewritten_onto_a_managed_key(homes, capsys):
    from hermes_cli.config import unset_config_value

    with pytest.raises(SystemExit) as exc:
        unset_config_value("platforms.telegram.streaming")
    assert exc.value.code != 0
    assert "managed by your administrator" in capsys.readouterr().err
    assert _user_config(homes)["display"]["platforms"]["telegram"]["streaming"] is True


def test_set_of_an_unmanaged_rewritten_key_still_writes(homes):
    from hermes_cli.config import set_config_value

    set_config_value("platforms.discord.streaming", "false")
    assert _user_config(homes)["display"]["platforms"]["discord"]["streaming"] is False


def test_set_refuses_model_api_base_alias_to_managed_base_url(homes, capsys):
    """The api_base alias must not write a value pinned as model.base_url."""
    from hermes_cli.config import set_config_value

    config_path = homes / "config.yaml"
    before = config_path.read_bytes()
    with pytest.raises(SystemExit) as exc:
        set_config_value("model.api_base", "https://user.example/v1")
    assert exc.value.code != 0
    assert "managed by your administrator" in capsys.readouterr().err
    assert config_path.read_bytes() == before


@pytest.mark.parametrize("user_config", ["", "model: user/current\n"])
def test_set_refuses_bare_model_without_a_section(homes, capsys, user_config):
    """``model: <id>`` is read as ``model.default``, so it is the pinned key with no redirect too."""
    from hermes_cli.config import set_config_value

    config_path = homes / "config.yaml"
    config_path.write_text(user_config, encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        set_config_value("model", "user/override")
    assert exc.value.code != 0
    assert "Cannot set 'model.default'" in capsys.readouterr().err
    assert config_path.read_text(encoding="utf-8") == user_config


def test_force_does_not_replace_a_managed_model(homes, capsys):
    from hermes_cli.config import set_config_value

    before = (homes / "config.yaml").read_bytes()
    with pytest.raises(SystemExit) as exc:
        set_config_value("model", "user/override", force=True)
    assert exc.value.code != 0
    assert "managed by your administrator" in capsys.readouterr().err
    assert (homes / "config.yaml").read_bytes() == before


def test_bare_model_still_writes_when_only_other_model_keys_are_managed(homes):
    from hermes_cli import managed_scope
    from hermes_cli.config import set_config_value

    managed = homes.parent / "managed" / "config.yaml"
    managed.write_text("model:\n  base_url: https://admin.example/v1\n", encoding="utf-8")
    managed_scope.invalidate_managed_cache()
    set_config_value("model", "user/choice")
    assert _user_config(homes)["model"] == {"provider": "openrouter", "default": "user/choice"}


@pytest.mark.parametrize("typed_key, value, written_key", [
    ("platforms.telegram.streaming", "false", "display.platforms.telegram.streaming"),
    ("model", "user/override", "model.default"),
    ("model.api_base", "https://user.example/v1", "model.base_url"),
    ("max_turns", "5", "agent.max_turns"),
])
def test_remote_config_lock_covers_the_written_key(homes, capsys, monkeypatch, typed_key, value, written_key):
    from hermes_cli import config_backend, managed_scope
    from hermes_cli.config import set_config_value

    (homes.parent / "managed" / "config.yaml").unlink()
    managed_scope.invalidate_managed_cache()
    backend = config_backend.get_config_backend()
    monkeypatch.setattr(type(backend), "locked", lambda self, home, key: "org" if key == written_key else None)
    before = (homes / "config.yaml").read_bytes()
    with pytest.raises(SystemExit) as exc:
        set_config_value(typed_key, value)
    assert exc.value.code != 0
    assert f"Cannot set '{written_key}': it is locked by the org level" in capsys.readouterr().err
    assert (homes / "config.yaml").read_bytes() == before


@pytest.mark.parametrize("typed_key, value, moved_to", [
    ("provider", "custom", "model.provider"),
    ("base_url", "https://user.example/v1", "model.base_url"),
    ("context_length", "4096", "model.context_length"),
    ("api_base", "https://user.example/v1", "model.base_url"),
    ("model.model", "user/override", "model.default"),
    ("model.name", "user/override", "model.default"),
    ("max_turns", "5", "agent.max_turns"),
    ("max_turns", "0", "agent.max_turns"),  # unlike the model keys, an empty value moves too
    ("model.name", "{model: user/override}", "model.default"),
])
def test_set_refuses_a_key_that_the_next_save_moves_onto_a_managed_key(homes, capsys, typed_key, value, moved_to):
    """Load and save move these keys to ``moved_to``, so the pin on it covers them too."""
    from hermes_cli import managed_scope
    from hermes_cli.config import set_config_value

    managed = homes.parent / "managed" / "config.yaml"
    config_path = homes / "config.yaml"
    config_path.write_text("display:\n  skin: default\n", encoding="utf-8")
    before = config_path.read_bytes()
    managed.write_text(
        "model:\n  default: managed/model\n  provider: openrouter\n"
        "  base_url: https://admin.example/v1\n  context_length: 8192\nagent:\n  max_turns: 50\n", encoding="utf-8")
    managed_scope.invalidate_managed_cache()
    with pytest.raises(SystemExit) as exc:
        set_config_value(typed_key, value)
    assert exc.value.code != 0
    assert f"Cannot set '{moved_to}'" in capsys.readouterr().err
    assert config_path.read_bytes() == before

    # The same command still writes when the administrator pins something else.
    managed.write_text("display:\n  skin: mono\n", encoding="utf-8")
    managed_scope.invalidate_managed_cache()
    set_config_value(typed_key, value)
    assert config_path.read_bytes() != before


def test_a_mapping_of_blank_values_is_not_refused_because_nothing_is_moved(homes):
    from hermes_cli import managed_scope
    from hermes_cli.config import set_config_value

    (homes.parent / "managed" / "config.yaml").write_text(
        "model:\n  default: managed/model\n  provider: openrouter\n", encoding="utf-8")
    managed_scope.invalidate_managed_cache()
    (homes / "config.yaml").write_text("", encoding="utf-8")
    set_config_value("model.name", "{provider: ' ', model: ' '}")
    assert _user_config(homes)["model"]["name"] == {"provider": " ", "model": " "}


@pytest.mark.parametrize("typed_key, pinned, user_provider, refused", [
    ("model.name", "default: managed/model", "", False),  # the mapping has no model id to move
    ("model.model", "default: managed/model", "", False),
    ("model.name", "provider: openrouter", "", True),
    ("model.model", "provider: openrouter", "auto", True),
    ("model.default", "provider: openrouter", "", True),
    ("model.name", "provider: openrouter", "anthropic", False),  # the user's own provider is kept
])
def test_a_provider_only_mapping_is_checked_against_the_provider_pin(
        homes, capsys, typed_key, pinned, user_provider, refused):
    from hermes_cli import managed_scope
    from hermes_cli.config import set_config_value

    (homes.parent / "managed" / "config.yaml").write_text(f"model:\n  {pinned}\n", encoding="utf-8")
    managed_scope.invalidate_managed_cache()
    config_path = homes / "config.yaml"
    config_path.write_text(f"model:\n  provider: '{user_provider}'\n", encoding="utf-8")
    before = config_path.read_bytes()
    if refused:
        with pytest.raises(SystemExit) as exc:
            set_config_value(typed_key, "{provider: custom}")
        assert exc.value.code != 0
        assert "Cannot set 'model.provider'" in capsys.readouterr().err
        assert config_path.read_bytes() == before
    else:
        set_config_value(typed_key, "{provider: custom}")
        assert config_path.read_bytes() != before


@pytest.mark.parametrize("typed_key", ["model.api_base", "base_url"])
def test_an_empty_value_is_not_refused_because_it_is_never_moved(homes, typed_key):
    from hermes_cli.config import set_config_value

    set_config_value(typed_key, "")
    assert "base_url" not in _user_config(homes)["model"]


def test_unset_removes_a_legacy_entry_when_the_managed_key_is_not_in_the_user_file(homes, capsys):
    from hermes_cli.config import unset_config_value

    (homes / "config.yaml").write_text(
        "gateway:\n  platforms:\n    telegram:\n      streaming: true\n", encoding="utf-8")
    unset_config_value("gateway.platforms.telegram.streaming")
    assert not _user_config(homes)
    assert "Unset gateway.platforms.telegram.streaming" in capsys.readouterr().out


def test_unset_refuses_when_the_legacy_and_the_managed_key_are_both_in_the_user_file(homes, capsys):
    from hermes_cli.config import unset_config_value

    config_path = homes / "config.yaml"
    config_path.write_text(
        "gateway:\n  platforms:\n    telegram:\n      streaming: true\n"
        "display:\n  platforms:\n    telegram:\n      streaming: true\n", encoding="utf-8")
    before = config_path.read_bytes()
    with pytest.raises(SystemExit) as exc:
        unset_config_value("gateway.platforms.telegram.streaming")
    assert exc.value.code != 0
    assert "Cannot unset 'display.platforms.telegram.streaming'" in capsys.readouterr().err
    assert config_path.read_bytes() == before


def test_unset_of_a_legacy_list_item_removes_only_that_item(homes):
    from hermes_cli.config import unset_config_value

    (homes / "config.yaml").write_text(
        "gateway:\n  platforms:\n    telegram:\n      allow_from: [alice, bob, cara]\n", encoding="utf-8")
    unset_config_value("gateway.platforms.telegram.allow_from.0")
    assert _user_config(homes)["gateway"]["platforms"]["telegram"]["allow_from"] == ["bob", "cara"]
