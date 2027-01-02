"""Tests for `hermes fallback` — chain reading, add/move/remove/clear, legacy migration."""
from __future__ import annotations

import types
from pathlib import Path
from unittest.mock import patch

import pytest
import hermes_yaml as yaml

# ---------------------------------------------------------------------------
# Shared fixture — isolate HERMES_HOME so save_config writes to tmp_path
# ---------------------------------------------------------------------------

@pytest.fixture()
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    return tmp_path

def _write_config(home: Path, data: dict) -> None:
    config_path = home / ".hermes" / "config.yaml"
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")

def _read_config(home: Path) -> dict:
    config_path = home / ".hermes" / "config.yaml"
    return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

# ---------------------------------------------------------------------------
# _read_chain / _write_chain
# ---------------------------------------------------------------------------

class TestReadChain:

    def test_returns_copies_not_aliases(self):
        from hermes_cli.fallback_cmd import _read_chain
        cfg = {"fallback_providers": [{"provider": "nous", "model": "foo"}]}
        result = _read_chain(cfg)
        result[0]["provider"] = "mutated"
        assert cfg["fallback_providers"][0]["provider"] == "nous"

# ---------------------------------------------------------------------------
# _extract_fallback_from_model_cfg
# ---------------------------------------------------------------------------

class TestExtractFallback:
    def test_extracts_from_default_field(self):
        from hermes_cli.fallback_cmd import _extract_fallback_from_model_cfg
        model_cfg = {"provider": "openrouter", "default": "anthropic/claude-sonnet-4.6"}
        assert _extract_fallback_from_model_cfg(model_cfg) == {
            "provider": "openrouter",
            "model": "anthropic/claude-sonnet-4.6",
        }

    def test_returns_none_without_model(self):
        from hermes_cli.fallback_cmd import _extract_fallback_from_model_cfg
        assert _extract_fallback_from_model_cfg({"provider": "openrouter"}) is None

    @pytest.mark.parametrize(
        "credential, expected",
        [
            ({"api_key": "${MY_CUSTOM_KEY}"}, {"key_env": "MY_CUSTOM_KEY"}),
            ({"api_key": "sk-literal"}, {"api_key": "sk-literal"}),
            ({"key_env": "MY_CUSTOM_KEY"}, {"key_env": "MY_CUSTOM_KEY"}),
            ({"api_key_env": "MY_CUSTOM_KEY"}, {"key_env": "MY_CUSTOM_KEY"}),
            ({}, {}),
        ],
        ids=["env-reference", "literal-key", "key-env", "api-key-env-alias", "no-credential"],
    )
    def test_carries_credential_pointer(self, credential, expected):
        from hermes_cli.fallback_cmd import _extract_fallback_from_model_cfg
        base = {"provider": "custom", "base_url": "https://api.example.com/v1"}
        entry = _extract_fallback_from_model_cfg({**base, "default": "some-model", **credential})
        assert entry == {**base, "model": "some-model", **expected}

    def test_env_reference_entry_resolves_to_the_env_value(self, monkeypatch):
        from hermes_cli.fallback_cmd import _extract_fallback_from_model_cfg
        from hermes_cli.fallback_config import resolve_entry_api_key
        monkeypatch.setenv("MY_CUSTOM_KEY", "sk-from-env")
        entry = _extract_fallback_from_model_cfg({
            "provider": "custom",
            "default": "some-model",
            "base_url": "https://api.example.com/v1",
            "api_key": "${MY_CUSTOM_KEY}",
        })
        assert resolve_entry_api_key(entry) == "sk-from-env"

# ---------------------------------------------------------------------------
# cmd_fallback_list
# ---------------------------------------------------------------------------

class TestListCommand:

    def test_list_with_entries(self, isolated_home, capsys):
        _write_config(isolated_home, {
            "model": {"provider": "anthropic", "default": "claude-sonnet-4-6"},
            "fallback_providers": [
                {"provider": "openrouter", "model": "anthropic/claude-sonnet-4.6"},
                {"provider": "nous", "model": "Hermes-4"},
            ],
        })
        from hermes_cli.fallback_cmd import cmd_fallback_list
        cmd_fallback_list(types.SimpleNamespace())
        out = capsys.readouterr().out
        assert "anthropic/claude-sonnet-4.6" in out
        assert "Hermes-4" in out
        # Primary should be shown too
        assert "claude-sonnet-4-6" in out

# ---------------------------------------------------------------------------
# cmd_fallback_add — mock select_provider_and_model
# ---------------------------------------------------------------------------

class TestAddCommand:
    def test_add_custom_endpoint_keeps_key_as_env_pointer(self, isolated_home, monkeypatch):
        """#136290: the custom-endpoint picker writes ``model.api_key: ${NAME}``; the fallback
        entry must resolve to that key, and the secret must never land in config.yaml."""
        _write_config(isolated_home, {"model": {"provider": "anthropic", "default": "claude-sonnet-4-6"}})
        secret = "sk-fallback-endpoint-secret-42"
        (isolated_home / ".hermes" / ".env").write_text(f"HERMES_CUSTOM_LAB_API_KEY={secret}\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_CUSTOM_LAB_API_KEY", secret)

        def fake_picker(args=None):
            config_path = isolated_home / ".hermes" / "config.yaml"
            raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            raw["model"] = {"provider": "custom", "default": "lab-model", "base_url": "http://127.0.0.1:9/v1",
                            "api_key": "${HERMES_CUSTOM_LAB_API_KEY}"}
            config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

        with patch("hermes_cli.main.select_provider_and_model", side_effect=fake_picker), \
                patch("hermes_cli.main._require_tty"):
            from hermes_cli.fallback_cmd import cmd_fallback_add
            cmd_fallback_add(types.SimpleNamespace())

        from hermes_cli.config import load_config
        from hermes_cli.fallback_config import get_fallback_chain, resolve_entry_api_key
        config_text = (isolated_home / ".hermes" / "config.yaml").read_text(encoding="utf-8")
        assert secret not in config_text
        [entry] = _read_config(isolated_home)["fallback_providers"]
        assert entry["key_env"] == "HERMES_CUSTOM_LAB_API_KEY" and "api_key" not in entry
        assert resolve_entry_api_key(get_fallback_chain(load_config())[0]) == secret

    def test_cancelled_picker_does_not_add_a_templated_primary(self, isolated_home, monkeypatch):
        """Cancelling leaves ``model`` as it was; its ``${URL}`` is still the primary's address."""
        monkeypatch.setenv("LAB_URL", "http://127.0.0.1:9/v1")
        model = {"provider": "custom", "default": "lab-model", "base_url": "${LAB_URL}", "api_key": "${LAB_KEY}"}
        _write_config(isolated_home, {"model": model})
        with patch("hermes_cli.main.select_provider_and_model"), patch("hermes_cli.main._require_tty"):
            from hermes_cli.fallback_cmd import cmd_fallback_add
            cmd_fallback_add(types.SimpleNamespace())
        assert not _read_config(isolated_home).get("fallback_providers")

    def test_pick_is_kept_when_the_provider_is_managed(self, isolated_home, monkeypatch):
        """``save_config`` strips a managed ``model.provider`` from the user's file; the pick still counts."""
        managed = isolated_home / "managed"
        managed.mkdir()
        (managed / "config.yaml").write_text("model:\n  provider: openai\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
        _write_config(isolated_home, {"model": {"default": "gpt-5"}})

        def fake_picker(args=None):
            from hermes_cli.config import load_config, save_config
            cfg = load_config()
            cfg["model"] = {"provider": "openai", "default": "gpt-4o-mini"}
            save_config(cfg)

        with patch("hermes_cli.main.select_provider_and_model", side_effect=fake_picker), \
                patch("hermes_cli.main._require_tty"):
            from hermes_cli.fallback_cmd import cmd_fallback_add
            cmd_fallback_add(types.SimpleNamespace())
        assert "provider" not in _read_config(isolated_home)["model"]
        assert _read_config(isolated_home)["fallback_providers"] == [{"provider": "openai", "model": "gpt-4o-mini"}]

    def test_add_appends_new_entry(self, isolated_home):
        _write_config(isolated_home, {
            "model": {"provider": "anthropic", "default": "claude-sonnet-4-6"},
        })

        def fake_picker(args=None):
            # Simulate what the real picker does: writes the selection to config["model"]
            from hermes_cli.config import load_config, save_config
            cfg = load_config()
            cfg["model"] = {
                "provider": "openrouter",
                "default": "anthropic/claude-sonnet-4.6",
                "base_url": "https://openrouter.ai/api/v1",
                "api_mode": "chat_completions",
            }
            save_config(cfg)

        with patch("hermes_cli.main.select_provider_and_model", side_effect=fake_picker), \
                patch("hermes_cli.main._require_tty"):
            from hermes_cli.fallback_cmd import cmd_fallback_add
            cmd_fallback_add(types.SimpleNamespace())

        cfg = _read_config(isolated_home)
        # Primary is preserved
        assert cfg["model"]["provider"] == "anthropic"
        assert cfg["model"]["default"] == "claude-sonnet-4-6"
        # Fallback was appended
        assert cfg["fallback_providers"] == [
            {
                "provider": "openrouter",
                "model": "anthropic/claude-sonnet-4.6",
                "base_url": "https://openrouter.ai/api/v1",
                "api_mode": "chat_completions",
            }
        ]

    def test_add_rejects_same_as_primary(self, isolated_home):
        _write_config(isolated_home, {
            "model": {"provider": "openrouter", "default": "gpt-5.4"},
        })

        def fake_picker(args=None):
            # User picks the same thing that's already the primary
            from hermes_cli.config import load_config, save_config
            cfg = load_config()
            cfg["model"] = {"provider": "openrouter", "default": "gpt-5.4"}
            save_config(cfg)

        with patch("hermes_cli.main.select_provider_and_model", side_effect=fake_picker), \
                patch("hermes_cli.main._require_tty"):
            from hermes_cli.fallback_cmd import cmd_fallback_add
            cmd_fallback_add(types.SimpleNamespace())

        cfg = _read_config(isolated_home)
        assert "fallback_providers" not in cfg or cfg["fallback_providers"] == []

    def test_add_preserves_primary_when_picker_changes_it(self, isolated_home):
        """The picker mutates config["model"]; fallback_add must restore the primary."""
        _write_config(isolated_home, {
            "model": {
                "provider": "anthropic",
                "default": "claude-sonnet-4-6",
                "base_url": "https://api.anthropic.com",
                "api_mode": "anthropic_messages",
            },
        })

        def fake_picker(args=None):
            from hermes_cli.config import load_config, save_config
            cfg = load_config()
            cfg["model"] = {
                "provider": "openrouter",
                "default": "anthropic/claude-sonnet-4.6",
                "base_url": "https://openrouter.ai/api/v1",
                "api_mode": "chat_completions",
            }
            cfg["custom_providers"] = [
                {
                    "name": "Picker-created endpoint",
                    "base_url": "https://picker.example/v1",
                    "model": "picker-model",
                }
            ]
            save_config(cfg)

        with patch("hermes_cli.main.select_provider_and_model", side_effect=fake_picker), \
                patch("hermes_cli.main._require_tty"):
            from hermes_cli.fallback_cmd import cmd_fallback_add
            cmd_fallback_add(types.SimpleNamespace())

        cfg = _read_config(isolated_home)
        # Primary exactly as it was
        assert cfg["model"]["provider"] == "anthropic"
        assert cfg["model"]["default"] == "claude-sonnet-4-6"
        assert cfg["model"]["base_url"] == "https://api.anthropic.com"
        assert cfg["model"]["api_mode"] == "anthropic_messages"
        # Fallback added
        assert len(cfg["fallback_providers"]) == 1
        assert cfg["fallback_providers"][0]["provider"] == "openrouter"
        assert cfg["custom_providers"] == [
            {
                "name": "Picker-created endpoint",
                "base_url": "https://picker.example/v1",
                "model": "picker-model",
            }
        ]

    def test_restore_preserves_absent_active_provider(self):
        from contextlib import nullcontext

        from hermes_cli import auth, fallback_cmd

        store = {"version": 1, "providers": {}}

        def save_auth(value):
            store.clear()
            store.update(value)

        with patch.object(auth, "_load_auth_store", lambda: dict(store)), patch.object(
            auth, "_save_auth_store", save_auth
        ), patch.object(auth, "_auth_store_lock", nullcontext):
            before = fallback_cmd._snapshot_auth_active_provider()
            fallback_cmd._restore_auth_active_provider(before)

        assert "active_provider" not in store

    @pytest.mark.parametrize("picker_error", [LookupError("picker failed"), KeyboardInterrupt()],
                             ids=["exception", "ctrl-c"])
    def test_picker_failure_restores_persisted_primary_without_masking_error(
        self, isolated_home, picker_error
    ):
        """An ordinary picker exception or a Ctrl+C mid-picker must leave config.yaml's
        ``model`` exactly as it was before ``fallback add`` started (base only handled SystemExit)."""
        from hermes_cli import fallback_cmd

        primary_model = {
            "provider": "anthropic",
            "default": "claude-sonnet-4-6",
            "base_url": "https://api.anthropic.com",
            "api_mode": "anthropic_messages",
        }
        _write_config(isolated_home, {"model": primary_model, "theme": "midnight"})

        def failing_picker(args=None):
            from hermes_cli.config import load_config, save_config

            cfg = load_config()
            cfg["model"] = {
                "provider": "openrouter",
                "default": "anthropic/claude-sonnet-4.6",
                "base_url": "https://openrouter.ai/api/v1",
                "api_mode": "chat_completions",
            }
            save_config(cfg)
            raise picker_error

        with patch(
            "hermes_cli.main.select_provider_and_model",
            side_effect=failing_picker,
        ), patch("hermes_cli.main._require_tty"):
            with pytest.raises(type(picker_error)) as exc_info:
                fallback_cmd.cmd_fallback_add(types.SimpleNamespace())

        assert exc_info.value is picker_error
        persisted = _read_config(isolated_home)
        assert persisted["model"] == primary_model
        assert persisted["theme"] == "midnight"

# ---------------------------------------------------------------------------
# cmd_fallback_remove
# ---------------------------------------------------------------------------

class TestRemoveCommand:

    def test_remove_selected_entry(self, isolated_home):
        _write_config(isolated_home, {
            "fallback_providers": [
                {"provider": "openrouter", "model": "gpt-5.4"},
                {"provider": "nous", "model": "Hermes-4"},
                {"provider": "anthropic", "model": "claude-sonnet-4-6"},
            ],
        })

        # Picker returns index 1 (the middle entry, "nous / Hermes-4")
        with patch("hermes_cli.setup._curses_prompt_choice", return_value=1):
            from hermes_cli.fallback_cmd import cmd_fallback_remove
            cmd_fallback_remove(types.SimpleNamespace())

        cfg = _read_config(isolated_home)
        assert cfg["fallback_providers"] == [
            {"provider": "openrouter", "model": "gpt-5.4"},
            {"provider": "anthropic", "model": "claude-sonnet-4-6"},
        ]

class TestMoveCommand:
    @staticmethod
    def move(source, destination):
        from hermes_cli.fallback_cmd import cmd_fallback
        cmd_fallback(types.SimpleNamespace(
            fallback_command="move", from_position=source, to_position=destination))

    @pytest.mark.parametrize("source, destination, order", [
        (1, 3, [1, 2, 0]), (3, 1, [2, 0, 1]), (2, 1, [1, 0, 2]),
    ])
    def test_move_uses_displayed_positions(self, isolated_home, source, destination, order):
        entries = [{"provider": "p", "model": model} for model in ("a", "b", "c")]
        ignored = {"provider": "incomplete"}
        _write_config(isolated_home, {
            "fallback_providers": [entries[0], ignored, entries[1]], "fallback_model": entries[2],
        })
        self.move(source, destination)
        saved = _read_config(isolated_home)
        first, second, third = (entries[i] for i in order)
        assert saved["fallback_providers"] == [first, ignored, second, third]
        assert "fallback_model" not in saved

    def test_move_cli_preserves_raw_fields(self, isolated_home, monkeypatch):
        import subprocess
        import sys

        monkeypatch.setenv("MOVE_A", "example-a")
        monkeypatch.setenv("MOVE_B", "example-b")
        first = {"provider": "custom:a", "model": "a", "api_key": "${MOVE_A}",
                 "base_url": "https://${MOVE_A}.invalid/v1/", "api_mode": "chat_completions"}
        second = {"provider": "custom:b", "model": "b", "api_key": "${MOVE_B}",
                  "options": {"name": "${MOVE_B}"}}
        _write_config(isolated_home, {"fallback_providers": [first, second], "other": "${MOVE_B}"})
        result = subprocess.run(
            [sys.executable, "-m", "hermes_cli.main", "fallback", "move", "2", "1"],
            capture_output=True, text=True, timeout=30, check=False)
        assert result.returncode == 0, result.stderr
        assert "Moved fallback from position 2 to 1" in result.stdout
        assert _read_config(isolated_home) == {"fallback_providers": [second, first], "other": "${MOVE_B}"}

    @pytest.mark.parametrize("source, destination", [(1, 1), (0, 1), (1, 0), (3, 1), (1, 3), (3, 3)])
    def test_noop_and_out_of_bounds_never_write(self, isolated_home, source, destination):
        path = isolated_home / ".hermes" / "config.yaml"
        original = (b"# Keep this comment and all four declarations\nfallback_providers:\n"
                    b"  - {provider: p, model: a}\n  - {provider: incomplete}\n"
                    b"  - {provider: p, model: a}\n  - {provider: p, model: b}\n")
        path.write_bytes(original)
        if (source, destination) == (1, 1):
            self.move(source, destination)
        else:
            with pytest.raises(SystemExit) as error:
                self.move(source, destination)
            assert error.value.code == 2
        assert path.read_bytes() == original

    def test_move_does_not_discard_shadowed_duplicates(self, isolated_home):
        first = {"provider": "p", "model": "a"}
        _write_config(isolated_home, {"fallback_providers": [first, first, {"provider": "p", "model": "b"}]})
        path = isolated_home / ".hermes" / "config.yaml"
        original = path.read_bytes()
        with pytest.raises(SystemExit, match="duplicate"):
            self.move(1, 2)
        assert path.read_bytes() == original

    def test_empty(self, isolated_home, capsys):
        _write_config(isolated_home, {})
        self.move(1, 1)
        assert "nothing to move" in capsys.readouterr().out
        assert _read_config(isolated_home) == {}


# ---------------------------------------------------------------------------
# cmd_fallback_clear
# ---------------------------------------------------------------------------

class TestClearCommand:

    def test_clear_with_confirmation(self, isolated_home, monkeypatch):
        _write_config(isolated_home, {
            "fallback_providers": [
                {"provider": "openrouter", "model": "gpt-5.4"},
                {"provider": "nous", "model": "Hermes-4"},
            ],
        })
        monkeypatch.setattr("builtins.input", lambda *a, **kw: "y")
        from hermes_cli.fallback_cmd import cmd_fallback_clear
        cmd_fallback_clear(types.SimpleNamespace())

        cfg = _read_config(isolated_home)
        assert cfg.get("fallback_providers") == []
