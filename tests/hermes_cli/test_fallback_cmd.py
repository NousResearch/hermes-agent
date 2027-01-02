"""Tests for `hermes fallback` — chain reading, add/remove/clear, legacy migration."""
from __future__ import annotations

import json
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
        self, isolated_home, monkeypatch, picker_error
    ):
        """Picker failure restores both persisted routes without dropping newly created auth
        provider metadata or appending a fallback entry."""
        from hermes_cli import fallback_cmd
        from hermes_cli.auth import _auth_store_lock, _load_auth_store, _save_auth_store

        # Keep the simulated HOME separate from the profile under test.
        fake_home = isolated_home / "home"
        fake_home.mkdir()
        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.setattr(Path, "home", lambda: fake_home)
        with _auth_store_lock():
            _save_auth_store({"active_provider": "anthropic", "providers": {}})

        primary_model = {
            "provider": "anthropic",
            "default": "claude-sonnet-4-6",
            "base_url": "https://api.anthropic.com",
            "api_mode": "anthropic_messages",
        }
        chain = [{"provider": "nous", "model": "Hermes-4"}]
        _write_config(isolated_home, {
            "model": primary_model, "theme": "midnight", "fallback_providers": chain,
        })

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
            with _auth_store_lock():
                store = _load_auth_store()
                store["active_provider"] = "openrouter"
                store["providers"]["openrouter"] = {"test_marker": "created-by-picker"}
                _save_auth_store(store)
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
        assert persisted["fallback_providers"] == chain
        auth = json.loads((isolated_home / ".hermes" / "auth.json").read_text(encoding="utf-8"))
        assert auth["active_provider"] == "anthropic"
        assert auth["providers"]["openrouter"] == {"test_marker": "created-by-picker"}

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
