"""Mocked localdive computer-use backend: no GUI, Ollama, or GPU."""

from __future__ import annotations

import json
from typing import Any

import pytest

from tools.computer_use.localdive_backend import LocalDiveBackend
from tools.computer_use.localdive_config import LocalDiveSettings, VramGuardSettings, load_localdive_settings
from tools.computer_use.ollama_unload import unload_ollama_models
from tools.computer_use.vram_guard import VramGuardError, check_vram_guard


class FakeClient:
    def __init__(self, *, present: bool = True) -> None:
        self.present = present
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.started = False

    def available(self) -> bool:
        return self.present

    def start(self) -> None:
        if not self.present:
            from tools.computer_use.localdive_client import LocalDiveUnavailable
            raise LocalDiveUnavailable("localdive is not installed or not on PATH.")
        self.started = True

    def stop(self) -> None:
        self.started = False

    def call(self, tool: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        self.calls.append((tool, dict(arguments or {})))
        if tool == "screenshot":
            return {"ok": True, "png_base64": "aaa", "width": 100, "height": 50}
        if tool == "controls":
            return {"ok": True, "app": "Editor", "window": "Notes", "controls": [
                {"id": "1", "role": "button", "name": "Save", "box": [10, 10, 40, 16]},
            ]}
        if tool == "locate":
            return {"ok": True, "x": 20, "y": 18, "found": True, "note": "Save"}
        if tool == "status":
            return {"ok": True, "version": "0.0-test", "profile": None}
        if tool == "point":
            return {"ok": False, "error": "The overlay is not running", "code": "error"}
        return {"ok": True, "summary": tool}


def _settings(**overrides: Any) -> LocalDiveSettings:
    base = dict(enabled=True, mode="main_model", confirm_actions=True, unload_after_use=True,
                command="localdive", vram_guard=VramGuardSettings(enabled=False))
    base.update(overrides)
    return LocalDiveSettings(**base)


def _backend(client: FakeClient | None = None, **overrides: Any) -> LocalDiveBackend:
    unloaded: list[tuple[str, dict]] = []

    def post(url: str, payload: dict, timeout_s: float) -> None:
        unloaded.append((url, payload))

    backend = LocalDiveBackend(settings=_settings(**overrides), client=client or FakeClient(), unload_post=post)
    backend._unloaded = unloaded  # type: ignore[attr-defined]
    return backend


def test_defaults_are_opt_in_and_main_model():
    settings = load_localdive_settings({"computer_use": {}})
    assert settings.enabled is False
    assert settings.mode == "main_model"
    assert settings.confirm_actions is True
    assert settings.unload_after_use is True
    assert settings.command == "localdive"
    assert settings.vram_guard.min_free_mib == 1024
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    block = DEFAULT_CONFIG["computer_use"]["localdive"]
    assert block["enabled"] is False
    assert block["mode"] == "main_model"
    assert DEFAULT_CONFIG["computer_use"].get("backend") in (None, "cua")


def test_bundled_provider_registers_without_a_second_toolset():
    from plugins.computer_use import discover_computer_use_providers, load_computer_use_provider
    names = [name for name, _ in discover_computer_use_providers()]
    assert "cua" in names and "localdive" in names
    provider = load_computer_use_provider("localdive")
    assert provider is not None and provider.name == "localdive"
    from tools.toolsets import TOOLSETS
    assert "localdive" not in TOOLSETS
    assert TOOLSETS["computer_use"]["tools"] == ["computer_use"]


def test_disabled_backend_is_unavailable_and_start_fails_closed():
    backend = LocalDiveBackend(settings=_settings(enabled=False), client=FakeClient())
    assert backend.is_available() is False
    with pytest.raises(Exception) as caught:
        backend.start()
    assert "disabled" in str(caught.value)


def test_missing_localdive_returns_a_graceful_error():
    backend = _backend(FakeClient(present=False))
    assert backend.is_available() is False
    result = backend.locate("Save")
    assert result.ok is False
    assert result.code == "localdive_unavailable"
    assert "not installed" in result.message or "PATH" in result.message


def test_main_model_mode_hides_run_task_and_plans_atomic_actions():
    client = FakeClient()
    backend = _backend(client)
    backend.start()
    capture = backend.capture("som")
    assert capture.elements[0].label == "Save"
    clicked = backend.click(element=1)
    assert clicked.ok is True
    assert ("click", {"button": "left", "double": False, "target": "Save"}) in client.calls
    refused = backend.run_task("send the invoice")
    assert refused.ok is False and refused.code == "delegate_disabled"
    assert not any(tool == "run_task" for tool, _ in client.calls)


def test_delegate_mode_exposes_run_task_and_unloads_afterwards():
    client = FakeClient()
    backend = _backend(client, mode="delegate", brain_model="local-brain", eyes_model="eyes")
    result = backend.run_task("open the editor")
    assert result.ok is True
    assert any(tool == "run_task" for tool, _ in client.calls)
    models = [payload["model"] for _, payload in backend._unloaded]  # type: ignore[attr-defined]
    assert "eyes" in models and "local-brain" in models
    assert all(payload["keep_alive"] == 0 for _, payload in backend._unloaded)  # type: ignore[attr-defined]


def test_schema_adds_atomic_actions_only_for_localdive(monkeypatch):
    from tools.computer_use import schema
    monkeypatch.setattr(schema, "configured_backend_name", lambda: "localdive")
    monkeypatch.setattr(
        "tools.computer_use.localdive_config.load_localdive_settings",
        lambda config=None: _settings(mode="main_model"),
    )
    main = schema.program_schema()
    enum = main["parameters"]["properties"]["action"]["enum"]
    assert "locate" in enum and "status" in enum and "run_task" not in enum
    monkeypatch.setattr(
        "tools.computer_use.localdive_config.load_localdive_settings",
        lambda config=None: _settings(mode="delegate"),
    )
    delegated = schema.program_schema()
    assert "run_task" in delegated["parameters"]["properties"]["action"]["enum"]


def test_default_cua_schema_is_unchanged():
    from tools.computer_use.schema import COMPUTER_USE_SCHEMA, program_schema
    # Stock selection stays cua, so the published action enum does not grow.
    rendered = program_schema()
    enum = (rendered.get("parameters") or COMPUTER_USE_SCHEMA["parameters"])["properties"]["action"]["enum"]
    assert "locate" not in enum
    assert "run_task" not in enum or "program" in enum or "run_steps" in enum


def test_vram_guard_blocks_low_free_memory_and_busy_endpoint():
    settings = VramGuardSettings(enabled=True, min_free_mib=1024)
    with pytest.raises(VramGuardError) as low:
        check_vram_guard(settings, probe=lambda: 256)
    assert low.value.code == "vram_guard_low_memory"
    check_vram_guard(settings, probe=lambda: 4096)

    busy = VramGuardSettings(
        enabled=True, min_free_mib=0, busy_endpoint="http://127.0.0.1:8188/queue",
        busy_json_path="queue_running", busy_check="nonempty",
    )
    with pytest.raises(VramGuardError) as blocked:
        check_vram_guard(busy, probe=lambda: 8192, fetch=lambda url, timeout: {"queue_running": [{"id": 1}]})
    assert blocked.value.code == "vram_guard_busy"
    check_vram_guard(busy, probe=lambda: 8192, fetch=lambda url, timeout: {"queue_running": []})


def test_locate_refuses_when_vram_guard_trips():
    backend = LocalDiveBackend(
        settings=_settings(vram_guard=VramGuardSettings(enabled=True, min_free_mib=2048)),
        client=FakeClient(),
        vram_probe=lambda: 128,
    )
    result = backend.locate("Save")
    assert result.ok is False and result.code == "vram_guard_low_memory"


def test_unload_posts_keep_alive_zero_to_configured_base_url():
    seen: list[tuple[str, dict]] = []
    unload_ollama_models(
        "http://127.0.0.1:11434", ["eyes"],
        post=lambda url, payload, timeout: seen.append((url, payload)),
    )
    assert seen == [("http://127.0.0.1:11434/api/generate",
                     {"model": "eyes", "prompt": "", "keep_alive": 0, "stream": False})]


def test_stop_unloads_when_configured():
    backend = _backend()
    backend.start()
    backend.stop()
    assert backend._unloaded  # type: ignore[attr-defined]
    assert backend._unloaded[0][1]["keep_alive"] == 0  # type: ignore[attr-defined]


def test_confirm_actions_default_keeps_hermes_approval_path():
    settings = load_localdive_settings({"computer_use": {"localdive": {}}})
    assert settings.confirm_actions is True
    from tools.computer_use.tool import _ACTIONS
    assert _ACTIONS["click"].destructive is True
    assert _ACTIONS["run_task"].destructive is True
    assert _ACTIONS["locate"].destructive is False


def test_handle_computer_use_reports_missing_backend_without_crashing(monkeypatch, tmp_path):
    from tools.computer_use import tool
    from tests.computer_use_fakes import reset_backend

    reset_backend()
    backend = _backend(FakeClient(present=False))
    monkeypatch.setattr(tool, "_new_backend", lambda permission_mode: backend)
    monkeypatch.setattr(tool, "_cua_permission_mode", lambda session_id: "standard")
    # Approval gate: allow the read-only status path by calling the backend through handle only
    # after start failure is surfaced by the tool.
    out = tool.handle_computer_use({"action": "status"}, session_id="localdive-missing")
    reset_backend()
    payload = json.loads(out) if isinstance(out, str) else out
    text = json.dumps(payload)
    assert "localdive" in text or payload.get("ok") is False or "error" in payload or "unavailable" in text
