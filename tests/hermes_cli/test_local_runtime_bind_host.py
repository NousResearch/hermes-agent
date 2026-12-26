"""Tests for configurable bind host on the managed llama-server router (#151161)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli.local_runtime import bootstrap, supervisor


def test_normalize_bind_host_defaults_and_ipv6_brackets():
    assert supervisor.normalize_bind_host(None) == "127.0.0.1"
    assert supervisor.normalize_bind_host("") == "127.0.0.1"
    assert supervisor.normalize_bind_host("   ") == "127.0.0.1"
    assert supervisor.normalize_bind_host(" 0.0.0.0 ") == "0.0.0.0"
    assert supervisor.normalize_bind_host("192.0.2.10") == "192.0.2.10"
    assert supervisor.normalize_bind_host("100.64.0.5") == "100.64.0.5"
    assert supervisor.normalize_bind_host("[::]") == "::"
    assert supervisor.normalize_bind_host("[::1]") == "::1"


@pytest.mark.parametrize(
    "bad_host",
    [
        "192.0.2.10 --extra",
        "http://192.0.2.10",
        "192.0.2.10/v1",
        "192.0.2.10\n--port",
        "user@192.0.2.10",
    ],
)
def test_normalize_bind_host_rejects_malformed_values(bad_host: str):
    with pytest.raises(ValueError):
        supervisor.normalize_bind_host(bad_host)


def test_supervisor_wildcard_bind_dials_loopback(tmp_path: Path):
    sup_v4 = supervisor.LlamaServerSupervisor(
        tmp_path / "llama-server",
        tmp_path / "models",
        host="0.0.0.0",
        port=18434,
    )
    assert sup_v4.bind_host == "0.0.0.0"
    assert sup_v4.base_url == "http://127.0.0.1:18434/v1"
    assert sup_v4._url("/health") == "http://127.0.0.1:18434/health"

    sup_v6 = supervisor.LlamaServerSupervisor(
        tmp_path / "llama-server",
        tmp_path / "models",
        host="::",
        port=18434,
    )
    assert sup_v6.bind_host == "::"
    assert sup_v6.base_url == "http://[::1]:18434/v1"
    assert sup_v6._url("/health") == "http://[::1]:18434/health"


def test_supervisor_specific_interface_bind_dials_that_interface(tmp_path: Path):
    sup_lan = supervisor.LlamaServerSupervisor(
        tmp_path / "llama-server",
        tmp_path / "models",
        host="192.0.2.10",
        port=18434,
    )
    assert sup_lan.bind_host == "192.0.2.10"
    assert sup_lan.base_url == "http://192.0.2.10:18434/v1"
    assert sup_lan._url("/models") == "http://192.0.2.10:18434/models"

    sup_v6 = supervisor.LlamaServerSupervisor(
        tmp_path / "llama-server",
        tmp_path / "models",
        host="2001:db8::10",
        port=18434,
    )
    assert sup_v6.bind_host == "2001:db8::10"
    assert sup_v6.base_url == "http://[2001:db8::10]:18434/v1"


def test_spawn_passes_configured_host_and_writes_bind_host_state(tmp_path: Path, monkeypatch):
    binary = tmp_path / "llama-server"
    binary.write_text("", encoding="utf-8")
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    captured_cmd: list[str] = []

    def fake_spawn(cmd, **kwargs):
        captured_cmd.extend(cmd)
        proc = SimpleNamespace(pid=424242, poll=lambda: None)
        return proc, None

    monkeypatch.setattr(supervisor, "spawn_server", fake_spawn)
    monkeypatch.setattr(supervisor, "_direct_io_args", lambda _exe: ())
    monkeypatch.setattr(supervisor, "_api_key_file_supported", lambda _exe: False)

    written_state: dict = {}

    def fake_atomic_json_write(path, data, mode=0o600):
        written_state.update(data)

    monkeypatch.setattr("utils.atomic_json_write", fake_atomic_json_write)
    monkeypatch.setattr(
        "psutil.Process",
        lambda pid=None: SimpleNamespace(
            pid=pid or 1,
            create_time=lambda: 1234.5,
            exe=lambda: str(binary),
        ),
    )
    monkeypatch.setattr("gateway.status.get_process_start_time", lambda _pid: 1234)

    sup = supervisor.LlamaServerSupervisor(
        binary,
        models_dir,
        host="0.0.0.0",
        port=18434,
    )
    sup._spawn()

    host_idx = captured_cmd.index("--host")
    assert captured_cmd[host_idx + 1] == "0.0.0.0"
    assert "--api-key" in captured_cmd
    assert written_state["bind_host"] == "0.0.0.0"
    assert written_state["base_url"] == "http://127.0.0.1:18434/v1"


def test_bootstrap_forwards_local_runtime_host_to_supervisor(tmp_path: Path, monkeypatch):
    binary = tmp_path / "llama-server"
    binary.write_text("", encoding="utf-8")
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "demo.gguf").write_bytes(b"GGUF")

    monkeypatch.setattr(bootstrap, "_SUPERVISOR", None)
    monkeypatch.setattr(bootstrap, "_SERVING_ENGINE", None)
    monkeypatch.setattr(bootstrap, "adopt_legacy_models", lambda: None)
    monkeypatch.setattr(bootstrap, "models_dir", lambda: models_dir)
    monkeypatch.setattr(bootstrap, "runtimes_root", lambda: tmp_path / "runtimes")
    monkeypatch.setattr(bootstrap, "_admitted_models_max", lambda _m, n, _t: n)
    monkeypatch.setattr(bootstrap, "_generate_presets", lambda *_a, **_kw: None)
    monkeypatch.setattr(bootstrap, "_stop_at_exit", lambda: None)
    monkeypatch.setattr(bootstrap, "_start_idle_sweeper", lambda _sup: None)
    monkeypatch.setattr("hermes_cli.local_runtime.endpoint._state_endpoint", lambda: None)
    monkeypatch.setattr(
        "hermes_cli.local_runtime.binaries.installed_engine",
        lambda _backend: SimpleNamespace(binary=binary, backend="cpu", tag="test"),
    )

    init_kwargs: dict = {}

    class FakeSupervisor:
        def __init__(self, *args, **kwargs):
            init_kwargs.update(kwargs)
            self.base_url = "http://127.0.0.1:19000/v1"

        def start(self):
            return None

        def stop(self):
            return None

    monkeypatch.setattr(supervisor, "LlamaServerSupervisor", FakeSupervisor)

    config = {
        "local_runtime": {
            "enabled": True,
            "host": "100.64.0.5",
            "port": 19000,
        }
    }
    sup = bootstrap.ensure_local_runtime(config)
    assert sup is not None
    assert init_kwargs["host"] == "100.64.0.5"
    assert init_kwargs["port"] == 19000
    monkeypatch.setattr(bootstrap, "_SUPERVISOR", None)
    monkeypatch.setattr(bootstrap, "_SERVING_ENGINE", None)
