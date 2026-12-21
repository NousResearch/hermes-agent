"""Explicit local_runtime.vram_gb / ram_gb ceilings: planner, fit placement and RAM scope."""

from __future__ import annotations

import json
import types

from hermes_cli.local_runtime.context_policy import WindowDecision, launch_args
from hermes_cli.local_runtime.estimator import profile_from_gguf
from hermes_cli.local_runtime.gguf import GGUFHeader
from hermes_cli.local_runtime import limits, supervisor

_ARCH = "moe-caps-test"


def _moe_profile():
    metadata = {
        "general.architecture": _ARCH,
        f"{_ARCH}.block_count": 4,
        f"{_ARCH}.context_length": 131072,
        f"{_ARCH}.attention.head_count_kv": 8,
        f"{_ARCH}.attention.key_length": 128,
        f"{_ARCH}.attention.value_length": 128,
        f"{_ARCH}.expert_count": 8,
    }
    return profile_from_gguf(GGUFHeader(path="test.gguf", version=3, metadata=metadata,
                                        n_tensors=0, tensor_bytes=0, embd_table_bytes=0))


def test_fit_target_replaces_moe_spill_overrides():
    profile = _moe_profile()
    assert profile.moe
    decision = WindowDecision(window=65536, spill_bytes=1 << 30, kv_on_gpu=True)

    default = launch_args(profile, decision)
    assert "-ot" in default

    capped = launch_args(profile, decision, fit_target_mb=1024)
    assert "-ot" not in capped and "--override-tensor" not in capped
    assert capped[capped.index("--fit") + 1] == "on"
    assert capped[capped.index("--fit-target") + 1] == "1024"


def test_fit_target_is_sent_for_resident_models_too():
    profile = _moe_profile()
    decision = WindowDecision(window=65536, spill_bytes=0, kv_on_gpu=True)

    args = launch_args(profile, decision, fit_target_mb=1024)
    assert args[args.index("--fit") + 1] == "on"
    assert args[args.index("--fit-target") + 1] == "1024"
    assert "-ot" not in args


def test_write_state_records_engine_binary_behind_launcher_wrapper(monkeypatch, tmp_path):
    import psutil

    from hermes_cli.local_runtime import supervisor

    class FakeProc:
        def __init__(self, pid):
            self.pid = pid

        def create_time(self):
            return 100.0

        def exe(self):
            return "/usr/bin/systemd-run" if self.pid == 4242 else "/usr/bin/python"

    engine = tmp_path / "engine" / "llama-server"
    monkeypatch.setattr(supervisor, "state_path", lambda: tmp_path / "server.json")
    monkeypatch.setattr(psutil, "Process", lambda pid=None: FakeProc(pid if pid is not None else 1))
    monkeypatch.setattr("gateway.status.get_process_start_time", lambda pid: 500)
    sup = supervisor.LlamaServerSupervisor(engine, tmp_path / "models", port=19001)
    sup.proc = types.SimpleNamespace(pid=4242)

    sup._write_state()

    state = json.loads((tmp_path / "server.json").read_text())
    assert state["executable"] == str(engine.resolve())


def test_memory_limited_command_wraps_only_with_a_cap(monkeypatch, tmp_path):
    monkeypatch.setattr(supervisor.sys, "platform", "linux")
    monkeypatch.setattr(supervisor.shutil, "which", lambda name: "/usr/bin/systemd-run")
    (tmp_path / "bus").write_text("")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.delenv("DBUS_SESSION_BUS_ADDRESS", raising=False)
    monkeypatch.setattr(limits, "ram_cap_bytes", lambda: 25 << 30)

    wrapped = supervisor._memory_limited_command(["/bin/echo", "hi"])
    assert wrapped[:4] == ["/usr/bin/systemd-run", "--user", "--scope", "--quiet"]
    assert "--property=MemoryMax=26843545600" in wrapped
    assert wrapped[-2:] == ["/bin/echo", "hi"]

    monkeypatch.setattr(limits, "ram_cap_bytes", lambda: 0)
    assert supervisor._memory_limited_command(["/bin/echo", "hi"]) == ["/bin/echo", "hi"]
