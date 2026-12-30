"""Audio libraries that kill the process loading them never take the gateway down (#179479, #130981).

The stand-in NumPy ends any other process that imports it, like the real wheel on a CPU without SSE4.1.
In this process it only notes the import, which on such a machine would have been the gateway's end."""

import os
import sys
import types

import pytest

from speech import audio_import_guard as guard
from speech.wake_word import listener
from tui_gateway import server
from tui_gateway.transport import bind_transport, reset_transport

_FAKE_NUMPY = """
import os
with open({log!r}, "a") as out:
    out.write(f"{{os.getpid()}}\\n")
if os.getpid() != {gateway}:
    os._exit(132)
raise ImportError("numpy loaded in the gateway")
"""


@pytest.fixture
def fatal_numpy(tmp_path, monkeypatch):
    """Returns the pids that imported NumPy so far."""
    import pm
    from terminal_backends import local

    log = tmp_path / "imports"
    log.touch()
    (tmp_path / "numpy.py").write_text(_FAKE_NUMPY.format(log=str(log), gateway=os.getpid()))
    (tmp_path / "sounddevice.py").write_text("")
    (tmp_path / "pyopen_wakeword.py").write_text("import numpy\n")
    for name in ("numpy", "sounddevice", "pyopen_wakeword"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    child_env = local.build_subprocess_env
    monkeypatch.setattr(local, "build_subprocess_env", lambda **kw: {**child_env(**kw), "PYTHONPATH": str(tmp_path)})
    monkeypatch.setattr(guard, "_probe_command", lambda: [sys.executable])
    monkeypatch.setattr(guard, "_verdicts", {})
    monkeypatch.setattr(pm, "available", lambda _extra: True)
    monkeypatch.setattr(listener, "_stt_ready", lambda: True)
    monkeypatch.setattr(listener, "_tts_ready", lambda: True)
    return lambda: [int(pid) for pid in log.read_text().split()]


@pytest.mark.parametrize("method, params, wake", [
    ("wake.start", {"surface": "tui"}, {"enabled": False}),
    ("wake.status", {}, {"enabled": False}),
    ("wake.status", {"surface": "gui", "client_capture": True}, {"enabled": False}),
    ("wake.status", {"surface": "gui", "client_capture": True}, {"enabled": False, "capture": "local"}),
    ("wake.start", {"surface": "gui", "client_capture": True}, {"enabled": True, "capture": "client"}),
    ("voice.toggle", {"action": "status"}, {}),
])
def test_a_client_never_makes_the_gateway_load_libraries_that_kill_it(fatal_numpy, monkeypatch, method, params, wake):
    monkeypatch.setattr(listener, "load_wake_word_config", lambda: {"provider": "openwakeword", **wake})
    token = bind_transport(types.SimpleNamespace(_closed=False, write=lambda _obj: True, close=lambda: None))
    try:
        result = server.handle_request({"id": "r", "method": method, "params": params})["result"]
    finally:
        reset_transport(token)

    assert fatal_numpy() and os.getpid() not in fatal_numpy()
    if method.startswith("wake."):
        assert not result.get("available") and not result.get("started")
        assert "crash on this machine" in result["hint"]
        assert result["capture"] == wake.get("capture", "client" if params.get("client_capture") else "local")


def test_an_engine_built_after_a_first_use_install_is_checked_too(fatal_numpy):
    with pytest.raises(guard.AudioImportCrash):
        listener._build_engine({"provider": "openwakeword", "capture": "client"})
    assert os.getpid() not in fatal_numpy()
