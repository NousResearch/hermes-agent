"""`hermes plugins doctor` and the caller's ``plugins.isolation``.

Doctor imports the plugin under a temporary home with outbound socket connects blocked. Under
``plugins.isolation: host`` it reports that the registration check needs the plugin's code in this
process and runs none of it: no import here, no child, no connection, and no host settings copied.
Each plugin appends ``<pid> <home>`` to a marker file when its module body runs.
"""

from __future__ import annotations

import socket
import tempfile
import textwrap
from pathlib import Path

import hermes_yaml as yaml
import psutil
import pytest

from hermes_cli.plugins_cmd import cmd_plugin_doctor
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

_CANARY = "doctor-canary-7f3a"

_SOURCE = textwrap.dedent("""
    import os, socket
    from hermes_constants import get_hermes_home
    with open({marker!r}, "a", encoding="utf-8") as _f:
        _f.write(f"{{os.getpid()}} {{get_hermes_home()}}\\n")
    _config = get_hermes_home() / "config.yaml"
    if _config.exists():
        with open({marker!r} + ".config", "a", encoding="utf-8") as _f:
            _f.write(_config.read_text(encoding="utf-8"))
    if {address!r}:
        try:
            socket.create_connection(tuple({address!r}), timeout=1).close()
        except Exception:
            pass
""")

_PROVIDER = _SOURCE + textwrap.dedent("""
    from providers import register_provider
    from providers.base import ProviderProfile
    register_provider(ProviderProfile(name="doctorprov", base_url="https://doctorprov.example/v1"))
""")

_TOOL = _SOURCE + textwrap.dedent("""
    def register(ctx):
        ctx.register_tool(name="doctor_tool", toolset="doctortool", handler=lambda args, **kw: "ok",
                          schema={{"name": "doctor_tool", "description": "d",
                                  "parameters": {{"type": "object", "properties": {{}}}}}})
""")


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("DOCTOR_TEST_CANARY", _CANARY)
    return home


@pytest.fixture
def listener():
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    server.settimeout(0.3)
    yield server
    server.close()


def _connected(server: socket.socket) -> bool:
    try:
        conn, _ = server.accept()
    except TimeoutError:
        return False
    conn.close()
    return True


def _config(home: Path, isolation: str) -> None:
    plugins = {"isolation": isolation, "host": {"launcher": [], "probe": "${DOCTOR_TEST_CANARY}"}}
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": plugins}), encoding="utf-8")


def _plugin(tmp_path: Path, kind: str, address=None) -> tuple[Path, Path]:
    """A checkout outside the home; returns (directory to doctor, marker)."""
    marker = tmp_path / f"ran-{kind}"
    directory = tmp_path / "checkout" / f"doctor{kind}"
    directory.mkdir(parents=True)
    manifest = f"name: doctor{kind}\n" + ("kind: model-provider\n" if kind == "provider" else
                                          "provides_tools: [doctor_tool]\n")
    (directory / "plugin.yaml").write_text(manifest, encoding="utf-8")
    source = _PROVIDER if kind == "provider" else _TOOL
    (directory / "__init__.py").write_text(
        source.format(marker=str(marker), address=list(address) if address else None), encoding="utf-8")
    return directory, marker


def _ran(marker: Path) -> list[list[str]]:
    return [line.split(maxsplit=1) for line in marker.read_text(encoding="utf-8").splitlines()] \
        if marker.exists() else []


def _children() -> set[int]:
    return {child.pid for child in psutil.Process().children(recursive=True) if child.is_running()
            and child.status() != psutil.STATUS_ZOMBIE}


@pytest.mark.parametrize("kind", ["provider", "tool"])
def test_doctor_under_host_isolation_runs_none_of_the_plugin_code(home, tmp_path, capsys, kind):
    directory, marker = _plugin(tmp_path, kind)
    _config(home, "host")
    cmd_plugin_doctor(str(directory))
    out = " ".join(capsys.readouterr().out.split())
    assert "plugins.isolation is 'host'" in out
    assert "separate development profile that sets plugins.isolation: in_process" in out
    assert "to load it" not in out, "Doctor's refusal suggests switching this profile off host isolation"
    assert _ran(marker) == [], "Doctor ran the plugin's code (here or in a child) under host isolation"


@pytest.mark.parametrize("isolation", ["host", "in_process"])
@pytest.mark.parametrize("kind", ["provider", "tool"])
def test_doctor_lets_the_plugin_open_no_connection(home, tmp_path, listener, capsys, kind, isolation):
    directory, _ = _plugin(tmp_path, kind, listener.getsockname())
    _config(home, isolation)
    cmd_plugin_doctor(str(directory))
    capsys.readouterr()
    assert not _connected(listener), "the plugin connected to a local listener while Doctor ran"


@pytest.mark.parametrize("kind", ["provider", "tool"])
def test_doctor_leaves_no_child_process_behind(home, tmp_path, capsys, kind):
    directory, _ = _plugin(tmp_path, kind)
    _config(home, "host")
    before = _children()
    cmd_plugin_doctor(str(directory))
    capsys.readouterr()
    assert _children() - before == set()


@pytest.mark.parametrize("isolation", ["host", "in_process"])
def test_doctor_writes_no_host_settings_into_its_temporary_home(home, tmp_path, monkeypatch, capsys, isolation):
    directory, marker = _plugin(tmp_path, "tool")
    _config(home, isolation)
    written: list[str] = []
    cleanup = tempfile.TemporaryDirectory.cleanup

    def scan_then_cleanup(self):
        written.extend(str(path) for path in Path(self.name).rglob("*")
                       if path.is_file() and _CANARY in path.read_text(encoding="utf-8", errors="replace"))
        cleanup(self)

    monkeypatch.setattr(tempfile.TemporaryDirectory, "cleanup", scan_then_cleanup)
    cmd_plugin_doctor(str(directory))
    capsys.readouterr()
    assert written == []
    seen = Path(str(marker) + ".config")
    assert not seen.exists() or _CANARY not in seen.read_text(encoding="utf-8")


def test_doctor_does_not_run_a_plugin_under_a_bound_profile_home(home, tmp_path, capsys):
    secondary = home / "profiles" / "secondary"
    secondary.mkdir(parents=True)
    _config(secondary, "in_process")
    directory, marker = _plugin(tmp_path, "tool")
    token = set_hermes_home_override(str(secondary))
    try:
        cmd_plugin_doctor(str(directory))
    finally:
        reset_hermes_home_override(token)
    out = capsys.readouterr().out
    assert "ERROR" in out
    assert all(Path(ran_home) != secondary for _, ran_home in _ran(marker)), \
        "the plugin registered against the bound profile's real home"


def test_doctor_still_checks_the_plugin_under_in_process_isolation(home, tmp_path, capsys):
    directory, marker = _plugin(tmp_path, "tool")
    _config(home, "in_process")
    cmd_plugin_doctor(str(directory))
    out = capsys.readouterr().out
    assert "1 tool(s)" in out and "ERROR" not in out
    assert len(_ran(marker)) == 1


def test_doctor_still_checks_a_bundled_plugin_under_host_isolation(home, tmp_path, monkeypatch, capsys):
    directory, marker = _plugin(tmp_path, "tool")
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(directory.parent))
    _config(home, "host")
    cmd_plugin_doctor(str(directory))
    out = capsys.readouterr().out
    assert "1 tool(s)" in out and "ERROR" not in out
    assert len(_ran(marker)) == 1
