"""Live Windows probe: the gateway service identity check runs System32's ``whoami.exe`` (#157356).

Runs only on real Windows (the on-demand ``wine2e/**`` windows-latest lane). Git for Windows ships
GNU coreutils ``whoami.exe`` in ``usr\\bin``, which rejects ``/USER`` ("extra operand"), and the
Desktop app's process can resolve that copy instead of System32's. The identity check then refuses
the installed task with ``service_identity_unverified`` and Desktop cannot start (#146763).

The task-manager side is a peer script (no Scheduled Task is registered on the runner); ``whoami``
is the REAL process, spawned by the real discovery code with a REAL GNU ``whoami.exe`` reachable
first by bare-name lookup from the current directory (the reported error, verbatim). The front-of-PATH case
is a control: ``CreateProcess`` searches the system directory before PATH, so it passes either way.
"""
import csv
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

pytestmark = pytest.mark.platforms("windows")  # live CreateProcess lookup of a real GNU whoami

_GIT_USR_BIN = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git" / "usr" / "bin"


def _system32_account() -> tuple[str, str]:
    from hermes_cli.gateway_windows import _schtasks_encoding
    whoami = Path(os.environ["SystemRoot"]) / "System32" / "whoami.exe"
    out = subprocess.run([str(whoami), "/USER", "/FO", "CSV", "/NH"], stdin=subprocess.DEVNULL,
                         capture_output=True, timeout=10, check=True).stdout
    account, sid = next(csv.reader(out.decode(_schtasks_encoding()).splitlines()))
    return account, sid


@pytest.mark.parametrize("shadow", ["cwd", "path"])
def test_task_discovery_verifies_the_owner_when_git_whoami_shadows_system32(shadow, tmp_path, monkeypatch):
    from hermes_cli import gateway_runtime_service as service
    from hermes_cli.gateway_windows import _build_gateway_launcher_spec, _build_scheduled_task_xml

    gnu = _GIT_USR_BIN / "whoami.exe"
    assert gnu.is_file(), f"runner has no Git for Windows GNU whoami at {gnu}"
    gnu_run = subprocess.run([str(gnu), "/USER"], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=10, check=False)
    assert gnu_run.returncode != 0 and "/USER" in gnu_run.stderr  # the copy the reports hit

    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    script = home / "gateway.launcher.json"
    script.write_text(_build_gateway_launcher_spec(sys.executable, str(home), str(home), ""), encoding="utf-8")
    _account, sid = _system32_account()
    name = "Hermes_Gateway" + ("_" + suffix if (suffix := service.service_suffix(home)) else "")
    xml = _build_scheduled_task_xml(name, script, sid)
    row = f'"\\{name}","N/A","Ready"'
    peer = tmp_path / "schtasks_peer.py"
    peer.write_text(f"import sys\nxml={xml!r}\n"
                    'if "/XML" in sys.argv: sys.stdout.buffer.write(xml.encode("utf-16"))\n'
                    f'elif "/Query" in sys.argv: print({row!r})\n', encoding="utf-8")

    actual = subprocess.run
    spawned = []

    def boundary(argv, **kw):
        if Path(argv[0]).name.lower() == "schtasks.exe":
            return actual([sys.executable, str(peer), *argv[1:]], **kw)
        spawned.append(argv[0])
        return actual(argv, **kw)

    monkeypatch.setattr(subprocess, "run", boundary)
    if shadow == "cwd":
        monkeypatch.chdir(_GIT_USR_BIN)
    else:
        monkeypatch.setenv("PATH", os.pathsep.join([str(_GIT_USR_BIN), os.environ.get("PATH", "")]))

    found = refused = None
    try:
        found = service.discover_existing_gateway_service(home, deadline=time.monotonic() + 20)
    except service.RuntimeStartError as exc:
        refused = f"{exc.reason}: {getattr(exc, 'detail', '')}"
    assert refused is None, f"identity check refused the owner with a GNU whoami on the {shadow} lookup: {refused}"
    assert found is not None and found.backend == "windows"
    assert spawned and all(Path(argv0).name.lower() == "whoami.exe" for argv0 in spawned)
