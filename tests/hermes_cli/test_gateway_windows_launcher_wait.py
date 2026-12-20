"""The logon task's GUI launcher waits for the gateway and exits with its code (#146976).

The launcher used to return at once (``bWaitOnReturn=False``), so ``RestartOnFailure`` could never
see the gateway die. ``gateway_windows_launcher.py`` runs under ``pythonw.exe -I`` (no WSH/VBScript),
spawns the child with ``CREATE_NO_WINDOW``, waits, and maps exit ``78`` -> ``0`` and owned exit
``1`` (while ``gateway.pid`` exists) -> ``0``.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import gateway_windows, gateway_windows_launcher
from hermes_cli.gateway_runtime_service_identity import Unverified, _vbs_identity, launcher_spec_identity


def _legacy_vbs(home: Path, python: Path, *, waiting: bool = True) -> str:
    """Legacy pre-GUI-launcher ``.vbs`` template still accepted during in-flight upgrades."""
    tail = (
        [
            f'code = sh.Run("{python} -m hermes_cli.main gateway run", 0, True)',
            "If code = 78 Then code = 0",
            f'If code = 1 And CreateObject("Scripting.FileSystemObject").FileExists("{home}\\gateway.pid") Then code = 0',
            "WScript.Quit code",
        ]
        if waiting
        else [f'sh.Run "{python} -m hermes_cli.main gateway run", 0, False']
    )
    return "\r\n".join([
        "' Hermes Agent Gateway - Messaging Platform Integration",
        "Option Explicit",
        "Dim sh, env, existing_pp, code" if waiting else "Dim sh, env, existing_pp",
        'Set sh = CreateObject("WScript.Shell")',
        'Set env = sh.Environment("PROCESS")',
        f'env.Item("HERMES_HOME") = "{home}"',
        'env.Item("PYTHONIOENCODING") = "utf-8"',
        'env.Item("HERMES_GATEWAY_DETACHED") = "1"',
        'env.Item("HERMES_SUPERVISED_CHILD") = "1"',
        'env.Item("VIRTUAL_ENV") = "C:\\Hermes"',
        'existing_pp = env.Item("PYTHONPATH")',
        'If Len(existing_pp) > 0 Then',
        '  env.Item("PYTHONPATH") = "C:\\Hermes;" & existing_pp',
        'Else',
        '  env.Item("PYTHONPATH") = "C:\\Hermes"',
        'End If',
        f'sh.CurrentDirectory = "{home}"',
        *tail,
        "",
    ])


def _spec(tmp_path, monkeypatch, python):
    monkeypatch.setattr(gateway_windows, "_resolve_detached_python", lambda exe: (str(python), tmp_path / "venv", []))
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    return home, gateway_windows._build_gateway_launcher_spec(str(python), str(tmp_path), str(home), "")


@pytest.mark.platforms("any")
def test_current_spec_and_both_legacy_vbs_generations_verify(tmp_path, monkeypatch):
    """The ownership check accepts the new ``.launcher.json`` spec AND pre-upgrade ``.vbs`` templates."""
    home, raw_spec = _spec(tmp_path, monkeypatch, tmp_path / "python.exe")
    configured, argv, requires = launcher_spec_identity(raw_spec.encode("utf-8"))
    assert configured == str(home) and requires is None
    assert argv[0] == str(tmp_path / "python.exe") and argv[-2:] == ["gateway", "run"]

    for waiting in (True, False):
        vbs = _legacy_vbs(home, tmp_path / "python.exe", waiting=waiting)
        configured, argv = _vbs_identity(vbs)
        assert configured == str(home)
        assert argv[0] == str(tmp_path / "python.exe") and argv[-2:] == ["gateway", "run"]


@pytest.mark.platforms("any")
@pytest.mark.parametrize("edit", [
    lambda s: s.replace("WScript.Quit code", "WScript.Quit 0"),
    lambda s: s.replace("If code = 78 Then code = 0", "If code <> 0 Then code = 0"),
    lambda s: s.replace("gateway.pid", "other.pid"),
    lambda s: s.replace("\r\nWScript.Quit code", ""),
])
def test_an_edited_legacy_exit_mapping_is_not_the_installers(tmp_path, edit):
    home = tmp_path / "home"
    home.mkdir()
    script = _legacy_vbs(home, tmp_path / "python.exe", waiting=True)
    with pytest.raises(ValueError):
        _vbs_identity(edit(script))


@pytest.mark.platforms("any")
@pytest.mark.parametrize("mutate", [
    lambda d: {**d, "version": 2},
    lambda d: {**d, "unexpected": True},
    lambda d: {**d, "env": {**d["env"], "EXTRA": "1"}},
    lambda d: {**d, "env": {**d["env"], "HERMES_HOME": "C:\\other"}},
    lambda d: {**d, "argv": []},
    lambda d: {**d, "pythonpath": "not-a-list"},
])
def test_tampered_launcher_spec_is_rejected(tmp_path, monkeypatch, mutate):
    _home, raw_spec = _spec(tmp_path, monkeypatch, tmp_path / "python.exe")
    with pytest.raises(Unverified):
        launcher_spec_identity(json.dumps(mutate(json.loads(raw_spec))).encode("utf-8"))


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("code, pid_file, expected", [
    (3, False, 3),     # a crash: the task's RestartOnFailure must see it
    (1, False, 1),     # an uncaught error after the gateway removed its own record
    (1, True, 0),      # another gateway owns the profile, or a CLI stop force-killed this one
    (78, False, 0),    # fatal config: restarting every minute would loop
    (0, False, 0),
])
def test_pythonw_waits_for_the_gateway_and_returns_its_mapped_exit(tmp_path, code, pid_file, expected):
    """Real ``pythonw.exe -I gateway_windows_launcher.py`` running over a stub script that exits
    ``code`` after writing a marker: the GUI parent must not return before the stub finished."""
    stub = tmp_path / "stub.py"
    marker = tmp_path / "finished"
    stub.write_text(
        f"import pathlib, sys, time\n"
        f"time.sleep(0.5)\n"
        f"pathlib.Path({str(marker)!r}).write_text('done', encoding='utf-8')\n"
        f"sys.exit({code})\n",
        encoding="utf-8",
    )
    home = tmp_path / "home"
    home.mkdir()
    if pid_file:
        (home / "gateway.pid").write_text("{}", encoding="utf-8")
    spec = tmp_path / "Hermes_Gateway.launcher.json"
    spec.write_text(json.dumps({
        "version": 1,
        "hermes_home": str(home),
        "working_dir": str(tmp_path),
        "env": {"HERMES_HOME": str(home)},
        "pythonpath": [],
        "argv": [sys.executable, str(stub)],
    }), encoding="utf-8")
    pythonw = Path(gateway_windows.gui_python_for(sys.executable))
    assert pythonw.is_file(), f"missing sibling pythonw.exe beside {sys.executable}"
    done = subprocess.run(
        [str(pythonw), "-I", str(Path(gateway_windows_launcher.__file__).resolve()), str(spec)],
        timeout=60, check=False, stdin=subprocess.DEVNULL, capture_output=True,
    )
    assert marker.exists(), "pythonw launcher returned before the gateway exited"
    assert done.returncode == expected
