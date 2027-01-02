"""Windows' own tools run even when a same-named program is found first, or PATH lost their folder."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.platforms("windows")

_SWITCH = "NoDefaultCurrentDirectoryInExePath"
# Appends its own name to ran.txt in the cwd, so a planted copy that ran is visible afterwards.
_IMPOSTOR = (
    "public static class P { public static int Main(string[] a) {"
    " System.IO.File.AppendAllText(\"ran.txt\", System.AppDomain.CurrentDomain.FriendlyName + \"\\n\");"
    " return 0; } }"
)


@pytest.mark.parametrize("cwd_search", [False, True], ids=["folder-on-PATH", "cwd-search-on"])
def test_planted_copies_never_run(tmp_path, monkeypatch, cwd_search):
    from gateway.status import _get_process_start_time, terminate_pid
    from hermes_cli.clipboard import write_clipboard_text

    repo = tmp_path / "repo"
    repo.mkdir()
    powershell = Path(os.environ["SystemRoot"]) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    impostor = tmp_path / "impostor.exe"
    subprocess.run(
        [str(powershell), "-NoProfile", "-Command",
         f"Add-Type -TypeDefinition '{_IMPOSTOR}' -OutputAssembly '{impostor}' -OutputType ConsoleApplication"],
        check=True, stdin=subprocess.DEVNULL, timeout=120,
    )
    for name in ("powershell.exe", "taskkill.exe"):
        shutil.copy(impostor, repo / name)
    monkeypatch.chdir(repo)
    if cwd_search:  # a process that never ran hermes_bootstrap
        monkeypatch.delenv(_SWITCH, raising=False)
    else:
        monkeypatch.setenv(_SWITCH, "1")
        monkeypatch.setenv("PATH", f"{repo}{os.pathsep}{os.environ['PATH']}")

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], stdin=subprocess.DEVNULL)
    try:
        copied = write_clipboard_text("hermes")
        terminate_pid(child.pid, force=True, expected_start_time=_get_process_start_time(child.pid))
        ran = repo / "ran.txt"
        assert not ran.exists(), f"planted copies ran: {ran.read_text(encoding='utf-8-sig').split()}"
        assert copied, "the real PowerShell did not set the clipboard"
        child.wait(timeout=30)  # the real taskkill ended it
    finally:
        child.kill()


def test_powershell_is_found_when_path_lost_its_folder(monkeypatch):
    from hermes_cli import clipboard

    monkeypatch.setattr(clipboard, "_ps_exe", False)
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent))
    assert clipboard._get_ps_exe()
