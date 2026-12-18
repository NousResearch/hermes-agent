"""The Startup-folder login item relaunches a gateway that exits 75 (#156780).

The Scheduled Task fallback writes a Startup-folder ``.vbs`` that chained the home's launcher once and
returned. Nothing then restarted a gateway that exited 75 (loop-liveness watchdog, lost host lock), so
it stayed down until the next logon. The chainer now waits and relaunches 75, rate-limited, and leaves
a 75 alone while an update owns the install (the update relaunches the gateway after its swap).
"""

import os
import subprocess
from pathlib import Path

import pytest

from hermes_cli import gateway_windows


@pytest.mark.platforms("any")
@pytest.mark.parametrize("profile", [None, "work"])
def test_update_marker_is_the_one_the_updater_writes(tmp_path, monkeypatch, profile):
    """The chainer watches ``update_lock.update_marker_path`` of its home: the root home's, also
    for a profile home."""
    from hermes_cli import update_lock
    from hermes_cli.gateway_windows_startup import update_marker_for

    root = tmp_path / "hermes"
    root.mkdir()
    (root / "config.yaml").write_text("{}", encoding="utf-8")
    home = root / "profiles" / profile if profile else root
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))

    marker = update_marker_for(home / "gateway-service" / "Hermes_Gateway.vbs")

    assert marker == str(update_lock.update_marker_path()) == str(root / ".hermes-update-in-progress")


def _install_entry(tmp_path, monkeypatch, target_body: str) -> tuple[Path, Path]:
    """The production ``_install_startup_entry`` under a temp APPDATA, chaining a stub target."""
    monkeypatch.setenv("APPDATA", str(tmp_path / "AppData" / "Roaming"))
    home = tmp_path / "hermes"
    service_dir = home / "gateway-service"
    service_dir.mkdir(parents=True)
    script_path = service_dir / "Hermes_Gateway.cmd"
    script_path.with_suffix(".vbs").write_text(target_body, encoding="utf-16", newline="")
    return gateway_windows._install_startup_entry(script_path), home


def _stub(runs: Path, exits_75: int) -> str:
    """A launcher stand-in: logs each run, quits 75 for the first ``exits_75`` runs and 0 after."""
    q = gateway_windows._quote_vbs_string
    return "\r\n".join([
        'Set fso = CreateObject("Scripting.FileSystemObject")',
        "n = 0",
        f"If fso.FileExists({q(str(runs))}) Then",
        f"  Set r = fso.OpenTextFile({q(str(runs))}, 1)",
        "  Do Until r.AtEndOfStream",
        "    r.ReadLine",
        "    n = n + 1",
        "  Loop",
        "  r.Close",
        "End If",
        f"Set f = fso.OpenTextFile({q(str(runs))}, 8, True)",
        'f.WriteLine "run"',
        "f.Close",
        f"If n < {exits_75} Then WScript.Quit 75 Else WScript.Quit 0",
    ]) + "\r\n"


def _runs(log: Path) -> list[str]:
    return log.read_text(encoding="ascii").split() if log.exists() else []


def _run_chainer(entry: Path) -> subprocess.CompletedProcess:
    wscript = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "wscript.exe"
    return subprocess.run([str(wscript), "//B", "//Nologo", str(entry)], timeout=90, check=False,
                          stdin=subprocess.DEVNULL, capture_output=True)


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("exits_75, runs_expected, code", [
    (1, 2, 0),    # one restart request: relaunched once, then a clean exit ends it
    (99, 6, 75),  # failing every start: the first run plus 5 relaunches, then it gives up
])
def test_startup_entry_relaunches_a_gateway_that_exits_75(tmp_path, monkeypatch, exits_75, runs_expected, code):
    """Real wscript.exe running the installed Startup entry: exit 75 is run again, at most 5 times."""
    from hermes_cli import gateway_windows_startup

    monkeypatch.setattr(gateway_windows_startup, "RESTART_DELAY_MS", 200, raising=False)
    runs = tmp_path / "runs.log"
    entry, _home = _install_entry(tmp_path, monkeypatch, _stub(runs, exits_75))

    done = _run_chainer(entry)

    assert _runs(runs) == ["run"] * runs_expected, "exit 75 was not relaunched as bounded"
    assert done.returncode == code


@pytest.mark.platforms("windows")
def test_startup_entry_leaves_a_75_alone_while_an_update_owns_the_install(tmp_path, monkeypatch):
    """``pause-for-update`` drains to 75 too; relaunching then would race the update's swap."""
    runs = tmp_path / "runs.log"
    entry, home = _install_entry(tmp_path, monkeypatch, _stub(runs, 1))
    (home / ".hermes-update-in-progress").write_text("{}", encoding="utf-8")

    done = _run_chainer(entry)

    assert _runs(runs) == ["run"]
    assert done.returncode == 75
