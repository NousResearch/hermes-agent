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
@pytest.mark.parametrize("home_parts, root_parts", [
    (("Users", "u", "AppData", "Local", "hermes"), ("Users", "u", "AppData", "Local", "hermes")),
    (("hermes", "profiles", "work"), ("hermes",)),
])
def test_update_marker_is_the_profile_tree_root_one(home_parts, root_parts):
    """``update_lock.update_marker_path`` is always the root home's: a profile's chainer looks there."""
    from hermes_cli.gateway_windows_startup import update_marker_for

    home = "C:\\" + "\\".join(home_parts)
    target = home + "\\gateway-service\\Hermes_Gateway_x.vbs"
    assert update_marker_for(target) == "C:\\" + "\\".join(root_parts) + "\\.hermes-update-in-progress"


def _install_entry(tmp_path, monkeypatch, target_body: str) -> tuple[Path, Path]:
    """The production ``_install_startup_entry`` under a temp APPDATA, chaining a stub target."""
    monkeypatch.setenv("APPDATA", str(tmp_path / "AppData" / "Roaming"))
    home = tmp_path / "hermes"
    service_dir = home / "gateway-service"
    service_dir.mkdir(parents=True)
    script_path = service_dir / "Hermes_Gateway.cmd"
    script_path.with_suffix(".vbs").write_text(target_body, encoding="utf-16", newline="")
    return gateway_windows._install_startup_entry(script_path), home


def _stub(runs: Path, first_code: int) -> str:
    """A launcher stand-in: logs each run, quits ``first_code`` the first time and 0 after."""
    q = gateway_windows._quote_vbs_string
    return "\r\n".join([
        'Set fso = CreateObject("Scripting.FileSystemObject")',
        f"seen = fso.FileExists({q(str(runs))})",
        f"Set f = fso.OpenTextFile({q(str(runs))}, 8, True)",
        'f.WriteLine "run"',
        "f.Close",
        f"If seen Then WScript.Quit 0 Else WScript.Quit {first_code}",
    ]) + "\r\n"


def _runs(log: Path) -> list[str]:
    return log.read_text(encoding="ascii").split() if log.exists() else []


def _run_chainer(entry: Path) -> subprocess.CompletedProcess:
    wscript = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "wscript.exe"
    return subprocess.run([str(wscript), "//B", "//Nologo", str(entry)], timeout=90, check=False,
                          stdin=subprocess.DEVNULL, capture_output=True)


@pytest.mark.platforms("windows")
def test_startup_entry_relaunches_a_gateway_that_exits_75(tmp_path, monkeypatch):
    """Real wscript.exe running the installed Startup entry: exit 75 is run again, 0 ends it."""
    runs = tmp_path / "runs.log"
    entry, _home = _install_entry(tmp_path, monkeypatch, _stub(runs, 75))

    done = _run_chainer(entry)

    assert _runs(runs) == ["run", "run"], "exit 75 was not relaunched"
    assert done.returncode == 0


@pytest.mark.platforms("windows")
def test_startup_entry_leaves_a_75_alone_while_an_update_owns_the_install(tmp_path, monkeypatch):
    """``pause-for-update`` drains to 75 too; relaunching then would race the update's swap."""
    runs = tmp_path / "runs.log"
    entry, home = _install_entry(tmp_path, monkeypatch, _stub(runs, 75))
    (home / ".hermes-update-in-progress").write_text("{}", encoding="utf-8")

    done = _run_chainer(entry)

    assert _runs(runs) == ["run"]
    assert done.returncode == 75
