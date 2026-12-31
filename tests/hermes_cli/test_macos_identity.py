"""Exercise the actual macOS image, not just a plist or a cosmetic argv[0]."""

import json
import os
import plistlib
import subprocess
import sys
import venv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil
import pytest

from hermes_cli import macos_identity


@pytest.mark.platforms("not macos")
def test_other_hosts_keep_the_selected_python(tmp_path):
    assert macos_identity.named_python("cron", tmp_path, sys.executable) is None
    assert not list(tmp_path.iterdir())


@pytest.mark.platforms("macos")
def test_concurrent_first_launch_and_switch_to_base_python(tmp_path):
    # The same base image can back both a venv and an unrelated bare Python.
    # A cached pyvenv.cfg would silently inject packages from the former.
    def launch(python):
        exe = macos_identity.named_python("cron", tmp_path, python)
        assert exe is not None
        probe = "import json, sys, ssl; print(json.dumps([sys.executable, sys.prefix, sys.base_prefix, sys.path]))"
        expected = subprocess.check_output([python, "-I", "-c", probe], timeout=15)
        actual = subprocess.check_output([exe, "-I", "-c", probe], timeout=15,
                                         env={**os.environ, "__PYVENV_LAUNCHER__": python})
        assert json.loads(actual) == json.loads(expected)
        return exe

    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = list(pool.map(launch, [sys.executable] * 6))
    assert len(set(paths)) == 1
    launch(sys._base_executable)
    launch(sys.executable)


@pytest.fixture
def gateway_probe(tmp_path, monkeypatch):
    """Record native image and PID at Python startup without running a gateway or installing a job."""
    from pm.environments import site_packages

    home = tmp_path / "home with spaces" / "profiles" / "work"
    home.mkdir(parents=True)
    (home / "SOUL.md").touch()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(home))
    prefix = tmp_path / "probe-venv"
    venv.EnvBuilder(symlinks=True).create(prefix)
    report = tmp_path / "boots.jsonl"
    # -I ignores PYTHONPATH. A private .pth lets the selected interpreter
    # report both sides of exec and import the test environment's packages.
    (site_packages(prefix) / "probe.pth").write_text(
        f"{Path(psutil.__file__).parents[1]}\n"
        "import json, os, sys, psutil; "
        f"f = open({str(report)!r}, 'a', encoding='utf-8'); "
        "print(json.dumps([os.getpid(), psutil.Process().exe(), sys.executable, "
        "os.getenv('XPC_SERVICE_NAME'), os.getenv('__PYVENV_LAUNCHER__')]), file=f); f.close()\n",
        encoding="utf-8",
    )
    return home, prefix / "bin/python", report


def _check_gateway(report, python):
    records = [json.loads(row) for row in report.read_text(encoding="utf-8").splitlines()]
    named = [row for row in records if Path(row[1]).name == "Hermes Gateway (work)"]
    # CPython may process a venv .pth twice during the same startup.
    assert len({tuple(row) for row in named}) == 1, records
    pid, path, selected, xpc, leaked = named[0]
    assert selected == str(python) and leaked is None
    assert any(row[0] == pid and row[1] != path for row in records)  # same PID across the handoff
    contents = Path(path).parents[1]
    info = plistlib.loads((contents / "Info.plist").read_bytes())
    assert info["CFBundleDisplayName"] == info["CFBundleExecutable"] == Path(path).name
    assert info["LSBackgroundOnly"] is True
    from io import BytesIO

    from PIL import Image

    icon = (contents / "Resources" / info["CFBundleIconFile"]).read_bytes()
    assert icon.startswith(b"icns")
    with Image.open(BytesIO(icon)) as image:
        # The black silhouette alone disappears against dark system rows.
        small = image.convert("RGBA").resize((16, 16))
        for shade in (27, 255):
            row = Image.new("RGBA", small.size, (shade, shade, shade, 255))
            row.alpha_composite(small)
            lo, hi = row.convert("L").getextrema()
            assert hi - lo > 80
    return xpc


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("install", ["external", "managed", "sealed"])
def test_native_supervised_gateway_keeps_install_launcher_and_lan_wrapper(
    gateway_probe, tmp_path, monkeypatch, install,
):
    from hermes_cli import _launchers, gateway, gateway_launchd
    from hermes_cli.gateway_runtime_service_identity import verify_launchd_plist
    from scripts.build.launchers import posix_launcher

    home, python, report = gateway_probe
    repo = Path(gateway.__file__).resolve().parents[1]
    root = tmp_path / "install" if install != "external" else repo
    monkeypatch.setattr(gateway, "PROJECT_ROOT", root)
    monkeypatch.setattr(gateway, "get_python_path", lambda: str(python))
    monkeypatch.setattr(_launchers, "resolve_store_python", lambda *a, **k: None if install == "external" else python)
    launcher = python
    if install == "managed":
        bindir = root / ".hermes/bin"
        bindir.mkdir(parents=True)
        launcher = bindir / "hermes"
        _launchers._mint_shell_launcher("hermes", bindir, python, _launchers._launcher_script("hermes", repo, None))
    elif install == "sealed":
        launcher = root / "bin/hermes"
        launcher.parent.mkdir(parents=True)
        launcher.write_text(posix_launcher(
            "hermes", "hermes_cli.main:main", python=str(python), repo=str(repo),
            site=str(Path(psutil.__file__).parents[1]), target="darwin-arm64"), encoding="utf-8")
        launcher.chmod(0o700)
        monkeypatch.setattr(_launchers, "sealed_service_launcher", lambda root: launcher)

    definition = plistlib.loads(gateway.generate_launchd_plist().encode())
    verify_launchd_plist(definition, definition["Label"], home)
    stdout, stderr = home / "logs/gateway.log", home / "logs/gateway.error.log"
    command = gateway_launchd._timestamped_stderr_gateway_command(stderr, external_supervisor=True)
    assert command[0] == command[command.index("--") + 1] == str(launcher)
    assert command[-1] == "--external-supervisor" and "--replace" not in command
    assert definition["ProgramArguments"] == gateway_launchd.launchd_program_arguments(command, stdout, stderr)
    # The only change for execution: opt out of starting the daemon via argparse's --help.
    wrapped = gateway_launchd.launchd_program_arguments([*command, "--help"], stdout, stderr)
    assert wrapped[0] == "/usr/bin/osascript"
    result = subprocess.run(wrapped, env={**os.environ, **definition["EnvironmentVariables"]},
                            timeout=30, check=False)
    assert result.returncode == 0, stderr.read_text(encoding="utf-8")
    assert "usage:" in stdout.read_text(encoding="utf-8")
    _check_gateway(report, python)


@pytest.mark.platforms("macos")
def test_one_off_gateway_runs_unsupervised_inside_osascript(gateway_probe, monkeypatch):
    from hermes_cli import gateway_launchd_runtime as runtime

    home, python, report = gateway_probe
    log = home / "stdio.log"
    definition = {}

    def capture(*args, timeout):
        if args[0] == "bootstrap":
            definition.update(plistlib.loads(Path(args[2]).read_bytes()))
        return subprocess.CompletedProcess(args, 0, stdout="")

    monkeypatch.setattr(runtime, "_launchctl", capture)
    env = {"HOME": str(home.parent.parent), "HERMES_HOME": str(home), "HERMES_DISABLE_LAZY_INSTALLS": "1"}
    repo = Path(runtime.__file__).resolve().parents[1]
    job = runtime.start_gateway_job([str(python), "-u", "-m", "hermes_cli.main", "gateway", "run", "--help"],
                                    env=env, cwd=repo, log_path=log)
    assert job is not None and not list(home.glob(".*.plist"))
    assert definition["ProgramArguments"][0] == "/usr/bin/osascript"
    assert "KeepAlive" not in definition and "HERMES_SUPERVISED_CHILD" not in definition["EnvironmentVariables"]
    result = subprocess.run(definition["ProgramArguments"], env=definition["EnvironmentVariables"],
                            cwd=definition["WorkingDirectory"], timeout=30, check=False)
    assert result.returncode == 0, log.read_text(encoding="utf-8")
    assert _check_gateway(report, python) == "0"
