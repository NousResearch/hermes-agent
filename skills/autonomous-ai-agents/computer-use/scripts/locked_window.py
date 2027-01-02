"""Read one approved, already visible Mac window over an existing SSH connection."""

import argparse
import base64
import io
import json
import os
from pathlib import Path
import plistlib
import re
import subprocess
import sys
import tempfile
import time


def display_ready(state):
    if isinstance(state, list):
        return any(display_ready(item) for item in state)
    if not isinstance(state, dict):
        return False
    power = state.get("IOPowerManagement", {})
    return power.get("CurrentPowerState") == 4 or any(
        display_ready(child) for child in state.get("IORegistryEntryChildren", [])
    )


def capture_preflight():
    state = plistlib.loads(
        subprocess.check_output(
            ["/usr/sbin/ioreg", "-a", "-n", "IODisplayWrangler", "-r", "-d", "1"],
            timeout=4,
        )
    )
    if not display_ready(state):
        raise ValueError("display_asleep_no_wake")
    reports = Path("/Library/Logs/DiagnosticReports")
    if any(
        p.stat().st_mtime > time.time() - 3600 for p in reports.glob("*.gpuRestart")
    ):
        raise ValueError("recent_gpu_failure")
    socket = Path.home() / "Library/Caches/cua-driver/cua-driver.sock"
    if not socket.is_socket():
        raise ValueError("capture_driver_not_running")


def safe_locked_session():
    session = locked_session()
    capture_preflight()
    return session


def session_id(state, uid):
    sessions = [
        s for s in state["IOConsoleUsers"] if s.get("kCGSSessionOnConsoleKey") is True
    ]
    if len(sessions) != 1 or state.get("IOConsoleLocked") is not True:
        raise ValueError("lock_not_confirmed")
    session = sessions[0]
    if (
        session.get("kCGSSessionUserIDKey") != uid
        or session.get("CGSSessionScreenIsLocked") is not True
        or not session.get("CGSSessionUniqueSessionUUID")
    ):
        raise ValueError("lock_not_confirmed")
    return session["CGSSessionUniqueSessionUUID"]


def locked_session():
    state = plistlib.loads(
        subprocess.check_output(
            ["/usr/sbin/ioreg", "-a", "-n", "Root", "-d1"], timeout=4
        )
    )
    return session_id(state, os.getuid())


def driver(tool, **params):
    result = json.loads(
        subprocess.check_output(
            [
                str(Path.home() / ".local/bin/cua-driver"),
                "call",
                tool,
                json.dumps(params),
                "--raw",
                "--socket",
                str(Path.home() / "Library/Caches/cua-driver/cua-driver.sock"),
            ],
            timeout=12,
            stderr=subprocess.DEVNULL,
        )
    )
    if result.get("isError"):
        raise ValueError("driver_refused")
    return result


def capture(app, call, guard, executable=None):
    def target():
        listing = call("list_windows", on_screen_only=True)["structuredContent"][
            "windows"
        ]
        matches = [
            w
            for w in listing
            if w["app_name"] == app
            and w.get("layer") == 0
            and w.get("is_on_screen") is True
        ]
        if len(matches) != 1 or matches[0].get("on_current_space") is not True:
            raise ValueError("need_one_visible_window")
        window = matches[0]
        pid, wid = int(window["pid"]), int(window["window_id"])
        if pid <= 0 or wid <= 0:
            raise ValueError("invalid_target")
        if (
            executable
            and subprocess.check_output(
                ["/bin/ps", "-p", str(pid), "-o", "comm="], text=True, timeout=4
            ).strip()
            != executable
        ):
            raise ValueError("unexpected_app")
        return pid, wid, window["bounds"]

    session = guard()
    before = target()
    result = call("screenshot", window_id=before[1], format="png")
    if target() != before or guard() != session:
        raise ValueError("target_changed")
    images = [item["data"] for item in result["content"] if item["type"] == "image"]
    if len(images) != 1:
        raise ValueError("no_window_image")
    return base64.b64decode(images[0], validate=True)


def fetch(ssh, app, executable, folder):
    from PIL import Image

    if not app or not executable.startswith("/"):
        raise ValueError("invalid_app_config")
    # Only a base64 token crosses the remote shell. Send the same worker on stdin;
    # neither a remote Hermes installation nor a listening service is needed.
    token = base64.b64encode(json.dumps([app, executable]).encode()).decode()
    command = [
        ssh[0],
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ForwardAgent=no",
        "-o",
        "ClearAllForwardings=yes",
        *ssh[1:],
    ]
    result = subprocess.run(
        command + ["/usr/bin/python3 -I - --worker " + token],
        input=Path(__file__).read_bytes(),
        capture_output=True,
        timeout=60,
        check=False,
    )
    if result.returncode:
        reason = result.stderr.decode(errors="replace").strip()
        raise ValueError(
            reason if re.fullmatch("[a-z_]{1,40}", reason) else "remote_capture_failed"
        )
    raw = result.stdout
    if len(raw) > 16_000_000:
        raise ValueError("oversized_image")
    with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
        if image.width * image.height > 20_000_000:
            raise ValueError("oversized_image")
        image.verify()
    with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
        if ("A" in image.getbands() and not image.getchannel("A").getbbox()) or all(
            lo == hi for lo, hi in image.convert("RGB").getextrema()
        ):
            raise ValueError("blank_image")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=folder, prefix="win-", suffix=".png", delete=False
    ) as out:
        out.write(raw)
        return Path(out.name)


def main():
    if sys.argv[1:2] == ["--worker"]:
        app, executable = json.loads(base64.b64decode(sys.argv[2]))
        sys.stdout.buffer.write(capture(app, driver, safe_locked_session, executable))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alias")
    alias = parser.parse_args().alias
    home = Path(os.environ.get("HERMES_HOME", "~/.hermes")).expanduser().resolve()
    config = json.loads((home / "locked-window.json").read_text(encoding="utf-8"))
    if (
        not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]*", config["host"])
        or alias not in config["apps"]
    ):
        raise ValueError("unknown_host_or_app")
    app = config["apps"][alias]
    path = fetch(
        ["ssh", config["host"]],
        app["name"],
        app["executable"],
        home / "cache/locked-windows",
    )
    print(f"MEDIA:{path}")


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        TypeError,
        LookupError,
        ImportError,
        SyntaxError,
        subprocess.SubprocessError,
        plistlib.InvalidFileException,
    ) as exc:
        # Never pass window titles, driver output or transport diagnostics to chat.
        reason = (
            str(exc)
            if type(exc) is ValueError and re.fullmatch("[a-z_]{1,40}", str(exc))
            else "capture_failed"
        )
        sys.exit(reason)
