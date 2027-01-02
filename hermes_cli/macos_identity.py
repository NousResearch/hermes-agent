"""Give background macOS Python processes a real executable name, not just argv[0].

Darwin follows symlinks for the process image. Run an unchanged copy of the
selected Mach-O, using CPython's own macOS launcher protocol to keep the real
sys.executable, venv and import paths. No interpreter is installed or modified.
"""

from __future__ import annotations

import errno
import hashlib
import logging
import os
import plistlib
import re
import struct
import subprocess
import sys
import tempfile
import time
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Literal

from hermes_constants import get_hermes_home, mkdir_under_hermes_home, profile_name_for_home
from hermes_platform.host.facts import os_family

logger = logging.getLogger(__name__)
# A non-relocatable build should not cost every scheduled job a failed
# interpreter startup. Bound both the memory and the retry delay.
_last_failed_probe: tuple[Path, str, float] | None = None


# Direct exec gives us the name, but no running application record. The
# public (deprecated) Process Manager query checks in a background bundle
# without NSApplication, a Dock item or an event loop. Registration follows
# the PID across exec. Keep native state out of the actual job, and don't run
# site hooks twice or let the working directory shadow ctypes.
_CHECK_IN = """\
import os, sys
try:
    import ctypes
    services = ctypes.CDLL('/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices')
    serial = (ctypes.c_uint32 * 2)()
    services.GetCurrentProcess(ctypes.byref(serial))
except (ImportError, OSError, AttributeError):
    pass
os.execve(sys.argv[1], sys.argv[2:], dict(os.environ, __PYVENV_LAUNCHER__=sys.executable))
"""


def background_argv(exe: Path, argv: list[str]) -> list[str]:
    """Run the selected interpreter's original arguments after isolated check-in."""
    return [str(exe), "-I", "-S", "-c", _CHECK_IN, str(exe), *argv]


@lru_cache(maxsize=1)
def _icon() -> bytes:
    # The CLI (including packaged installs) ships a 256px PNG. ICNS type ic08
    # holds exactly that PNG, without needing iconutil or a writable checkout.
    from PIL import Image, ImageDraw

    badge = Image.new("RGBA", (256, 256))
    ImageDraw.Draw(badge).rounded_rectangle((0, 0, 255, 255), radius=52, fill="#ffb854")
    with Image.open(Path(__file__).with_name("assets") / "nous-girl-black.png") as logo:
        badge.alpha_composite(logo.convert("RGBA").resize((224, 224)), (16, 16))
    stream = BytesIO()
    badge.save(stream, format="PNG")
    png = stream.getvalue()
    return struct.pack(">4sI4sI", b"icns", len(png) + 16, b"ic08", len(png) + 8) + png


def _publish(app: Path, image: bytes, lib: Path, icon: bytes, python: str) -> None:
    name = app.stem
    with tempfile.TemporaryDirectory(dir=app.parent) as tmp:
        staged = Path(tmp) / app.name
        contents = staged / "Contents"
        executable = contents / "MacOS" / name
        executable.parent.mkdir(parents=True)
        executable.write_bytes(image)
        executable.chmod(0o700)
        # Expose only the runtime dylib. A link to the entire lib directory
        # makes relocatable CPython treat Contents as its standard library root.
        (contents / "lib").mkdir()
        for dylib in lib.glob("libpython*.dylib"):
            (contents / "lib" / dylib.name).symlink_to(dylib)
        resources = contents / "Resources"
        resources.mkdir()
        (resources / "Hermes.icns").write_bytes(icon)
        (contents / "Info.plist").write_bytes(plistlib.dumps({
            "CFBundleName": name,
            "CFBundleDisplayName": name,
            "CFBundleExecutable": name,
            "CFBundleIdentifier": "ai.hermes." + re.sub(r"[^a-z0-9]+", ".", name.lower()).strip("."),
            "CFBundlePackageType": "APPL",
            "CFBundleIconFile": "Hermes.icns",
            "LSBackgroundOnly": True,
        }))
        # A non-relocatable build, noexec volume or dyld refusal must not
        # strand the gateway. Never run site hooks or a job as a probe.
        subprocess.run(
            [python, "-I", "-S", "-c", "import os, sys; sys.exit(sys.executable != sys.argv[1])", python],
            executable=str(executable), env={"__PYVENV_LAUNCHER__": python},
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            timeout=5, check=True,
        )
        try:
            staged.rename(app)
        except OSError as exc:
            # Another process published the same immutable directory first.
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise


def named_python(role: Literal["gateway", "cron"], home: Path, python: str) -> Path | None:
    """Optional image; always pair it with __PYVENV_LAUNCHER__ set to python."""
    global _last_failed_probe
    if os_family() != "darwin":
        return None
    try:
        profile = profile_name_for_home(home)
        name = "Hermes Gateway" if role == "gateway" else "Hermes Cron"
        if profile and profile != "default":
            name += " (" + re.sub(r"[^A-Za-z0-9._-]", "-", profile) + ")"
        python = os.path.abspath(python)
        source = Path(python).resolve(strict=True)
        # Framework bin/python is itself a stub that execs Python.app.
        base = source.parent.parent
        framework = base / "Resources/Python.app/Contents/MacOS/Python"
        image = (framework if framework.is_file() else source).read_bytes()
        lib = base / "lib"
        icon = _icon()
        # Never retarget a path already handed to a concurrent spawn. The
        # venv is selected afresh at exec, not part of this shared image.
        key = hashlib.sha256(b"dylibs-v1\0" + image + os.fsencode(lib) + icon).hexdigest()[:24]
        root = mkdir_under_hermes_home(home / "macos-apps" / key)
        app = root / f"{name}.app"
        if not app.exists():
            failed = _last_failed_probe
            if failed and failed[:2] == (app, python) and time.monotonic() < failed[2]:
                return None
            try:
                _publish(app, image, lib, icon, python)
            except subprocess.SubprocessError:
                _last_failed_probe = (app, python, time.monotonic() + 60)
                raise
        contents = app / "Contents"
        exe = contents / "MacOS" / name
        if (exe.is_symlink() or not os.access(exe, os.X_OK) or exe.read_bytes() != image
                or (contents / "lib").is_symlink() or (contents / "pyvenv.cfg").exists()):
            return None
        expected = {p.name: p for p in lib.glob("libpython*.dylib")}
        if {p.name: p.readlink() for p in (contents / "lib").iterdir()} != expected:
            return None
        return exe
    except (ImportError, OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        logger.debug("Using original %s interpreter; macOS identity unavailable: %s", role, exc)
        return None


def enter_gateway() -> bool:
    """Name only the actual service/one-off gateway, after its launcher selected Python.

    Leave the JXA responsible process, timestamp wrapper, install launcher and
    their persisted argv untouched. Replace the image in-place, preserving PID,
    process group and bootstrap flags. Never replay a caller's arbitrary -c code.
    """
    if not (os.environ.get("HERMES_SUPERVISED_CHILD") or os.environ.get("HERMES_GATEWAY_DETACHED")):
        return False
    from gateway.status_inline_source import inline_bootstrap_argv

    argv = sys.orig_argv
    entry = inline_bootstrap_argv(argv) or argv
    index = 1
    while index < len(entry) and entry[index] in {"-u", "-I", "-E", "-B", "-s", "-X", "-W"}:
        index += 2 if entry[index] in {"-X", "-W"} else 1
    if entry[index:index + 2] != ["-m", "hermes_cli.main"]:
        return False
    try:
        import psutil
    except ImportError:
        return False

    try:
        # sys.executable deliberately remains Python. Check the kernel image
        # instead, including when a home or its profile changed during exec.
        if Path(psutil.Process().exe()).name.startswith("Hermes Gateway"):
            return True
        python = sys.executable
        exe = named_python("gateway", get_hermes_home(), python)
        if exe is not None:
            os.execve(exe, background_argv(exe, [python, *argv[1:]]), {**os.environ, "__PYVENV_LAUNCHER__": python})
    except (OSError, psutil.Error) as exc:
        logger.debug("Keeping the original gateway interpreter: %s", exc)
    return False
