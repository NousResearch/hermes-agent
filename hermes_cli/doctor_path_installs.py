"""``hermes doctor`` check: every ``hermes`` command on PATH, and which install the first one runs.

A second ``hermes`` earlier on PATH (an old pip install, a stale managed-environment snapshot, another
checkout) makes the command the user types run different code than the install doctor is diagnosing.
Only the first command is run (``--version``), as the user's shell would; the ones it shadows are listed.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from hermes_cli.doctor_report import Finding, check_info, check_ok, check_warn, doctor_check

_VERSION_TIMEOUT_S = 20
# Hermes Desktop's install probe (apps/desktop/electron/backend-probes.ts DEFAULT_PROBE_TIMEOUT_MS) waits this
# long for `hermes --version` (and retries once) before it stops trusting that command.
_DESKTOP_PROBE_TIMEOUT_S = 15.0
_SLOW_NOTE_S = 3.0


def _path_commands() -> list[Path]:
    """Every ``hermes`` on the terminal's PATH in lookup order, deduplicated by resolved target."""
    from hermes_platform.resolver import LookupContext, locate_all_commands
    from pm.environments import inherited_path  # startup put Hermes's own command dirs first on PATH itself

    first_at: dict[Path, Path] = {}
    for hit in locate_all_commands("hermes", LookupContext(path=inherited_path())):
        first_at.setdefault(Path(hit).resolve(), Path(hit))
    return list(first_at.values())


def _version_of(command: Path) -> tuple[str, Path | None, bool]:
    """(version label, install directory, answered) of ``<command> --version``; the label explains a failure."""
    from pm.environments import inherited_path

    # As a terminal runs it: with this process's PYTHONPATH an old pip install would import THIS checkout.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"PATH": inherited_path()}
    try:
        proc = subprocess.run(
            [str(command), "--version"], stdin=subprocess.DEVNULL, capture_output=True, env=env,
            encoding="utf-8", errors="replace", timeout=_VERSION_TIMEOUT_S, check=False,
        )
    except subprocess.TimeoutExpired:
        return f"(no answer to --version within {_VERSION_TIMEOUT_S} s)", None, False
    except OSError as exc:
        return f"(could not run: {exc})", None, False
    lines = proc.stdout.splitlines()
    label = next((line.strip() for line in lines if line.startswith("Hermes Agent")), "")
    if proc.returncode or not label:
        tail = (proc.stderr.strip().splitlines() or [f"exit code {proc.returncode}"])[-1]
        return f"(--version failed: {tail})", None, False
    # Releases before July 2026 print "Project:".
    install = next((line.split(":", 1)[1].strip() for line in lines
                    if line.startswith(("Install directory:", "Project:"))), "")
    return label, Path(install).resolve() if install else None, True


@doctor_check()
def _check_path_installs(should_fix: bool, f: Finding) -> None:
    """List every ``hermes`` on PATH; warn when the one that wins lookup is not this install."""
    from hermes_cli.doctor import PROJECT_ROOT

    if sys.platform == "win32":
        return
    commands = _path_commands()
    if not commands:
        return check_warn("No hermes command on PATH")
    first, *shadowed = commands
    started = time.monotonic()
    label, install, answered = _version_of(first)
    seconds = time.monotonic() - started
    if answered and seconds >= _SLOW_NOTE_S:
        label = f"{label} (answered in {seconds:.1f} s)"
    slow = seconds >= _DESKTOP_PROBE_TIMEOUT_S
    if slow:
        check_warn(f"{first} --version took {seconds:.1f} s",
                   f"slower than Hermes Desktop's {_DESKTOP_PROBE_TIMEOUT_S:.0f} s install probe "
                   "(HERMES_PROBE_TIMEOUT_MS raises it)")
    ours = Path(PROJECT_ROOT).resolve()
    if install == ours:
        check_ok(f"{first}  {label}", f"→ {install}")
    elif install is not None:
        check_warn(f"{first}  {label}", f"→ {install} (runs first on PATH, but is not this install: {ours})")
        f.manual_issues.append(f"`hermes` on PATH runs {install}, not {ours}: remove the other install or put "
                               f"this install's command earlier on PATH")
    else:  # it never named its install, so it may well be this one
        check_warn(f"{first}  {label}", "(runs first on PATH; which install it belongs to is unknown)")
        if not answered and not slow:
            f.manual_issues.append(f"`hermes` on PATH runs {first}, which fails `--version`: repair or remove it")
    for command in shadowed:
        target = command.resolve()
        check_info(f"also on PATH (shadowed): {command}" + (f" → {target}" if target != command else ""))
