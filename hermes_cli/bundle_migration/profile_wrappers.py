"""Repoint generated named-profile CLI wrappers off a source checkout during an accepted switch.

``hermes profile create`` writes ``~/.local/bin/<alias>`` as the exact two-line script
``#!/bin/sh`` / ``exec <hermes> -p <profile> "$@"`` with ``<hermes>`` frozen to whatever
``hermes`` resolved to at the time. That can be a checkout launcher or the stable shim
itself. If the switch removed that shim, restore the link without rewriting its aliases.

Only a wrapper that has a valid alias filename, is byte-for-byte what Hermes generates, is a
regular file (never a symlink), names an existing profile, and execs the inspected checkout's
own ``hermes`` launcher (``.hermes/bin``, ``venv/bin`` or ``.venv/bin`` directly under the
source root) is touched. It is rewritten (atomically, in place) to exec the stable per-user
``~/.local/bin/hermes`` command that Desktop keeps pointed at the current bundle across
upgrades, never a version-pinned payload path. That happens only when ``~/.local/bin/hermes``
already is a bundled ``agent-payload/bin/hermes`` link, or is absent and gets linked to the
running bundle's launcher here (the shape Desktop manages). A custom script or a link to any
other install is never replaced, and the wrappers then stay as they are. Edited scripts,
comments, symlinks, other checkouts, nested worktrees, backup copies and removed aliases are
left alone.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import secrets
import shlex
import stat

from hermes_cli.bundle_migration._paths import _norm_path_key, _profile_homes
from hermes_constants import PROFILE_ID_RE

_WRAPPER_RE = re.compile(r'#!/bin/sh\nexec (?P<exe>[^\n]+) -p (?P<profile>[a-z0-9][a-z0-9_-]{0,63}) "\$@"\n')
_READ_LIMIT = 4096
# The checkout launcher layouts a source install exposes as ``hermes`` (see launchers.py).
_SOURCE_LAUNCHERS = ((".hermes", "bin", "hermes"), ("venv", "bin", "hermes"), (".venv", "bin", "hermes"))


def _render(exe: str, profile: str) -> str:
    return f'#!/bin/sh\nexec {shlex.quote(exe)} -p {profile} "$@"\n'


def _parse_generated(text: str) -> tuple[str, str] | None:
    """``(exe, profile)`` when *text* is exactly a Hermes-generated POSIX wrapper, else ``None``."""
    match = _WRAPPER_RE.fullmatch(text)
    if not match:
        return None
    try:
        tokens = shlex.split(match["exe"])
    except ValueError:
        return None
    if len(tokens) != 1:
        return None
    exe, profile = tokens[0], match["profile"]
    return (exe, profile) if _render(exe, profile) == text else None


def _inside(path: Path, root: Path) -> bool:
    """*path* is *root* or under it, lexically or once symlinks are resolved."""
    pairs = (
        (os.path.normcase(os.path.abspath(path)), os.path.normcase(os.path.abspath(root))),
        (_norm_path_key(path), _norm_path_key(root)),
    )
    return any(key == root_key or key.startswith(root_key.rstrip(os.sep) + os.sep) for key, root_key in pairs)


def _owned_wrapper(
    path: Path, source_root: Path, profiles: set[str], target: Path, target_removed: bool
) -> tuple[str, str] | None:
    """``(text, profile)`` for an alias whose launcher this switch needs to repair."""
    try:
        st = os.lstat(path)
        if not stat.S_ISREG(st.st_mode) or st.st_size > _READ_LIMIT:
            return None
        text = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    parsed = _parse_generated(text)
    if parsed is None:
        return None
    exe, profile = parsed
    exe_path = Path(exe)
    if profile not in profiles or not exe_path.is_absolute() or exe_path.name != "hermes":
        return None
    # Check the shim before resolving symlinks: an unremoved shim can still point into source.
    if exe_path == target:
        return (text, profile) if target_removed else None
    if not _is_source_launcher(exe_path, source_root):
        return None
    return text, profile


def _is_source_launcher(exe: Path, source_root: Path) -> bool:
    """*exe* is exactly one of the source root's own launchers, never one in a nested worktree."""
    for parts in _SOURCE_LAUNCHERS:
        launcher = source_root.joinpath(*parts)
        if os.path.normcase(os.path.abspath(exe)) == os.path.normcase(os.path.abspath(launcher)):
            return True
        if _norm_path_key(exe) == _norm_path_key(launcher):
            return True
    return False


def _payload_launcher_shape(path: Path, name: str = "hermes") -> bool:
    """*path* has the absolute ``.../agent-payload/bin/<name>`` shape Desktop links and relinks."""
    return (
        path.is_absolute()
        and path.name == name
        and path.parent.name == "bin"
        and path.parent.parent.name == "agent-payload"
    )


def bundled_hermes_command() -> Path | None:
    """The running bundled payload's executable ``hermes`` launcher, or ``None``."""
    try:
        from hermes_cli._startup_fast import project_root_str
        from pm.environments import payload_command_dir

        command_dir = payload_command_dir(Path(project_root_str()))
    except (ImportError, RuntimeError, ValueError, OSError):
        return None
    if command_dir is None:
        return None
    command = command_dir / "hermes"
    return command if command.is_file() and os.access(command, os.X_OK) else None


def stable_cli_command() -> Path:
    """The per-user command Desktop relinks to the current bundle on every upgrade."""
    return Path.home() / ".local" / "bin" / "hermes"


def _usable_stable_command(target: Path, bundled_cli: Path, source_root: Path) -> str | None:
    """Make sure *target* launches a bundled ``hermes``; return why not, else ``None``.

    An existing bundled ``agent-payload/bin/hermes`` link is used as is. An absent *target* is
    linked to *bundled_cli* (exactly the link Desktop provisions, and only when absent: the
    symlink call fails rather than overwrite anything that appeared meanwhile). Anything else,
    such as a custom script or a link to another install, is the user's and is kept.
    """
    def launches_bundle() -> bool:
        try:
            destination = Path(os.readlink(target))
            resolved = target.resolve(strict=True)
        except (OSError, RuntimeError):
            return False
        return (
            _payload_launcher_shape(destination)
            and os.access(resolved, os.X_OK)
            and not _inside(resolved, source_root)
        )

    if os.path.lexists(target):
        if launches_bundle():
            return None
        return f"{target} does not launch the bundled hermes"
    if not _payload_launcher_shape(bundled_cli) or _inside(bundled_cli, source_root):
        return f"{bundled_cli} is not a bundled hermes launcher"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(bundled_cli, target)
    except OSError as exc:
        return f"could not link {target} to {bundled_cli}: {exc}"
    return None if launches_bundle() else f"{target} does not launch the bundled hermes"


def _replace_atomically(path: Path, expected: str, new_text: str) -> str | None:
    """Swap *path* for *new_text* only if it still holds *expected*; return an error text on failure."""
    staged = path.with_name(f".{path.name}.hermes-repoint-{os.getpid()}-{secrets.token_hex(4)}")
    try:
        mode = stat.S_IMODE(os.lstat(path).st_mode)
        fd = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(new_text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(staged, mode)
        st = os.lstat(path)
        if not stat.S_ISREG(st.st_mode) or path.read_bytes().decode("utf-8") != expected:
            return f"Profile wrapper {path} changed during the switch; left it as is"
        os.replace(staged, path)
        return None
    except (OSError, UnicodeDecodeError) as exc:
        return f"Could not repoint profile wrapper {path}: {exc}; left it unchanged"
    finally:
        if staged.exists() or staged.is_symlink():
            try:
                staged.unlink()
            except OSError:
                pass


def repoint_source_profile_wrappers(
    *,
    source_root: Path,
    hermes_home: Path,
    bundled_cli: Path | None,
    warnings: list[str],
    wrapper_dir: Path | None = None,
    stable_command: Path | None = None,
    removed_shims: list[str] | None = None,
) -> list[str]:
    """Rewrite owned profile wrappers to exec the stable CLI; return the paths rewritten.

    ``bundled_cli`` is the running bundle's ``hermes`` launcher; without it nothing is rewritten.
    The stable command must already be a bundled payload link or be absent (then it is linked to
    ``bundled_cli``); otherwise the wrappers are kept as they are.
    """
    bin_dir = wrapper_dir or (Path.home() / ".local" / "bin")
    target = stable_command or stable_cli_command()
    profiles = {name for name, _ in _profile_homes(hermes_home) if name != "default"}
    if not profiles or not bin_dir.is_dir():
        return []
    try:
        entries = sorted(bin_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return []
    target_removed = str(target) in (removed_shims or ())
    candidates = [
        (entry, owned) for entry in entries
        if PROFILE_ID_RE.match(entry.name)
        and (owned := _owned_wrapper(entry, source_root, profiles, target, target_removed))
    ]
    if not candidates:
        return []
    if bundled_cli is None:
        warnings.append(
            "Kept profile wrapper(s) "
            + ", ".join(str(e) for e, _ in candidates)
            + " unchanged: no bundled hermes command is available to point them at."
        )
        return []
    problem = _usable_stable_command(target, bundled_cli, source_root)
    if problem:
        warnings.append(
            "Kept profile wrapper(s) "
            + ", ".join(str(e) for e, _ in candidates)
            + f" unchanged: {problem}."
        )
        return []
    rewritten: list[str] = []
    for entry, (text, profile) in candidates:
        replacement = _render(str(target), profile)
        if text == replacement:
            continue
        error = _replace_atomically(entry, text, replacement)
        if error:
            warnings.append(error)
        else:
            rewritten.append(str(entry))
    return rewritten
