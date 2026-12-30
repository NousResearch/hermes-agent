"""``read_file`` on a folder over a terminal backend (Docker, SSH, the user's own device, ...).

The backend needs only a POSIX shell and ``stat``: GNU and busybox take ``stat -c``, macOS and the
BSDs ``stat -f``. Python is not assumed: a slim container has none, and macOS answers a bare
``python3`` with an installer dialog. Names travel as ``./name/`` because ``/`` is the one character
a file name cannot hold, so spaces, newlines and leading dashes need no quoting rules of their own.
"""

from __future__ import annotations

import shlex

from tools.builtin.files.models import entry_kind, format_directory_listing
from tools.builtin.files.operations import _new_sentinel

_STAT = ("command -v stat >/dev/null || exit 3; [ $# -gt 0 ] || exit 0; "
         "if stat -c %s . >/dev/null 2>&1; then stat -c 'gnu %f %s %y/%n/' \"$@\"; "
         "else stat -f 'bsd %p %z %Sm/%N/' -t '%Y-%m-%d %H:%M' \"$@\"; fi")
_MODE_BASE = {"gnu": 16, "bsd": 8}  # %f is raw hex, %p octal


def _each_entry(folder: str, script: str) -> str:
    """Run ``script`` with the folder's entries as ``./name`` arguments, in ARG_MAX-sized batches.
    A minimal image without ``find`` gets one batch from globs."""
    run = f"sh -c {shlex.quote(script)} sh"
    return (f"( CDPATH= cd {folder} && if command -v find >/dev/null; "
            f"then find . ! -name . -prune -exec {run} {{}} +; "
            f"else shopt -s nullglob; {run} ./* ./.[!.]* ./..?*; fi ) 2>/dev/null")


def _parse_entries(stats: str, links: str, mark: str) -> list[dict]:
    targets = {}
    for record in links.split(mark + "\n")[:-1]:
        name, _, target = record.removeprefix("./").partition("/")
        targets[name] = target.removesuffix("\n")
    items = []
    fields = stats.split("/")
    for meta, name in zip(fields[0::3], fields[2::3]):
        flavor, mode, size, mtime = meta.strip().split(" ", 3)
        kind = entry_kind(int(mode, _MODE_BASE[flavor]))
        item = {"name": name, "type": kind, "size": int(size), "mtime": mtime[:16]}
        if kind == "link":
            item["target"] = targets.get(name, "?")
        items.append(item)
    return items


def remote_directory_listing(file_ops, path: str, *, structured: bool, max_chars: int | None) -> dict | None:
    """The listing ``directory_listing`` gives for a host folder, read through the backend's shell.
    None when ``path`` is not a folder there; ``{"error": ...}`` when it is one that cannot be listed."""
    path = file_ops._expand_path(path)
    folder = file_ops._escape_shell_arg(f"./{path}" if path.startswith("-") else path)
    mark = _new_sentinel("__hermes_link_")
    readlinks = f"for f do [ -L \"$f\" ] && {{ printf %s/ \"$f\"; readlink \"$f\"; echo {mark}; }}; done; :"
    segments, status, _ = file_ops._fenced_read(
        _each_entry(folder, _STAT), _each_entry(folder, readlinks),
        f"[ -d {folder} ] && echo dir && ( CDPATH= cd {folder} && [ -r . ] && pwd -P ) 2>/dev/null")
    if segments is None or not segments[2].startswith("dir\n"):
        return None
    real_path = segments[2].removeprefix("dir\n").removesuffix("\n")
    if not real_path:
        return {"error": f"Cannot list '{path}': permission denied."}
    try:
        items = _parse_entries(segments[0], segments[1], mark)
    except (ValueError, KeyError):
        items = None
    if items is None or (status and not items):
        return {"error": f"Cannot list '{path}': the backend's 'stat' gave no usable answer. "
                         "Use the terminal tool to list it."}
    return format_directory_listing(real_path, items, structured=structured, max_chars=max_chars)
