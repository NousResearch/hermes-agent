"""Windows facts and changes for ``hermes gateway migrate --backends``: find the old backend, name what
starts it, move it to the gateway (apply, rollback, ``--restore``), and the steps that move it by hand.

Hermes never starts ``hermes dashboard`` / ``hermes serve`` at sign-in itself, so a Windows user who
keeps one running made a Task Scheduler task (``At log on``) or put a shortcut/script in the Startup
folder. The process scan has to work without ``wmic`` (Windows 11 24H2 and later ship without it):
psutil reads the same command lines. The ``hermes.exe`` launcher runs the real backend as a child with
the same arguments; only the child (the one that listens) is the backend.

The engine drives the three shapes the scan names (:func:`drive_kind`): a Task Scheduler task is ended
and disabled (rollback enables and runs it), a Startup-folder entry is moved into the home's
``backend_migration`` folder after its process is stopped (Explorer opens any file left in the Startup
folder, even a renamed one; rollback moves it back and starts the backend again), and a hand-started
process is stopped (rollback starts it again from its recorded command line). Whatever cannot be done
as the signed-in user, unelevated, stays printed steps (exit 6): an unidentified supervisor (the
``wmic`` scan names none), a backend in another Windows session or elevated, a run that is itself
elevated or in session 0, a task this user may not change, several matching Startup entries.
:func:`manual_steps` prints one command per line that runs as typed in PowerShell or Command Prompt.

The gateway side never rewrites a gateway task that is already registered (an old ``.cmd`` task, or one
an administrator registered, which this user could not put back): it starts the gateway process itself,
as ``hermes gateway start`` does after its task check. Only a home with no gateway autostart gets one,
the Startup-folder login item ``hermes gateway install`` writes without administrator rights.
"""

from __future__ import annotations

import contextlib
import html
import functools
import logging
import os
import re
import subprocess
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_TASK_NS = "{http://schemas.microsoft.com/windows/2004/02/mit/task}"
_TASK_HEADER = re.compile(r"<!--\s*(\\[^>]*?)\s*-->")
_XML_DECL = re.compile(r"<\?xml[^>]*\?>")
_TASKS_OPEN = re.compile(r"[\s\ufeff]*(?:<\?xml[^>]*\?>\s*)?<Tasks\b[^>]*?(/?)>")  # the dump's wrapper, when it has one
_CUT_SHORT = "(the task list is cut short)"  # stands in *unread* for the tasks a cut dump does not show
_STARTUP_SUFFIXES = (".lnk", ".cmd", ".bat", ".vbs", ".ps1")


@functools.lru_cache(maxsize=1)
def wmic_missing() -> bool:
    """True on a Windows without ``wmic`` (11 24H2 and later), the only place this module's scan and
    ownership readers are used; where wmic works the report stays exactly main's."""
    from hermes_platform.resolver import locate_command
    return not locate_command("wmic").command


def process_rows() -> list[tuple[int, str]]:
    """``(pid, command line)`` of every process this user can read, via psutil."""
    import psutil
    rows: list[tuple[int, str]] = []
    for proc in psutil.process_iter(["pid", "cmdline"]):
        with contextlib.suppress(Exception):
            argv = proc.info.get("cmdline") or []
            if argv:
                rows.append((int(proc.info["pid"]), subprocess.list2cmdline(argv)))
    return rows


def hidden_listeners(roots: list[str], own_roots: Optional[list[str]] = None) -> list[dict]:
    """``{"pid", "exe", "host", "port", "session"}`` for each listening process whose command line this user
    cannot read (it runs as administrator or in another session, so the scan above never lists it) and whose
    program file is inside one of *roots* (the Hermes install). Such a process may be an old backend: the plan
    names it instead of reporting nothing to migrate."""
    import psutil
    found: dict[int, dict] = {}
    try:
        conns = psutil.net_connections(kind="tcp")
    except (psutil.Error, OSError):
        return []
    import ntpath
    norm = [ntpath.normcase(ntpath.normpath(r)) + "\\" for r in roots if r]
    own = [ntpath.normcase(ntpath.normpath(r)) + "\\" for r in (own_roots or []) if r]
    for c in conns:
        if c.status != psutil.CONN_LISTEN or not c.pid or c.pid in found or not c.laddr:
            continue
        try:
            proc = psutil.Process(c.pid)
        except psutil.Error:
            continue
        try:
            proc.cmdline()
            continue  # readable: the scan saw it
        except psutil.AccessDenied:
            pass
        except psutil.Error:
            continue
        exe = ""
        with contextlib.suppress(psutil.Error, OSError):
            exe = proc.exe() or ""
        if not exe or not any(ntpath.normcase(exe).startswith(r) for r in norm):
            continue
        # Hermes only when its program is under this installation's own root, not merely the shared Python.
        hermes = any(ntpath.normcase(exe).startswith(r) for r in own)
        found[c.pid] = {"pid": c.pid, "exe": exe, "host": c.laddr.ip, "port": c.laddr.port,
                        "session": _session_of(c.pid), "hermes": hermes}
    return sorted(found.values(), key=lambda d: (d["port"], d["pid"]))


def hidden_listener_blocker(rows: list[dict]) -> Optional[str]:
    if not rows:
        return None
    r = rows[0]
    where = f"{r['host']}:{r['port']}"
    session = "an unreadable Windows session" if r["session"] is None else f"Windows session {r['session']}"
    if r.get("hermes"):
        return (f"A Hermes process (pid {r['pid']}, {r['exe']}, {session}) listens on {where}, but "
                f"this user cannot read its command line: it runs as administrator or in another session, so the "
                f"move cannot tell what it is or stop it. If it is this home's old dashboard or serve, stop it from "
                f"an administrator window (taskkill /PID {r['pid']} /T /F), start it again from the signed-in "
                f"desktop without administrator rights, and re-run. Nothing changed.")
    return (f"An unidentified process (pid {r['pid']}, {r['exe']}, {session}) listens on {where}. It runs the "
            f"Python that Hermes uses, but this user cannot read its command line (it runs as administrator or in "
            f"another session), so the move cannot tell whether it is this home's old dashboard or serve. Find "
            f"out what it is from an administrator window; if it is the old backend, stop it there, start it "
            f"again from the signed-in desktop without administrator rights, and re-run. Nothing changed.")


def _ppid(pid: int) -> Optional[int]:
    import psutil
    with contextlib.suppress(Exception):
        return psutil.Process(pid).ppid()
    return None


def drop_launchers(rows: list[tuple[int, str]], ppid_of=_ppid) -> list[tuple[int, str]]:
    """*rows* without a backend whose own child is a backend too (the ``hermes.exe`` launcher)."""
    pids = {pid for pid, _ in rows}
    parents = {ppid_of(pid) for pid in pids} & pids
    return [(pid, cmd) for pid, cmd in rows if pid not in parents]


def argv_of(pid: int) -> Optional[list[str]]:
    import psutil
    with contextlib.suppress(Exception):
        return list(psutil.Process(pid).cmdline()) or None
    return None


def _ancestors(pid: int, depth: int = 8) -> list[tuple[int, str]]:
    """``(pid, name)`` of *pid*'s parent chain, nearest first, followed by parent pid: ``psutil``'s own
    ``parents()`` stops below a process this user cannot read (it compares start times), and the Task
    Scheduler's svchost is one, so a task-started backend read as hand-started. A name that cannot be read
    is ``""``."""
    import psutil
    chain: list[tuple[int, str]] = []
    current = pid
    while len(chain) < depth:
        try:
            parent = psutil.Process(current).ppid()
        except psutil.Error:
            break
        if not parent or parent == current or any(parent == p for p, _ in chain):
            break
        name = ""
        with contextlib.suppress(psutil.Error):
            # Only a parent of this user is compared: the start time read for a SYSTEM process across
            # that boundary was hours off on Windows 11 26100 (the Task Scheduler's svchost read younger
            # than the task it had started).
            older = psutil.Process(parent)
            if older.username() and older.create_time() > psutil.Process(current).create_time():
                break  # the real parent exited and its pid now names a younger process
        with contextlib.suppress(psutil.Error):
            name = (psutil.Process(parent).name() or "").lower()
        chain.append((parent, name))
        current = parent
    return chain


def _schedule_service_pid() -> Optional[int]:
    import psutil
    with contextlib.suppress(Exception):
        return psutil.win_service_get("Schedule").pid()
    return None


def _entry_index(argv: list[str]) -> Optional[int]:
    """Index of the ``hermes`` / ``hermes.exe`` / ``hermes_cli.main`` entry token, or None."""
    for i, token in enumerate(argv):
        low = token.strip("\"'").replace("\\", "/").lower()
        if low.rsplit("/", 1)[-1] in ("hermes", "hermes.exe") or low.endswith("hermes_cli.main") \
                or low.endswith("hermes_cli/main.py"):
            return i
    return None


def _hermes_args(argv: list[str]) -> list[str]:
    """The arguments after the ``hermes`` / ``hermes.exe`` / ``hermes_cli.main`` entry token."""
    i = _entry_index(argv)
    return argv[i + 1:] if i is not None else []


def _install(argv: list[str]) -> Optional[str]:
    """Which install *argv* runs: the entry's full path (``...\\bin\\hermes.exe``), or for
    ``python -m hermes_cli.main`` the interpreter's. None for a bare name, whose install is not known."""
    i = _entry_index(argv)
    if i is None:
        return None
    token = argv[i] if not argv[i].strip("\"'").lower().endswith("hermes_cli.main") else argv[0]
    path = token.strip("\"'").replace("/", "\\").lower()
    return path if "\\" in path else None


def _entry_install(command: list[str]) -> Optional[str]:
    """:func:`_install`, with a bare ``hermes`` resolved the way the entry's shell resolves it (PATH)."""
    if (install := _install(command)) is not None:
        return install
    i = _entry_index(command)
    if i is None or i != 0:
        return None
    found = _on_path(command[0].strip("\"'"))
    return _install([found]) if found else None


def _on_path(name: str) -> Optional[str]:
    """Where PATH resolves the bare command *name* (the shared resolver), else None."""
    from hermes_platform.resolver import locate_command
    return next(iter(locate_command(name).command), None)


def _runs_hermes(command: list[str]) -> bool:
    """The command line's program IS the ``hermes`` entry (``hermes.exe ...``), or a Python that runs it with
    nothing but interpreter options before it (``python -I hermes.exe ...``, ``python -m hermes_cli.main``):
    a program that only mentions it in its arguments (``cmd /c echo hermes.exe dashboard``) is not."""
    i = _entry_index(command)
    if i == 0:
        return True
    program = command[0].strip("\"'").replace("\\", "/").rsplit("/", 1)[-1].lower() if command else ""
    return i is not None and program.startswith("python") and all(t.startswith("-") for t in command[1:i])


def backend_argv(argv: list[str]) -> list[str]:
    """*argv* as the ``hermes`` command it runs: a relaunch through an inline launcher (``python -I -I -c
    <source>``, ``venv_sync.relaunch_command`` after ``hermes update`` changed the interpreter) unwrapped
    into ``python <hermes.exe> dashboard ...``, so it is matched like the command a sign-in starter runs."""
    from gateway.status_inline_source import inline_bootstrap_argv
    with contextlib.suppress(Exception):
        if unwrapped := inline_bootstrap_argv(list(argv)):
            return [t.replace("\\\\", "\\") for t in unwrapped]  # the source spells paths as repr() does
    return list(argv)


def _profile_of(args: list[str]) -> Optional[str]:
    for i, word in enumerate(args):
        if word in ("-p", "--profile") and i + 1 < len(args):
            return args[i + 1]
        if word.startswith("--profile="):
            return word.split("=", 1)[1]
    return None


#: The ``hermes dashboard`` / ``hermes serve`` options and sub-actions that print or act and exit (their
#: parsers: ``hermes_cli/subcommands/dashboard.py``). A command line with one starts no server.
_EXITS_WITHOUT_SERVING = ("--status", "--stop", "--help", "-h")
_ACTIONS_WITHOUT_SERVING = ("register", "password")
#: Their options that take the next word as a value (and the profile flag, which ``hermes`` reads wherever
#: it sits): that word is never an option or a sub-action.
_OPTIONS_WITH_VALUE = ("--port", "--host", "--open-profile", "--ssh-session-token-file", "--ssh-owner-nonce",
                       "--profile", "-p")
_SHELL_OPERATOR = re.compile(r"([&|;<>]+)")


def _shell_commands(words: list[str]) -> list[list[str]]:
    """*words* (a line of a script, a task's arguments) as the commands a shell runs from it, each with its
    own arguments only: ``&``, ``&&``, ``|``, ``||`` and ``;`` start the next command (attached too:
    ``--no-open&rem``), a redirection (``--status>>log``, ``2>nul``) ends a command's arguments, a word
    that starts with ``#`` ends the line (a PowerShell comment)."""
    commands, current, redirected = [], [], False
    for word in words:
        if word.startswith("#"):
            break
        for part in filter(None, _SHELL_OPERATOR.split(word)):
            if part[0] in "&|;":
                commands.append(current)
                current, redirected = [], False
            elif part[0] in "<>":
                redirected = True
            elif not redirected:
                current.append(part)
    return [*commands, current]


def _abbreviates(option: str, known: tuple) -> bool:
    """*option* is one of *known* or an abbreviation argparse reads as one (or refuses as ambiguous)."""
    return option in known or (len(option) > 2 and option.startswith("--") and any(k.startswith(option) for k in known))


def _serves(args: list[str]) -> Optional[bool]:
    """Whether one ``hermes`` command's own *args* start a ``dashboard`` / ``serve`` server: False when an
    option or sub-action above makes it print or act and exit, None when they name neither subcommand.
    The value of an option that takes one is skipped."""
    own, skip = [], False
    for word in args:
        option = word.partition("=")[0]
        if skip and not word.startswith("-"):
            skip = False
            continue
        if _abbreviates(option, _EXITS_WITHOUT_SERVING):
            return False
        skip = "=" not in word and _abbreviates(option, _OPTIONS_WITH_VALUE)
        own.append(word)
    at = next((i for i, word in enumerate(own) if word in ("dashboard", "serve")), None)
    if at is None:
        return None
    return not any(word in _ACTIONS_WITHOUT_SERVING for word in own[at + 1:])


def _exits_without_serving(args: list[str]) -> bool:
    """*args* (what follows the ``hermes`` entry on a command line) make that ``hermes`` command exit
    without starting a server, and no later command on the line is a ``hermes dashboard`` / ``serve`` that
    starts one (``hermes dashboard --stop & hermes dashboard``). Only each command's own arguments are
    judged: not a comment, a redirection or another program's words."""
    first, *later = _shell_commands([a.strip("\"'") for a in args])
    return _serves(first) is False and not any(_runs_hermes(c) and _serves(_hermes_args(c)) for c in later)


def _starts_backend(command: list[str], argv: list[str]) -> bool:
    """*command* (a task action, a Startup entry's command line) runs the backend *argv* runs: exactly its
    arguments, or the same subcommand, profile and listen address (the defaults when it names none), so a
    backend relaunched with its options in another order or another form is still tied to its starter. A
    command that exits without starting a server (``dashboard --status``) starts no backend."""
    want = _hermes_args(argv)
    if not _runs_hermes(command) or _exits_without_serving(_hermes_args(command)):
        return False
    if _hermes_args(command) == want:
        return True
    from hermes_cli.gateway_migrate_backends_plan import _canonical
    from hermes_cli.main_dashboard import _parse_dashboard_runtime
    mine, theirs = _parse_dashboard_runtime(argv), _parse_dashboard_runtime(command)
    return bool(mine and theirs and mine[2] and mine[0] == theirs[0] and mine[2] == theirs[2]
                and _canonical(mine[1]) == _canonical(theirs[1])
                and _profile_of(_hermes_args(command)) == _profile_of(want))


def tasks_running(xml_text: str, argv: list[str], *, unread: Optional[list[str]] = None) -> list[tuple[str, bool]]:
    """``(task path, enabled)`` of every task in a ``schtasks /Query /XML`` dump whose action runs the
    backend's own install (the same ``hermes.exe`` or interpreter path) with exactly its arguments. A task
    whose definition does not parse goes to *unread* (when given): it may run the backend too. So does a
    marker when the dump is cut short (no closing ``</Tasks>``, or text that is no complete named task):
    the tasks it does not show may run the backend as well."""
    argv = backend_argv(argv)
    want, install = _hermes_args(argv), _install(argv)
    if not want or install is None:  # a task of another install with the same arguments is not this one's
        return []
    from defusedxml import ElementTree as SafeET  # call-time: an old process's env may predate the dependency
    from defusedxml.common import DefusedXmlException

    found: list[tuple[str, bool]] = []
    text = (xml_text or "").lstrip("\ufeff")
    whole, wrapper = True, _TASKS_OPEN.match(text)
    if wrapper:  # <Tasks> ... </Tasks>: complete only when it closes after the last task
        text, closing, after = text[wrapper.end():].rpartition("</Tasks>")
        if wrapper.group(1):  # <Tasks/>: no tasks, and nothing may follow
            text, whole = "", not (text + closing + after).strip()
        elif not closing or after.strip():
            text, whole = text + closing + after, False
    parts = _TASK_HEADER.split(text)
    whole = whole and not parts[0].strip()  # text before the first named task is no task
    for path, body in zip(parts[1::2], parts[2::2]):
        end = body.rfind("</Task>") + len("</Task>")  # what follows a task is the next one's name, or nothing
        whole = whole and not body[end:].strip()
        body = body[:end]
        try:
            root = SafeET.fromstring(_XML_DECL.sub("", body, count=1).strip())
        except (SafeET.ParseError, DefusedXmlException):
            if unread is not None:
                unread.append(path.lstrip("\\"))
            continue
        enabled = (root.findtext(f"{_TASK_NS}Settings/{_TASK_NS}Enabled") or "true").strip().lower() != "false"
        for action in root.iter(f"{_TASK_NS}Exec"):
            command = (action.findtext(f"{_TASK_NS}Command") or "").strip()
            args = (action.findtext(f"{_TASK_NS}Arguments") or "").strip()
            with contextlib.suppress(ValueError):
                task = [command, *_split_windows_args(args)]
                if _starts_backend(task, argv) and _install(task) == install:
                    found.append((path.lstrip("\\"), enabled))
                    break
    if not whole and unread is not None:
        unread.append(_CUT_SHORT)
    return found


def _split_windows_args(text: str) -> list[str]:
    import shlex
    return [t.strip('"') for t in shlex.split(text, posix=False)]


def _query_tasks_xml() -> Optional[str]:
    """Every task's definition (``schtasks /Query /XML``), or None when Task Scheduler did not return
    them: a failed query is not a list with no tasks in it."""
    from hermes_cli.gateway_windows import _exec_schtasks
    code, out, _err = _exec_schtasks(["/Query", "/XML"], timeout=30)
    return out if code == 0 and out.strip() else None


def startup_dirs() -> list[Path]:
    dirs = []
    for var, tail in (("APPDATA", r"Microsoft\Windows\Start Menu\Programs\Startup"),
                      ("PROGRAMDATA", r"Microsoft\Windows\Start Menu\Programs\StartUp")):
        if os.environ.get(var):
            dirs.append(Path(os.environ[var]) / tail)
    return dirs


def _in_all_users_startup(path: str) -> bool:
    """Whether the Startup-folder entry *path* is in the all-users folder (``%PROGRAMDATA%``), not this user's."""
    import ntpath
    folder = os.environ.get("PROGRAMDATA")
    if not folder:
        return False
    common = ntpath.normcase(ntpath.join(folder, r"Microsoft\Windows\Start Menu\Programs\StartUp"))
    return ntpath.normcase(ntpath.dirname(path)) == common


def lnk_command(raw: bytes) -> Optional[list[str]]:
    """``[target, *arguments]`` of a Shell Link (``.lnk``) file's bytes, or None when they are not one.
    Reads the header's flags, the LinkInfo's local base path and the StringData (MS-SHLLINK 2.1-2.4)."""
    import struct
    if len(raw) < 0x4C or raw[:4] != b"\x4c\x00\x00\x00":
        return None
    try:
        flags = struct.unpack_from("<I", raw, 0x14)[0]
        pos, target = 0x4C, None
        if flags & 0x01:  # HasLinkTargetIDList
            pos += 2 + struct.unpack_from("<H", raw, pos)[0]
        if flags & 0x02:  # HasLinkInfo: prefer Unicode LocalBasePath when header >= 0x24
            size, hsize, info_flags, _vol, base = struct.unpack_from("<IIIII", raw, pos)
            if info_flags & 0x01:
                if hsize >= 0x24:
                    ubase = struct.unpack_from("<I", raw, pos + 0x1C)[0]
                    start = pos + ubase
                    uend = next(
                        (i for i in range(start, pos + size - 1, 2) if raw[i:i + 2] == b"\x00\x00"),
                        pos + size,
                    )
                    target = raw[start:uend].decode("utf-16-le", "replace")
                else:
                    end = raw.index(b"\x00", pos + base)
                    target = raw[pos + base:end].decode("mbcs" if os.name == "nt" else "latin-1", "replace")
            pos += size
        unicode, strings = bool(flags & 0x80), {}
        for bit, name in ((0x04, "name"), (0x08, "relative"), (0x10, "workdir"), (0x20, "args"), (0x40, "icon")):
            if flags & bit:
                count = struct.unpack_from("<H", raw, pos)[0]
                width = 2 if unicode else 1
                chunk = raw[pos + 2:pos + 2 + count * width]
                strings[name] = chunk.decode("utf-16-le" if unicode else "latin-1", "replace")
                pos += 2 + count * width
    except (struct.error, ValueError):
        return None
    target = target or strings.get("relative")
    if not target:
        return None
    try:
        return [target, *_split_windows_args(strings.get("args", ""))]
    except ValueError:
        return None


def _script_commands(text: str) -> list[list[str]]:
    """The command lines a ``.cmd`` / ``.bat`` / ``.ps1`` / ``.vbs`` script may run: each line, and each
    double-quoted string in it (``WScript.Shell``'s ``Run "hermes dashboard", 0``)."""
    found = []
    for line in text.splitlines():
        for candidate in (line, *re.findall(r'"([^"]*)"', line)):
            with contextlib.suppress(ValueError):
                found.append(_split_windows_args(candidate))
    return found


def _startup_entry(entry: Path) -> tuple[str, list[list[str]]]:
    """``(text, command lines)`` of a Startup-folder entry: a script decoded as launchers are (UTF-16 with
    a BOM, else UTF-8), a ``.lnk`` by its target and arguments. Raises ``OSError`` / ``ValueError`` when
    it cannot be read and may start ``hermes`` (its bytes name it): nothing then shows what it starts. One
    that never names ``hermes`` (an ANSI script, a link to a shell item) is no starter of a backend."""
    from hermes_cli.gateway_runtime_service_identity import launcher_text, read_definition
    raw = read_definition(entry)
    names_hermes = b"hermes" in raw.lower().replace(b"\x00", b"")  # ANSI, UTF-8 and UTF-16 alike
    if entry.suffix.lower() == ".lnk":
        command = lnk_command(raw)
        if command is None:
            if names_hermes:
                raise ValueError("it is not a shell link this can read")
            return "", []
        return raw.decode("latin-1") + "\n" + " ".join(command), [command]
    try:
        text = launcher_text(raw)
        if "\x00" in text:  # UTF-16 with no BOM reads as UTF-8 with NULs in it
            raise ValueError("it is UTF-16 without a byte order mark")
    except ValueError:
        if names_hermes:
            raise
        return "", []
    return text, _script_commands(text)


def startup_entries_running(argv: list[str], dirs: Optional[list[Path]] = None, *,
                            other_installs: Optional[list[Path]] = None,
                            unread: Optional[list[Path]] = None) -> list[Path]:
    """Startup-folder entries that start THIS installation's ``hermes`` (the same ``hermes.exe`` or
    interpreter path as the backend) with exactly the backend's arguments: a ``.lnk`` by its target and
    arguments, a script by a command line in it. Same rule as for tasks: every argument after the ``hermes``
    entry token must match, so ``dashboard --port 9200`` is not ``dashboard``. An entry with the same
    arguments whose program is another installation's, or a bare ``hermes`` whose installation is not known,
    goes to *other_installs* (when given): it may start this backend, but the move cannot prove it. A
    possible starter (or a Startup folder) that cannot be read goes to *unread* (when given)."""
    argv = backend_argv(argv)
    want, install = _hermes_args(argv), _install(argv)
    if not want:
        return []
    hits: list[Path] = []
    for folder in (startup_dirs() if dirs is None else dirs):
        try:
            entries = sorted(folder.iterdir())
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:
            if unread is not None:
                unread.append(folder)
            continue
        for entry in entries:
            if entry.suffix.lower() not in _STARTUP_SUFFIXES or not entry.is_file():
                continue
            try:
                text, commands = _startup_entry(entry)
            except (OSError, ValueError):
                if unread is not None:
                    unread.append(entry)
                continue
            same = [c for c in commands if _starts_backend(c, argv)]
            sets_home = "hermes_home" in text.lower()  # its own home: not provably this backend's
            if install is not None and not sets_home and any(_entry_install(c) == install for c in same):
                hits.append(entry)
            elif same and other_installs is not None:
                other_installs.append(entry)
    return hits


def startup_entries_left(argv: list[str], home, dirs: Optional[list[Path]] = None) -> list[Path]:
    """Startup-folder entries that start *argv*'s backend command and may run *home*, although this
    installation cannot show it owns them (so the move never parks them): one that sets HERMES_HOME to
    *home* (or a home this cannot read), or sets none and does not clearly run another installation's
    ``hermes``. An entry clearly for another home or another installation is not listed."""
    from hermes_cli.gateway_service_owner import _resolve, service_definition_homes
    others: list[Path] = []
    startup_entries_running(argv, dirs, other_installs=others)
    argv = backend_argv(argv)
    install, mine = _install(argv), _resolve(home)
    left = []
    for entry in others:
        try:
            text, commands = _startup_entry(entry)
        except (OSError, ValueError):  # read a moment ago, unreadable now: it may still run this home
            left.append(entry)
            continue
        if homes := service_definition_homes(text):
            if mine is None or any(_resolve(h.strip().strip('"')) == mine for h in homes):
                left.append(entry)
            continue
        if "hermes_home" in text.lower():  # it sets a home this cannot read
            left.append(entry)
            continue
        same = [c for c in commands if _starts_backend(c, argv)]
        if any(_entry_install(c) in (None, install) for c in same):
            left.append(entry)
    return left


def supervisor(pid: int, argv: list[str]) -> tuple[str, Optional[str], Optional[str]]:
    """``(supervisor, unit, unit_path)`` of a running backend: ``scheduled-task`` when the Task Scheduler
    service is its ancestor (unit = the task path, None when no single task names its arguments),
    ``startup-folder`` when Startup-folder entries start exactly its command (unit/unit_path = the entry
    when there is one, None when several match: the operator must say which), else ``manual``. A
    Startup-folder match is a same-command fact, not proof that the entry started this process. A task's
    unit_path is a Startup-folder entry that starts the same command too (drive_kind refuses that).
    ``unknown`` when Task Scheduler is not its ancestor and the tasks could not all be read: one of them
    may start it at sign-in, so nothing shows it is ``manual`` (unit_path as for a task)."""
    others: list[Path] = []
    entries = startup_entries_running(argv, other_installs=others)
    beside = str(entries[0]) if entries else None  # only this installation's: the steps move it
    xml = _query_tasks_xml()  # once: every branch below reads the same answer
    unread: list[str] = []
    tasks = tasks_running(xml or "", argv, unread=unread)
    schedule = _schedule_service_pid()
    if schedule is not None and any(p == schedule for p, _name in _ancestors(pid)):
        return "scheduled-task", (tasks[0][0] if len(tasks) == 1 and not unread else None), beside
    if xml is None or unread:
        return "unknown", None, beside
    # Started some other way (`hermes update` relaunches a backend it stopped from its argv), but one
    # enabled task runs exactly this command: that task starts it again at the next sign-in, so it is
    # the supervisor the move must disable.
    enabled = [name for name, on in tasks if on]
    if len(enabled) == 1:
        return "scheduled-task", enabled[0], beside
    if enabled:  # several tasks start it: which one to disable is the operator's call (printed steps)
        return "scheduled-task", None, beside
    if len(entries) == 1 and not others:
        return "startup-folder", entries[0].name, str(entries[0])
    if entries or others:  # several, or one this installation cannot be shown to own: printed steps
        return "startup-folder", None, None
    return "manual", None, None


def _hermes_command(home: Optional[str]) -> tuple[list[str], str]:
    """``(lines to run first, how to type hermes)`` for *home*. A home outside the standard root pins
    ``HERMES_HOME`` on every line, quoted for PowerShell (``$env:HERMES_HOME='…'; hermes -p NAME``)."""
    from hermes_cli.gateway_migrate_backends_plan import hermes_command
    hermes = hermes_command(home, powershell=True)
    if hermes.startswith("$env:"):
        return ["# these lines set HERMES_HOME for this Hermes root: run them in PowerShell, not Command Prompt"], hermes
    return [], hermes


def _startup_entry_aside(path: str, home: Optional[str]) -> list[str]:
    """Move a Startup-folder shortcut to ``<home>\\backend_migration\\`` (not a rename in place: Explorer
    opens every file in the Startup folder at sign-in), with the line that puts it back."""
    if not home:
        return ["# move it to a folder outside shell:startup, and move it back to undo"]
    import ntpath
    folder = ntpath.join(home, "backend_migration")
    backup = ntpath.join(folder, ntpath.basename(path))
    return [f'mkdir "{folder}"', "# (an 'already exists' error from mkdir is fine)", f'move "{path}" "{backup}"',
            f'# to undo later: move "{backup}" "{path}"']


def manual_steps(old_host: Optional[str], old_port: Optional[int], item, *, env_keys=(), home: Optional[str] = None,
                 public_url=None, headless: bool = False) -> list[str]:
    """One command per line, in order, each valid as typed in PowerShell and in Command Prompt (prose
    lines start with ``#``). The old backend is stopped and kept from starting at sign-in before the
    gateway is installed, started or restarted (by what ``hermes gateway status`` says), so the gateway
    can bind the port; ``hermes webapp --status`` checks the result. *public_url*: ``(url, problem)``."""
    from hermes_cli.gateway_migrate_backends_plan import gateway_tail, public_url_steps
    env = str(Path(home) / ".env") if home else "the Hermes .env file"
    first, hermes = _hermes_command(home)
    steps = [*first, *([] if headless else [f"{hermes} webapp --build-only"]),
             f"{hermes} config set webapp.enabled true"]
    if old_host is not None and old_port is not None:
        steps += [f"{hermes} config set webapp.host {old_host}", f"{hermes} config set webapp.port {old_port}"]
    else:
        steps.append(f"# set the old backend's address: {hermes} config set webapp.host HOST, then webapp.port PORT")
    url, problem = public_url or (None, None)
    if url:  # never on a command line: PowerShell expands $name and $(...) inside double quotes
        steps.append("# copy the old backend's public URL (dashboard.public_url, or HERMES_DASHBOARD_PUBLIC_URL in "
                     f"its environment) into webapp.public_url: open config.yaml with {hermes} config edit")
    elif problem:
        steps += public_url_steps(hermes, public_url)  # prose only: the refused value is never printed
    if env_keys:
        steps.append(f"# copy {', '.join(sorted(env_keys))} from the old backend's environment into {env} "
                     "(values are never printed here)")
    sup, unit, path, pid = (getattr(item, "supervisor", None), getattr(item, "unit", None),
                            getattr(item, "unit_path", None), getattr(item, "pid", None))
    kill = [f"taskkill /PID {pid} /T /F"] if pid else []
    if sup == "scheduled-task" and unit:
        steps += [f'schtasks /End /TN "{unit}"', f'schtasks /Change /TN "{unit}" /DISABLE']
    elif sup == "scheduled-task":  # no single task's action names its arguments (a wrapper script runs it)
        steps += (kill or ["# in Task Scheduler, End the task that starts it"]) \
            + ["# and Disable that task in Task Scheduler"]
    elif sup == "startup-folder" and path:
        steps += kill + ["# this Startup-folder entry starts the same command; if it is what starts this backend "
                         "at sign-in, move it out of the Startup folder (Windows tries to open any file left "
                         "there, even a renamed one):", *_startup_entry_aside(path, home)]
    elif sup == "startup-folder":
        steps += kill + ["# more than one Startup-folder entry starts this exact command, or one that may belong to "
                         "another installation: find the one that starts this backend (shell:startup) and move it "
                         "aside"]
    else:
        steps += [kill[0] if kill else "# stop the old backend (Ctrl+C in its window)",
                  "# and remove whatever starts it at sign-in"]
    if sup in ("scheduled-task", "unknown") and path:  # a Startup-folder entry starts the same command too
        steps += ["# this Startup-folder entry starts the same command at sign-in: move it out of the Startup "
                  "folder too", *_startup_entry_aside(path, home)]
    return steps + gateway_tail(hermes, windows=True)


# --------------------------------------------------------------------------- what the engine drives

#: The supervisors the engine moves by itself; any other one (``unknown`` where ``wmic`` does the scan)
#: keeps the printed steps.
DRIVEN = ("scheduled-task", "startup-folder", "manual")


def drive_kind(item, host) -> tuple[str, Optional[str]]:
    """``(kind, why not)`` for a Windows backend: its supervisor when the engine moves it by itself, else
    ``("windows", reason)``, the printed-steps kind (exit 6), with what keeps it from moving automatically
    (None for a supervisor this scan cannot name). Everything the move does runs as this signed-in,
    unelevated user, so a run or a backend across that boundary is refused here, before anything changes."""
    sup = getattr(item, "supervisor", None)
    if sup not in DRIVEN:
        return "windows", None
    if sup == "scheduled-task" and not item.unit:
        return "windows", ("No single Task Scheduler task runs exactly this command (a wrapper script may start "
                           "it), so the move cannot tell which task to end and disable.")
    if sup == "scheduled-task" and item.unit_path:
        return "windows", (f"The task {item.unit} and the Startup-folder entry {item.unit_path} both start "
                           f"this command, and the move retires only one of them: the other would start the old "
                           f"backend beside the gateway at the next sign-in.")
    if sup == "scheduled-task" and item.argv and (left := startup_entries_left(item.argv, host.home)):
        return "windows", (f"The task {item.unit} starts this backend, and the Startup-folder entry {left[0]} may "
                           f"start it for this home too, but this installation cannot show it owns that entry, so "
                           f"the move would leave it and it would start the old backend beside the gateway at the "
                           f"next sign-in. Remove or move that entry out of the Startup folder by hand "
                           f"(shell:startup), then follow the steps below for the task.")
    if sup == "startup-folder" and not item.unit_path:
        return "windows", ("More than one Startup-folder entry starts exactly this command, so the move cannot "
                           "tell which one starts this backend.")
    if sup == "startup-folder" and _in_all_users_startup(item.unit_path):
        return "windows", (f"The Startup-folder entry {item.unit_path} is in the all-users Startup folder: this "
                           f"user cannot move it, and moving it would change sign-in for every user of this "
                           f"computer. Move it from an administrator window, with the steps below.")
    unread: list[Path] = []
    if item.argv:
        startup_entries_running(item.argv, unread=unread)
    if unread:
        return "windows", (f"The Startup-folder entry {unread[0]} cannot be read, so whether it starts this backend "
                           f"at sign-in is unknown: the move would leave it, and it could start the old backend "
                           f"beside the gateway at the next sign-in. Check it (shell:startup), remove or move it "
                           f"out of the Startup folder if it starts this backend, then follow the steps below.")
    store = host.windows_store_autostart()
    if store:
        return "windows", store
    caller = host.windows_caller()
    if (why := caller_refusal(caller)) is not None:
        return "windows", why
    if item.pid:
        proc = host.windows_process(item.pid)
        own, theirs = caller.get("session"), proc.get("session")
        if own is not None and theirs is not None and own != theirs:
            return "windows", (f"The old backend (pid {item.pid}) runs in another Windows session ({theirs}), so "
                               f"this session cannot stop it or start it again.")
        if proc.get("elevated") is None and theirs is None:
            return "windows", (f"This user cannot read the old backend's (pid {item.pid}) Windows session or "
                               f"whether it runs as administrator, so the move cannot tell whether it can stop it "
                               f"and start it again the same way.")
        if proc.get("elevated") or (proc.get("elevated") is None and theirs is not None):
            return "windows", (f"The old backend (pid {item.pid}) runs as administrator, so this unelevated "
                               f"command cannot stop it or start it again the same way.")
    if sup == "scheduled-task":
        writable = host.windows_task_writable(item.unit)
        if writable is not True:
            why = ("an administrator registered it, so this user can end it but not disable it"
                   if writable is False else "its security descriptor cannot be read")
            return "windows", (f"The task {item.unit} cannot be changed by this user ({why}). Disable it from an "
                               f"administrator window, with the steps below.")
    return sup, None


def caller_refusal(caller: dict) -> Optional[str]:
    """Why this run may not start the gateway or an old backend (a move, a ``--restore``, the rollback of an
    unfinished run): they would run under its token or in its session, else None."""
    if caller.get("elevated"):
        return ("This command runs as administrator: the gateway or old backend it started would run elevated, and "
                "this user's Hermes apps could not reach it. Run it from a normal (not administrator) PowerShell "
                "window.")
    if caller.get("session") == 0:
        return ("This command runs in session 0 (an SSH login or a service), not in the signed-in Windows session: "
                "the gateway or old backend it started would be out of reach of this user's Hermes apps. Run it "
                "from the signed-in desktop.")
    return None


STORE_BLOCKER = (
    "This is a Microsoft Store (MSIX) install of Hermes. Windows lets only Hermes itself run the Python inside "
    "its package folder ({interpreter}), so a sign-in launcher (Task Scheduler or Startup folder) cannot start "
    "the gateway (#154335): after the next sign-in the old address would answer nothing until Hermes Desktop is "
    "opened. Keep the old backend for now, or move it with the steps below and start the gateway from Hermes "
    "Desktop.")


def in_package_folder(path: str) -> bool:
    """True for a file inside an MSIX package's install folder (``<volume>\\...\\WindowsApps\\<package>\\...``),
    which only a process with that package's identity may run. False for the app execution alias folder
    ``%LOCALAPPDATA%\\Microsoft\\WindowsApps``, whose aliases any process of the user may run."""
    import ntpath
    parts = [p.casefold() for p in ntpath.normpath(path).split("\\") if p]
    for i, part in enumerate(parts):
        if part == "windowsapps" and not (i and parts[i - 1] == "microsoft"):
            return i + 2 < len(parts)  # a package folder below it and a file inside that
    return False


def _launcher_interpreter(home: Path) -> Optional[str]:
    """The program this home's gateway sign-in launcher runs: the one the installed task or Startup entry
    starts, else a launcher file on disk, else the one ``hermes gateway install`` would write into it."""
    from hermes_cli import gateway_windows as w
    from hermes_cli.gateway_windows_store import _launcher_identity, _registered_launcher_info

    name = w.get_task_name()
    registered, _command = _registered_launcher_info(Path(home), name)
    found = _launcher_identity(Path(home), name, launcher_path=registered)
    if found is not None and found[2]:
        return found[2]
    with contextlib.suppress(Exception):
        return w._resolve_detached_python(w._launcher_settings(Path(home))[0])[0]
    return None


def store_autostart_blocker(home: Path) -> Optional[str]:
    """Why the gateway cannot start at sign-in on this install, else None: a sealed Windows payload (the
    Store/MSIX layout, ``pm.user_facing.applies``) whose gateway launcher runs an interpreter inside the
    package folder. Any other install, or one whose layout cannot be read, is unchanged (None)."""
    # TODO(#154335): once the sign-in launcher runs the app execution alias on a Store install, narrow this
    # condition to "the alias-based launcher cannot be installed" (not every sealed payload with a packaged
    # interpreter); this is the only place that decides it.
    try:
        from pm.user_facing import applies
        if not applies():
            return None
    except Exception:  # a layout that cannot be read is not a Store install: unchanged
        logger.debug("sealed-payload check failed", exc_info=True)
        return None
    interpreter = _launcher_interpreter(home)
    if interpreter is None or in_package_folder(interpreter):
        return STORE_BLOCKER.format(interpreter=interpreter or "the bundled Python")
    return None


def caller_facts() -> dict:
    """This process's Windows session and elevation."""
    from hermes_dir_acl import process_is_elevated
    return {"elevated": process_is_elevated(), "session": _session_of(os.getpid())}


def process_facts(pid: int) -> dict:
    """*pid*'s session and elevation (None where they cannot be read)."""
    from hermes_dir_acl import process_elevation
    return {"elevated": process_elevation(pid), "session": _session_of(pid)}


def _session_of(pid: int) -> Optional[int]:
    import ctypes
    from ctypes import wintypes
    session = wintypes.DWORD()
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # ty: ignore[missing-attribute]
    ok = kernel32.ProcessIdToSessionId(wintypes.DWORD(pid), ctypes.byref(session))
    return int(session.value) if ok else None


def _schtasks(args: list[str]) -> tuple[int, str, str]:
    from hermes_cli.gateway_windows import _exec_schtasks
    return _exec_schtasks(args, timeout=30)


def _schtasks_required(args: list[str], what: str) -> None:
    code, out, err = _schtasks(args)
    if code != 0:
        detail = (err or out or f"exit {code}").strip().splitlines()
        raise RuntimeError(f"could not {what}: {detail[-1] if detail else code}")


def task_state(name: str) -> Optional[str]:
    """``enabled`` / ``disabled`` for the task *name* (``Settings/Enabled``; absent is enabled), None when
    it cannot be read."""
    code, out, _err = _schtasks(["/Query", "/TN", name, "/XML"])
    if code != 0:
        return None
    from defusedxml import ElementTree as SafeET  # call-time: an old process's env may predate the dependency
    from defusedxml.common import DefusedXmlException
    try:
        root = SafeET.fromstring(_XML_DECL.sub("", out, count=1).strip())
    except (SafeET.ParseError, DefusedXmlException):
        return None
    enabled = (root.findtext(f"{_TASK_NS}Settings/{_TASK_NS}Enabled") or "true").strip().lower() != "false"
    return "enabled" if enabled else "disabled"


#: SIDs (and SDDL aliases) of the groups every unelevated user token holds. Administrators is not one:
#: an unelevated token carries it deny-only.
_EVERYONE_SIDS = frozenset({"WD", "S-1-1-0", "AU", "S-1-5-11", "BU", "S-1-5-32-545", "IU", "S-1-5-4"})
_ACE = re.compile(r"\((A|D);[^;]*;([^;]*);[^;]*;[^;]*;([^;)]*)\)")
_WRITE_ALIASES = ("FA", "GA", "GW", "FW")
_WRITE_BITS = 0x2 | 0x10000000 | 0x40000000  # FILE_WRITE_DATA, GENERIC_ALL, GENERIC_WRITE


def _writes(rights: str) -> bool:
    if rights.lower().startswith("0x"):
        try:
            return bool(int(rights, 16) & _WRITE_BITS)
        except ValueError:
            return False
    return any(rights[i:i + 2] in _WRITE_ALIASES for i in range(0, len(rights), 2))


def sddl_grants_write(sddl: str, user_sid: str) -> bool:
    """Whether the DACL of *sddl* lets *user_sid*'s unelevated token change the object (Task Scheduler
    checks file rights on a task): an allow ACE with a write right for the user or a group every such token
    holds, and no deny ACE with one."""
    dacl = sddl.split("D:", 1)[1].split("S:", 1)[0] if "D:" in sddl else ""
    sids = _EVERYONE_SIDS | {user_sid}
    allowed = False
    for kind, rights, sid in _ACE.findall(dacl):
        if sid in sids and _writes(rights):
            if kind == "D":
                return False
            allowed = True
    return allowed


_TASK_SD = ("$ErrorActionPreference='Stop'; $s = New-Object -ComObject Schedule.Service; $s.Connect(); "
            "$t = $s.GetFolder('\\').GetTask('\\' + $env:HERMES_MIGRATE_TASK); "
            "[Security.Principal.WindowsIdentity]::GetCurrent().User.Value; $t.GetSecurityDescriptor(4)")


def task_writable(name: str) -> Optional[bool]:
    """Whether this user may disable and enable the task *name*, read from its security descriptor (a task
    an administrator registered for this user grants it read only: it can be ended and run, never
    disabled). None when the descriptor cannot be read. Read-only."""
    from hermes_cli._subprocess_compat import windows_hide_flags
    from terminal_backends.local import build_subprocess_env
    env = build_subprocess_env(extra={"HERMES_MIGRATE_TASK": name})  # PowerShell reads no credential
    try:
        try:
            from hermes_platform.resolver.windows_system import system_tool
            # The subfolder is spelled out: a process started before an update may hold a resolver that only joins names.
            powershell = system_tool(r"WindowsPowerShell\v1.0\powershell.exe")
        except ImportError:  # partly updated install without the resolver: run it by name
            powershell = None
        res = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", _TASK_SD], executable=powershell,
                             env=env,
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
                             creationflags=windows_hide_flags(), check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [line.strip() for line in (res.stdout or "").splitlines() if line.strip()]
    if res.returncode != 0 or len(lines) < 2 or not lines[0].startswith("S-1-"):
        return None
    return sddl_grants_write(lines[1], lines[0])


# --------------------------------------------------------------------------- the old backend


def startup_backup(home, unit_path: str) -> Path:
    """Where an apply keeps a Startup-folder entry: the home's ``backend_migration`` folder, where the
    printed steps move it too (:func:`_startup_entry_aside`)."""
    import ntpath
    return Path(home) / "backend_migration" / ntpath.basename(unit_path)


def _protected_pids() -> set[int]:
    """This process and its ancestors: a run started from the old dashboard's own Move button is that
    dashboard's descendant and must survive the stop."""
    import psutil
    pids = {os.getpid()}
    with contextlib.suppress(Exception):
        pids |= {p.pid for p in psutil.Process().parents()}
    return pids


def terminate_tree(host, pid: int, started) -> None:
    """End *pid* (while it is still the process recorded with *started*), its descendants except this run's
    own ancestry, and the ``hermes.exe`` launcher waiting on it. A Windows backend has no signal it can
    act on: TerminateProcess is what ``taskkill /F`` does too."""
    import psutil
    protected = _protected_pids()
    try:
        proc = psutil.Process(pid)
        children = [c for c in proc.children(recursive=True) if c.pid not in protected]
        parent = proc.parent()
    except psutil.Error:
        return
    launcher = None
    with contextlib.suppress(psutil.Error):
        mine, theirs = proc.cmdline(), parent.cmdline() if parent is not None else []
        if parent is not None and parent.pid not in protected and (parent.name() or "").lower() == "hermes.exe" \
                and _entry_index(theirs) == 0 and _install(theirs) is not None and _install(theirs) == _install(mine) \
                and _hermes_args(theirs) == _hermes_args(mine):
            launcher = parent  # this installation's own launcher for this backend, never another install's
    if not host.same_process(pid, started):
        return  # gone already, or the pid names another process now: never signal it
    with contextlib.suppress(psutil.NoSuchProcess):
        proc.kill()
    for victim in [*children, *([launcher] if launcher else [])]:
        with contextlib.suppress(psutil.Error):
            victim.kill()


def stop_backend(host, rec: dict) -> None:
    pid, started = rec.get("pid"), rec.get("start_time")
    if rec["supervisor"] == "scheduled-task" and rec.get("unit"):
        code, out, err = _schtasks(["/End", "/TN", rec["unit"]])
        # the message is in the display language: a backend that exited meanwhile is no failure
        gone = pid is not None and not host.same_process(pid, started)
        if code != 0 and not gone and "not running" not in f"{out} {err}".lower():
            raise RuntimeError(f"could not end the task {rec['unit']}: {(err or out).strip()}")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and host.same_process(pid, started):
            time.sleep(0.2)
    if pid is None:
        return
    if started is None:
        raise RuntimeError(f"the old backend (pid {pid}) has no recorded start time; refusing to stop it")
    if host.same_process(pid, started):
        terminate_tree(host, int(pid), started)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and host.same_process(pid, started):
        time.sleep(0.2)
    if host.same_process(pid, started):
        raise RuntimeError(f"the old backend (pid {pid}) did not exit within 30s")


def disable_backend(host, rec: dict) -> None:
    if rec["supervisor"] == "scheduled-task":
        _schtasks_required(["/Change", "/TN", rec["unit"], "/DISABLE"], f"disable the task {rec['unit']}")
    elif rec["supervisor"] == "startup-folder":
        import shutil
        entry, backup = Path(rec["unit_path"]), startup_backup(host.home, rec["unit_path"])
        if backup.exists() and not entry.exists():
            return  # an earlier, interrupted run moved it already
        if backup.exists():
            raise RuntimeError(f"{backup} already exists; move it aside, then run this again")
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(entry), str(backup))


def enable_backend(host, rec: dict) -> None:
    if rec["supervisor"] == "scheduled-task":
        if rec.get("unit_file_state") != "disabled":
            _schtasks_required(["/Change", "/TN", rec["unit"], "/ENABLE"], f"enable the task {rec['unit']}")
    elif rec["supervisor"] == "startup-folder":
        import shutil
        entry, backup = Path(rec["unit_path"]), startup_backup(host.home, rec["unit_path"])
        if backup.exists() and not entry.exists():
            shutil.move(str(backup), str(entry))
        elif not entry.exists():
            raise RuntimeError(f"neither {entry} nor its copy {backup} exists")


def start_backend(host, rec: dict, launcher_env: Optional[dict], argv: Optional[list[str]]) -> Optional[int]:
    """A task is run again by Task Scheduler (with its own environment); a Startup-folder or hand-started
    backend is started again from its recorded command line and environment, as on other systems."""
    if rec["supervisor"] == "scheduled-task":
        # Task Scheduler refuses to run a disabled task, and a task may have been disabled while it ran:
        # enable it for the run, then disable it again (the instance keeps running).
        disabled = rec.get("unit_file_state") == "disabled"
        if disabled:
            _schtasks_required(["/Change", "/TN", rec["unit"], "/ENABLE"], f"enable the task {rec['unit']} to run it")
        try:
            _schtasks_required(["/Run", "/TN", rec["unit"]], f"run the task {rec['unit']}")
        finally:
            if disabled:
                _schtasks_required(["/Change", "/TN", rec["unit"], "/DISABLE"], f"disable the task {rec['unit']} again")
        return None
    return host._respawn_manual(rec, launcher_env, argv)


def rollback_steps(m: dict) -> list[str]:
    """The by-hand lines that put a Windows old backend back, from the recorded state."""
    rec = m["old_backend"]
    sup, unit = rec.get("supervisor"), rec.get("unit")
    if sup == "scheduled-task" and unit:
        run = [f'schtasks /Change /TN "{unit}" /ENABLE', f'schtasks /Run /TN "{unit}"']
        # A disabled task cannot be run: it is enabled for the run and disabled again, as it was.
        return run + ([f'schtasks /Change /TN "{unit}" /DISABLE'] if rec.get("unit_file_state") == "disabled" else [])
    if sup == "startup-folder" and rec.get("unit_path") and m.get("home"):
        backup = startup_backup(m["home"], rec["unit_path"])
        return [f'move "{backup}" "{rec["unit_path"]}"',
                f"start the old backend again (open {rec['unit_path']}, or sign out and back in), so it serves "
                f"{m.get('old_address') or 'its address'} again"]
    pid = f" (it was pid {rec['pid']})" if rec.get("pid") else ""
    return [f"start the old backend again the way you started it before{pid}, so it serves "
            f"{m.get('old_address') or 'its address'} again"]


# --------------------------------------------------------------------------- the gateway


def _launcher_paths() -> list[Path]:
    """The files ``hermes gateway install`` writes for this home's Startup-folder login item (no mkdir:
    the dry run reads this)."""
    from hermes_cli import gateway_windows as w
    script = w._hermes_home() / "gateway-service" / f"{w._sanitize_filename(w.get_task_name())}.cmd"
    return [w.get_startup_entry_path(), script, w.launcher_spec_path(script)]


_TASK_COMMAND = re.compile(r"<Command>\s*\"?([^\"<]+?\.(?:launcher\.json|vbs|cmd))\"?\s*</Command>", re.IGNORECASE)


def foreign_task(home) -> Optional[str]:
    """Why the profile's registered gateway task is not *home*'s, else None (no task, or its launcher runs
    *home*). The task is named after the profile only, so another installation or custom root can share it:
    its launcher's ``HERMES_HOME`` must be read and be *home*. One whose home cannot be read is not taken."""
    from hermes_cli import gateway_windows as w
    if not w.is_task_registered():
        return None
    xml = w._query_scheduled_task_xml(w.get_task_name())
    if not xml:
        return "cannot be read (Task Scheduler did not return its definition), so whose home it runs is unknown"
    xml = html.unescape(xml)  # a path with "&" is registered as "&amp;"
    return _foreign_definition(xml, home, _TASK_COMMAND.findall(xml))


def foreign_startup_entry(home) -> Optional[str]:
    """:func:`foreign_task` for the Startup-folder login item, which is named after the profile only too."""
    return next(_foreign_startup_entries(home), None)


def _foreign_startup_entries(home) -> Iterator[str]:
    from hermes_cli import gateway_windows as w
    from hermes_cli.gateway_runtime_service_identity import Unverified, launcher_text, read_definition
    from hermes_cli.gateway_service_owner import service_definition_homes
    for entry in (w.get_startup_entry_path(), *w._legacy_startup_entry_paths()):
        if not entry.exists():
            continue
        try:
            raw = read_definition(entry)
            if entry.suffix.lower() == ".lnk":
                cmd = lnk_command(raw)
                if cmd is None:
                    raise ValueError("unreadable shell link")
                definition = " ".join(f'"{part}"' for part in cmd)
            else:
                definition = launcher_text(raw)
        except (OSError, ValueError, Unverified) as exc:
            yield f"{entry} {_unreadable(exc)}, so whose home it runs is unknown"
            continue
        # a legacy .cmd entry sets HERMES_HOME itself; a task's XML is no launcher and names none
        if (why := _foreign_definition(definition, home, homes=service_definition_homes(definition))) is not None:
            yield f"{entry} {why}"


def other_home_autostart(home) -> Optional[str]:
    """Which registration runs, or may run, another home, else None. Unlike the checks above, a missing or
    broken launcher does not count: ``doctor --fix`` must still clear a leftover entry whose launcher is
    gone. One Windows denies access to does: it may work."""
    from hermes_cli import gateway_windows as w
    task = foreign_task(home)
    reasons = [*([f"Scheduled Task {w.get_task_name()} {task}"] if task else []), *_foreign_startup_entries(home)]
    return next((why for why in reasons if _OTHER_HOME in why or _DENIED in why), None)


_OTHER_HOME = "runs HERMES_HOME="
_DENIED = "cannot be read (access denied)"


def _unreadable(exc: Exception) -> str:
    return _DENIED if isinstance(exc, PermissionError) else "cannot be read"


def _foreign_definition(definition: str, home, commands: Iterable[str] = (),
                        homes: Iterable[str] = ()) -> Optional[str]:
    """Why *definition* (a task's XML, a Startup-folder entry) does not run *home*, else None: the launchers it
    starts (and *commands*) are read for their HERMES_HOME, besides the *homes* it sets itself."""
    from hermes_cli.gateway_runtime_service_identity import Unverified, launcher_text, read_definition
    from hermes_cli.gateway_service_owner import _resolve, service_definition_homes, service_definition_launchers
    launchers = list(dict.fromkeys([*service_definition_launchers(definition), *commands]))
    homes = list(homes)
    for launcher in launchers:
        try:
            homes += service_definition_homes(launcher_text(read_definition(Path(launcher))))
        except (OSError, ValueError, Unverified) as exc:
            return f"starts {launcher}, which {_unreadable(exc)}, so whose home it runs is unknown"
    if not homes:
        return "starts a launcher that names no HERMES_HOME, so whose home it runs is unknown"
    mine = _resolve(home)
    for other in homes:
        if mine is None or _resolve(other.strip().strip('"')) != mine:
            return f"{_OTHER_HOME}{other.strip()}"
    return None


def gateway_state(home: Path) -> dict:
    """The gateway's autostart (a Scheduled Task or Startup-folder login item: installed is enabled) and
    whether a gateway of this home runs; ``launcher_files``: which of the login item's files exist now, so
    a rollback removes only the ones the move wrote."""
    from gateway.status import live_gateway_pid_for_home
    from hermes_cli import gateway_windows as w
    pid = None
    with contextlib.suppress(Exception):
        pid = live_gateway_pid_for_home(home)
    task = w.is_task_registered()
    # A disabled task starts nothing at sign-in: not auto-start (the plan refuses, see _gateway).
    installed = task or w.is_startup_entry_installed()
    state = task_state(w.get_task_name()) if task else None
    enabled = state != "disabled" if task else installed
    foreign = foreign_task(home) if task else foreign_startup_entry(home) if installed else None
    return {"kind": "windows", "installed": installed, "enabled": enabled, "active": pid is not None,
            "running_pid": pid, "unit": w.get_task_name(), "task": task, "foreign": foreign,
            "state_unread": bool(task) and state is None,  # the plan refuses: disabled or not is unknown
            "launcher_files": [str(p) for p in _launcher_paths() if p.exists()]}


def install_gateway() -> None:
    """The Startup-folder login item ``hermes gateway install`` falls back to without administrator rights
    (a Scheduled Task needs them, and an unattended run never opens a UAC prompt), written, not started:
    the start step starts the gateway once the old backend is down."""
    from hermes_cli import gateway_windows as w
    w._install_startup_entry(w._write_task_script())


def uninstall_gateway(before: list[str]) -> None:
    """Remove the login item files the move wrote (*before*: the ones that existed before it), never a
    task or a file that was there already."""
    for path in _launcher_paths():
        if str(path) not in before:
            path.unlink(missing_ok=True)


def _start() -> None:
    from hermes_cli import gateway_windows as w
    if w._gateway_pids():
        return
    w._spawn_detached()
    if not w._wait_for_gateway_ready(timeout_s=30.0):
        raise RuntimeError("the gateway did not stay up after it was started; see logs\\gateway.log")


def gateway_verb(verb: str) -> None:
    """``start`` / ``restart`` / ``stop`` the gateway process. A registered gateway task is never run or
    re-registered here (``hermes gateway start`` repairs an outdated task first, which needs administrator
    rights for one an administrator made): it keeps starting the gateway at sign-in as it is. Enablement is
    the autostart's presence, so ``enable`` / ``disable`` have nothing to do."""
    from hermes_cli import gateway_windows as w
    if verb in ("stop", "restart"):
        if (why := foreign_task(w._hermes_home())) is not None:  # w.stop() ends the task by its name
            raise RuntimeError(f"refusing to {verb} the gateway: its task {w.get_task_name()} {why} (it may "
                               f"belong to another Hermes home)")
        w.stop()
        if not w._wait_for_gateway_absent(timeout_s=30.0):
            raise RuntimeError("the gateway was still running 30 s after it was asked to stop")
    if verb == "restart":
        w._mark_planned_restart()
    if verb in ("start", "restart"):
        _start()
