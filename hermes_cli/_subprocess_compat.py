"""Windows subprocess compatibility helpers.

* ``["npm", ...]`` — on Windows ``npm`` is ``npm.cmd``, a batch shim; ``Popen`` fails with
  WinError 193 because CreateProcessW can't run a ``.cmd`` without ``shell=True``/PATHEXT.
* ``start_new_session=True`` — POSIX ``os.setsid()`` detach; silently ignored on Windows, whose
  equivalent is the ``CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW`` creationflags bundle.
"""

from __future__ import annotations

import errno
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Mapping, NamedTuple, NoReturn, Sequence

__all__ = [
    "FILTER_DISCOVERY_FAILED",
    "IS_WINDOWS",
    "NO_DRIVER_DIFF_FLAGS",
    "NO_LAZY_FETCH_ENV",
    "UPLOAD_PACK_ARGS",
    "WorkspaceGit",
    "agent_job_prefix",
    "bounded_git_probe",
    "bounded_probe_run",
    "expose_pm_git",
    "noninteractive_git_env",
    "noninteractive_repo_git_env",
    "pid_exists_stdlib",
    "pid_is_hermes",
    "popen_detached",
    "resolve_node_command",
    "restore_ambient_pythonpath",
    "selected_git_env",
    "split_command_line",
    "suppress_platform_ver_console",
    "windows_detach_flags",
    "windows_detach_flags_without_breakaway",
    "windows_detach_popen_kwargs",
    "windows_hide_flags",
    "workspace_git",
    "workspace_git_requirement",
]

# Flags that neutralize *attribute-scoped* diff drivers on any diff-rendering git command. A
# malicious repo can name a driver in ``.gitattributes`` (``* diff=evil``) and point it at an
# arbitrary program via ``[diff "evil"] command=/textconv=`` in ``.git/config``; because the
# attacker chooses the name, ``GIT_CONFIG_KEY`` overrides in ``noninteractive_git_env`` cannot
# enumerate it — only these flags do. ``--no-ext-diff`` kills ``command=``; ``--no-textconv`` kills
# ``textconv=``; each alone leaves the other live. Repository-named clean/smudge/process filters
# are handled separately by ``noninteractive_repo_git_env`` at repo-scoped automatic call sites.
NO_DRIVER_DIFF_FLAGS = ("--no-ext-diff", "--no-textconv")

# Only these subcommands accept ``NO_DRIVER_DIFF_FLAGS`` — ``status`` and friends reject them
# (``unknown option``), so the helper gates on this set rather than blanket-prepending.
_DIFF_RENDERING_SUBCOMMANDS = frozenset({"diff", "show", "log", "blame"})
# ``log.showSignature`` makes log/show verify each signed commit with the repository-chosen
# ``gpg.program`` / ``gpg.<format>.program``, whatever the pretty format asks for.
_SIGNATURE_SHOWING_SUBCOMMANDS = frozenset({"show", "log"})

# Options that consume the FOLLOWING token, so that value is never mistaken for the subcommand
# (``-C diff`` is a path; ``-c diff=x`` is a config pair).
_GIT_VALUE_OPTS = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path"}


def run(cmd, **kwargs) -> NoReturn:
    # Shim to suppress old updater work until relaunch. Do not start its installer.
    from hermes_cli._old_updater import stop_historical_updater

    stop_historical_updater("hermes_cli._subprocess_compat.run")


def harden_git_argv(args: Sequence[str]) -> list[str]:
    """Copy of subcommand-first git *args* (no leading ``"git"``) with :data:`NO_DRIVER_DIFF_FLAGS`
    inserted right after a diff-rendering subcommand (plus ``--no-show-signature`` after log/show);
    other subcommands are returned unchanged.

    Pair with :func:`noninteractive_git_env`: the env layer disables fsmonitor/hooks/pager/editor/
    credential sinks, this closes the one class (attacker-named attribute drivers) env cannot reach.
    """
    out = list(args)
    i = 0
    while i < len(out):
        tok = out[i]
        if tok in _GIT_VALUE_OPTS:
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        if tok in _DIFF_RENDERING_SUBCOMMANDS:
            no_signature = ["--no-show-signature"] if tok in _SIGNATURE_SHOWING_SUBCOMMANDS else []
            return out[: i + 1] + list(NO_DRIVER_DIFF_FLAGS) + no_signature + out[i + 1 :]
        return out  # first non-option token is a non-diff subcommand
    return out


IS_WINDOWS = sys.platform == "win32"

# Private launcher-to-child metadata. This is diagnostic state, not user config.
_WINDOWS_GATEWAY_BREAKAWAY_ENV = "_HERMES_GATEWAY_BREAKAWAY"


def split_command_line(line: str) -> list[str]:
    """Split a user-supplied command line into tokens, Windows-safely.

    ``shlex.split`` (posix=True) treats every backslash as an escape, mangling Windows paths. On
    Windows use ``posix=False`` and strip one layer of matching quotes per token; on POSIX this is
    exactly ``shlex.split``. Raises ValueError on unbalanced quotes.

    ``shlex.split(line)`` (posix=True) treats every backslash as an escape character, so Windows paths are
    silently mangled: ``C:\\Users\\me\\out.txt`` becomes ``C:Usersmeout.txt`` — no error, just a wrong path
    that then "succeeds" against a mangled relative filename (#83934) or makes a valid hook script report
    "not executable" (#78293).
    """
    import shlex

    if not IS_WINDOWS:
        return shlex.split(line)
    out: list[str] = []
    for tok in shlex.split(line, posix=False):
        if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ("'", '"'):
            tok = tok[1:-1]
        out.append(tok)
    return out


# -----------------------------------------------------------------------------
# Node ecosystem launcher resolution
# -----------------------------------------------------------------------------


def restore_ambient_pythonpath(env: Mapping[str, str]) -> dict:
    """Re-add the ambient ``PYTHONPATH`` to a child environment that a
    ``build_subprocess_env``-style factory already built.

    No-boot-through-venv: the boot interpreter is the pm STORE python, whose
    imports arrive via ``PYTHONPATH=<repo>;<venv>/site-packages`` (it has no
    editable install). The subprocess-env factories strip Hermes-owned
    PYTHONPATH entries so agent-run children on DIFFERENT interpreter
    versions never load the backend's C extensions — but a child that
    re-execs THIS interpreter (``sys.executable -m hermes_cli.main``) runs
    on the same version and needs those entries back. Prepending keeps the
    launcher's repo-first ordering intact.
    """
    merged = dict(env)
    ambient = os.environ.get("PYTHONPATH")
    if ambient:
        existing = merged.get("PYTHONPATH", "")
        merged["PYTHONPATH"] = (
            ambient + os.pathsep + existing if existing else ambient
        )
    return merged


def resolve_node_command(name: str, argv: Sequence[str]) -> list[str]:
    """Resolve a Node-ecosystem command name (``npm``, ``npx``, ``yarn``…) to an absolute-path argv.

    On Windows these ship as ``.cmd`` batch shims that CreateProcessW won't execute by bare name;
    ``shutil.which`` resolves via PATHEXT to a fully-qualified path whose extension routes it
    through ``cmd.exe /c``.
    """
    resolved = shutil.which(name)
    return [resolved or name, *argv]


# Win32 CreationFlags — defined here because CREATE_NO_WINDOW / DETACHED_PROCESS aren't guaranteed
# to exist on stdlib subprocess for older Pythons or non-Windows builds.
_CREATE_NEW_PROCESS_GROUP = 0x00000200
# DETACHED_PROCESS (0x00000008) is intentionally NOT part of any flag bundle — do not re-add it
# (the recurring console-flash bug #54220 / #56747): (1) MSDN: CREATE_NO_WINDOW "is ignored if used with either
# CREATE_NEW_CONSOLE or DETACHED_PROCESS"; (2) a DETACHED_PROCESS child has NO console, so every
# console-subsystem descendant (git, gh, cmd, node, powershell, …) allocates its own — a visible
# flash per spawn, including inside third-party libraries no per-site sweep can reach. A
# CREATE_NO_WINDOW child instead OWNS a hidden console all descendants inherit (A/B verified on
# Windows 11 by the desktop backend fix, commit aa2ae36c3f: with per-site hide flags neutered,
# naive git/gh/cmd spawns don't flash under a hidden-console parent and do under a console-less one).
# 1. Combining them means DETACHED_PROCESS governs and the no-window bit is dead. 2. See #54220, #56747.
_CREATE_NO_WINDOW = 0x08000000
# Escape any Win32 job object the parent belongs to. Without this a detached child inherits the
# parent's job, and when that parent (Electron, Tauri, Windows Terminal, the Desktop bootstrap
# installer) dies the OS tears down the whole job — taking the "detached" child with it. Critical
# for the post-update gateway watcher spawned from inside Electron's job.
_CREATE_BREAKAWAY_FROM_JOB = 0x01000000


def windows_detach_flags() -> int:
    """Win32 creationflags detaching a child from the parent console/group; 0 elsewhere.

    Pair with the default ``start_new_session=False`` (POSIX uses ``start_new_session=True``).
    CREATE_NEW_PROCESS_GROUP stops Ctrl+C propagating; CREATE_NO_WINDOW gives the child a hidden
    console descendants (git, gh, cmd, node, …) inherit so they don't flash — deliberately replacing
    the old DETACHED_PROCESS approach, which re-created the per-descendant console-flash bug
    (#54220/#56747) at every spawn; CREATE_BREAKAWAY_FROM_JOB escapes Electron/Tauri job objects. A
    job that forbids breakaway yields PermissionError (WinError 5) from Popen: :func:`popen_detached`
    retries with :func:`windows_detach_flags_without_breakaway`. Only for children that must outlive
    this process; an owned child (``process_identity.spawn_owned``) never breaks away.

    Rationale: This both detaches it from the parent's console lifetime (closing the launching terminal
    doesn't CTRL_CLOSE it) AND gives every console-subsystem descendant (git, gh, cmd, node, …) a console to
    inherit, so they don't allocate visible flashing ones. This deliberately replaces the old
    ``DETACHED_PROCESS`` approach: MSDN specifies CREATE_NO_WINDOW is *ignored* when combined with
    DETACHED_PROCESS, and a truly console-less daemon re-creates the per-descendant console-flash bug
    (#54220/#56747) at every spawn — see the note on ``_DETACHED_PROCESS`` above. Electron (Desktop app) and
    Tauri (bootstrap installer) wrap their children in job objects; without breakaway, those children die
    when the parent process exits even though they have their own console. This was the missing flag that
    made the post-update gateway respawn watcher silently die alongside the Tauri updater after the Electron
    Desktop's update flow finished.
    """
    if not IS_WINDOWS:
        return 0
    return _CREATE_NEW_PROCESS_GROUP | _CREATE_NO_WINDOW | _CREATE_BREAKAWAY_FROM_JOB


def windows_detach_flags_without_breakaway() -> int:
    """:func:`windows_detach_flags` minus ``CREATE_BREAKAWAY_FROM_JOB``; 0 on non-Windows."""
    if not IS_WINDOWS:
        return 0
    return _CREATE_NEW_PROCESS_GROUP | _CREATE_NO_WINDOW


def windows_hide_flags() -> int:
    """Win32 creationflags hiding the child's console without detaching it; 0 elsewhere.

    For short-lived synchronous helpers (``taskkill``, ``where``, version probes): no flash, but the
    child stays in the parent's process group and job so Ctrl+C and job teardown still propagate.
    Stdio is inherited, so ``capture_output=True`` works.
    """
    return _CREATE_NO_WINDOW if IS_WINDOWS else 0


_AGENT_JOB_NICE = 10


def agent_job_prefix(command: str = "", *, program: str = "") -> list[str]:
    """argv prefix running an agent's own command (terminal, execute_code, cron script) at a lower
    CPU priority than the Hermes process that started it, so a busy build cannot keep that process
    from answering chats. It is a share, not a cap: an idle core is still used in full.

    ``nice`` execs in place (same pid, exit code, stdio) and the whole process tree inherits it.
    Not ``preexec_fn``, unsafe in a threaded process. Not ``SCHED_IDLE``: a job holding the
    state.db write lock would then be descheduled for long. Hermes's own processes are never
    lowered, nor is a shell ``command`` that starts a Hermes server: it serves every chat, and an
    unprivileged process can never raise its own priority again. Empty on Windows, without
    ``nice``, and for a missing ``program``, so that the spawn itself fails and names it.
    """
    if IS_WINDOWS:
        return []
    from hermes_platform.resolver import locate_command  # health: allow PLC0415 -- this module stays dependency-free for the update bootstrap

    if program and not locate_command(program).command:
        return []
    if command:
        from hermes_cli.server_commands import starts_hermes_server  # health: allow PLC0415 -- this module stays dependency-free for the update bootstrap

        if starts_hermes_server(command):
            return []
    nice = locate_command("nice", known_dirs=("/usr/bin", "/bin")).command
    return [*nice, "-n", str(_AGENT_JOB_NICE)] if nice else []



def no_prompt_git_kwargs() -> dict:
    """``subprocess.run`` kwargs for the updater's network git calls.

    GitHub answers anonymous fetches with HTTP 401 during outages (and for
    unreachable repos); git then prompts ``Username for 'https://github.com':``
    on the inherited terminal and the update sits there forever. Disable the
    prompt so the fetch fails fast into ``_classify_fetch_failure``. Only the
    *prompt* is disabled — a configured credential helper / askpass still
    runs, so a private-fork origin keeps authenticating non-interactively.
    Lives here, dependency-free, because the update hand-off's bootstrap
    interpreter runs the treeless conversion before any dependency exists.
    """
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GCM_INTERACTIVE"] = "Never"
    # Every network git spawn (fetch/pull/shallow heal) runs under a console-less
    # desktop backend on Windows; hide the per-spawn console (#117781).
    return {"stdin": subprocess.DEVNULL, "env": env, "creationflags": windows_hide_flags()}

def suppress_platform_ver_console() -> None:
    """Stub ``platform._syscmd_ver`` on Windows so it never flashes a console. No-op elsewhere.

    ``platform.win32_ver()`` shells out ``cmd /c ver`` without CREATE_NO_WINDOW, so a windowless
    parent (pythonw gateway, kanban workers) flashes a cmd window whenever a dependency touches
    ``platform.uname()`` at import. With the stub, ``win32_ver()`` takes its documented fallback to
    ``sys.getwindowsversion()`` — same data, in-process. Call before heavy imports.
    """
    if not IS_WINDOWS:
        return
    try:
        import platform

        if hasattr(platform, "_syscmd_ver"):
            def _quiet_syscmd_ver(system="", release="", version="",
                                  supported_platforms=("win32", "win16", "dos")):
                return system, release, version

            platform._syscmd_ver = _quiet_syscmd_ver
    except Exception:
        pass  # Purely cosmetic hardening — never let it break startup.


def windows_detach_popen_kwargs() -> dict:
    """Popen kwargs detaching a child on Windows, or ``start_new_session=True`` on POSIX.

    Bare ``start_new_session=True`` is accepted but has no effect on Windows: the child stays
    attached to the parent console and dies when it closes.
    """
    if IS_WINDOWS:
        return {"creationflags": windows_detach_flags()}
    # detached-spawn: ok — the detach helper itself; every call site is checked on its own
    return {"start_new_session": True}


_ERROR_ACCESS_DENIED = 5


def popen_detached(argv, **popen_kwargs) -> subprocess.Popen:
    """``subprocess.Popen`` for a child that must OUTLIVE this process: the one way to detach.

    POSIX: ``start_new_session=True``. Windows: :func:`windows_detach_flags`, so the child escapes a
    job that would take it down with its parent. A job without ``JOB_OBJECT_LIMIT_BREAKAWAY_OK`` (an
    IDE or agent host, Task Scheduler, some service wrappers) refuses ``CREATE_BREAKAWAY_FROM_JOB``
    with ERROR_ACCESS_DENIED; the child is then started inside that job with
    :func:`windows_detach_flags_without_breakaway`, which is the best that parent allows. Any other
    refusal propagates. ``popen_kwargs`` must not carry ``creationflags``/``start_new_session``.
    A child that must die WITH this process uses ``process_identity.spawn_owned`` instead.
    """
    try:
        return subprocess.Popen(argv, **popen_kwargs, **windows_detach_popen_kwargs())  # detached-spawn: ok — the detach helper itself
    except OSError as exc:
        if not IS_WINDOWS or getattr(exc, "winerror", None) != _ERROR_ACCESS_DENIED:
            raise
        return subprocess.Popen(argv, **popen_kwargs, creationflags=windows_detach_flags_without_breakaway())


def reap_in_background(proc: subprocess.Popen) -> None:
    """Reap a detached, fire-and-forget child once it exits; returns at once, never raises.

    A child nobody waits for stays a zombie (STAT=Z) under a long-lived parent: CPython only polls
    abandoned ``Popen`` objects when the same process starts another one, and a process that spawns
    one helper and nothing else (a plugin host, an idle dashboard) never does. A daemon thread
    blocked in ``wait()`` holds that one responsibility and ends with the child; it dies with a
    short-lived parent, whose exit already hands the child to init.
    """
    try:
        # health: allow HX012 -- the thread only wait()s on one child; it reads no profile scope
        threading.Thread(target=proc.wait, name=f"reap-child-{proc.pid}", daemon=True).start()
    except RuntimeError:  # "can't start new thread": the child stays unreaped until its parent exits
        pass


# Read-only probes must never lazy-fetch. In a partial (blobless/treeless) clone a missing object makes
# git spawn ``git fetch`` from the promisor remote, and a probe's timeout kills only its own git: the
# startup update check's ``merge-base --is-ancestor <fresh upstream tip>`` started a ~233k-object
# history download on every launch that ran on orphaned, piling up partial packs. With this set the
# probe fails fast on the missing object instead (git >= 2.44; older git ignores the variable).
NO_LAZY_FETCH_ENV = {"GIT_NO_LAZY_FETCH": "1"}

# ``remote.<name>.uploadpack`` is a shell command git runs on THIS host for a local-path remote, and
# git keeps the FIRST value it reads, so a command-scope override cannot outrank the repository's.
# Only the command-line option does; internal fetch/ls-remote of a repository Hermes did not create
# pass it. (Over ssh the value names the remote-side program, so a custom remote path is not used.)
# The option reaches neither a submodule fetch (those fetches also pass --no-recurse-submodules) nor
# the lazy fetch of a partial clone (``noninteractive_repo_git_env`` sets GIT_NO_LAZY_FETCH).
UPLOAD_PACK_ARGS = ("--upload-pack=git-upload-pack",)
# Transports automatic git on a user workspace may use (``noninteractive_repo_git_env``). Overrides
# every ``protocol.*.allow`` a repository sets, so its ``ext::`` URL or ``remote.<name>.vcs`` helper
# path cannot start a program; a custom remote helper (``codecommit::``, ``hg::``) is refused too.
_INTERNAL_GIT_PROTOCOLS = "file:git:ssh:http:https"


# GIT_CONFIG_KEY_n/VALUE_n overrides for internal git children: no credential/askpass prompts, no
# repo-configured fsmonitor/hooks/pager/editor/external-diff programs.
_GIT_CONFIG_INJECT_PREFIXES = ("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
# Variables that point git at a repository other than its cwd (credential/ssh variables stay).
_GIT_LOCATION_ENV = ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
                     "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_NAMESPACE")
_GIT_CONFIG_OVERRIDES = {
    "credential.helper": "",
    "core.askPass": "",
    "core.fsmonitor": "false",
    "core.untrackedCache": "false",
    "core.hooksPath": os.devnull,
    "core.pager": "cat",
    "core.editor": "true",
    "sequence.editor": "true",
    "diff.external": "",
    # A repository's ``format.pretty`` (or a ``pretty.<name>`` alias it names) could add ``%G``
    # placeholders, which verify signatures with its ``gpg.program`` even under
    # --no-show-signature; internal log/show use git's built-in default.
    "format.pretty": "medium",
    # Run as a shell command against each alternate on fetch; ``true`` advertises no extra tips.
    "core.alternateRefsCommand": "true",
    # Hermes parses diff/log text; a repo's `color.ui`/`color.diff = always` wraps every line in ANSI
    # codes (the review pane then finds no `@@` hunk and shows nothing) and `diff.suppressBlankEmpty`
    # drops the ' ' marker on blank context lines. Command-scope config outranks the repo's own.
    "color.ui": "false",
    "color.diff": "false",
    "diff.suppressBlankEmpty": "false",
    # ssh itself bypasses stdin=DEVNULL/GIT_TERMINAL_PROMPT and opens /dev/tty directly — an
    # unknown host key (or password auth) prompts there and steals the caller's terminal (#104591).
    # BatchMode makes ssh fail instead of prompting; a working ssh-agent still succeeds. Injected
    # at the config layer so an explicit user GIT_SSH_COMMAND (env) still takes precedence.
    "core.sshCommand": "ssh -o BatchMode=yes",
}

# PuTTY-family clients take ``-batch``, not ``-o BatchMode``; Git's own plink detection uses these names.
_PLINK_NAME_RE = re.compile(r"^(?:tortoise(?:git)?)?plink(?:\.exe)?$", re.IGNORECASE)
_SSH_EXECUTABLE_RE = re.compile(r"""^\s*(?:"([^"]+)"|'([^']+)'|(\S+))""")
# Any explicit batch choice (``BatchMode=no`` included) is the user's call and is left alone.
_SSH_BATCH_CHOICE_RE = re.compile(r"(?:^|\s)-batch(?:\s|$)|batchmode", re.IGNORECASE)


def _batch_flag(client: str) -> str:
    """The no-prompt flag of the ssh client at path *client*."""
    return "-batch" if _PLINK_NAME_RE.match(_client_name(client)) else "-o BatchMode=yes"


def _client_name(client: str) -> str:
    return re.split(r"[/\\]", client)[-1]


def _with_batch_flag(command: str) -> str:
    """*command* with its client's no-prompt flag inserted right after the executable. A command that
    starts the client through another program (``env X=1 ssh``, ``SSH_AUTH_SOCK=... ssh``) is left
    alone: that program would take the flag as its own option and every fetch would fail."""
    match = _SSH_EXECUTABLE_RE.match(command)
    if not match or _SSH_BATCH_CHOICE_RE.search(command):
        return command
    client = next(g for g in match.groups() if g)
    flag, name = _batch_flag(client), _client_name(client).lower()
    if flag != "-batch" and name not in {"ssh", "ssh.exe"} and command[match.end():].strip():
        return command
    return f"{command[:match.end()]} {flag}{command[match.end():]}"


def _internal_ssh_command(env: Mapping[str, str]) -> str:
    """``core.sshCommand`` for internal git: the user's ``GIT_SSH`` client when set (the config
    pin outranks ``GIT_SSH``, so pinning plain ssh would silently swap out e.g. TortoiseGitPlink
    and its Pageant keys), else OpenSSH, either way in batch mode. ``GIT_SSH`` is a literal path and
    the pin runs through a POSIX shell, so the path is quoted (``C:\\PuTTY\\plink.exe`` loses its
    backslashes otherwise)."""
    client = (env.get("GIT_SSH") or "").strip().strip("\"'")
    if not client:
        return _GIT_CONFIG_OVERRIDES["core.sshCommand"]
    return f"{shlex.quote(client)} {_batch_flag(client)}"


def _safe_directory_cache_key(env: Mapping[str, str]) -> tuple:
    """Everything that decides which files ``git config --system/--global`` reads, plus the
    global candidates' ``file_cache_version`` so an edit to ``~/.gitconfig`` is picked up without a restart."""
    home = env.get("HOME", "")
    xdg = env.get("XDG_CONFIG_HOME") or os.path.join(home, ".config")
    candidates = (
        env.get("GIT_CONFIG_SYSTEM") or "/etc/gitconfig",
        env.get("GIT_CONFIG_GLOBAL") or os.path.join(home, ".gitconfig"),
        os.path.join(xdg, "git", "config"),
    )
    from utils import file_cache_version
    stamps = []
    for path in candidates:
        try:
            stamps.append(file_cache_version(path))
        except OSError:
            stamps.append(None)
    return (
        env.get("GIT_CONFIG_GLOBAL"), env.get("GIT_CONFIG_SYSTEM"), env.get("GIT_CONFIG_NOSYSTEM"),
        home, env.get("XDG_CONFIG_HOME"), env.get("PATH"), *stamps,
    )


_safe_directory_cache: dict[tuple, list[str]] = {}


def _git_resolver():
    """Import ``hermes_platform.resolver.git`` lazily; returns None during cold bootstrap
    when ``hermes_platform`` is not yet on ``sys.path``."""
    try:
        from hermes_platform.resolver import git as git_resolver
        return git_resolver
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".", 1)[0] == "hermes_platform":
            return None
        raise


def _git_usable(env: Mapping[str, str] | None = None) -> bool:
    resolver = _git_resolver()
    return True if resolver is None else resolver.resolve_usable_git(env) is not None


def _git_argv0_unusable(
    argv: Sequence[str],
    env: Mapping[str, str] | None = None,
    *,
    cwd: str | os.PathLike[str] | None = None,
) -> bool:
    if not argv:
        return False
    resolver = _git_resolver()
    if resolver is None:
        return False
    return resolver.is_git_command(argv[0], cwd=cwd) and not resolver.is_usable_git_command(argv[0], env, cwd=cwd)


def _user_safe_directories(base_env: Mapping[str, str]) -> list[str]:
    """The user's configured ``safe.directory`` values, in git's own effective order.

    Read with ``git config -z --get-all`` under *base_env* (the caller's untouched environment) so
    an explicit ``GIT_CONFIG_GLOBAL``/``GIT_CONFIG_SYSTEM`` still points at the file the user means.
    Best-effort: any failure (git missing, malformed config, timeout) yields no entries and leaves
    the caller exactly as it behaved before. Memoised per process on the inputs that select the
    config files (and the global file's mtime): ``noninteractive_git_env()`` runs on every internal
    git call, including the startup banner probe, and two ``git config`` children per call is
    ~10 ms against ~0.2 ms for the rest of the function.

    ``safe.directory`` is an *ordered* multi-valued setting and an empty value resets every entry
    seen so far, so a user can revoke a system-wide ``safe.directory=*`` and then name only the
    repositories they actually trust. Order and empty resets are therefore policy, not formatting:
    scopes are read lowest-precedence first (system, then global) and every value is preserved
    verbatim -- no de-duplication (it is a sequence, not a set) and no dropping of the reset
    marker, either of which would resurrect a revoked wildcard and widen trust. ``-z`` keeps a
    value containing whitespace or a newline as the single entry git reads it as.
    """
    if not _git_usable(base_env):
        return []
    cache_key = _safe_directory_cache_key(base_env)
    cached = _safe_directory_cache.get(cache_key)
    if cached is not None:
        return list(cached)
    env = dict(base_env)
    # --get-all itself must not be derailed by ambient injection or an interactive prompt.
    for key in list(env):
        if key == "GIT_CONFIG_PARAMETERS" or key.startswith(_GIT_CONFIG_INJECT_PREFIXES):
            env.pop(key, None)
    env.pop("GIT_CONFIG_COUNT", None)
    env["GIT_TERMINAL_PROMPT"] = "0"
    values: list[str] = []
    for scope in ("--system", "--global"):
        try:
            proc = subprocess.run(
                ["git", "config", scope, "-z", "--get-all", "safe.directory"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=5, stdin=subprocess.DEVNULL, env=env, check=False,
                creationflags=windows_hide_flags(),
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode != 0:
            continue
        # -z terminates every value with NUL, so the trailing split field is always empty and is
        # not a config entry; interior empty fields are real reset markers and must survive.
        records = proc.stdout.split("\0")
        if records and records[-1] == "":
            records.pop()
        values.extend(records)
    _safe_directory_cache[cache_key] = list(values)
    return values


def selected_git_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """PM's full Git environment, or the original base for system-Git fallback.

    Keep lazy acquisition under PM's policy (not just installed-package lookup).
    Unsupported targets and failed acquisition must not disable a working system
    Git. Callers apply their own config/security isolation after selection.
    """
    env = dict(base if base is not None else os.environ)
    try:
        from pm import ensure

        return ensure("git", base_env=env).env
    except Exception:
        return env


def expose_pm_git(project_root: Path) -> None:
    """Put PM's git on PATH, and in PM's facts, for a Windows git checkout.

    install.ps1 stages the pinned Git for Windows into PM's store for its own
    process only, and PM's facts never record it, so every later bare ``git``
    (``hermes update``, the source-completion stamp, plugin installs, doctor)
    died with ``[WinError 2]``. A git found under PM's store is that unrecorded
    copy inherited from the installer, so it is recorded too. Callers are
    explicit user actions (like ``ensure_tools_for_sync``), so acquire PM's git
    outright; children inherit the PATH. The machine's own git, and a git-less
    ZIP install that never runs git, are untouched. Raises what ``pm.ensure``
    raises.
    """
    if sys.platform != "win32" or not (Path(project_root) / ".git").exists():
        return
    from hermes_platform.resolver import locate_command
    from pm.paths import store_root

    found = locate_command("git").command
    if found and not Path(found[0]).resolve().is_relative_to(store_root()):
        return
    from pm import ensure

    env = ensure("git", explicit=True).env
    path = next((value for key, value in env.items() if key.upper() == "PATH"), None)
    if path:
        os.environ["PATH"] = path


def noninteractive_git_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Environment for *internal* git invocations that must never prompt.

    Copy of ``base`` (default ``os.environ``) with ``GIT_TERMINAL_PROMPT=0`` (fail instead of
    prompting), ``GIT_OPTIONAL_LOCKS=0`` (a read-only probe killed at its timeout cannot orphan
    ``index.lock``), ``GCM_INTERACTIVE=Never`` (no Git Credential Manager dialog), and isolated git
    config: inherited ``GIT_CONFIG_*`` injection, global/system config, pagers, editors, fsmonitor,
    external diff and hooks are all disabled so a user's repo/global config cannot hang or mutate
    Hermes's plumbing calls. ``core.sshCommand`` is pinned to ``ssh -o BatchMode=yes`` so the ssh
    child of a fetch/ls-remote fails instead of prompting — ssh bypasses ``stdin=DEVNULL`` and
    opens ``/dev/tty`` directly (#104591); an agent-authenticated ssh still succeeds, and an
    explicit user ``GIT_SSH_COMMAND`` env var still takes precedence over this config-layer pin.
    ``GIT_ASKPASS``/``SSH_ASKPASS`` env vars are left alone, but OpenSSH BatchMode disables
    passphrase/password prompts, including SSH askpass. Usable keys and ssh-agent authentication
    still work; Git's own working askpass helper is unaffected. Pair with
    ``stdin=subprocess.DEVNULL``. Internal plumbing only — the agent-facing terminal tool has its
    own policy layer and visible PTY.

    Hermes shells out to git from many non-interactive contexts — plugin install/update, profile
    distribution staging, worktree base fetches, desktop review-pane fetch/push.
    When the remote is private, misconfigured, or requires auth, git's default behavior is to prompt on the
    inherited terminal (or via an askpass helper), which silently hangs the operation until its timeout — or
    forever at call sites without one. Ported from openai/codex#34540 / #34612 ("detach non-interactive
    subprocesses from stdin"): a background tool invocation must fail fast with a readable error, not wait
    for input nobody can type.
    """
    env = dict(base if base is not None else os.environ)
    # Captured before the isolation below rewrites GIT_CONFIG_GLOBAL/SYSTEM to /dev/null --
    # reading after that point would resolve the user's config to an empty file.
    safe_directories = _user_safe_directories(base if base is not None else os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["GCM_INTERACTIVE"] = "Never"
    # Drop caller-supplied config injection; the GIT_CONFIG_COUNT block is rebuilt below so
    # ambient -c values cannot re-enable pagers, hooks, fsmonitor, editors or credential prompts.
    for key in list(env):
        if key == "GIT_CONFIG_PARAMETERS" or key.startswith(_GIT_CONFIG_INJECT_PREFIXES):
            env.pop(key, None)
    env.pop("GIT_CONFIG_COUNT", None)
    # An inherited GIT_DIR/GIT_WORK_TREE (a dotfiles alias, a git hook) retargets the call at the
    # user's other repo instead of the cwd the caller names; a plugin's stash/reset would act on
    # it (#146032). A caller that needs one sets it on the returned env.
    for key in _GIT_LOCATION_ENV:
        env.pop(key, None)
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_SYSTEM"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_PAGER"] = "cat"
    env["PAGER"] = "cat"
    env["GIT_EDITOR"] = "true"
    # An explicit GIT_SSH_COMMAND outranks core.sshCommand, so it gets the batch flag itself
    # (a custom identity like ``ssh -i key`` otherwise prompts for an unknown host key on /dev/tty).
    if env.get("GIT_SSH_COMMAND"):
        env["GIT_SSH_COMMAND"] = _with_batch_flag(env["GIT_SSH_COMMAND"])
    overrides = list({**_GIT_CONFIG_OVERRIDES, "core.sshCommand": _internal_ssh_command(env)}.items())
    # safe.directory is honoured ONLY from global/system config (git rejects it from repo-level
    # config so a hostile repo cannot self-authorise), and both are blanked just above. Without
    # re-injection every internal git call fails "detected dubious ownership" on any repo whose
    # st_uid != geteuid() -- NFS/CIFS mounts without idmapping, shared checkouts, containers with
    # a remapped uid -- even though the user's own `git config --global --add safe.directory` is
    # correctly set and their interactive git works fine. Carried over the GIT_CONFIG_KEY_n
    # channel, which survives GIT_CONFIG_GLOBAL=/dev/null. Read-only and non-widening: the values
    # are replayed in git's own effective order, empty reset markers included (see
    # _user_safe_directories), so a global reset still revokes a system-wide wildcard exactly as it
    # does for the user's interactive git. Appended last, but the hardening overrides above are
    # distinct keys, so they are unaffected by ordering within safe.directory.
    overrides.extend(("safe.directory", value) for value in safe_directories)
    env["GIT_CONFIG_COUNT"] = str(len(overrides))
    for idx, (key, value) in enumerate(overrides):
        env[f"GIT_CONFIG_KEY_{idx}"] = key
        env[f"GIT_CONFIG_VALUE_{idx}"] = value
    return env


_FILTER_COMMAND_KEY = re.compile(r"^filter\..*\.(?:clean|smudge|process)$", re.IGNORECASE | re.DOTALL)
# git 2.54+ runs ``hook.<name>.command`` for every event ``hook.<name>.event`` lists, whatever
# core.hooksPath says. The event-level ``hook.<event>.enabled`` switch is void once a repository also
# sets ``hook.<event>.command``, so each discovered name is disabled on its own.
_HOOK_EVENT_KEY = re.compile(r"^hook\.(.*)\.event$", re.IGNORECASE | re.DOTALL)  # an empty name runs too
# ``includeIf`` is evaluated against the CURRENT checkout: ``onbranch:`` against the current branch,
# ``gitdir:`` against the current git dir (``.git/worktrees/<name>`` during ``worktree add``), so
# the spawned git can load an include this discovery's ``--includes`` skipped. Every include target
# is therefore read directly, whatever its condition, and its filter names are neutralized too.
# Global/system config is already /dev/null, so only repo-local includes reach this.
_INCLUDE_IF_KEY = re.compile(r"^includeif\..*\.path$", re.IGNORECASE)
# Any include (conditional or not) inside an include target: discovery does not walk it twice.
_INCLUDE_KEY = re.compile(r"^include(?:if\..*)?\.path$", re.IGNORECASE)
# `git config --get-regexp` pattern for the keys discovery reads (filter commands and includes).
_DISCOVERY_KEYS_REGEXP = (r"^(filter\..*\.(clean|smudge|process)|hook\..*\.event|include\.path|includeif\..*\.path"
                          r"|extensions\.partialclone|remote\..*\.promisor)$")
# Each include target costs one bounded spawn on every hardened git call; refuse past this many.
_MAX_INCLUDE_TARGETS = 16
# Each discovered key costs two env entries; a repo with tens of thousands of filters would make
# every spawn fail with E2BIG ("Argument list too long"), so refuse past a generous cap.
_MAX_FILTER_KEYS = 256
# Repositories (superproject + nested submodules) walked per hardened call; refuse past this many.
_MAX_SUBMODULE_REPOS = 64
# Stand-in stderr for a git call refused because filter discovery could not be trusted.
FILTER_DISCOVERY_FAILED = "git filter discovery failed"
# Discovery output is read as the bytes git stores: config names and include paths may be any bytes,
# and a UTF-8 locale makes git's ``--get-regexp`` skip a name that is not valid UTF-8.
_DISCOVERY_DECODE = "surrogateescape"
_DISCOVERY_LOCALE = {"LC_ALL": "C"}
# First git that reads GIT_CONFIG_COUNT/KEY/VALUE, which carry every workspace pin.
_MIN_WORKSPACE_GIT = (2, 31, 0)
# GIT_NO_LAZY_FETCH (promisor-remote.c): 2.45.1 and later, and these maintenance releases of older
# lines (minor -> first patch), checked against the tagged sources. Same table as the Desktop app.
_NO_LAZY_FETCH_SINCE = (2, 45, 1)
_NO_LAZY_FETCH_BACKPORTS = {39: 4, 40: 2, 41: 1, 42: 2, 43: 4, 44: 1}
# A key that makes the repository a partial clone, whose missing objects git fetches on demand.
_PARTIAL_CLONE_KEY = re.compile(r"^(?:extensions\.partialclone|remote\..*\.promisor)$", re.IGNORECASE | re.DOTALL)


def _honours_no_lazy_fetch(version: tuple[int, int, int]) -> bool:
    major, minor, patch = version
    return version >= _NO_LAZY_FETCH_SINCE or (major == 2 and patch >= _NO_LAZY_FETCH_BACKPORTS.get(minor, 1 << 30))


# (git path, version) -> measured by _probe_no_lazy_fetch, once per process.
_LAZY_FETCH_PROBED: dict[tuple[str, tuple[int, int, int]], bool] = {}


def _lazy_fetch_honoured(git: str, version: tuple[int, int, int], env: Mapping[str, str]) -> bool:
    """Whether *git* honours GIT_NO_LAZY_FETCH. An upstream release with the fix is trusted by its
    version; any other git is measured, because distributions backport the fix without changing
    ``git --version`` (Ubuntu 24.04's 2.43.0 carries it)."""
    if _honours_no_lazy_fetch(version):
        return True
    key = (git, version)
    if key not in _LAZY_FETCH_PROBED:
        _LAZY_FETCH_PROBED[key] = _probe_no_lazy_fetch(git, env)
    return _LAZY_FETCH_PROBED[key]


def _probe_no_lazy_fetch(git: str, env: Mapping[str, str]) -> bool:
    """Clone a one-file local repository with ``--filter=blob:none`` and read the missing blob with
    GIT_NO_LAZY_FETCH set: a git that honours it fails the read and the blob stays missing. Any
    other outcome (a step failing, the blob fetched) reads as not honoured."""
    env = {**env, "GIT_NO_LAZY_FETCH": "1", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull,
           "GIT_CONFIG_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0"}
    try:
        with tempfile.TemporaryDirectory(prefix="hermes-lazy-fetch-") as tmp:
            src, dst = Path(tmp, "src"), Path(tmp, "dst")

            def git_ok(*args: str) -> subprocess.CompletedProcess | None:
                proc = bounded_probe_run([git, *args], timeout=10, env=env)
                return proc if proc is not None and proc.returncode == 0 else None

            if git_ok("init", "-q", str(src)) is None:
                return False
            (src / "f").write_text("probe\n", encoding="utf-8")
            blob = None
            if (git_ok("-C", str(src), "add", "f")
                    and git_ok("-C", str(src), "-c", "user.name=hermes", "-c", "user.email=hermes@localhost",
                               "-c", "commit.gpgsign=false", "commit", "-q", "-m", "probe")
                    and git_ok("-C", str(src), "config", "uploadpack.allowFilter", "true")):
                blob = git_ok("-C", str(src), "rev-parse", "HEAD:f")
            if blob is None or git_ok("-c", "protocol.file.allow=always", "clone", "-q", "--bare",
                                      "--filter=blob:none", src.as_uri(), str(dst)) is None:
                return False
            sha = blob.stdout.strip()
            read = bounded_probe_run([git, "-C", str(dst), "cat-file", "-p", sha], timeout=10, env=env)
            listed = git_ok("-C", str(dst), "rev-list", "--objects", "--missing=print", "--all")
            return (read is not None and read.returncode != 0 and listed is not None
                    and f"?{sha}" in listed.stdout.split())
    except OSError:  # a full or unwritable temp dir: unmeasured, so not honoured
        return False


def supports_no_lazy_fetch(git: str, env: Mapping[str, str]) -> bool:
    """Can this exact executable safely operate on a newly created partial clone?"""
    version = _read_git_version(git, env)
    return version is not None and _lazy_fetch_honoured(git, version, env)


def workspace_git_requirement(cwd: str | os.PathLike[str], base: Mapping[str, str] | None = None) -> str | None:
    """The git upgrade :func:`noninteractive_repo_git_env` needs for *cwd*, as user-facing text, or
    None when the git version is not why it refuses."""
    env = noninteractive_git_env(_workspace_base(base))
    resolved = _workspace_git(env)
    if resolved is None or resolved[1] < _MIN_WORKSPACE_GIT:
        return "git 2.31 or newer"
    git, version = resolved
    if _lazy_fetch_honoured(git, version, env):
        return None
    probe = _discovery_probe(git, ["-C", str(cwd), "config", "--get-regexp",
                              r"^(extensions\.partialclone|remote\..*\.promisor)$"], env)
    if probe is not None and probe.returncode == 1:
        return None
    return "git 2.45.1 or newer (or 2.39.4, 2.40.2, 2.41.1, 2.42.2, 2.43.4, 2.44.1) for a partial clone"


def _discovery_probe(git: str, args: Sequence[str], env: Mapping[str, str], timeout: float = 2):
    """:func:`bounded_probe_run` of ``git *args`` for discovery: byte locale, and stdout read as bytes
    and decoded here, because text mode translates a carriage return inside a config name or path."""
    proc = bounded_probe_run([git, *args], timeout=timeout, env={**env, **_DISCOVERY_LOCALE}, text=False)
    if proc is None:
        return None
    return subprocess.CompletedProcess(proc.args, proc.returncode, proc.stdout.decode("utf-8", _DISCOVERY_DECODE), "")


def _round_trips(text: str) -> bool:
    """Whether *text* (decoded with surrogateescape) reaches a child's env or a path as git's bytes."""
    try:
        return os.fsencode(text) == text.encode("utf-8", _DISCOVERY_DECODE)
    except UnicodeError:
        return False


def _child_expanduser(value: str, env: Mapping[str, str]) -> str | None:
    """*value* with a leading ``~/`` expanded as the git child does: from *env*'s HOME, not this
    process's (None when the child has no HOME)."""
    if value != "~" and not value.startswith("~/"):
        return os.path.expanduser(value)  # ``~user/``: git reads the same passwd entry
    home = env.get("HOME")
    return home + value[1:] if home else None


def _repo_filter_names(git: str, cwd: str | os.PathLike[str], env: Mapping[str, str]) -> list[str] | None:
    """Filter-command and include keys git would load for the repository at *cwd*, or None when
    discovery cannot be trusted (see :func:`noninteractive_repo_git_env`)."""
    # bounded_probe_run, not subprocess.run: Windows' post-timeout communicate() can deadlock and
    # a bare spawn flashes a console. (Not bounded_git_probe: rc 1 = "no filters" is a verdict.)
    # One probe lists the filter keys and the include paths with their origin file: -z --show-origin
    # yields "file:<origin>", "<key>\n<value>" pairs.
    proc = _discovery_probe(
        git, ["-C", str(cwd), "config", "--includes", "--show-origin", "-z", "--get-regexp",
         _DISCOVERY_KEYS_REGEXP],
        env,
    )
    if proc is None or proc.returncode not in (0, 1):
        return None
    names: list[str] = []
    targets: set[Path] = set()
    toplevel: Path | None = None
    fields = proc.stdout.split("\0")
    for origin, entry in zip(fields[0::2], fields[1::2]):
        key, _, value = entry.partition("\n")
        if not _INCLUDE_IF_KEY.fullmatch(key):
            names.append(key)
            continue
        # ``%(prefix)/`` names git's install prefix, which this walk does not resolve.
        if not origin.startswith("file:") or value.startswith("%(prefix)/") or not _round_trips(value):
            return None
        origin_path = Path(origin[len("file:"):])
        if not origin_path.is_absolute():
            # git prints repo-local origins relative to the worktree top level, not to *cwd*.
            if toplevel is None:
                top = _discovery_probe(git, ["-C", str(cwd), "rev-parse", "--show-toplevel"], env)
                if top is None or top.returncode != 0:
                    return None
                toplevel = Path(top.stdout.removesuffix("\n"))  # a checkout path may end in a space
            origin_path = toplevel / origin_path
        # A relative include path resolves against the directory of the config file naming it.
        expanded = _child_expanduser(value, env)
        if expanded is None:
            return None
        target = (origin_path.parent / expanded).resolve()
        if target in targets or not target.exists():
            continue  # already read, or missing (git skips a missing include file)
        if not target.is_file() or len(targets) >= _MAX_INCLUDE_TARGETS:
            return None  # a FIFO/device/directory, or too many targets to read on every call
        targets.add(target)
        probe = _discovery_probe(
            git, ["config", "--file", str(target), "--name-only", "-z", "--get-regexp", _DISCOVERY_KEYS_REGEXP],
            env,
        )
        if probe is None or probe.returncode not in (0, 1):
            return None
        found = probe.stdout.split("\0")
        # An include inside an include target would need the same walk again; refuse instead.
        if any(_INCLUDE_KEY.fullmatch(name) for name in found):
            return None
        names.extend(found)

    return names


def _initialized_submodules(git: str, cwd: str | os.PathLike[str], env: Mapping[str, str]) -> list[Path] | None:
    """Checked-out submodule roots (gitlinks with a ``.git`` entry) of the repository at *cwd*."""
    # ``:/`` lists the whole index from any subdirectory; paths stay relative to *cwd*. A non-zero
    # exit (not a repository, unreadable index) is "no submodules": status would die on the same
    # index read. Only a timeout is untrusted.
    proc = _discovery_probe(git, ["-C", str(cwd), "ls-files", "--stage", "-z", ":/"], env, timeout=5)
    if proc is None:
        return None
    if proc.returncode != 0:
        return []
    roots = []
    for entry in proc.stdout.split("\0"):
        meta, _, path = entry.partition("\t")
        if meta.startswith("160000 ") and os.path.lexists(Path(cwd) / path / ".git"):
            roots.append(Path(cwd) / path)
    return roots


def _read_git_version(git: str, env: Mapping[str, str]) -> tuple[int, int, int] | None:
    proc = bounded_probe_run([git, "--version"], timeout=5, env=env)
    match = re.match(r"git version (\d+)\.(\d+)(?:\.(\d+))?", proc.stdout) if proc and proc.returncode == 0 else None
    return (int(match[1]), int(match[2]), int(match[3] or 0)) if match else None


# (absolute path, mtime, inode, DEVELOPER_DIR) -> version; a binary replaced in place gets a new key.
_GIT_VERSIONS: dict[tuple, tuple[int, int, int]] = {}


def _workspace_git(env: Mapping[str, str]) -> tuple[str, tuple[int, int, int]] | None:
    """Absolute path and version of the ``git`` that *env* resolves. Guarded calls spawn that path
    (Windows' CreateProcess search would not follow *env*'s PATH for a bare ``git``)."""
    resolver = _git_resolver()
    # Without hermes_platform (cold bootstrap) automatic workspace git is skipped rather than guessed.
    git = resolver.inspect_git(env).executable if resolver else None
    if git is None:
        return None
    git = os.path.abspath(git)
    try:
        stat = os.stat(git)
    except OSError:
        return None
    developer_dir = env.get("DEVELOPER_DIR", "")
    # macOS's /usr/bin/git shim follows xcode-select, which can change without touching the shim.
    # Elsewhere /usr/bin/git is the real binary, keyed by its own stat like any other path.
    if (resolver and not developer_dir and sys.platform == "darwin"
            and os.path.realpath(git) == os.path.realpath(resolver.APPLE_GIT_STUB)):
        version = _read_git_version(git, env)
        return (git, version) if version else None
    key = (git, stat.st_mtime_ns, stat.st_ino, developer_dir)
    if key not in _GIT_VERSIONS:
        version = _read_git_version(git, env)
        if version is None:
            return None
        _GIT_VERSIONS[key] = version
    return git, _GIT_VERSIONS[key]


def _workspace_base(base: Mapping[str, str] | None) -> dict[str, str]:
    """*base* without the inherited variables that would make workspace git read other config or
    run another binary. Applied before noninteractive_git_env, whose own preliminary git lookups
    (``safe.directory``, usability) must not run a repository's ``git`` either."""
    env = dict(base if base is not None else os.environ)
    # ``git config`` reads GIT_CONFIG as its only file, other commands ignore it: discovery would
    # read a different config than the guarded command runs with.
    env.pop("GIT_CONFIG", None)
    # git puts GIT_EXEC_PATH first on its children's PATH, resolved against the call's cwd when
    # relative: a workspace directory would supply the helpers git runs. git's built-in exec path is used.
    env.pop("GIT_EXEC_PATH", None)
    # Pathspec modes change what discovery's ``:/`` lists (GIT_LITERAL_PATHSPECS makes it a filename,
    # hiding submodules that status still enters); git's default reading is used for both.
    for name in ("GIT_LITERAL_PATHSPECS", "GIT_GLOB_PATHSPECS", "GIT_NOGLOB_PATHSPECS", "GIT_ICASE_PATHSPECS"):
        env.pop(name, None)
    # POSIX resolves a bare ``git`` from this PATH after chdir to the call's own cwd, so a relative
    # entry could select a repository's own ``git`` and a different binary per call site. Only
    # absolute entries are kept: the version gate then checks the binary every automatic call runs.
    if os.name != "nt" and "PATH" in env:
        env["PATH"] = os.pathsep.join(entry for entry in env["PATH"].split(os.pathsep) if os.path.isabs(entry))
    return env


def noninteractive_repo_git_env(
    cwd: str | os.PathLike[str],
    base: Mapping[str, str] | None = None,
) -> dict[str, str] | None:
    """Harden internal git for one repository, including named clean/smudge/process filters.

    The static environment can pin fixed config keys such as core.fsmonitor and
    core.hooksPath, but a repository chooses filter driver names through .gitattributes.
    Discover the effective filter command keys for this checkout and append empty command
    overrides plus required=false to the already-isolated config block; every configured hook
    name (``hook.<name>.event``) is disabled the same way. Discovery is
    bounded and fail-closed: if filter discovery cannot be trusted, callers skip the
    automatic git operation instead of running with only partial hardening.
    """
    guarded = _guarded_workspace(cwd, base)
    return guarded[1] if guarded else None


def _guarded_workspace(
    cwd: str | os.PathLike[str], base: Mapping[str, str] | None
) -> tuple[str, dict[str, str]] | None:
    """:func:`noninteractive_repo_git_env` with the absolute ``git`` its gate and discovery ran."""
    clean = _workspace_base(base)
    if not _git_usable(clean):
        return None
    env = noninteractive_git_env(clean)
    # Every pin travels in GIT_CONFIG_COUNT/KEY/VALUE, which git before 2.31 ignores.
    resolved = _workspace_git(env)
    if resolved is None or resolved[1] < _MIN_WORKSPACE_GIT:
        return None
    git, version = resolved
    # Transport of a workspace Hermes did not create (its automatic fetch/ls-remote, a lazy fetch): an
    # empty GIT_PROXY_COMMAND skips the repository's ``core.gitProxy``, and GIT_ALLOW_PROTOCOL overrides
    # its ``protocol.*.allow`` for ``ext::`` URLs and ``remote.<name>.vcs`` helpers. A caller's own
    # values are kept; plugin and profile clones and user-clicked pushes use noninteractive_git_env.
    env.setdefault("GIT_PROXY_COMMAND", "")
    env.setdefault("GIT_ALLOW_PROTOCOL", _INTERNAL_GIT_PROTOCOLS)
    # A partial clone fetches a missing object from its promisor remote without the caller's
    # --upload-pack pin, so a repository-chosen uploadpack would run; automatic git fails soft instead.
    env.update(NO_LAZY_FETCH_ENV)
    # ``status``/``diff`` recurse into every checked-out submodule to report it dirty, and that
    # nested git loads the SUBMODULE's own config, filters included (openai/codex#60669). The
    # neutralizing overrides travel in the inherited env, so discover each submodule's names too.
    names: list[str] = []
    pending, visited = [Path(cwd)], 0
    while pending:
        repo = pending.pop()
        visited += 1
        found = _repo_filter_names(git, repo, env) if visited <= _MAX_SUBMODULE_REPOS else None
        subs = _initialized_submodules(git, repo, env) if found is not None else None
        if found is None or subs is None:
            return None
        names.extend(found)
        pending.extend(subs)

    keys: list[str] = []
    required: list[str] = []
    hooks: list[str] = []
    seen: set[str] = set()
    partial = False
    # Dedup on the exact key name git prints: section and variable lowercased, subsection case kept,
    # and ``[filter "Evil"]`` is a different driver from ``[filter "evil"]``.
    for raw in names:
        key = raw.strip()
        partial = partial or bool(_PARTIAL_CLONE_KEY.fullmatch(key))
        hook = _HOOK_EVENT_KEY.fullmatch(key)
        if not key or key in seen or not (hook or _FILTER_COMMAND_KEY.fullmatch(key)):
            continue
        if not _round_trips(key):  # the pin could not name it
            return None
        seen.add(key)
        if hook:
            hooks.append(f"hook.{hook.group(1)}.enabled")
        else:
            keys.append(key)
            required_key = key.rsplit(".", 1)[0] + ".required"
            if required_key not in seen:
                seen.add(required_key)
                required.append(required_key)
        if len(keys) + len(hooks) > _MAX_FILTER_KEYS:
            return None
    # A lazy fetch does not inherit the callers' --upload-pack pin; older git ignores
    # GIT_NO_LAZY_FETCH, so automatic git in a partial clone (or one of its submodules) is refused there
    # unless the probe shows this binary carries a backport of it.
    if partial and not _lazy_fetch_honoured(git, version, env):
        return None

    start = int(env["GIT_CONFIG_COUNT"])  # always set by noninteractive_git_env
    overrides = [(key, "") for key in keys] + [(key, "false") for key in required + hooks]
    if keys:
        # With the filters emptied a stat refresh hashes raw bytes: `status` and `diff` must not write
        # it back to the index, or a file that only the clean filter changes reads clean to the user.
        env["GIT_OPTIONAL_LOCKS"] = "0"
        overrides.append(("diff.autoRefreshIndex", "false"))
    for offset, (key, value) in enumerate(overrides):
        env[f"GIT_CONFIG_KEY_{start + offset}"] = key
        env[f"GIT_CONFIG_VALUE_{start + offset}"] = value
    env["GIT_CONFIG_COUNT"] = str(start + len(overrides))
    return git, env


class WorkspaceGit(NamedTuple):
    """An automatic workspace git call's binary and env, kept together from the gate to the spawn."""

    git: str  # the absolute git the version gate checked and discovery ran
    env: dict[str, str]  # noninteractive_repo_git_env for that git


def workspace_git(
    cwd: str | os.PathLike[str],
    base: Mapping[str, str] | None = None,
    *,
    worktree_add: bool = False,
) -> WorkspaceGit | None:
    """``(git, env)`` for an automatic git call on the workspace *cwd*: the absolute ``git`` the
    version gate checked, which the call must spawn instead of a bare ``git`` (Windows'
    CreateProcess search does not follow *env*'s PATH), and :func:`noninteractive_repo_git_env`.

    *worktree_add*: ``worktree add`` copies the current worktree's ``config.worktree`` into the new
    tree's git dir and checks out under it, so a relative include in that file resolves to a
    different file than the one discovery read. Refuse (None) when the file names such an include,
    as for any other untrusted discovery.
    """
    guarded = _guarded_workspace(cwd, base)
    if guarded is None:
        return None
    git, env = guarded
    if not worktree_add:
        return WorkspaceGit(git, env)
    path = _discovery_probe(git, ["-C", str(cwd), "rev-parse", "--path-format=absolute", "--git-path",
                                  "config.worktree"], env)
    if path is None or path.returncode != 0:
        return None
    copied = Path(path.stdout.removesuffix("\n"))
    if not copied.exists():
        return WorkspaceGit(git, env)
    proc = _discovery_probe(
        git, ["config", "--file", str(copied), "-z", "--get-regexp", r"^include(if\..*)?\.path$"], env)
    if proc is None or proc.returncode not in (0, 1):
        return None
    for entry in filter(None, proc.stdout.split("\0")):
        value = entry.partition("\n")[2]
        expanded = _child_expanduser(value, env)
        if value.startswith("%(prefix)/") or expanded is None or not os.path.isabs(expanded):
            return None
    return WorkspaceGit(git, env)


def posix_is_zombie(pid: int) -> bool:
    """Zombie via ``/proc/<pid>/stat`` field 3, or ``ps -o state=`` without /proc (macOS/BSD)."""
    try:
        # Linux comm can contain spaces, closing parentheses or truncated UTF-8.
        fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
        return fields[0] == b"Z"
    except FileNotFoundError:
        try:
            r = subprocess.run(
                ["ps", "-o", "state=", "-p", str(pid)],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5,
                check=False,
            )
            return r.returncode == 0 and r.stdout.strip().startswith("Z")
        except Exception:
            pass
    except (IndexError, PermissionError, OSError):
        pass
    return False


def _win32_pid_listed(kernel32, pid: int) -> bool:
    """Whether *pid* is on the system process list (EnumProcesses); True when it cannot be read."""
    import ctypes
    from ctypes import wintypes

    size = 1024
    while True:
        pids, needed = (wintypes.DWORD * size)(), wintypes.DWORD()
        if not kernel32.K32EnumProcesses(pids, ctypes.sizeof(pids), ctypes.byref(needed)):
            return True  # unknown is not dead: keep the ACCESS_DENIED verdict
        count = needed.value // ctypes.sizeof(wintypes.DWORD)
        if count < size:
            return pid in pids[:count]
        size *= 2  # a full buffer may be truncated: retry with a larger one


def win32_pid_exists(pid: int) -> bool:
    """psutil-free Windows liveness probe via OpenProcess/WaitForSingleObject (EnumProcesses when
    OpenProcess is denied)."""
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        # Pin restypes: default c_int mangles WAIT_* DWORDs into negatives.
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.WaitForSingleObject.restype = ctypes.c_uint
        kernel32.GetLastError.restype = ctypes.c_uint
        PROCESS_QUERY_LIMITED_INFORMATION, SYNCHRONIZE = 0x1000, 0x100000  # SYNCHRONIZE: for Wait*
        WAIT_TIMEOUT, ERROR_ACCESS_DENIED = 0x00000102, 5
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, False, pid)
        if not handle:
            # ERROR_INVALID_PARAMETER (87): PID definitely gone. ACCESS_DENIED: a process we may
            # not open -- one running under another user/session, or an exited one that another
            # process still holds a handle to (its PID stays taken, so a stale gateway record can
            # name it after a reboot, #159631). Only a running one is on the process list. Any
            # other error: conservative False.
            return kernel32.GetLastError() == ERROR_ACCESS_DENIED and _win32_pid_listed(kernel32, pid)
        try:
            # WAIT_TIMEOUT = still running; anything else = gone.
            return kernel32.WaitForSingleObject(handle, 0) == WAIT_TIMEOUT
        finally:
            kernel32.CloseHandle(handle)
    except (OSError, AttributeError):
        return False


def pid_exists_stdlib(pid: int) -> bool:
    """Stdlib-only "is this PID alive" check that never signals the target (zombies report dead).

    For code that must run without the dependency environment: the detached gateway restart
    watcher is started by whatever interpreter the updater runs on (the bare store Python after
    the package-manager handoff), so it cannot import ``gateway.status`` (``utils`` pulls in
    ``ruamel``). ``gateway.status._pid_exists`` prefers psutil and falls back to this.
    """
    pid = int(pid)
    if IS_WINDOWS:
        return win32_pid_exists(pid)
    try:
        os.kill(pid, 0)  # windows-footgun: ok — POSIX-only branch (Windows returned above)
    except PermissionError:
        return not posix_is_zombie(pid)  # Exists but we can't signal it.
    except (OSError, OverflowError):  # Gone or outside the native PID range.
        return False
    return not posix_is_zombie(pid)  # a zombie still answers os.kill(pid, 0)


def process_start_time_stdlib(pid: int) -> int | None:
    """``/proc/<pid>/stat`` field 22 (start time in clock ticks since boot), stdlib only; None
    without /proc (macOS, Windows) or when the process is gone. ``gateway.status``'s start-time
    fingerprint reads the same field first, so the two agree on Linux."""
    try:
        # Field 22 counted after comm's last ")": comm may hold spaces or non-UTF-8 bytes.
        return int(Path(f"/proc/{int(pid)}/stat").read_bytes().rsplit(b")", 1)[1].split()[19])
    except (IndexError, ValueError, OSError):
        return None


def _process_start_time(pid: int) -> int | None:
    """The repository's stable process-start fingerprint, if available."""
    try:
        from gateway.status import get_process_start_time

        return get_process_start_time(pid)
    except Exception:
        return None


def _text_names_hermes(text: str) -> bool:
    r"""True when *text* names Hermes at a path-segment / token boundary.

    A bare ``"hermes" in text`` substring test would also match unrelated processes whose paths
    merely contain the letters (``...\shermesa\...``) — the false-positive class this prevents.
    """
    return any(token.startswith(("hermes", ".hermes"))
               for token in re.split(r"[\\/\s=,;\"']+", text.lower()))


def _process_command_is_hermes(pid: int) -> bool:
    """Best-effort check that *pid* currently runs Hermes code."""
    try:
        import psutil

        process = psutil.Process(pid)
        command = " ".join(process.cmdline() or [])
        executable = process.exe() or ""
        return _text_names_hermes(f"{command} {executable}")
    except Exception:
        return False


def pid_is_hermes(pid: int, *, expected_start_time: int | None = None) -> bool:
    """Whether it is safe to use ``taskkill`` for *pid*.

    The PID must be valid, currently exist, and identify a Hermes process. When the caller captured
    a start-time fingerprint before the destructive action, the live process must still have the
    same ``(pid, start_time)`` identity. Any ambiguity fails closed.
    """
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    if not IS_WINDOWS:
        if expected_start_time is None:
            return True
        try:
            return _process_start_time(pid) == expected_start_time
        except Exception:
            return False
    try:
        current_start_time = _process_start_time(pid)
    except Exception:
        return False
    if current_start_time is None:
        return False
    if expected_start_time is not None and current_start_time != expected_start_time:
        return False
    try:
        return _process_command_is_hermes(pid)
    except Exception:
        return False


def kill_process_tree(proc: subprocess.Popen, *, grace: float = 0.0) -> None:
    """Best-effort terminate *proc* and its descendants on both platforms; never raises.

    ``grace`` > 0 (POSIX): SIGTERM the tree first and SIGKILL only if *proc* outlives ``grace``
    seconds, so a git can delete its lock and tmp files on the way out (Windows always forces);
    when *proc* exits in time, what is left of the group it leads is SIGKILLed.

    ``proc.kill()`` alone only terminates the direct child. This is cleanup on an already-failing
    path whose contract is to fail open, so every failure (access denied, already reaped) is
    swallowed rather than escaping the caller's ``except``.

    On Windows a suspended descendant (e.g. ``git.exe``) can survive holding duplicates of the captured pipe
    handles, which keeps the pipes from reaching EOF and leaks two reader threads + the process per fired
    timeout — ``taskkill /T /F`` takes the whole tree down so the bounded drain that follows can actually
    reach EOF. On POSIX the same class exists: killing the launcher leaves descendants (credential helpers,
    ``git-remote-https``, hook children) running and holding the pipe write ends. Callers spawn the child in
    its own process group (``process_group=0``, Python ≥3.11), so when — and only when — the child leads its
    own group (``pgid == pid``), the entire group is signalled with ``os.killpg``. The ownership check means
    a fallback spawn that shares our group can never cause us to kill unrelated processes. Ported from
    openai/codex#36793 ("Terminate timed-out Git process trees"); generalized for the shell-hook runner via
    openai/codex#37527 ("Terminate timed-out hook process trees").
    """
    try:
        from agent.deadline import kill_process_tree as _deadline_kill_tree

        if grace > 0 and not IS_WINDOWS:
            import signal as _signal

            try:
                leads_group = os.getpgid(proc.pid) == proc.pid
            except ProcessLookupError:
                leads_group = False
            _deadline_kill_tree(proc.pid, sig=_signal.SIGTERM)
            try:
                proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                pass
            else:
                # The leader went on TERM; a group member that ignores it would outlive us. The
                # pgid stays reserved while any member lives, so this reaches only that group.
                if leads_group:
                    try:
                        os.killpg(proc.pid, _signal.SIGKILL)  # windows-footgun: ok — POSIX-only branch
                    except ProcessLookupError:
                        pass
                return
        _deadline_kill_tree(proc.pid)
    except Exception:
        _legacy_kill_process_tree(proc)
        return
    # Ensure Popen's own bookkeeping sees the exit so communicate()/wait() cannot hang.
    try:
        proc.kill()
    except OSError:
        pass


def _legacy_kill_process_tree(proc: subprocess.Popen) -> None:
    """Local tree-kill fallback when agent.deadline is unavailable (partial install, cycle)."""
    if not IS_WINDOWS:
        # Verify the child leads its own process group before signalling, never a shared group.
        try:
            import signal as _signal

            pgid = os.getpgid(proc.pid)
            if pgid == proc.pid:
                os.killpg(pgid, _signal.SIGKILL)  # windows-footgun: ok — inside `if not IS_WINDOWS` gate
        except Exception:
            pass
    try:
        proc.kill()
    except OSError:
        pass
    if IS_WINDOWS:
        # No identity guard on purpose: *proc* is our own retained Popen handle, so the PID cannot
        # be recycled while we hold it. The fail-closed ``pid_is_hermes`` guard is for BARE pids.
        try:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],  # windows-footgun: ok — fallback for a partial install, where the resolver may be missing
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           stdin=subprocess.DEVNULL, timeout=2, check=False,
                           creationflags=windows_hide_flags())
        except Exception:
            pass


def bounded_probe_run(
    argv: Sequence[str], *, timeout: float, errors: str = "replace",
    env: Mapping[str, str] | None = None, cwd: str | os.PathLike[str] | None = None,
    raise_on_spawn_failure: bool = False, input: str | bytes | None = None, owned: bool = False, text: bool = True,
    max_output_bytes: int | None = None,
) -> subprocess.CompletedProcess | None:
    """Deadlock-safe ``subprocess.run(argv, capture_output=True, timeout=…)`` for fail-open probes.

    ``input`` (bytes with ``text=False``) is written to the child's stdin (closed afterwards); without it
    stdin is ``DEVNULL``.
    ``text=False`` returns stdout/stderr as bytes (no decoding, no newline translation).

    ``max_output_bytes`` keeps at most that many bytes of each captured stream: the pipes are
    drained as they fill instead of buffered whole, and the first byte past the cap tree-kills
    the child, which is returned with what was kept (its returncode is the kill's). Without it a
    runaway writer is held in memory until it exits or the timeout fires.

    ``owned=True`` (POSIX) hands the probe's process group to the owner-death supervisor until it
    finishes, so a probe still running when this process exits (one started from a daemon thread,
    abandoned by a ``/exit``) dies with it instead of reparenting to init with its helpers.

    Returns a ``CompletedProcess`` when the child finished within *timeout* (any exit code), or
    ``None`` on spawn failure or timeout. With ``raise_on_spawn_failure=True`` the ``Popen``
    exception propagates instead, so callers that treat a *timeout* as a verdict can still tell
    "our own probe never started" apart from "the child hung".

    Why not ``subprocess.run``: on Windows, ``run()``'s post-timeout cleanup calls an *unbounded*
    ``communicate()`` after killing the direct child. Killing it can leave a descendant (``git.exe`` under a
    launcher shim, ``conhost.exe`` under wmic/powershell) holding duplicates of the captured stdout/stderr
    handles, so the pipes never reach EOF and the reader-thread join blocks forever. The wmic /
    ``Get-CimInstance Win32_Process`` gateway scan hit exactly this during ``hermes update`` on slow-WMI
    machines (#87134); the git probes hit it first (#68609 / #66037).
    """
    if _git_argv0_unusable(argv, env, cwd=cwd):
        if raise_on_spawn_failure:
            raise FileNotFoundError(errno.ENOENT, "git is unavailable", os.fspath(argv[0]))
        return None
    # detached-spawn: ok — awaited probe; a timeout or failure tree-kills its group (kill_and_drain)
    _popen_kwargs: dict = {"creationflags": windows_hide_flags()} if IS_WINDOWS else {"process_group": 0}
    job = None
    try:
        # Windows: contain the probe in a Job Object. `taskkill /T` walks LIVE parent pids, and a
        # Cygwin/MSYS `exec` lets the forked stub exit once the new image runs, so a Git Bash grandchild
        # (`sleep`, `cat`) has a dead parent and survives the tree-kill holding our pipes (#73403, proven
        # on windows-latest). KILL_ON_JOB_CLOSE reaches it regardless of ancestry.
        from hermes_cli.local_runtime.processes import spawn_server

        proc, job = spawn_server(
            list(argv), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL if input is None else subprocess.PIPE,
            text=text, encoding="utf-8" if text else None, errors=errors if text else None,
            env=dict(env) if env is not None else None, cwd=cwd, **_popen_kwargs)
    except Exception:
        if raise_on_spawn_failure:
            raise
        return None
    owned = owned and not IS_WINDOWS
    if owned:
        from hermes_cli.process_identity import own_process_groups, release_process_group_once_empty

        own_process_groups([proc.pid])
    try:
        if max_output_bytes is None:
            stdout, stderr = proc.communicate(input=input, timeout=timeout)
        else:
            stdout, stderr = _communicate_capped(
                proc, input, timeout, max_output_bytes, errors if text else None,
                kill=lambda: (_close_job(job), kill_process_tree(proc)))
    except Exception:
        # Timeout OR any other communicate() failure (torn-down pipe, decode error): tree-kill and
        # drain bounded — leaving it running would leak the suspended-descendant class this guards.
        _close_job(job)
        kill_and_drain(proc, 1)
        if owned:
            release_process_group_once_empty(proc.pid, proc=proc)
        return None
    # The probe exited on its own; anything it left behind (`&` jobs) goes with the job.
    _close_job(job)
    if owned:
        # A member it left running keeps the group covered, so it still dies with us.
        release_process_group_once_empty(proc.pid, proc=proc, timeout=0)
    return subprocess.CompletedProcess(list(argv), proc.returncode, stdout, stderr)


def _communicate_capped(
    proc: subprocess.Popen, input: str | bytes | None, timeout: float, cap: int, errors: str | None, *, kill,
) -> tuple:
    """``proc.communicate(input, timeout)`` that keeps at most ``cap`` bytes of each stream; the first
    byte past it runs ``kill()`` (the whole tree), so a runaway writer stops instead of filling
    memory. ``errors=None`` is for a bytes-mode ``proc`` and returns bytes. EOF on both pipes and the child's exit must both land
    before the deadline, as with ``communicate``. Each reader closes its pipe when it is done; on
    ``TimeoutExpired`` the pipes are detached from ``proc`` and left to them, as
    :func:`kill_and_drain` expects."""
    deadline = time.monotonic() + timeout
    killed = threading.Lock()
    sinks: tuple[list[bytes], list[bytes]] = ([], [])

    def drain(stream, sink: list[bytes]) -> None:
        # The thread holds the text wrapper, not just its buffer: dropping the wrapper's last
        # reference would close the buffer, which blocks on the lock this read holds.
        kept = 0
        raw = getattr(stream, "buffer", stream)
        with stream:
            while chunk := raw.read1(1 << 16):
                if kept + len(chunk) > cap:
                    sink.append(chunk[:cap - kept])
                    if killed.acquire(blocking=False):  # once, whichever stream overflows first
                        kill()
                    return
                sink.append(chunk)
                kept += len(chunk)

    def feed(stdin) -> None:
        try:
            stdin.write(input)
            stdin.close()
        except (BrokenPipeError, OSError, ValueError):
            pass  # the child exited or closed stdin without reading it all, as communicate allows

    # health: allow HX012 -- pipe readers touch only their pipe and the kill callback, no profile state
    threads = [threading.Thread(target=drain, args=(stream, sink), daemon=True)
               for stream, sink in zip((proc.stdout, proc.stderr), sinks)]
    if input is not None:
        # health: allow HX012 -- writes the given input to the child's stdin, no profile state
        threads.append(threading.Thread(target=feed, args=(proc.stdin,), daemon=True))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    proc.stdin = proc.stdout = proc.stderr = None
    if any(thread.is_alive() for thread in threads):
        raise subprocess.TimeoutExpired(proc.args, timeout)
    proc.wait(max(0.0, deadline - time.monotonic()))
    out, err = (b"".join(sink) for sink in sinks)
    if errors is None:
        return out, err
    # Same decoding as text-mode communicate: UTF-8 with ``errors``, universal newlines.
    return tuple(data.decode("utf-8", errors).replace("\r\n", "\n").replace("\r", "\n") for data in (out, err))


def kill_and_drain(proc: subprocess.Popen, seconds: float) -> tuple | None:
    """Tree-kill *proc* (:func:`kill_process_tree`), then read what its pipes still hold for at
    most *seconds*: ``(stdout, stderr)``, or ``None`` when a descendant the kill missed still
    holds them. Those pipes are left to ``communicate()``'s reader threads, never closed
    (closing a pipe a thread is reading blocks; a ``with Popen`` exit would close them)."""
    kill_process_tree(proc)
    try:
        return proc.communicate(timeout=seconds)
    except (OSError, ValueError, subprocess.SubprocessError):
        proc.stdin = proc.stdout = proc.stderr = None
        return None


def _close_job(job) -> None:
    if job is None:
        return
    try:
        job.close()
    except Exception:
        pass


def bounded_git_probe(argv: Sequence[str], *, timeout: float, env: Mapping[str, str] | None = None) -> str:
    """Run a short ``git`` probe and return stripped stdout, or ``""`` on ANY failure.

    On Windows ``run()``'s post-timeout cleanup calls an unbounded ``communicate()``; a suspended
    descendant git.exe holding the pipe handles then blocks forever. Here: bounded ``communicate``,
    tree-kill plus a 1s drain, then abandon the pipes; on POSIX the probe gets its own process
    group so cleanup also takes down credential/remote helpers.

    Security (GHSA-7x36-8jrh-v4pw): these probes run automatically against whatever directory the
    session sits in, before any tool call or trust prompt, and an index refresh executes the
    repo-configured ``core.fsmonitor`` program. Every probe therefore runs under
    :func:`noninteractive_git_env`; diff-rendering callers additionally pass
    :data:`NO_DRIVER_DIFF_FLAGS` (attribute-scoped drivers can't be disabled via env).

    Killing the PATH-resolved launcher can leave a suspended descendant ``git.exe`` holding duplicates of
    the captured stdout/stderr handles, so the pipes never reach EOF and the reader-thread join blocks
    forever. On the Desktop agent-build path (``_start_agent_build → _session_info → branch() → run_git``)
    that turned an optional branch label into ``agent initialization timed out`` (issues #68609 / #66037).
    The normal-path spawn contract mirrors the previous ``run`` call byte-for-byte: PIPE/PIPE/DEVNULL,
    ``text`` with UTF-8 ``errors="replace"`` decoding, and the hidden-window ``creationflags`` on Windows
    only. On POSIX the probe is additionally placed in its own process group (``process_group=0``, Python
    ≥3.11) so timeout cleanup can take down descendants — credential helpers, ``git-remote-https``, hook
    children — with the launcher instead of orphaning them (see :func:`kill_process_tree`; port of
    openai/codex#36793). ``process_group`` only changes which group the child belongs to; it does not detach
    the terminal or alter the fast path.
    """
    if _git_argv0_unusable(argv, env):
        return ""
    result = bounded_probe_run(argv, timeout=timeout, env={**(env or noninteractive_git_env()), **NO_LAZY_FETCH_ENV})
    if result is None or result.returncode != 0:
        return ""
    return (result.stdout or "").strip()
