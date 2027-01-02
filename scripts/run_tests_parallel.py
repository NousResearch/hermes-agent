#!/usr/bin/env python3
"""Per-file parallel test runner.

The minimum-viable replacement for pytest-xdist + a subprocess-isolation
plugin. Discovers test files under ``tests/`` (excluding integration/e2e
unless explicitly requested), then runs one ``python -m pytest <file>``
subprocess per file, with bounded parallelism (default: ``_default_workers()``).

Why per-file rather than per-test?
    Per-test spawn overhead (~250ms × 17k tests = 70min CPU minimum)
    swamped the actual work. Per-file spawn (~250ms × ~850 files = ~3.5min)
    fits in the budget while still giving every file a fresh Python
    interpreter — the only isolation boundary that actually matters
    (cross-file module-level state leakage was the original flake source;
    intra-file state is the test author's responsibility).

Why drop xdist entirely?
    xdist's persistent workers accumulate state across files, which is
    exactly the leakage we wanted to fix. xdist also adds complexity
    (loadfile vs loadscope, --max-worker-restart, internal control plane)
    that we don't need when the unit of work is "run pytest on one file".
    A subprocess.Popen pool gated by a semaphore is ~60 lines and does
    the job.

Usage:
    python scripts/run_tests_parallel.py [pytest_args...]

    Common pytest args pass through to each per-file pytest invocation
    (e.g. ``-q``, ``-v``, ``-x``, ``--tb=long``, ``-k 'pattern'``, ``--lf``)
    with no special separator — a bare ``-q`` "just works". Anything after
    a literal ``--`` is also passed through, and stacks with bare flags.
    ``-h``/``--help`` prints this usage; a bare flag pytest does not know
    (a typo like ``--jbs``) is a usage error here rather than a per-file
    pytest failure. Tokens after ``--`` are never validated.

Environment:
    HERMES_TEST_WORKERS  Override worker count (default: every CPU under CI,
                         at most 8 elsewhere). Locally every worker also
                         takes a slot from the machine-wide pool that all
                         runs, vitest too, share (scripts/run_tests/slots.py), so an
                         explicit count is still bounded by the pool.
                         The default is also clamped to a cgroup memory.max
                         cap; see _default_job_count().
    HERMES_TEST_PATHS    Override discovery roots (colon-sep; on Windows
                         ';' also works and drive letters are handled;
                         default: 'tests')

Exit code: 0 if every file's pytest exited 0; 1 otherwise.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, Future
from pathlib import Path, PurePath
from typing import Callable, Dict, List, Optional, Tuple

# The CI lane selector owns the platforms() spec resolver; share it so the
# "skipped on this host" note and the lanes can never disagree.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.ci.list_os_marked_tests import gated_specs, spec_hosts
from scripts.run_tests import slots
from scripts.run_tests.node_ids import translate_node_id_selectors
from scripts.run_tests.quarantine import (
    add_quarantine_and_junit_arguments,
    apply_quarantine_selection,
    create_junit_collector,
    unfinished_files,
)
from scripts.run_tests.split import plan_chunks
from scripts.run_tests_launch import start_pytest


def _sweep_killed_run_roots(root: str) -> None:
    """Remove per-file temp roots older runs left behind. Each attempt deletes its own root
    in ``finally``, but a runner that is SIGKILLed (a tool timeout, a stray pkill) never gets
    there and leaks one root per in-flight worker; nothing else looks at this directory, so
    983 of them (3.4 GB) accumulated on one host in three days. Idle for a day = dead."""
    try:
        from hermes_constants_scratch import prune_idle_entries
    except ImportError:  # runner invoked from outside the repo root
        return
    prune_idle_entries(Path(root), 24, frozenset())


def _rmtree_force(path: str) -> None:
    def _chmod_retry(fn, p, _exc):
        try:
            os.chmod(os.path.dirname(p) if fn is os.rmdir or fn is os.listdir else p, 0o700)
            os.chmod(p, 0o700)
            fn(p)
        except OSError:
            pass
    shutil.rmtree(path, onerror=_chmod_retry)

def _runner_scratch_root() -> str:
    """Per-run temp roots live on DISK, never the system temp dir: a full-suite run writes
    gigabytes of tmp_path fixtures and /tmp is RAM-backed tmpfs on many Linux hosts. /var/tmp is
    the FHS disk-backed temp root and is used because the alternatives fail tests that assume
    the root's shape: under the Hermes home conftest relocates the basetemp; under a dot-dir
    (~/.cache) the hidden-dir search tests see every fixture as hidden; anything longer than
    the old /tmp root pushes AF_UNIX test sockets past sun_path.

    The name is per-USER because a fixed literal in a world-writable sticky dir belongs to
    whoever created it first: a root-owned root (a container or system-service run) makes every
    later makedirs/mkdtemp here fail with EPERM for every other user on the host, with no way
    back that does not need root. Keying by uid means no run is blocked by another's leftovers.
    """
    name = "hermes-pytest" + (f"-{os.getuid()}" if hasattr(os, "getuid") else "")
    if os.name == "nt" or not os.path.isdir("/var/tmp"):  # no-tmp: ok — probing the disk-backed FHS root
        root = os.path.join(tempfile.gettempdir(), name)
    else:
        root = f"/var/tmp/{name}"  # no-tmp: ok — /var/tmp is disk-backed by FHS, never tmpfs
    os.makedirs(root, exist_ok=True)
    return root



def _default_workers() -> int:
    """Every CPU on a CI runner; at most 8 locally, where several checkouts share one machine
    (and each worker also waits for a slot in the shared pool: scripts/run_tests/slots.py)."""
    cpus = os.cpu_count() or 4
    return cpus if os.environ.get("CI") else min(cpus, 8)


# Default test discovery roots.
_DEFAULT_ROOTS = ["tests"]

# Directories to skip during discovery — these suites require real
# external services (a model gateway, a docker daemon with a prebuilt
# image, etc.) and are run in their own dedicated CI jobs:
#
#   tests/e2e/         — .github/workflows/tests.yml :: e2e job
#   tests/integration/ — historical; legacy --ignore flags
#   tests/docker/      — .github/workflows/docker.yml ::
#                        build-amd64 job (runs against the freshly-loaded
#                        nousresearch/hermes-agent:test image, via
#                        ``HERMES_TEST_IMAGE`` so the fixture skips
#                        rebuild). The full pytest-shard runner can't
#                        host these because the session-scoped
#                        ``built_image`` fixture would do a 3-7min
#                        ``docker build``,
#                        so the build is guaranteed to die in fixture
#                        setup. The dedicated job sidesteps both costs.
_SKIP_PARTS = {"integration", "e2e", "docker"}

# Per-file wall-clock cap. Override
# via --file-timeout or HERMES_TEST_FILE_TIMEOUT.
#
# Set to 300s (5 min) deliberately generous: the per-test subprocess
# isolation plugin spawns a fresh Python process per test, so a
# large-collection file pays N × (interpreter startup + import) of
# overhead before any test logic runs — and that overhead dilates under
# load on shared CI runners, producing false "no tests ran" timeouts on
# files that finish in ~100s on a quiet box. The Docker build matrix jobs
# take 7-10 min anyway, so this headroom costs nothing on total CI wall
# time while keeping a genuinely hung file bounded.
_DEFAULT_FILE_TIMEOUT_SECONDS = 300.0

# One-shot retry of failing test FILES. A file that exits non-zero is re-run
# once in a fresh subprocess; if the re-run passes, the file counts as passed
# but is loudly reported as FLAKY so it gets fixed rather than hidden.
# Deterministic failures fail both attempts — a real regression can never be
# laundered into green by this (it would have to flake in our favor twice in
# a row on the same runner, which is exactly the definition of a flake).
# Set to 0 to disable (env: HERMES_TEST_FILE_RETRIES).
_DEFAULT_FILE_RETRIES = 1

# Duration cache: maps relative file paths to last-observed subprocess
# wall-clock seconds. Used by ``--slice`` to distribute files across
# CI jobs by estimated total time, so no one job gets all the slow files.
_DURATIONS_FILE = "test_durations.json"

# Slice weights: the committed per-file estimates --slice partitions by (see
# _slice_files). Coarse on purpose: only files whose CI wall reaches the floor,
# rounded to a power of two, so the file changes only when a slow file's time
# halves or doubles. Every other file weighs _DEFAULT_FILE_DURATION.
_SLICE_WEIGHTS_FILE = "scripts/run_tests_slice_weights.json"
_SLICE_WEIGHT_FLOOR_SECONDS = 8.0
# One per-file progress line (_print_progress), as it reads in a CI job log.
_PROGRESS_LINE = re.compile(r"[✓✗] (tests[/\\].+?\.py) \((?:[^()]*, )?(\d+(?:\.\d+)?)s\)\s*$")

# Conservative per-worker memory budget: one ``python -m pytest <file>``
# subprocess commonly peaks at 150-250MB RSS. Used only to clamp the default
# job count inside a finite memory.max (container, CI job, MemoryMax= scope).
# Without the clamp, cpu_count workers on a many-core host can overrun the
# cap and the kernel OOM-kills the cgroup's top-level process: the caller,
# not a test.
_ASSUMED_WORKER_RSS_BYTES = 300 * 1024 * 1024


def _cgroup_memory_max_bytes(
    proc_cgroup: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> int | None:
    """Effective cgroup-v2 memory cap of this process, or ``None`` if
    unavailable/unlimited.

    cgroup-v2 limits are hierarchical: a leaf whose own ``memory.max`` is
    ``max`` is still bound by any finite ancestor. So walk from this
    process's cgroup up to the visible root and take the smallest finite
    ``memory.max``. Levels without the file (the host root) or with ``max``
    are skipped. Self-contained on purpose: this script runs standalone
    without importing the package.
    """
    try:
        lines = proc_cgroup.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return None
    v2 = next((ln for ln in lines if ln.startswith("0::")), None)
    if v2 is None:
        return None
    parts = [p for p in v2.partition("::")[2].split("/") if p]
    limits = []
    for depth in range(len(parts), -1, -1):
        try:
            raw_limit = cgroup_root.joinpath(*parts[:depth], "memory.max").read_text(encoding="utf-8-sig").strip()
        except OSError:
            continue
        if raw_limit.isdigit():  # "max" means no cap at this level
            limits.append(int(raw_limit))
    return min(limits) if limits else None


def _default_job_count() -> int:
    """Default ``-j`` worker count.

    ``HERMES_TEST_WORKERS`` is an explicit override and is always honored
    verbatim, uncapped — the caller stated intent. Absent that, the
    default is ``_default_workers()`` (all CPUs on CI, at most 8 locally),
    but when this process runs inside a cgroup with a finite ``memory.max``,
    that default is clamped so the spawned worker fleet fits the cap instead
    of getting the whole cgroup OOM-killed.
    """
    env_override = os.environ.get("HERMES_TEST_WORKERS", "").strip()
    if env_override:
        return int(env_override)
    workers_default = _default_workers()
    mem_max = _cgroup_memory_max_bytes()
    if mem_max is None:
        return workers_default
    mem_capped = max(1, mem_max // _ASSUMED_WORKER_RSS_BYTES)
    if mem_capped >= workers_default:
        return workers_default
    print(
        f"⚠ run_tests_parallel: detected a cgroup memory.max={mem_max // (1024 * 1024)}MiB "
        f"cap — clamping default -j from {workers_default} to "
        f"{mem_capped} (~{_ASSUMED_WORKER_RSS_BYTES // (1024 * 1024)}MiB/worker budget) to "
        "avoid the kernel OOM-killing this process. Pass -j/--jobs or set "
        "HERMES_TEST_WORKERS explicitly to override.",
        file=sys.stderr,
    )
    return mem_capped


def _split_pathspec(value: str) -> list[str]:
    """Split a separator-joined path list (``--paths``/``--files``/
    ``HERMES_TEST_PATHS``) into individual paths.

    POSIX: ``:``-separated, as documented.

    Windows: ``;`` (``os.pathsep``) and ``:`` are both accepted as
    separators, but a ``:`` that forms a drive letter (``C:\\...`` or
    ``C:/...``) stays glued to its path — a naive ``split(":")`` turns
    ``C:\\repo\\tests`` into ``['C', '\\repo\\tests']``, where the bogus
    ``C`` becomes a phantom discovery root and the rooted remainder only
    resolves by accident of ``Path.__truediv__`` re-anchoring it onto
    ``repo_root``'s drive.
    """
    if sys.platform != "win32":
        return [p for p in value.split(":") if p.strip()]
    parts: list[str] = []
    for chunk in value.split(";"):
        raw = chunk.split(":")
        i = 0
        while i < len(raw):
            part = raw[i]
            if (
                len(part) == 1
                and part.isalpha()
                and i + 1 < len(raw)
                and raw[i + 1][:1] in ("\\", "/")
            ):
                part = f"{part}:{raw[i + 1]}"
                i += 1
            parts.append(part)
            i += 1
    return [p for p in parts if p.strip()]

# Host-OS gating (see the ``_OS_MARKS`` block in tests/conftest.py): tests
# marked for another host are collected and SKIPPED by the conftest hook —
# this runner never executes them, by construction. The summary calls that
# out explicitly so a local run isn't misread as covering macOS/Windows
# behaviour, and names the CI lane where those tests actually execute.


def _apply_pytest_ignores(
    files: list[Path], pytest_args: list[str], repo_root: Path
) -> list[Path]:
    """Drop the files a passthrough ``--ignore``/``--ignore-glob`` names.

    Each file is handed to its own pytest as an explicit argument, and pytest
    applies ``--ignore``/``--ignore-glob`` only while recursing directories,
    never to an explicit file argument. Forwarded as-is, the flags are no-ops:
    the CI lane's ``--ignore-glob='*test_desktop_update_windows_*.py'`` gate
    ran every one of those files on PRs it was meant to spare. Apply them here
    with pytest's own matching (``fnmatch`` on the absolute path, relative
    patterns anchored at the invocation directory, the repo root here).
    """
    paths: list[Path] = []
    globs: list[str] = []
    i = 0
    while i < len(pytest_args):
        tok = pytest_args[i]
        flag, eq, value = tok.partition("=")
        if flag in ("--ignore", "--ignore-glob"):
            if not eq:
                i += 1
                value = pytest_args[i] if i < len(pytest_args) else ""
            if value:
                anchored = Path(value) if Path(value).is_absolute() else repo_root / value
                if flag == "--ignore":
                    paths.append(anchored.resolve())
                else:
                    globs.append(str(anchored))
        i += 1
    if not paths and not globs:
        return files

    def _ignored(file: Path) -> bool:
        real = file.resolve()
        if any(real == p or p in real.parents for p in paths):
            return True
        return any(fnmatch.fnmatch(str(file), g) or fnmatch.fnmatch(str(real), g) for g in globs)

    kept = [f for f in files if not _ignored(f)]
    ignored = len(files) - len(kept)
    if ignored:
        print(f"note: --ignore/--ignore-glob excluded {ignored} test "
              f"file{'s' if ignored != 1 else ''} from this run.", flush=True)
    return kept


def _select_files(
    args: argparse.Namespace, pytest_passthrough: list[str], repo_root: Path
) -> tuple[list[Path], list[Path]]:
    """Return ``(files, discovery roots)`` for this run, passthrough ignores applied."""
    # --files / --files-from: explicit file list (argv or file-backed) from
    # the CI generate job — skip discovery.
    if args.files and args.files_from:
        print(
            "error: --files and --files-from are mutually exclusive", file=sys.stderr
        )
        sys.exit(2)
    named = args.paths_positional or args.files or args.files_from or args.paths != ":".join(_DEFAULT_ROOTS)
    if args.require_paths and not named:
        print("error: name a test path (scripts/run_tests.sh with no path runs the full suite)",
              file=sys.stderr)
        sys.exit(2)
    roots: list[Path] = []
    if args.files:
        files = [repo_root / f for f in _split_pathspec(args.files)]
    elif args.files_from:
        files = [repo_root / f for f in _read_files_from(args.files_from)]
    else:
        # Resolve discovery roots: positional path args override --paths if any
        # were supplied, otherwise --paths (which itself defaults to 'tests').
        if args.paths_positional:
            roots = [repo_root / p for p in args.paths_positional]
            # Discovery skips a root that does not exist, which is right for
            # the --paths defaults but turns a mistyped or deleted file the
            # caller NAMED into a green run that never tested it.
            missing = [p for p, root in zip(args.paths_positional, roots) if not root.exists()]
            if missing:
                print(f"error: no such test path: {' '.join(missing)}", file=sys.stderr)
                sys.exit(2)
        else:
            roots = [repo_root / p for p in _split_pathspec(args.paths)]

        if args.include_integration:
            # Caller takes responsibility — typically used via explicit -k filter.
            global _SKIP_PARTS
            _SKIP_PARTS = set()

        files = _discover_files(roots)
    return _apply_pytest_ignores(files, pytest_passthrough, repo_root), roots


def _read_files_from(spec: str) -> list[str]:
    """Read an explicit test-file list from *spec* - a path, or ``-`` for stdin.

    One path per line, blank lines ignored. This is the file-backed
    counterpart of ``--files`` for lists that exceed the kernel's
    per-argument cap (``MAX_ARG_STRLEN``, 128 KiB on Linux): the
    whole-suite list is already ~210 KB, so passing it as one ``--files``
    argv element dies with ``E2BIG`` in ``execve`` before the runner's
    first line can even run.
    """
    if spec == "-":
        text = sys.stdin.read()
    else:
        try:
            text = Path(spec).read_text(encoding="utf-8-sig")
        except OSError as exc:
            print(f"error: --files-from: cannot read {spec!r}: {exc}", file=sys.stderr)
            sys.exit(2)
    return [line.strip() for line in text.splitlines() if line.strip()]


# Lane names keyed the way platforms() specs resolve (scripts/ci/list_os_marked_tests.py
# shares the resolver with the CI selector so the note and the lanes never disagree).
_HOST_LANE = {"linux": "linux", "darwin": "macos", "win32": "windows"}
_LANES = {
    "linux": "the main Linux CI lane",
    "macos": "the macOS Python-tests lane",
    "windows": "the Windows Python-tests lane",
}


def _off_host_marker_files(files: list[Path]) -> dict[str, int]:
    """Count discovered files carrying a platforms() spec that excludes this host.

    Text-level scan, same resolver as scripts/ci/list_os_marked_tests.py:
    over-counting a prose mention is harmless here (the note is informational);
    what matters is never reporting 0 while gated tests exist.
    """
    host = _HOST_LANE.get(sys.platform, sys.platform)
    counts: dict[str, int] = {}
    for path in files:
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        for spec in gated_specs(text):
            hosts = spec_hosts(spec)
            if hosts and host not in hosts:
                counts[spec] = counts.get(spec, 0) + 1
    return counts


def _approximately_count_tests(
    files: list[Path], repo_root: Path
) -> dict[Path, int]:
    """
    Make a decent estimate at individual tests per file.
    Running ``pytest --co -q`` is WAY too slow because it actually imports everything.

    Returns a mapping ``{file_path: test_count}``. Files with zero
    collected tests are omitted from the dict (not an error — e.g. the
    file only defines fixtures / conftest helpers).

    """

    results = {}

    for path in files:
        with open(path, "r", encoding="utf-8-sig") as f:
            contents = f.read()
        results[path] = contents.count("def test_")

    return results


def _discover_files(roots: list[Path]) -> list[Path]:
    """Return every ``test_*.py`` under the given roots (sorted).

    Roots may be directories (recursed for ``test_*.py``) or explicit
    ``.py`` files (included as-is, even if they don't match the
    ``test_*`` prefix — caller knows what they want).

    Exclude any file whose path contains a component in ``_SKIP_PARTS``,
    UNLESS the user explicitly named it as a root (in which case the
    user's intent overrides the skip filter). This makes
    ``scripts/run_tests.sh tests/docker/`` work locally the same way
    ``pytest tests/docker/`` does — the CI-level skip exists to keep
    the sharded matrix from blowing up, not to block targeted runs.
    """
    seen: set[Path] = set()
    out: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        if root.is_file():
            # Explicit file: include it as-is, skip the _SKIP_PARTS filter
            # since the user named it directly.
            real = root.resolve()
            if real not in seen:
                seen.add(real)
                out.append(root)
            continue
        # If the explicit root itself sits inside a skipped dir (e.g.
        # the user said ``tests/docker``), the user has overridden the
        # skip for that subtree. Compute the set of skip-parts the user
        # opted into, and only filter files whose path crosses a
        # skip-part *outside* that opt-in.
        root_skip_overrides = {
            part for part in root.parts if part in _SKIP_PARTS
        }
        effective_skips = _SKIP_PARTS - root_skip_overrides
        for path in root.rglob("test_*.py"):
            if any(part in effective_skips for part in path.parts):
                continue
            real = path.resolve()
            if real in seen:
                continue
            seen.add(real)
            out.append(path)
    return sorted(out)


def _kill_tree(proc: subprocess.Popen, pgid: int | None = None) -> None:
    """Kill the pytest subprocess and every descendant it spawned.

    A test run can spin up uvicorn servers, async runtimes, or other
    long-running grandchildren that survive the pytest subprocess exit
    if we don't kill the whole tree. ``subprocess.Popen.kill()`` only
    targets the immediate child; grandchildren reparent to PID 1
    (Linux) / get adopted by services.exe (Windows) and leak.

    POSIX: the caller must pass ``pgid`` — the process group id captured
    immediately after Popen (via ``os.getpgid(proc.pid)``). We can't
    look it up here in the happy path because by the time we get
    called the leader process has already been reaped and its pid is
    gone from the kernel's process table, even though descendants in
    the group are still alive. SIGKILL'ing the captured pgid takes out
    everything in that group atomically.

    Windows: ``taskkill /F /T /PID`` walks the recorded ppid chain and
    terminates the whole tree, even when the root has already exited.

    Why not psutil: psutil walks the parent-child tree, but in the
    happy path the root has already been reaped so ``psutil.Process(pid)``
    can't find it; grandchildren reparented to PID 1 are also
    unreachable by tree walk at that point. The platform-native
    primitives (process groups / taskkill) handle both cases correctly
    without an extra abstraction layer.
    """
    if proc.pid is None:
        return

    if sys.platform == "win32":
        try:
            
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],  # windows-footgun: ok — dev test runner, started from the repo root
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )  # windows-footgun: ok
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            pass
    else:
        # POSIX: kill the captured pgid. Local-import signal so the
        # SIGKILL attribute is never referenced on Windows.
        if pgid is not None:
            try:
                import signal as _signal
                os.killpg(pgid, _signal.SIGKILL)  # windows-footgun: ok
            except (ProcessLookupError, PermissionError, OSError):
                pass

    # Belt-and-suspenders: ensure subprocess.communicate() sees the exit.
    try:
        proc.kill()
    except (ProcessLookupError, OSError):
        pass


def _kill_detached_leftovers(temproot: str) -> None:
    """SIGKILL every process whose environment still points into this attempt's temp root.

    ``_kill_tree`` reaches the attempt's process group only. A detached child
    (``start_new_session=True``: an auto-started ``gateway run``, a ``setsid``
    server) leaves that group, is reparented to init when its parent exits, and
    used to run forever: 215 orphan gateways (~52 GB RSS) piled up on one host.
    Every descendant carries the attempt's unique temproot in its environment
    (``PYTEST_DEBUG_TEMPROOT``/``TMPDIR``, or a ``HOME``/``HERMES_HOME`` a fixture
    made under it), so it names exactly this attempt's processes and nothing else.
    Linux-only (``/proc``); elsewhere the process-group kill is all there is.
    """
    if not os.path.isdir("/proc"):
        return
    import signal as _signal

    root = os.fsencode(temproot)
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) == os.getpid():
            continue
        try:
            with open(f"/proc/{entry}/environ", "rb") as fh:
                values = [item.partition(b"=")[2] for item in fh.read().split(b"\0")]
            if not any(v == root or v.startswith(root + b"/") for v in values):
                continue
            os.kill(int(entry), _signal.SIGKILL)  # windows-footgun: ok — /proc exists only on Linux
        except OSError:
            continue


def _effective_file_timeout(
    file: Path,
    repo_root: Path,
    file_timeout: float,
    durations: dict[str, float] | None,
) -> float:
    """Scale the per-file timeout for files whose last observed runtime
    approaches the flat cap.

    The flat ``file_timeout`` (default 300s) is sized for the typical file,
    but a handful of large-collection files legitimately run 200s+ on a
    quiet runner. Under CI load that dilates past the cap, the file is
    SIGKILL'd mid-run, and the automatic retry then passes — a manufactured
    FLAKY report for a file that was never broken (seen 2026-08-18 on main:
    first attempt killed at 300s, retry passed in 205s).

    Rule: a file gets ``max(flat_cap, 3 × last_observed_duration)``. Files
    without a cache entry keep the flat cap. This only ever *raises* the
    bound — a genuinely hung file is still killed, just with headroom
    proportional to its known-good runtime.
    """
    if not durations:
        return file_timeout
    cached = durations.get(_format_file(file, repo_root))
    if not cached:
        return file_timeout
    return max(file_timeout, float(cached) * 3.0)


def _clean_pass_durations(
    file_times: list[tuple[Path, float]],
    failures: list[tuple[Path, str, dict[str, int]]],
    flaky: list[tuple[Path, str]],
) -> list[tuple[Path, float]]:
    """Keep only durations from files that passed on their first attempt.

    ``file_times`` records every file's total subprocess wall, including a
    timed-out attempt (~the cap) and retry-summed walls for FLAKY files.
    Feeding those into the cache would let the timeout scaler compound: a
    file that hung once is cached at ~300s, gets a 900s bound next run,
    hangs again and is cached at ~900s, and so on until the job timeout
    is the only bound left. A duration is a measurement of a healthy run
    or it is not a measurement; failed and retried files keep their last
    known-good entry instead.
    """
    excluded = {f for f, _o, _s in failures} | {f for f, _o in flaky}
    # A file split into -k chunks (--split-over) records one wall per chunk;
    # its duration is their sum, the cost of running it whole.
    summed: dict[Path, float] = {}
    for f, t in file_times:
        if f not in excluded:
            summed[f] = summed.get(f, 0.0) + t
    return list(summed.items())


def _junit_flag_present(pytest_args: list[str]) -> bool:
    return any(tok == "--junitxml" or tok.startswith("--junitxml=") for tok in pytest_args)


def _read_junit_text(path: Path) -> str:
    if not path.is_file():
        return ""
    try:
        return path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return ""


def _run_one_file(
    file: Path,
    pytest_args: list[str],
    repo_root: Path,
    file_timeout: float,
    retries: int = 0,
    *,
    junit_collector=None,
) -> tuple[Path, int, str, dict[str, int], float]:
    """Run ``python -m pytest <file> <pytest_args>`` in a fresh subprocess.

    Returns (file, returncode, captured_combined_output, summary_counts, subprocess_wall_seconds).

    ``retries`` > 0 enables the one-shot flake retry: a non-zero exit is
    re-run in a fresh subprocess; if the re-run passes, the file counts as
    passed but the output is prefixed with a FLAKY banner and the file/output
    are recorded in ``_FLAKY_RESULTS`` so the summary can call it out. A
    deterministic failure fails every attempt, so real regressions cannot
    be laundered green.

    ``summary_counts`` is the result of ``_parse_pytest_summary(output)`` —

    pytest exit codes (https://docs.pytest.org/en/stable/reference/exit-codes.html):
        0 = all tests passed
        1 = some tests failed
        2 = test execution interrupted
        3 = internal error
        4 = pytest CLI usage error
        5 = no tests collected

    We treat exit 5 as a pass: it just means every test in the file was
    skipped or filtered by a marker (e.g. ``-m 'not integration'`` skips
    files where every test is marked integration). That's intentional and
    not a failure mode.

    On per-file timeout (``file_timeout`` seconds) or any other exception
    during ``communicate()``, we kill the whole process group / process
    tree so grandchildren (uvicorn servers, async runtimes, etc.) do not
    orphan onto PID 1. This outer timeout exists only to
    bound a pathologically slow or hung file as a whole.
    """
    attempt_junits: list[str] = []
    first_junit: list[str] | None = [] if junit_collector is not None else None
    with slots.worker_slot(os.getcwd()):
        file, rc, output, summary, subproc_wall = _run_one_file_once(
            file, pytest_args, repo_root, file_timeout, junit_out=first_junit,
        )
    if first_junit:
        attempt_junits.append(first_junit[-1])
    attempt = 0
    # A worker killed by signal (OOM, SIGKILL) or the file timeout is a runaway, not a flake:
    # relaunching it doubles the damage while the first tree is still being reaped.
    if rc < 0 or rc == 124:
        retries = 0
    while rc != 0 and attempt < retries:
        attempt += 1
        first_output = output
        retry_junit: list[str] | None = [] if junit_collector is not None else None
        with slots.worker_slot(os.getcwd()):
            file, rc, output, summary, subproc_wall2 = _run_one_file_once(
                file, pytest_args, repo_root, file_timeout, junit_out=retry_junit,
            )
        subproc_wall += subproc_wall2
        if retry_junit:
            attempt_junits.append(retry_junit[-1])
        if rc == 0:
            output = (
                f"⚠ FLAKY: failed on attempt 1, passed on retry "
                f"(attempt {attempt + 1}). Fix the flake — do not ignore this.\n"
                f"--- first-attempt output ---\n{first_output}\n"
                f"--- retry output ---\n{output}"
            )
            with _flaky_lock:
                _FLAKY_RESULTS.append((file, output))
            if os.environ.get("GITHUB_ACTIONS") == "true":
                # The run stays green; the annotation keeps the flake on the run page.
                print(f"::warning title=FLAKY test file::{_format_file(file, repo_root)} failed once and "
                      "passed on its in-job retry; the first attempt's output is in the job log", flush=True)
    if junit_collector is not None and attempt_junits:
        rel_file = _format_file(file, repo_root).replace("\\", "/")
        # A case can recover even when a different case fails the final attempt.
        if len(attempt_junits) >= 2:
            junit_collector.add_retry_healed(
                attempt_junits[:-1], attempt_junits[-1], default_file=rel_file,
            )
        elif attempt_junits[-1]:
            junit_collector.add_xml(attempt_junits[-1], default_file=rel_file)
    return file, rc, output, summary, subproc_wall


# Files that failed once and passed on retry, with both attempts' output.
# Keeping the traceback is load-bearing: a self-healed flake without its
# failing assertion is only a filename, which forces another expensive full
# run to rediscover the race.
_FLAKY_RESULTS: list[tuple[Path, str]] = []
_flaky_lock = threading.Lock()


def _run_one_file_once(
    file: Path,
    pytest_args: list[str],
    repo_root: Path,
    file_timeout: float,
    *,
    junit_out: list[str] | None = None,
) -> tuple[Path, int, str, dict[str, int], float]:
    """Single attempt of a per-file pytest subprocess (see _run_one_file)."""

    # Give this subprocess its own pytest temp root.
    #
    # pytest builds its tmp_path root as <temproot>/pytest-of-<user>/. At the
    # end of a session it walks that directory with cleanup_dead_symlinks().
    # The walk lists the directory. Then it asks whether the `pytest-current`
    # symlink resolves. Then it unlinks the symlink.
    #
    # Every file shared one root. A second process replaced that symlink
    # between the question and the unlink. The first process then died with
    # FileNotFoundError after all of its tests passed.
    #
    # The risk grows with the number of processes that finish together. At 8
    # workers it never occurred. At 144 workers it occurs.
    #
    # One root for each subprocess removes the shared directory that the race
    # needs. The parent deletes the root after the attempt.
    env = os.environ.copy()
    temproot = tempfile.mkdtemp(prefix="r-", dir=_runner_scratch_root())
    env["PYTEST_DEBUG_TEMPROOT"] = temproot
    # Every tempfile.* call inside the test process lands in the same per-run root, so the
    # parent's cleanup of ``temproot`` removes them too instead of leaving them in /tmp.
    env["TMPDIR"] = temproot
    env[slots.WORKER_SLOT_ENV] = "1"
    junit_path = Path(temproot) / "junit.xml" if junit_out is not None else None
    effective_args = (
        [*pytest_args, f"--junitxml={junit_path}"]
        if junit_path is not None and not _junit_flag_present(pytest_args)
        else pytest_args
    )

    subproc_start = time.monotonic()
    proc, pgid = start_pytest(file, effective_args, repo_root, env, _runner_scratch_root())

    quarantine_empty = False
    try:
        output, _ = proc.communicate(timeout=file_timeout)
        rc = proc.returncode
        quarantine_empty = rc == 5 and (Path(temproot) / "quarantine-empty.json").is_file()
    except subprocess.TimeoutExpired:
        _kill_tree(proc, pgid=pgid)
        try:
            output, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            output = "(file timeout exceeded; output unavailable)"
        rc = 124  # de facto convention for "killed by timeout".
        output = (
            f"({file_timeout:.0f}s exceeded; "
            f"process tree SIGKILL'd)\n{output}"
        )
    except BaseException:
        # KeyboardInterrupt / runner crash — make sure no zombie
        # grandchildren outlive us.
        _kill_tree(proc, pgid=pgid)
        raise
    else:
        # Happy path: pytest exited on its own. Kill the group anyway in
        # case it left grandchildren behind; already-dead is a no-op.
        _kill_tree(proc, pgid=pgid)

        output +=  "\n"
    finally:
        if junit_out is not None and junit_path is not None:
            junit_out.append(_read_junit_text(junit_path))
        _kill_detached_leftovers(temproot)
        # Delete the temp root for this attempt. Nothing reads it after the
        # subprocess exits. More than 3000 of them fill the disk of the
        # runner over one suite. Permission fixtures leave read-only dirs
        # behind; make them writable and retry instead of skipping them.
        _rmtree_force(temproot)

    if rc not in (0, 5) and not output.strip():
        output = f"pytest child exited {rc} (0x{rc & 0xffffffff:08x}) with no output: {file}\n"
    elif rc > 1 and rc not in (5, 124):
        # A file can pass every test and still exit non-zero; without the
        # status the failure dump shows only a green pytest summary.
        output += f"(pytest child exit status {rc})\n"

    if rc == 5:
        # No tests collected in THIS file — legitimate per-file: a
        # platform-gated or fully-marker-filtered file (e.g. a win32-only
        # suite on Linux) collects nothing and must not fail the suite.
        # Tolerated here; the RUN-level guard in main() still fails when
        # NOTHING was collected across every file, so a broken invocation
        # (venv without pytest, -k that matches nothing) can't report green.
        rc = 0
    summary = _parse_pytest_summary(output)
    if quarantine_empty:
        summary["quarantine_empty"] = 1
    if rc == 124:
        summary["timed_out"] = 1
    if rc != 0 and junit_out is not None and not junit_out[-1]:
        summary["no_report"] = 1  # e.g. an unloadable conftest.py: pytest stopped before its report
    if rc != 0 and _COLLECTION_ERROR_RE.search(output):
        summary["collect_error"] = 1
    crash = _describe_interpreter_crash(rc, output) if rc != 0 else None
    if crash:
        # Same convention as the timeout path: the diagnosis leads the
        # captured output, so the failure dump reads correctly on its own.
        summary["crashed"] = 1
        output = f"(interpreter crashed: {crash})\n{output}"
    subproc_wall = time.monotonic() - subproc_start
    return file, rc, output, summary, subproc_wall


def _parse_pytest_summary(output: str) -> dict[str, int]:
    """Extract per-file test pass/fail/skip counts from pytest output.

    pytest prints a summary line like ``12 passed, 3 skipped, 1 failed in 2.1s``
    as the last non-empty line before the short test summary.  We scrape that
    line for the individual counts so the progress display can show test-level
    granularity instead of just file-level pass/fail.

    Returns a dict with keys ``passed``, ``failed``, ``skipped``, ``errors``,
    ``xfailed``, ``xpassed`` (only keys found in the output are present).
    """
    result: dict[str, int] = {}
    # Walk backwards from the end — the summary line is always near the tail.
    for line in reversed(output.splitlines()):
        line = line.strip()
        if not line:
            continue
        # Match "N passed", "N failed", "N skipped", "N errors", "N xfailed", "N xpassed"
        for m in re.finditer(r"(\d+)\s+(passed|failed|skipped|errors|xfailed|xpassed)", line):
            result[m.group(2)] = int(m.group(1))
        # Also match "N error" (singular — pytest uses this sometimes).
        for m in re.finditer(r"(\d+)\s+error\b", line):
            result.setdefault("errors", result.get("errors", 0) + int(m.group(1)))
        if result:
            # Found the counts line — done.
            break
        # Stop at the short test summary header (if any) — everything above
        # that is individual failure details, not the counts line.
        if line.startswith("FAILED") or line.startswith("SHORT TEST SUMMARY"):
            break
    return result


def _describe_interpreter_crash(rc: int, output: str) -> Optional[str]:
    """Return a one-line description when the pytest subprocess died instead of exiting.

    A native fault (sqlite stepping a connection another thread closed,
    #113186) kills the interpreter mid-file: faulthandler prints ``Fatal
    Python error: Segmentation fault`` and the process dies by signal, so
    there is no summary line and every count parses to 0. Without this the
    file is reported as "no tests ran (collection/import error)" under a
    summary that says ``0 failed`` — the wrong diagnosis in both places.
    """
    fatal = next(
        (line.strip() for line in output.splitlines() if "Fatal Python error:" in line),
        None,
    )
    if fatal:
        # The faulthandler banner is appended to the progress dots of the
        # last test; keep only the banner.
        fatal = fatal[fatal.index("Fatal Python error:"):]
    if rc < 0:
        import signal as _signal

        try:
            name = _signal.Signals(-rc).name
        except ValueError:
            name = f"signal {-rc}"
        return f"{fatal} ({name})" if fatal else f"killed by {name}"
    return fatal


def _format_file(file: Path, repo_root: Path) -> str:
    """Render a test-file path for display: strip the repo-root prefix
    when possible so output reads ``tests/acp_adapter/test_auth.py`` instead of
    ``/home/runner/work/hermes-agent/hermes-agent/tests/acp_adapter/test_auth.py``.

    Falls back to the absolute path for anything outside the repo root.
    """
    try:
        return str(file.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        return str(file)


def _print_progress(
    tests_done: int,
    approx_total_tests: int,
    file: Path,
    rc: int,
    dur: float,
    repo_root: Path,
    tests_passed: int,
    tests_failed: int,
    test_counts: dict[Path, int],
    file_summary: dict[str, int] | None = None,
    subproc_wall: float | None = None,
) -> None:
    """Single-line live progress.

    When ``file_summary`` is provided (parsed from pytest output), the
    per-file parenthetical shows individual test pass/fail counts instead
    of just the total test count.

    ``subproc_wall`` is the actual subprocess wall-clock time (excluding
    queue-wait). When available, the display shows both the subprocess
    time and the queue-inclusive elapsed time.
    """
    status = "✓" if rc == 0 else "✗"
    pct = min((tests_done / approx_total_tests * 100), 100) if approx_total_tests else 0
    # Digit width for left-side counter padding (derived from total file count).
    fw = len(str(tests_passed + tests_failed))
    # Build per-file test count string.
    if file_summary:
        parts = []
        p = file_summary.get("passed", 0)
        f = file_summary.get("failed", 0)
        s = file_summary.get("skipped", 0)
        e = file_summary.get("errors", 0)
        if p:
            parts.append(f"{p}✓")
        if f:
            parts.append(f"{f}✗")
        if s:
            parts.append(f"{s}s")
        if e:
            parts.append(f"{e}e")
        # xfailed/xpassed are rare; include if present.
        xf = file_summary.get("xfailed", 0)
        xp = file_summary.get("xpassed", 0)
        if xf:
            parts.append(f"{xf}xf")
        if xp:
            parts.append(f"{xp}xp")
        if file_summary.get("crashed"):
            parts.append("CRASHED")
        test_str = " ".join(parts) + ", " if parts else ""
    else:
        n_tests = test_counts.get(file, 0)
        test_str = f"{n_tests} tests, " if n_tests else ""
    # Show subprocess time when available; fall back to queue-inclusive dur.
    if subproc_wall is not None:
        time_str = f"{subproc_wall:.1f}s"
    else:
        time_str = f"{dur:.1f}s"
    msg = (
        f"[{pct:5.1f}% | {tests_done:>5}/~{approx_total_tests}"
        f" | ✓{tests_passed:>{fw}} | ✗{tests_failed:>{fw}}] "
        f"{status} {_format_file(file, repo_root)} ({test_str}{time_str})"
    )
    # Truncate to terminal width if available (no clobbering ANSI lines).
    try:
        cols = os.get_terminal_size().columns
        if len(msg) > cols:
            msg = msg[: cols - 1] + "…"
    except OSError:
        pass
    print(msg, flush=True)


def _print_inline_failure(
    file: Path, output: str, repo_root: Path, pytest_passthrough: list[str]
) -> None:
    """Print a compact failure summary immediately when a file fails.

    Shows the tail of the pytest output (the failure section with stack
    traces) and a ready-to-run repro command, so the developer doesn't
    have to wait for the full run to finish before seeing what broke.
    """
    rel = _format_file(file, repo_root)
    # Build a repro command the developer can copy-paste.
    passthrough_str = " ".join(pytest_passthrough) if pytest_passthrough else ""
    repro = f"python -m pytest {rel}"
    if passthrough_str:
        repro += f" {passthrough_str}"

    # Grab just the failure lines (last ~30 lines of pytest output —
    # typically the FAILED summary + short test info).
    lines = output.rstrip().splitlines()
    tail = "\n".join(lines[-30:])

    print(flush=True)
    print(f"  ╔╍ Failed: {rel} ╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍", flush=True)
    for line in tail.splitlines():
        print(f"  ║ {line}", flush=True)
    print("  ║", flush=True)
    print(f"  ║  Repro: {repro}", flush=True)
    print("  ╚╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍", flush=True)
    print(flush=True)


def _load_durations(repo_root: Path) -> dict[str, float]:
    """Read the duration cache from the repo root.

    Returns a dict mapping relative file paths (e.g.
    ``tests/tools/test_code_execution.py``) to wall-clock seconds from
    the last run. Missing or corrupt file → empty dict (safe fallback).
    """
    path = repo_root / _DURATIONS_FILE
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, OSError):
        print("[ERROR] Failed to load json durations file! {e}")
        return {}


def _save_durations(
    file_times: list[tuple[Path, float]],
    repo_root: Path,
) -> None:
    """Write the duration cache so future ``--slice`` runs can use it.

    Merges with any existing cache so entries from files not in the
    current run (e.g. from a different slice) are preserved. Keys are
    repo-relative paths so the cache is portable across checkouts
    and CI runners.
    """
    data: dict[str, float] = _load_durations(repo_root)
    for f, t in file_times:
        key = _format_file(f, repo_root)
        data[key] = round(t, 3)
    path = repo_root / _DURATIONS_FILE
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


#: Estimate for a file with no cached duration (roughly the P50 from profiling).
_DEFAULT_FILE_DURATION = 2.0


def _estimated_duration(file: Path, durations: dict[str, float], repo_root: Path) -> float:
    return float(durations.get(_format_file(file, repo_root), _DEFAULT_FILE_DURATION))


def _compute_lpt_slices(
    files: list[Path],
    slice_count: int,
    durations: dict[str, float],
    repo_root: Path,
) -> list[list[Path]]:
    """Distribute files across N slices using LPT (Longest Processing Time first).

    Sorts files by estimated duration descending, then greedily assigns each
    file to the slice with the smallest accumulated time so far. This
    minimizes the makespan (max slice duration) and keeps CI jobs balanced.

    Files with no cached duration get _DEFAULT_FILE_DURATION. This means first-time runs (no cache) still
    get reasonable distribution, and new files don't all land in one slice.

    Returns a list of N file-lists, one per slice (0-indexed).
    """
    if slice_count < 2:
        return [files]

    file_durs: list[tuple[Path, float]] = []
    for f in files:
        dur = _estimated_duration(f, durations, repo_root)
        file_durs.append((f, dur))

    # Sort longest first (LPT).
    file_durs.sort(key=lambda x: x[1], reverse=True)

    # Greedy assignment: for each file, add it to the slice with the
    # smallest current total.
    bucket_files: list[list[Path]] = [[] for _ in range(slice_count)]
    bucket_totals: list[float] = [0.0] * slice_count

    for f, dur in file_durs:
        min_idx = min(range(slice_count), key=lambda i: bucket_totals[i])
        bucket_files[min_idx].append(f)
        bucket_totals[min_idx] += dur

    return bucket_files


def _load_slice_weights(repo_root: Path) -> dict[str, float]:
    """The committed slice weights; a missing file weighs every file the same (round-robin)."""
    path = repo_root / _SLICE_WEIGHTS_FILE
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _slice_weights_from_logs(logs: list[str]) -> dict[str, float]:
    """Slice weights from runner output: the median wall of each file across *logs*,
    kept when it reaches the floor and rounded to the nearest power of two."""
    walls: dict[str, list[float]] = {}
    for text in logs:
        per_log: dict[str, list[float]] = {}
        for match in map(_PROGRESS_LINE.search, text.splitlines()):
            if match:
                path = match[1]
                if path.startswith("tests\\"):
                    path = path.replace("\\", "/")
                per_log.setdefault(path, []).append(float(match[2]))
        # A file split into -k chunks (--split-over) prints one line per chunk:
        # its weight is the whole file's, so sum the chunks within one log.
        for path, times in per_log.items():
            walls.setdefault(path, []).append(sum(times))
    medians = {path: statistics.median(times) for path, times in sorted(walls.items())}
    return {path: 2 ** round(math.log2(wall)) for path, wall in medians.items()
            if wall >= _SLICE_WEIGHT_FLOOR_SECONDS}


def _slice_durations(
    files: list[PurePath], weights: dict[str, float], repo_root: PurePath
) -> dict[str, float]:
    """The committed *weights* as the duration map _compute_lpt_slices reads, keyed by
    the native relative path it looks each file up by. The weights file stores POSIX
    paths (it is made from Linux logs), so a file matches on its POSIX form and the
    weights apply on Windows too. *files* and *repo_root* must be resolved."""
    rels = (f.relative_to(repo_root) for f in files if f.is_relative_to(repo_root))
    return {str(rel): weights[rel.as_posix()] for rel in rels if rel.as_posix() in weights}


def _is_windows_log(text: str) -> bool:
    """A Windows runner's log: its progress lines name files with backslashes."""
    match = next(filter(None, map(_PROGRESS_LINE.search, text.splitlines())), None)
    return match is not None and "\\" in match[1]


def _write_slice_weights(log_paths: list[str], repo_root: Path) -> int:
    """--write-slice-weights: regenerate the committed weights from runner logs.

    Only POSIX runners' logs count: --slice partitions the Linux lanes, and a Windows-only
    file (an install journey: 900 s on its runner, skipped in ~1.5 s on Linux) would weigh
    its Windows wall in a Linux slice. Windows logs are skipped and counted.
    """
    logs = [Path(p).read_text(encoding="utf-8-sig", errors="replace") for p in log_paths]
    windows = sum(map(_is_windows_log, logs))
    if windows:
        print(f"skipped {windows} Windows runner log(s): their walls are not Linux slice weights")
    weights = _slice_weights_from_logs([text for text in logs if not _is_windows_log(text)])
    if not weights:
        print("error: no per-file progress lines found in the given logs", file=sys.stderr)
        return 1
    path = repo_root / _SLICE_WEIGHTS_FILE
    path.write_text(json.dumps(weights, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(weights)} slice weights to {_SLICE_WEIGHTS_FILE}")
    return 0


def _longest_first(
    files: list[Path], durations: dict[str, float], repo_root: Path
) -> list[Path]:
    """Order files for submission: slowest cached duration first.

    The pool starts files in submission order, so a slow file submitted late
    runs alone at the end while the other workers sit idle. Starting the slow
    ones first leaves only short files for the tail. Files without a cached
    duration get _DEFAULT_FILE_DURATION. Ties keep their original order, so an
    empty cache leaves the order unchanged.
    """
    if not durations:
        return files  # skip a path resolve per file when there is nothing to sort by
    return sorted(files, key=lambda f: -_estimated_duration(f, durations, repo_root))


def _slice_files(
    files: list[Path],
    slice_index: int,
    slice_count: int,
    durations: dict[str, float],
    repo_root: Path,
) -> list[Path]:
    """Return the subset of *files* belonging to slice *slice_index*.

    Every slice job computes the partition on its own, so it must come only from
    the checkout: a duration cache restored separately per job can differ (a main
    push saves a newer one in between) and silently drop or double-run files.
    So LPT runs on the committed slice weights (_SLICE_WEIGHTS_FILE), never on
    the restored cache: sorted input and a stable sort make every job compute
    the same partition. Equal weights would make it round-robin over paths,
    which left the slowest of 6 CI slices 20-30 s behind the mean. Stale
    weights only unbalance the slices (regenerate with --write-slice-weights);
    every file still runs exactly once.

    ``slice_index`` is 1-indexed (1..slice_count) for ergonomics —
    ``--slice 1/4`` reads more naturally than ``--slice 0/4``.
    """
    if slice_count < 2:
        return files
    if not (1 <= slice_index <= slice_count):
        print(
            f"error: --slice index must be 1..{slice_count}, got {slice_index}",
            file=sys.stderr,
        )
        sys.exit(2)

    weights = _load_slice_weights(repo_root)
    root = repo_root.resolve()
    by_file = _slice_durations([f.resolve() for f in files], weights, root)
    bucket_files = _compute_lpt_slices(sorted(files), slice_count, by_file, repo_root)
    if stale := sum(not (repo_root / name).is_file() for name in weights):
        print(f"note: {stale} slice weights name files that no longer exist; "
              "regenerate them (--write-slice-weights)", flush=True)

    target = bucket_files[slice_index - 1]
    target_dur = sum(_estimated_duration(f, durations, repo_root) for f in target)
    total_dur = sum(
        _estimated_duration(f, durations, repo_root) for bucket in bucket_files for f in bucket
    )
    print(
        f"Slice {slice_index}/{slice_count}: {len(target)} files "
        f"(~{target_dur:.0f}s estimated of {total_dur:.0f}s total)",
        flush=True,
    )

    return target


def _parse_slice(slice_raw: str | None) -> tuple[int | None, int]:
    """``--slice I/N`` → (I, N); no slice → (None, 1). Bad input exits with usage status 2."""
    if not slice_raw:
        return None, 1
    try:
        idx_s, count_s = slice_raw.split("/", 1)
        return int(idx_s), int(count_s)
    except ValueError:
        print(f"error: --slice must be I/N (e.g. 1/4), got: {slice_raw!r}", file=sys.stderr)
        sys.exit(2)


def _print_slice_matrix(files: list[Path], slice_count: int, repo_root: Path) -> None:
    """--generate-slices: the LPT partition on cached durations as a CI matrix, on stdout for $()."""
    slices = _compute_lpt_slices(files, slice_count, _load_durations(repo_root), repo_root)
    matrix = {
        "slice": [
            {"index": i + 1, "files": ":".join(_format_file(f, repo_root) for f in bucket)}
            for i, bucket in enumerate(slices)
        ]
    }
    print(json.dumps(matrix))


def _make_stdio_glyph_safe() -> None:
    """Keep status glyphs from killing the runner on narrow console encodings.

    On native Windows, piped or legacy-console stdio defaults to a locale
    codec (usually cp1252) that cannot encode the ✓/✗ progress glyphs — the
    first per-file status line then dies with UnicodeEncodeError before a
    single test result is reported. Declare the runner's own output UTF-8
    (what CI and every modern terminal already are), with errors="replace"
    as the can't-crash backstop; where the encoding can't be changed, fall
    back to errors="replace" alone so glyphs degrade to "?" instead of
    killing the run. On already-UTF-8 stdio this is a no-op.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            try:
                reconfigure(errors="replace")
            except Exception:
                pass


def _pytest_flag_error(tokens: list[str]) -> Optional[str]:
    """Return pytest's own complaint about the bare passthrough tokens, if any.

    A mistyped flag (``--jbs``) that is not one of OUR options used to be
    forwarded to every per-file pytest, so the run discovered the whole suite
    and each file died with ``unrecognized arguments`` — an hours-long way to
    learn about a typo. Ask pytest's own argparse parser (with the installed
    plugins loaded, so ``-n``/``--timeout`` count) which tokens it does not
    know; argparse handles the attached-value (``-rA``), combined-flag
    (``-xvs``) and ``-k expr`` forms for us. A known flag with a bad or
    missing value (``--tb`` alone) makes that parser raise ``UsageError``;
    it is reported the same way instead of once per discovered file. Only
    if the parser cannot be built is the check skipped and tokens forwarded
    as before.
    """
    try:
        from _pytest.config import UsageError, get_config

        config = get_config()
        config.pluginmanager.load_setuptools_entrypoints("pytest11")
        parser = config._parser.optparser
    except Exception:
        return None
    try:
        _, unknown = parser.parse_known_args(tokens)
    except UsageError as exc:
        # "usage: ...\n<prog>: error: argument --tb: expected one argument"
        return str(exc).rsplit("error: ", 1)[-1].strip()
    unknown = [tok for tok in unknown if tok.startswith("-")]
    return f"unrecognized arguments: {' '.join(unknown)}" if unknown else None


def _report_skips(
    skipped_files: list[tuple[Path, int]], repo_root: Path,
) -> bool:
    """--fail-on-skip: a skip is a failure of the lane, not of a test.

    Decided from pytest's parsed per-file counts, never from the progress
    line's display format. Returns True when the run must fail.
    """
    total = sum(n for _, n in skipped_files)
    if not total:
        return False
    print()
    print(f"=== ✗ {total} test{'s' if total != 1 else ''} SKIPPED under --fail-on-skip. This is NOT a pass. ===")
    for file, n in sorted(skipped_files, key=lambda item: str(item[0])):
        print(f"  {_format_file(file, repo_root)}  ({n} skipped)")
    return True


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'s' if n != 1 else ''}"


# A file that dies while importing/collecting is interrupted by pytest with
# exit 2 and ``collected 0 items / 1 error``: it has no failed-test count, so
# it must be named as its own cause or a run reads "N passed, 0 failed".
_COLLECTION_ERROR_RE = re.compile(
    r"\d+ errors? during collection|^_+ ERROR collecting ", re.MULTILINE,
)


def _collection_error_reason(output: str) -> str:
    """The one-line cause pytest gave for a file that failed to import/collect."""
    # The traceback's last ``E`` line is whole; the short-summary ``ERROR``
    # line is cut to the terminal width and only stands in under --tb=no.
    lines = output.splitlines()
    for prefix in ("E   ", "ERROR "):
        for line in reversed(lines):
            if line.startswith(prefix):
                return line[len(prefix):].strip()
    return "(see the failure output above)"


def _failure_cause(summary: dict[str, int]) -> str:
    """Bucket key for one failing file, most specific diagnosis first."""
    if summary.get("crashed"):
        return "crashed"
    if summary.get("collect_error"):
        return "collect"
    if summary.get("failed", 0):
        return "failed"
    if summary.get("errors", 0):
        return "errors"
    if summary.get("passed", 0):
        return "nonzero"
    return "none_ran"


# cause -> (header after "=== N file(s) ", per-file detail(output, summary)),
# printed in this order.
_FAILURE_BUCKETS: dict[str, tuple[str, Callable[[str, dict[str, int]], str]]] = {
    "crashed": (
        "where the interpreter CRASHED mid-run (native fault — a real bug, not a "
        "collection error; the tests that did run are not counted)",
        lambda out, _s: out.splitlines()[0],
    ),
    "collect": (
        "that FAILED AT IMPORT/COLLECTION (0 tests ran)",
        lambda out, _s: _collection_error_reason(out),
    ),
    "failed": (
        "with test failures",
        lambda _o, s: f"({_plural(s.get('failed', 0), 'test')} failed)",
    ),
    # Setup/teardown ERRORs with no test failures: under "all tests passed but
    # pytest exited non-zero" they read like a warnings-as-errors quirk.
    "errors": (
        "with pytest ERRORs (fixture setup/teardown; grep '^ERROR ' in the failure output)",
        lambda _o, s: f"({s.get('passed', 0)} passed, {_plural(s.get('errors', 0), 'error')})",
    ),
    "nonzero": (
        "where all tests passed but pytest exited non-zero (warnings-as-errors, hook failures, etc.)",
        lambda _o, s: f"({s.get('passed', 0)} passed)",
    ),
    "none_ran": (
        "where no tests ran (timeout before collection, pytest usage error, etc.)",
        lambda _o, _s: "",
    ),
}


def _print_failure_report(
    failures: list[tuple[Path, str, dict[str, int]]], repo_root: Path,
) -> None:
    """Every failing file's output, then the failures grouped by cause."""
    print()
    print("=== Failure output ===")
    for file, output, _summary in failures:
        print()
        print(f"--- {_format_file(file, repo_root)} ---")
        print(output.rstrip())
    print()
    by_cause: dict[str, list[tuple[Path, str, dict[str, int]]]] = {}
    for failure in failures:
        by_cause.setdefault(_failure_cause(failure[2]), []).append(failure)
    for cause, (header, detail) in _FAILURE_BUCKETS.items():
        group = by_cause.get(cause, [])
        if not group:
            continue
        print(f"=== {_plural(len(group), 'file')} {header} ===")
        for file, output, summary in group:
            print(f"  {_format_file(file, repo_root)}  {detail(output, summary)}".rstrip())


def _summary_notes(
    failures: list[tuple[Path, str, dict[str, int]]],
    total_files: int,
    tests_errored: int,
    files_crashed: int,
    tests_skipped: int,
) -> str:
    """Everything the Summary line must say beyond passed/failed counts.

    ERRORs, crashes and import/collection failures have no failed-test count;
    without these notes a red run reads "N passed, 0 failed" on the one line
    everyone reads, while the exit code says 1.
    """
    notes = ""
    if tests_errored:
        notes += f", {_plural(tests_errored, 'error')}"
    if files_crashed:
        notes += f", {_plural(files_crashed, 'file')} CRASHED"
    if tests_skipped:
        notes += f", {tests_skipped} skipped"
    if failures:
        collect = sum(1 for _f, _o, s in failures if s.get("collect_error"))
        notes += f"; FAILED: {len(failures)} of {_plural(total_files, 'file')}"
        if collect:
            notes += f" ({collect} at import/collection)"
    return notes


def _add_pooled_arguments(parser: argparse.ArgumentParser) -> None:
    """Register pooled-worker CLI options (env defaults read and popped once)."""
    env_pooled = os.environ.pop("HERMES_TEST_POOLED", "").strip().lower() in ("1", "true", "yes")
    env_batch = int(os.environ.pop("HERMES_TEST_BATCH_SIZE", "30") or "30")
    env_shuffle = os.environ.pop("HERMES_TEST_SHUFFLE", "").strip() or None
    env_strict = os.environ.pop("HERMES_TEST_POOLED_STRICT", "").strip().lower() in ("1", "true", "yes")
    parser.add_argument("--pooled", dest="pooled", action="store_true", default=env_pooled, help="Batch unit files into pooled persistent pytest workers.")
    parser.add_argument("--no-pooled", dest="pooled", action="store_false", help="Force per-file subprocess isolation even when HERMES_TEST_POOLED=1.")
    parser.add_argument("--batch-size", type=int, default=env_batch, help="Max files per pooled worker batch (default: 30).")
    parser.add_argument("--shuffle", nargs="?", const="1", default=env_shuffle, help="Shuffle file order inside pooled workers via pytest_collection_modifyitems (optional seed).")
    parser.add_argument("--strict-pooled", action="store_true", default=env_strict, help="Fail immediately on pooled batch failures without isolated per-file retry.")


def _empty_selection_failed(file_count: int, quarantine_emptied: bool) -> bool:
    # A manifest alone doesn't prove that the user's selectors matched anything.
    if quarantine_emptied:
        print("All selected tests were excluded by quarantine.")
        return False
    print()
    print(
        "=== ✗ NO TESTS RAN — 0 collected across "
        f"{file_count} file{'s' if file_count != 1 else ''}. "
        "This is NOT a pass. ==="
    )
    print(
        "  Common causes: the selected venv has no pytest; a -k/-m filter "
        "matched nothing; or collection errored in every file."
    )
    print("  Check the per-file output above for the real error.")
    return True


def _print_time_distribution(
    file_times: list[tuple[Path, float]], elapsed: float, jobs: int, repo_root: Path,
) -> None:
    if not file_times:
        return
    times = sorted([t for _, t in file_times])
    total_subproc = sum(times)
    p50 = times[len(times) // 2]
    p90 = times[int(len(times) * 0.90)]
    p95 = times[int(len(times) * 0.95)]
    p99 = times[min(int(len(times) * 0.99), len(times) - 1)]
    max_t = times[-1]
    fast = sum(1 for t in times if t < 1.0)
    fast_2s = sum(1 for t in times if t < 2.0)
    print()
    print("=== Per-file subprocess time distribution ===")
    print(f"  Files:   {len(times)}")
    print(f"  Total subprocess CPU-wall: {total_subproc:.1f}s  (runner wall: {elapsed:.1f}s, parallelism: {jobs}x)")
    print(f"  P50: {p50:.2f}s  P90: {p90:.2f}s  P95: {p95:.2f}s  P99: {p99:.2f}s  Max: {max_t:.2f}s")
    print(f"  <1s: {fast} files ({fast/len(times)*100:.0f}%)  <2s: {fast_2s} files ({fast_2s/len(times)*100:.0f}%)")
    slowest = sorted(file_times, key=lambda x: x[1], reverse=True)[:10]
    print("  Top 10 slowest:")
    for f, t in slowest:
        print(f"    {t:>6.2f}s  {_format_file(f, repo_root)}")


def _add_run_shape_arguments(parser: argparse.ArgumentParser) -> None:
    """--fail-on-skip and --split-over: what counts as a pass, and how a slow file runs."""
    parser.add_argument("--fail-on-skip", action="store_true", help="Fail the run if any test is skipped.")
    parser.add_argument(
        "--split-over",
        metavar="SECONDS",
        type=float,
        default=0.0,
        help=(
            "Run a file whose committed slice weight exceeds SECONDS as parallel -k chunks "
            "(scripts/run_tests/split.py) instead of one process. 0 (default) runs every file whole."
        ),
    )


def _dispatch_suite_work(
    files: list[Path],
    args: argparse.Namespace,
    pytest_passthrough: list[str],
    repo_root: Path,
    record_result,
    on_done,
) -> None:
    """Execute *files* via pooled batches when ``--pooled`` is on, else per-file."""
    junit_collector = getattr(args, "junit_collector", None)
    if getattr(args, "pooled", False) and len(files) > 1:
        if str(repo_root / "scripts") not in sys.path:
            sys.path.insert(0, str(repo_root / "scripts"))
        import run_tests_pooled  # type: ignore[import-not-found]
        run_tests_pooled.execute_pooled_work(
            sys.modules[__name__], files, args, pytest_passthrough, repo_root, record_result,
        )
        return
    with slots.executor(args.jobs) as pool:
        timeout_durations = _load_durations(repo_root)
        futures: list[Future] = []
        for file in _longest_first(files, timeout_durations, repo_root):
            timeout = _effective_file_timeout(file, repo_root, args.file_timeout, timeout_durations)
            for unit_args in _file_units(file, args.split_over, pytest_passthrough, repo_root):
                t0 = time.monotonic()
                fut = pool.submit(
                    _run_one_file, file, unit_args, repo_root, timeout, args.file_retries,
                    junit_collector=junit_collector,
                )
                fut.add_done_callback(slots.unless_stopped(lambda f, file=file, t0=t0: on_done(file, t0, f)))
                futures.append(fut)
        for fut in futures:
            fut.result() if fut.exception() is None else None


def _file_units(file: Path, split_over: float, pytest_passthrough: list[str], repo_root: Path) -> list[list[str]]:
    """The pytest args of each process *file* runs in: one, or one per ``-k`` chunk.

    --split-over splits a file whose committed slice weight exceeds it
    (scripts/run_tests/split.py). A caller's own ``-k`` wins: the file runs whole.
    """
    if split_over <= 0 or any(t == "-k" or t.startswith("-k") for t in pytest_passthrough):
        return [pytest_passthrough]
    weight = _load_slice_weights(repo_root).get(PurePath(_format_file(file, repo_root)).as_posix(), 0.0)
    chunks = plan_chunks(file.read_text(encoding="utf-8-sig"), weight, split_over)
    if chunks:
        print(f"note: {_format_file(file, repo_root)} (weight {weight:.0f}s) runs as "
              f"{len(chunks)} parallel chunks: " + "; ".join(c.label for c in chunks), flush=True)
    return [pytest_passthrough + ["-k", c.keyword] for c in chunks] or [pytest_passthrough]


def _apply_slice_if_requested(files: list[Path], slice_index: int | None, slice_count: int, repo_root: Path, test_counts: dict[Path, int]) -> tuple[list[Path], dict[Path, int], int]:
    if slice_index is not None:
        durations = _load_durations(repo_root)
        files = _slice_files(files, slice_index, slice_count, durations, repo_root)
        test_counts = {f: test_counts[f] for f in files if f in test_counts}
    return files, test_counts, sum(test_counts.values())


_TEST_ENV_LEASE = None


def _prepare_process() -> None:
    """Make stdio glyph-safe and lease this run's shared test environment.

    Test environments are shared across checkouts and reclaimed when unused, so the
    run holds a lease on its own for its whole lifetime. A runner copied outside a
    checkout (its own tests) has no pm to lease with.
    """
    global _TEST_ENV_LEASE
    _make_stdio_glyph_safe()
    slots.open_for_run()
    try:
        from pm.operations import hold_generation
        _TEST_ENV_LEASE = hold_generation(Path(sys.prefix))
    except ImportError:
        pass
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


def main() -> int:
    _prepare_process()
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-j", "--jobs", type=int,
                        default=_default_job_count(),
                        help="Parallel workers (default: $HERMES_TEST_WORKERS, else all CPUs on CI, <=8 locally, clamped to fit a cgroup memory.max, bounded by the shared worker-slot pool)")
    parser.add_argument(
        "--paths",
        default=os.environ.get("HERMES_TEST_PATHS", ":".join(_DEFAULT_ROOTS)),
        help=(
            "Colon-separated discovery roots (default: 'tests'). On "
            "Windows, ';' also separates and drive letters (C:\\...) are "
            "kept intact."
        ),
    )
    parser.add_argument(
        "--include-integration",
        action="store_true",
        help="Don't skip integration/ e2e/ during discovery",
    )
    parser.add_argument(
        "--file-timeout",
        type=float,
        default=float(
            os.environ.get("HERMES_TEST_FILE_TIMEOUT", _DEFAULT_FILE_TIMEOUT_SECONDS)
        ),
        help=(
            "Per-file wall-clock cap in seconds. On timeout, the pytest "
            "subprocess and its full process tree are SIGKILL'd. "
            f"Default: {_DEFAULT_FILE_TIMEOUT_SECONDS}s ({round(_DEFAULT_FILE_TIMEOUT_SECONDS/60)} min), env: HERMES_TEST_FILE_TIMEOUT."
        ),
    )
    parser.add_argument(
        "--file-retries",
        type=int,
        default=int(
            os.environ.get("HERMES_TEST_FILE_RETRIES", _DEFAULT_FILE_RETRIES)
        ),
        help=(
            "Re-run a failing test FILE this many times in a fresh subprocess "
            "before declaring it failed. A pass-on-retry counts as passed but "
            "is reported as FLAKY in the summary. 0 disables. "
            f"Default: {_DEFAULT_FILE_RETRIES}, env: HERMES_TEST_FILE_RETRIES."
        ),
    )
    parser.add_argument(
        "--slice",
        metavar="I/N",
        help=(
            "Run only slice I of N (e.g. --slice 1/4). "
            f"Files are distributed across slices by the committed {_SLICE_WEIGHTS_FILE} "
            "so each slice takes roughly equal wall time; every slice job "
            "computes the same partition from the checkout alone. "
            "Env: HERMES_TEST_SLICE (format: I/N)."
        ),
    )
    parser.add_argument(
        "--generate-slices",
        metavar="N",
        type=int,
        help=(
            "Discover test files, distribute them across N slices using "
            "LPT on cached durations, and print a JSON matrix to stdout "
            "then exit (no tests run). The JSON has the shape "
            "'{\"slices\": [{\"index\": 1, \"files\": [\"tests/foo.py\", ...]}, ...]}' "
            "so the CI generate job can feed it directly into a matrix."
        ),
    )
    parser.add_argument(
        "--write-slice-weights",
        metavar="LOG",
        nargs="+",
        help=(
            f"Regenerate {_SLICE_WEIGHTS_FILE} (what --slice partitions by) "
            "from the per-file progress lines of full runs: the log of each Linux "
            "slice job of three green main pushes, saved one job at a time "
            "(gh run view <run-id> --job <job-id> --log), then exit (no tests run)."
        ),
    )
    parser.add_argument(
        "--files",
        metavar="LIST",
        help=(
            "Explicit colon-separated list of test files to run (on "
            "Windows, ';' also separates and drive letters are kept "
            "intact). Bypasses discovery entirely — used by CI matrix "
            "jobs that receive their file list from the generate job. "
            "A whole-suite list (~210 KB) exceeds the kernel's "
            "per-argument cap (MAX_ARG_STRLEN, 128 KiB) and dies with "
            "E2BIG before this script starts — pass it via --files-from."
        ),
    )
    parser.add_argument(
        "--files-from",
        metavar="PATH",
        help=(
            "Read the explicit list of test files from PATH (one per "
            "line, blank lines ignored), or from stdin when PATH is '-'. "
            "File-backed counterpart of --files for lists that exceed "
            "the per-argv-element cap; mutually exclusive with --files."
        ),
    )
    parser.add_argument("--require-paths", action="store_true", help="Refuse to run with no test path (`just test`).")
    _add_pooled_arguments(parser)
    add_quarantine_and_junit_arguments(parser)
    _add_run_shape_arguments(parser)
    parser.add_argument("paths_positional", nargs="*", metavar="PATH", help="Restrict discovery to these paths (directories or .py files); '--' forwards trailing flags to pytest.")
    OUR_FLAGS = {
        "-h", "--help", "-j", "--jobs", "--paths", "--include-integration",
        "--file-timeout", "--file-retries", "--slice", "--generate-slices", "--write-slice-weights", "--files",
        "--files-from", "--fail-on-skip", "--require-paths", "--pooled", "--no-pooled", "--split-over",
        "--batch-size", "--shuffle", "--strict-pooled",
        "--quarantine-mode", "--quarantine-manifest", "--junit-xml",
    }
    # pytest short flags that consume the NEXT token as their value.
    PYTEST_VALUE_FLAGS = {"-k", "-m", "-p", "-o", "-c", "-r", "-W"}

    def _is_our_flag(tok: str) -> bool:
        # Match exact (``-j``, ``--paths``), ``=``-joined (``--paths=x``),
        # and attached short-value (``-j4``) forms of our own options.
        if tok in OUR_FLAGS:
            return True
        head = tok.split("=", 1)[0]
        if head in OUR_FLAGS:
            return True
        # Attached short value, e.g. ``-j4`` → ``-j``.
        if len(tok) > 2 and tok[:2] in OUR_FLAGS and not tok[1] == "-":
            return True
        return False

    argv = sys.argv[1:]
    # argparse treats a bare "-" as a positional, so "--files-from -"
    # would die with "expected one argument" before our code ever runs.
    # Normalize to the "="-joined form, which argparse accepts.
    if "--files-from" in argv:
        i = argv.index("--files-from")
        if i + 1 < len(argv) and argv[i + 1] == "-":
            argv[i : i + 2] = ["--files-from=-"]
    if "--" in argv:
        sep = argv.index("--")
        before, explicit_passthrough = argv[:sep], argv[sep + 1 :]
    else:
        before, explicit_passthrough = argv, []

    our_args: list[str] = []
    bare_passthrough: list[str] = []
    i = 0
    while i < len(before):
        tok = before[i]
        if tok.startswith("-") and not _is_our_flag(tok):
            bare_passthrough.append(tok)
            # Pull the value token for space-separated value flags.
            if tok in PYTEST_VALUE_FLAGS and i + 1 < len(before):
                bare_passthrough.append(before[i + 1])
                i += 2
                continue
        else:
            our_args.append(tok)
        i += 1

    args = parser.parse_args(our_args)
    if args.write_slice_weights:
        return _write_slice_weights(args.write_slice_weights, Path(__file__).resolve().parent.parent)

    # Bare tokens are validated against pytest's option set so a typo fails
    # here with usage instead of once per discovered file. Anything after a
    # literal ``--`` is the caller's explicit choice and is forwarded as-is.
    if bare_passthrough:
        flag_error = _pytest_flag_error(bare_passthrough)
        if flag_error:
            parser.error(flag_error)

    # ── Node-id selectors → file + ``-k`` filter ────────────────────────────
    bare_passthrough = translate_node_id_selectors(args, bare_passthrough, explicit_passthrough)

    # Bare flags run before any explicit ``--`` passthrough so ordering is
    # intuitive (``run_tests.sh tests/foo.py -q -- --tb=long`` → ``-q --tb=long``).
    pytest_passthrough = bare_passthrough + explicit_passthrough

    # Parse --slice (or HERMES_TEST_SLICE) early so we can exit on bad input
    # before doing any expensive discovery.
    slice_index, slice_count = _parse_slice(args.slice or os.environ.get("HERMES_TEST_SLICE"))
    # Read once, here: test processes inherit this env, and a runner they start (the
    # runner's own probe tests) must run its whole file set, not "its" slice of it.
    os.environ.pop("HERMES_TEST_SLICE", None)

    repo_root = Path(__file__).resolve().parent.parent

    files, roots = _select_files(args, pytest_passthrough, repo_root)
    files, quarantine_ids, skip_quarantine = apply_quarantine_selection(files, args, repo_root)
    if skip_quarantine:
        return 0
    if not files:
        print("No test files to run", file=sys.stderr)
        return 1
    args.junit_collector = create_junit_collector(args)

    # --generate-slices: compute LPT distribution and emit JSON, then exit.
    if args.generate_slices is not None:
        _print_slice_matrix(files, args.generate_slices, repo_root)
        return 0

    # Count individual tests per file and apply slicing if requested.
    test_counts = _approximately_count_tests(files, repo_root)
    files, test_counts, approx_total_tests = _apply_slice_if_requested(
        files, slice_index, slice_count, repo_root, test_counts,
    )

    if roots:
        roots_str = [str(r.relative_to(repo_root)) if r.is_relative_to(repo_root) else str(r) for r in roots]
        print(
            f"Discovered {len(files)} test files (~{approx_total_tests} tests) under "
            f"{roots_str}; running with -j {args.jobs}",
            flush=True,
        )
    else:
        print(
            f"Running {len(files)} test files (~{approx_total_tests} tests) "
            f"with -j {args.jobs}",
            flush=True,
        )

    # Capture and print on completion (out-of-order is fine — keeps the
    # terminal clean rather than interleaving N parallel pytest outputs).
    failures: list[tuple[Path, str, dict[str, int]]] = []
    file_times: list[tuple[Path, float]] = []  # (file, subprocess_wall) for distribution
    started = time.monotonic()
    files_done = 0
    tests_done = 0
    pass_count = 0
    fail_count = 0
    tests_passed = 0
    tests_failed = 0
    tests_skipped = 0
    skipped_files: list[tuple[Path, int]] = []
    # pytest setup/teardown ERRORs ("41 passed, 7 errors"). Not failures, but
    # they make pytest exit non-zero, so the Summary line must name them or it
    # reads "0 failed" under an exit code of 1.
    tests_errored = 0
    # Every collected outcome, not just pass/fail: a legitimately all-skipped
    # (platform-gated) file reports "2 skipped" and must NOT trip the
    # nothing-ran guard, whereas a file that died before collection reports
    # nothing at all and must.
    tests_collected = 0
    quarantine_emptied = False
    files_crashed = 0
    lock = threading.Lock()

    def _record_result(
        fpath: Path,
        rc: int,
        output: str,
        summary: dict[str, int],
        subproc_wall: float,
        dur: float | None = None,
    ) -> None:
        nonlocal files_done, tests_done, pass_count, fail_count, tests_passed, tests_failed, tests_skipped
        nonlocal tests_collected, files_crashed, tests_errored, quarantine_emptied
        with lock:
            quarantine_emptied |= bool(summary.get("quarantine_empty"))
            files_done += 1
            tests_done += test_counts.get(fpath, 0)
            tests_passed += summary.get("passed", 0)
            tests_failed += summary.get("failed", 0)
            tests_skipped += summary.get("skipped", 0)
            if summary.get("skipped", 0):
                skipped_files.append((fpath, summary["skipped"]))
            tests_errored += summary.get("errors", 0)
            files_crashed += summary.get("crashed", 0)
            tests_collected += sum(
                summary.get(k, 0)
                for k in ("passed", "failed", "skipped", "errors", "xfailed", "xpassed")
            )
            file_times.append((fpath, subproc_wall))
            if rc == 0:
                pass_count += 1
            else:
                fail_count += 1
                failures.append((fpath, output, summary))
            _print_progress(
                tests_done, approx_total_tests, fpath, rc,
                subproc_wall if dur is None else dur,
                repo_root, tests_passed, tests_failed,
                test_counts,
                file_summary=summary,
                subproc_wall=subproc_wall,
            )
            if rc != 0:
                _print_inline_failure(fpath, output, repo_root, pytest_passthrough)

    def _on_done(file: Path, started_at: float, fut: Future[tuple[Path, int, str, dict[str, int], float]]) -> None:
        try:
            fpath, rc, output, summary, subproc_wall = fut.result()
        except Exception as exc:  # health: allow BLE001 -- worker boundary records the exception as a test failure
            _record_result(file, 1, f"runner crashed: {exc!r}", {"crashed": 1}, 0.0, time.monotonic() - started_at)
            return
        _record_result(fpath, rc, output, summary, subproc_wall, time.monotonic() - started_at)

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    _sweep_killed_run_roots(_runner_scratch_root())
    if quarantine_ids:
        os.environ["HERMES_TEST_QUARANTINE_MODE"] = args.quarantine_mode
        os.environ["HERMES_TEST_QUARANTINE_IDS"] = json.dumps(quarantine_ids)
    try:
        _dispatch_suite_work(files, args, pytest_passthrough, repo_root, _record_result, _on_done)
    finally:
        if quarantine_ids:
            os.environ.pop("HERMES_TEST_QUARANTINE_MODE", None)
            os.environ.pop("HERMES_TEST_QUARANTINE_IDS", None)

    elapsed = time.monotonic() - started
    print()
    pct = min(100, (tests_done / approx_total_tests * 100)) if approx_total_tests else 0
    notes = _summary_notes(failures, len(files), tests_errored, files_crashed, tests_skipped)
    print(f"=== Summary: {len(files)} files, {tests_passed} tests passed, {tests_failed} failed{notes} ({pct:.0f}% complete) in {elapsed:.1f}s ({args.jobs} workers) ===")

    # Host-OS gating note: tests marked for another OS were skipped by the
    # conftest hook, not run. Say so explicitly — a green local run on Linux
    # proves nothing about the platforms("windows") tests, and the reader
    # should know where they DO run rather than misreading skips as coverage.
    off_host = _off_host_marker_files(files)
    if off_host:
        print()
        for spec, n in sorted(off_host.items()):
            lanes = ", ".join(_LANES[lane] for lane in sorted(spec_hosts(spec)))
            print(
                f"  note: platforms({spec!r}) tests (in {n} file{'s' if n != 1 else ''}) were "
                f"SKIPPED on this host ({sys.platform}); they run on {lanes}."
            )

    empty_selection_failed = (
        bool(files) and tests_collected == 0 and not files_crashed
        and _empty_selection_failed(len(files), quarantine_emptied and not failures)
    )

    # Flaky files: failed once, passed on the automatic retry. Green, but
    # loudly reported so they get fixed instead of silently re-flaking.
    if _FLAKY_RESULTS:
        print()
        print(f"=== ⚠ {len(_FLAKY_RESULTS)} FLAKY file{'s' if len(_FLAKY_RESULTS) != 1 else ''} (failed once, passed on retry — fix these) ===")
        for f, output in _FLAKY_RESULTS:
            print(f"  {_format_file(f, repo_root)}")
            print(output.rstrip())

    # Save durations for future runs (LPT slicing and the per-file timeout
    # scaler, see _effective_file_timeout). _save_durations merges with any
    # existing cache so entries from previous runs aren't lost.
    clean_times = _clean_pass_durations(
        file_times, failures, _FLAKY_RESULTS,
    )
    if clean_times and args.quarantine_mode != "only":
        _save_durations(clean_times, repo_root)
        print(f"  Durations cached to {_DURATIONS_FILE} ({len(clean_times)} files)")

    if args.junit_collector is not None and args.junit_xml:
        written = args.junit_collector.write(Path(args.junit_xml), unfinished=unfinished_files(failures))
        print(f"  JUnit XML written to {args.junit_xml} ({written} test cases)")

    _print_time_distribution(file_times, elapsed, args.jobs, repo_root)

    skips_fail_the_run = bool(args.fail_on_skip) and _report_skips(skipped_files, repo_root)

    if failures:
        _print_failure_report(failures, repo_root)
        return 1

    if empty_selection_failed or skips_fail_the_run:
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
