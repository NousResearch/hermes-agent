"""systemd transient scopes for gateway children: whether this process may create one, the
``systemd-run --user --scope`` argv that places a child (cron job, kanban worker, background command)
outside the gateway cgroup, and the stop that reaps a scope's whole cgroup."""

import logging
import os
import platform
import stat
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Literal, NamedTuple, Optional

from hermes_platform.resolver import LookupContext, locate_command

logger = logging.getLogger(__name__)

# systemd transient scopes exist only on Linux; gate every scope-path branch on this
# (not merely "not Windows") so macOS and other POSIX platforms never touch systemd.
# See #70716.
_IS_LINUX = platform.system() == "Linux"


# --- systemd cgroup isolation for gateway-spawned local executors ------------------
# Under a systemd gateway with MemoryMax, local background commands inherit the gateway's
# cgroup, so a memory-heavy executor can get the ENTIRE gateway killed by systemd-oomd;
# ``systemd-run --user --scope`` gives the worker its own transient cgroup. Usability is
# probed and cached for a bounded TTL (binary present but user D-Bus absent in system services/containers).
# A memory-heavy executor (Codex, tests, Node) can push the whole cgroup past MemoryMax and trigger
# systemd-oomd to kill the ENTIRE gateway — taking down the messaging control plane and silently losing the
# active turn. We probe whether ``systemd-run --user --scope`` is actually usable (the binary can
# exist on the PATH while the user D-Bus session is unavailable — common for system services and
# containers), and cache the verdict for a bounded TTL. See #70716.
_SYSTEMD_SCOPE_AVAILABLE: Optional[bool] = None
_SYSTEMD_SCOPE_PROBE_LOCK = threading.Lock()
_SYSTEMD_SCOPE_PROBED_AT = 0.0
# Both verdicts expire: the user bus can vanish after a True (session logout without linger,
# #110803) and reappear after a False (linger enabled later, #104893).
_SYSTEMD_SCOPE_PROBE_TTL_SECONDS = 60.0
# systemd >= 254 expands ``$$``/``${X}`` in a ``--scope`` command line itself unless told not to;
# older systemd-run rejects the option (and never expanded there), so the probe drops it on rejection.
_SYSTEMD_RUN_NO_EXPAND = True
_MIN_WORKER_MEMORY_MAX_BYTES = 64 * 1024 * 1024
_DEFAULT_WORKER_MEMORY_MAX_BYTES = 1024 * 1024 * 1024
# RAM a single worker must leave for the rest of the machine: this much or 10%, whichever is
# larger, but never more than half (small hosts).
_HOST_MEMORY_RESERVE_BYTES = 2 * 1024 * 1024 * 1024
# Highest kernel OOM preference. Children inherit the gateway's own score (200 in the generated
# unit), so when the whole host runs out of memory the kernel would pick the largest process,
# often the gateway (#170213). Raising the score needs no privilege.
_CHILD_OOM_SCORE_ADJ = 1000
# What systemd gives a user service, the generated gateway unit included.
_SERVER_OOM_SCORE_ADJ = 200
# ``choom`` prefix that applies it, set only once the availability probe has seen it work.
# systemd has no property for this on scopes (``OOMScoreAdjust=`` is refused), and a ``sh -c``
# prefix is not transparent: dash drops variables such as exported bash functions.
_OOM_PREFERENCE_PREFIX: list[str] = []
# The same prefix for a command that gets no scope; None until ``unscoped_oom_prefix`` has an answer.
_unscoped_oom_prefix: Optional[list[str]] = None
# It exists where systemd runs the machine (``sd_booted``). A systemd service or user scope then stops as
# a whole after one OOM kill by default (``OOMPolicy=stop``): a command marked to die first would take
# the gateway or a terminal tab with it, also when another program used the memory.
_SYSTEMD_RUNTIME_DIR = "/run/systemd/system"
_CGROUP_ROOT = Path("/sys/fs/cgroup")
_UNSCOPED_OOM_LOCK = threading.Lock()
_UNSCOPED_OOM_CHECK_SECONDS = 3
_UNSCOPED_OOM_RETRY_SECONDS = 60
_unscoped_oom_retry_at = 0.0
_OOM_DEGRADED_CONSEQUENCE = ("if memory runs out, the kernel may kill Hermes instead of the command "
                             "that used it up")


def drop_inherited_oom_preference() -> None:
    """A long-lived Hermes process (gateway, dashboard backend, ACP server, model proxy, a Kanban
    dispatcher for its workers) started from an agent's command (a kanban worker's client,
    ``hermes update`` in a terminal) outlives that command: go back to a service's score, so it is
    not killed first in the command's place. Best effort."""
    if not _IS_LINUX:
        return
    score = Path("/proc/self/oom_score_adj")
    try:
        if int(score.read_text(encoding="utf-8-sig")) == _CHILD_OOM_SCORE_ADJ:
            score.write_text(str(_SERVER_OOM_SCORE_ADJ), encoding="utf-8")
    except (OSError, ValueError) as exc:
        logger.debug("Could not reset the inherited OOM score: %s", exc)


def unscoped_oom_prefix() -> list[str]:
    """argv prefix that raises a command's OOM score where the command gets no scope of its own, in a
    container: the kernel then kills the command, not the larger gateway. Set before the command
    starts, so it cannot allocate first. Empty off Linux; on a systemd machine (only a command in its
    own scope is marked there, ``_OOM_PREFERENCE_PREFIX``) and in a cgroup with ``memory.oom.group``,
    where one kill would end more than the command; and where ``choom`` is missing or refused: it
    would exit without running the command. A container with no cgroup of its own stays in its
    caller's unit, which cannot be seen from inside."""
    global _unscoped_oom_prefix
    if not _IS_LINUX or os.path.isdir(_SYSTEMD_RUNTIME_DIR) or _oom_kill_takes_the_whole_cgroup():
        return []
    with _UNSCOPED_OOM_LOCK:
        if _unscoped_oom_prefix is None and time.monotonic() >= _unscoped_oom_retry_at:
            _unscoped_oom_prefix = _check_unscoped_oom_prefix()
        return _unscoped_oom_prefix or []


def _check_unscoped_oom_prefix() -> Optional[list[str]]:
    """The ``choom`` prefix, [] where it does not work, None when the check ended without an answer."""
    global _unscoped_oom_retry_at
    # Absolute PATH entries only: a relative one would find a ``choom`` in the command's own folder.
    path = os.pathsep.join(entry for entry in os.get_exec_path() if os.path.isabs(entry))
    choom = locate_command("choom", LookupContext(path=path)).command
    problem = "is missing"
    if choom:
        prefix = [*choom, "-n", str(_CHILD_OOM_SCORE_ADJ), "--"]
        try:
            code = subprocess.run([*prefix, *choom, "--version"], stdin=subprocess.DEVNULL, capture_output=True,
                                  timeout=_UNSCOPED_OOM_CHECK_SECONDS, check=False).returncode
        except subprocess.TimeoutExpired:  # a busy host: do not make each command wait for the next check
            _unscoped_oom_retry_at = time.monotonic() + _UNSCOPED_OOM_RETRY_SECONDS
            logger.info("choom did not answer in %ss; commands start with a normal OOM score for %ss",
                        _UNSCOPED_OOM_CHECK_SECONDS, _UNSCOPED_OOM_RETRY_SECONDS)
            return None
        except OSError as exc:  # a broken choom, or no memory to start it: wait, as for a timeout
            _unscoped_oom_retry_at = time.monotonic() + _UNSCOPED_OOM_RETRY_SECONDS
            _warn_scope_degraded_once(f"could not raise the OOM score of commands: choom (util-linux) did not start ({exc})",
                                      consequence=_OOM_DEGRADED_CONSEQUENCE)
            return None
        if code < 0:  # killed, for example by the kernel: the check itself has the highest score
            return None
        if code == 0:
            return prefix
        problem = "was refused"
    _warn_scope_degraded_once(f"could not raise the OOM score of commands: choom (util-linux) {problem}",
                              consequence=_OOM_DEGRADED_CONSEQUENCE)
    return []


def _memory_overrides() -> list[int]:
    """Valid ``TERMINAL_LOCAL_MEMORY_MAX_MB`` limits in bytes: the process environment's, and the
    active profile's ``.env`` value, which a multiplexed gateway keeps out of ``os.environ``."""
    from agent.secret_scope import current_secret_scope

    name = "TERMINAL_LOCAL_MEMORY_MAX_MB"
    limits: list[int] = []
    for raw in {os.getenv(name) or "", (current_secret_scope() or {}).get(name) or ""}:
        value = raw.strip()
        if not value:
            continue
        try:
            parsed = int(value) * 1024 * 1024
        except ValueError:
            parsed = -1
        if parsed >= _MIN_WORKER_MEMORY_MAX_BYTES:
            limits.append(parsed)
        else:
            logger.warning(
                "Ignoring invalid TERMINAL_LOCAL_MEMORY_MAX_MB=%r; "
                "expected an integer representing at least %d MiB",
                value, _MIN_WORKER_MEMORY_MAX_BYTES // (1024 * 1024))
    return limits


def _own_cgroup_dirs() -> list[Path]:
    """This process's cgroup-v2 directory and every ancestor up to the mount (a container sees its own
    cgroup there); [] where it cannot be read."""
    try:
        lines = Path("/proc/self/cgroup").read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        return []
    relative = next((line[3:].lstrip("/") for line in lines if line.startswith("0::")), None)
    if relative is None:
        return []
    leaf = _CGROUP_ROOT / relative
    return [directory for directory in (leaf, *leaf.parents) if directory.is_relative_to(_CGROUP_ROOT)]


def _oom_kill_takes_the_whole_cgroup() -> bool:
    """``memory.oom.group``: one OOM kill then ends every process of the cgroup, the gateway with the
    command. Kubernetes sets it on its containers on cgroup v2."""
    for directory in _own_cgroup_dirs():
        try:
            if (directory / "memory.oom.group").read_text(encoding="utf-8-sig").strip() == "1":
                return True
        except (OSError, ValueError):
            continue
    return False


def _enclosing_cgroup_limits() -> list[int]:
    """Finite cgroup-v2 ``memory.max`` values of this process's cgroup and every ancestor: the
    limit may sit on a parent slice or a container's root instead of the gateway's own unit."""
    limits: list[int] = []
    for directory in _own_cgroup_dirs():
        try:
            raw_limit = (directory / "memory.max").read_text(encoding="utf-8-sig").strip()
        except (OSError, ValueError):
            continue
        if raw_limit.isdigit() and int(raw_limit) >= _MIN_WORKER_MEMORY_MAX_BYTES:
            limits.append(int(raw_limit))
    return limits


def _worker_memory_max_bytes() -> int:
    """Per-worker cgroup limit: physical RAM minus a reserve for the rest of the machine, never
    above a limit enclosing the gateway. ``TERMINAL_LOCAL_MEMORY_MAX_MB`` can only tighten it.

    It bounds one worker, not the sum of several; what keeps the gateway alive when the host
    itself runs out is ``_OOM_PREFERENCE_PREFIX``.
    """
    candidates = _enclosing_cgroup_limits()
    try:
        physical = int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
        reserve = min(physical // 2, max(_HOST_MEMORY_RESERVE_BYTES, physical // 10))
        candidates.append(max(_MIN_WORKER_MEMORY_MAX_BYTES, physical - reserve))
    except (OSError, ValueError, TypeError):
        pass
    return min([*(candidates or [_DEFAULT_WORKER_MEMORY_MAX_BYTES]), *_memory_overrides()])


def _systemd_scope_argv(binary: str, unit_name: str, *argv: str, memory_max: bool = True) -> list[str]:
    """``systemd-run --user --scope`` argv shared by the probe and real spawns.
    ``--collect`` self-cleans the scope after exit; ``--unit`` names it for systemctl.
    No ``OOMPolicy=``: transient scopes reject it on systemd <253 (#102486).
    ``--expand-environment=no`` keeps the command byte-identical (#132385).
    ``memory_max=False`` keeps the separate cgroup but no worker cap (foreground commands)."""
    no_expand = ["--expand-environment=no"] if _SYSTEMD_RUN_NO_EXPAND else []
    limit = ["--property", f"MemoryMax={_worker_memory_max_bytes()}"] if memory_max else []
    return [
        binary, "--user", "--scope", "--quiet", *no_expand, "--unit", unit_name, "--collect",
        "--property", "MemoryAccounting=yes", *limit,
        "--", *argv,
    ]


def _default_user_runtime_dir() -> Path:
    """``/run/user/<uid>``; a function so tests can point it at a temp dir with a real socket."""
    return Path(f"/run/user/{os.getuid()}")  # windows-footgun: ok — only reached behind the _IS_LINUX gate in systemd_user_bus_env


def _secure_user_runtime_dir(path: Path) -> bool:
    """Accept only an absolute, owned, non-writable real directory."""
    try:
        metadata = path.lstat()
        return (
            path.is_absolute()
            and stat.S_ISDIR(metadata.st_mode)
            and metadata.st_uid == os.getuid()  # windows-footgun: ok — only reached behind the _IS_LINUX gate in systemd_user_bus_env
            and metadata.st_mode & 0o022 == 0
        )
    except OSError:
        return False


def systemd_user_bus_env(base_env: Optional[dict[str, str]] = None) -> dict[str, str]:
    """Build an environment that can reach this user's lingering systemd manager.

    System-level gateway units run as an unprivileged ``User=`` but normally do
    not inherit login-session variables.  When the conventional runtime
    directory is owned by this uid and its bus exists, derive the two standard
    variables.  Derived fresh on every call rather than adopted once at boot:
    linger may be enabled after the gateway started (existing installs), so
    the bus can appear later and the probe's failure TTL must be able to
    recover (#104893).
    The returned copy is passed explicitly to the probe and every scoped spawn;
    ``os.environ`` is left unchanged.
    """
    env = dict(os.environ if base_env is None else base_env)
    if not _IS_LINUX:
        return env
    configured = env.get("XDG_RUNTIME_DIR")
    if configured and _secure_user_runtime_dir(Path(configured)):
        runtime_dir = Path(configured)
    else:
        runtime_dir = _default_user_runtime_dir()
        if not _secure_user_runtime_dir(runtime_dir):
            return env

    bus_path = runtime_dir / "bus"
    try:
        bus_metadata = bus_path.lstat()
    except OSError:
        return env
    if not stat.S_ISSOCK(bus_metadata.st_mode) or bus_metadata.st_uid != os.getuid():  # windows-footgun: ok — behind the _IS_LINUX gate above
        return env

    env["XDG_RUNTIME_DIR"] = str(runtime_dir)
    env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={bus_path}"
    return env


def _systemd_scope_cached() -> Optional[bool]:
    """Cached probe verdict, or None when a (re)probe is due."""
    if _SYSTEMD_SCOPE_AVAILABLE is None:
        return None
    stale = time.monotonic() - _SYSTEMD_SCOPE_PROBED_AT >= _SYSTEMD_SCOPE_PROBE_TTL_SECONDS
    return None if stale else _SYSTEMD_SCOPE_AVAILABLE


def _systemd_run_user_scope_available() -> bool:
    """True if ``systemd-run --user --scope`` can create a cgroup.
    ``shutil.which`` alone is insufficient: system services and containers may lack
    the user D-Bus bus even with the binary on PATH (every spawn would fail with
    ``Failed to connect to user bus``), so a cheap probe is run and cached.

    Use ``/bin/sh`` and its builtins only: NixOS provides ``/bin/sh`` but not ``/bin/true``
    (#105365), regardless of the gateway service's PATH."""
    global _SYSTEMD_SCOPE_AVAILABLE, _SYSTEMD_SCOPE_PROBED_AT, _SYSTEMD_RUN_NO_EXPAND, _OOM_PREFERENCE_PREFIX
    verdict = _systemd_scope_cached()
    if verdict is not None:
        return verdict
    # Double-checked locking: a concurrent first-use spawn must not observe a temporary
    # False mid-probe, or it would launch back inside the gateway cgroup.
    with _SYSTEMD_SCOPE_PROBE_LOCK:
        verdict = _systemd_scope_cached()
        if verdict is not None:
            return verdict
        available = False
        if _IS_LINUX:
            try:
                import shutil

                binary = shutil.which("systemd-run")
                if binary:
                    # Unique unit avoids collisions; the timeout bounds D-Bus.
                    probe_unit = f"hermes-probe-scope-{os.getpid()}-{uuid.uuid4().hex[:8]}"
                    choom = shutil.which("choom")
                    prefix = [choom, "-n", str(_CHILD_OOM_SCORE_ADJ), "--"] if choom else []
                    for _attempt in range(2):
                        result = subprocess.run(
                            # Exits 0 even when choom fails, so that cannot cost the scope; stdout is the
                            # score a command started through the prefix really got.
                            _systemd_scope_argv(binary, probe_unit, "/bin/sh", "-c", '"$@"; exit 0', "sh",
                                                *prefix, "/bin/sh", "-c",
                                                'read -r n </proc/self/oom_score_adj && echo "$n"'),
                            stdin=subprocess.DEVNULL, capture_output=True,
                            timeout=3,
                            env=systemd_user_bus_env(),
                            check=False,
                        )
                        if not (result.returncode and _SYSTEMD_RUN_NO_EXPAND
                                and b"expand-environment" in (result.stderr or b"")):
                            break
                        # systemd < 254 rejects the option: drop it and probe again.
                        _SYSTEMD_RUN_NO_EXPAND = False
                    available = result.returncode == 0
                    raised = (result.stdout or b"").strip() == str(_CHILD_OOM_SCORE_ADJ).encode()
                    _OOM_PREFERENCE_PREFIX = prefix if available and raised else []
                    if available and not raised:
                        _warn_scope_degraded_once(
                            "could not raise the OOM score of gateway children (choom from util-linux)",
                            consequence=_OOM_DEGRADED_CONSEQUENCE)
                    if not available:
                        logger.debug(
                            "systemd-run --user --scope probe failed (rc=%s): %s",
                            result.returncode, (result.stderr or b"").decode("utf-8", "replace").strip(),
                        )
            except Exception as exc:
                logger.debug("systemd-run --user --scope probe error: %s", exc)
        _SYSTEMD_SCOPE_AVAILABLE = available
        _SYSTEMD_SCOPE_PROBED_AT = time.monotonic()
        return available


def _is_supervised_gateway_process() -> bool:
    """Whether this process is the live, supervised Hermes gateway itself.
    Supervisor markers and ``_HERMES_GATEWAY`` are inherited by every descendant (and
    importing ``gateway.run`` sets the latter), so also require ownership of the live
    gateway PID file — scopes are for the gateway, not terminal children or CLIs.
    Reads the launch marker (``HERMES_SUPERVISED_CHILD`` included), not the restart-route
    probe: a Windows Scheduled-Task gateway sets only that marker, and the self-kill guards
    gated here must protect it too (#113667)."""
    if os.environ.get("_HERMES_GATEWAY") != "1":
        return False
    try:
        from gateway.restart import is_supervised_gateway_launch
        from gateway.status import get_running_pid

        return is_supervised_gateway_launch() and get_running_pid(cleanup_stale=False) == os.getpid()
    except Exception as exc:
        logger.debug("Could not verify supervised gateway process identity: %s", exc)
        return False


def _build_systemd_scope_argv(shell_argv: list[str], unit_suffix: str, *,
                              prefix: str = "hermes-worker", memory_max: bool = True) -> list[str]:
    """Wrap *shell_argv* in a ``systemd-run --user --scope`` invocation with its own
    memory accounting, so an OOM in the worker cannot kill the gateway cgroup, and make it
    the kernel's preferred victim when the whole host runs out (``_OOM_PREFERENCE_PREFIX``).

    ``--collect`` makes the transient scope self-clean after exit; ``--unit`` gives it a recognisable name
    for ``systemctl --user status`` / journalctl. See #70716.
    """
    import shutil

    binary = shutil.which("systemd-run")
    if binary is None:
        # Caller should have probed availability; never pass None into Popen anyway.
        return shell_argv
    return _systemd_scope_argv(binary, f"{prefix}-{unit_suffix}", *_OOM_PREFERENCE_PREFIX, *shell_argv,
                               memory_max=memory_max)


_scope_degraded_warned: set[str] = set()


class RestartSafeScopeUnavailable(RuntimeError):
    """A ``require_restart_safe_scope=True`` child could not get its transient scope.

    Host-level (no user D-Bus / no ``systemd-run``), never a property of the
    child being launched: callers that keep per-job retry budgets must not
    charge it (a kanban card parked ``blocked`` for an unreachable bus, #114720).
    """


def _warn_scope_degraded_once(detail: str, *, consequence: str) -> None:
    """Warn once per consequence; different callers need their own remedy."""
    if consequence in _scope_degraded_warned:
        return
    _scope_degraded_warned.add(consequence)
    logger.warning("%s; %s", detail, consequence)


_CRON_DEGRADED_CONSEQUENCE = (
    "cron children are dispatched as direct external subprocesses without restart-safe "
    "cgroup isolation (killed if the gateway restarts mid-job). Set "
    "cron.require_restart_safe_scope=true in config.yaml to fail closed instead."
)
_UNIT_DEGRADED_CONSEQUENCE = (
    "workers are spawned unmanaged inside this systemd unit's cgroup and will be KILLED when the "
    "unit exits (Type=oneshot dispatch timers lose every worker within a second). Give the unit's "
    "user a session bus (`loginctl enable-linger <user>`) so workers get their own scope, or set "
    "KillMode=process on the unit."
)


class GatewayChildDispatch(NamedTuple):
    """How a managed-gateway child is launched.

    ``in_process``: not a managed systemd gateway, ``argv is command``, the caller
    keeps its in-process path.  ``scoped``: ``argv`` is the systemd-run wrapper.
    ``degraded``: no user scope could be created; ``argv`` is the direct command but
    the caller MUST still launch it as an external subprocess — the distinct mode
    exists so this case can never collapse into ``in_process`` and recreate the
    restart interruption #101940 closed.
    """

    mode: Literal["in_process", "scoped", "degraded"]
    argv: list[str]


def scoped_spawn_lost_user_bus(spawn_env: dict[str, str]) -> bool:
    """After a ``systemd-run --user --scope`` wrapper exits before its child could start: True
    when the user bus is gone (:func:`systemd_user_bus_env` derives nothing), in which case the
    cached True verdict is replaced so the next dispatch re-probes and degrades instead of
    consuming another occurrence on the same dead wrapper (#110803).

    *spawn_env* is the environment the wrapper was launched with: re-deriving from it (minus the
    bus address it carried) honours a configured ``XDG_RUNTIME_DIR`` exactly as the spawn did, so
    an unrelated wrapper exit on a host whose bus lives outside ``/run/user/<uid>`` is not
    misread as a lost bus."""
    global _SYSTEMD_SCOPE_AVAILABLE, _SYSTEMD_SCOPE_PROBED_AT
    base_env = dict(spawn_env)
    base_env.pop("DBUS_SESSION_BUS_ADDRESS", None)
    if "DBUS_SESSION_BUS_ADDRESS" in systemd_user_bus_env(base_env):
        return False
    with _SYSTEMD_SCOPE_PROBE_LOCK:
        _SYSTEMD_SCOPE_AVAILABLE = False
        _SYSTEMD_SCOPE_PROBED_AT = time.monotonic()
    return True


def restart_safe_gateway_child_argv(
    command: list[str], *, unit_suffix: str, require_restart_safe_scope: bool,
    outlives_parent: bool = False, degraded_consequence: str = _CRON_DEGRADED_CONSEQUENCE,
) -> GatewayChildDispatch:
    """Place a managed-systemd gateway child outside the gateway cgroup.

    A systemd-supervised gateway restart kills every process in the service
    cgroup, so children that must survive it run in a transient user scope.
    Hosts with no user systemd session (containers, LXCs without linger) cannot
    create one; hard-failing there is a silent cron outage, so callers state the
    policy: ``require_restart_safe_scope=True`` raises
    :class:`RestartSafeScopeUnavailable` (kanban's long-lived workers), ``False``
    degrades to a direct external subprocess with a once-per-process warning
    (cron, behind ``cron.require_restart_safe_scope``).

    ``outlives_parent=True`` (fire-and-forget kanban workers): any *other*
    systemd unit — a ``Type=oneshot`` dispatch timer, an operator's sequencer
    service — tears its cgroup down when it exits, so the child is scope-wrapped
    there too (#113612). Whether that unit actually kills its children
    (``KillMode``, lifetime) is not knowable here, so without a user bus it
    degrades with a loud warning instead of refusing: a long-lived
    ``Type=simple`` sequencer without linger keeps working. A cron job blocks its
    caller until it finishes and never needs this.
    """
    if not _IS_LINUX:
        return GatewayChildDispatch("in_process", command)
    if not os.environ.get("INVOCATION_ID"):
        return GatewayChildDispatch("in_process", command)
    supervised_gateway = _is_supervised_gateway_process()
    if not supervised_gateway and not outlives_parent:
        return GatewayChildDispatch("in_process", command)

    def _degrade(detail: str) -> GatewayChildDispatch:
        if supervised_gateway:
            if require_restart_safe_scope:
                # Stored as the cron execution's error and shown on the job row: name the remedy.
                raise RestartSafeScopeUnavailable(
                    f"cannot create restart-safe systemd scope for gateway child: {detail}"
                )
            _warn_scope_degraded_once(f"managed gateway: {detail}", consequence=degraded_consequence)
        else:
            _warn_scope_degraded_once(f"systemd unit dispatch: {detail}", consequence=_UNIT_DEGRADED_CONSEQUENCE)
        return GatewayChildDispatch("degraded", command)

    if not _systemd_run_user_scope_available():
        return _degrade(
            "systemd-run --user --scope is unavailable (usually no reachable user D-Bus session at "
            f"/run/user/{os.getuid()}/bus). On a system-level service install, run "  # windows-footgun: ok — behind the _IS_LINUX return above
            "`sudo loginctl enable-linger <gateway-user>` and restart the gateway."
        )
    scoped = _build_systemd_scope_argv(command, unit_suffix=unit_suffix)
    if scoped == command:
        return _degrade("systemd-run disappeared after the availability probe")
    return GatewayChildDispatch("scoped", scoped)


def list_systemd_user_scope_units(pattern: str) -> list[str]:
    """Unit names the user manager currently has loaded as scopes matching ``pattern``.

    Fail-closed, like the other systemd seams here: no ``systemctl``, an unreachable
    manager, or a failed call returns ``[]``, which callers read as "nothing to do".
    ``--all`` is deliberate — a scope whose processes are gone can still be loaded.
    """
    import shutil

    binary = shutil.which("systemctl")
    if binary is None:
        return []
    try:
        result = subprocess.run(
            [
                binary,
                "--user",
                "list-units",
                "--type=scope",
                "--all",
                "--plain",
                "--no-legend",
                "--no-pager",
                pattern,
            ],
            capture_output=True,
            timeout=15,
            stdin=subprocess.DEVNULL,
            env=systemd_user_bus_env(),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode != 0:
        return []
    units: list[str] = []
    for line in (result.stdout or b"").decode(errors="replace").splitlines():
        fields = line.split()
        if fields and fields[0].endswith(".scope"):
            units.append(fields[0])
    return units


def _stop_systemd_unit(unit_name: str, *, no_block: bool = False) -> bool:
    """Stop a transient systemd user scope by unit name.
    Reaps the *entire* cgroup — catching double-forked descendants reparented to init
    inside the scope that survive a plain PID signal (SIGTERM all, SIGKILL after
    ``TimeoutStopSec``). True if stopped or already gone; False if ``systemctl`` is
    unavailable or the stop failed.

    ``no_block`` enqueues the job and returns without waiting for it (``systemctl
    --no-block``), for shutdown and restart paths that must not spend the unit's
    ``TimeoutStopSec`` on an escapee that ignores SIGTERM.

    See #70716.
    """
    import shutil

    binary = shutil.which("systemctl")
    if binary is None:
        return False
    try:
        result = subprocess.run(
            [binary, "--user", *(("--no-block",) if no_block else ()), "stop", unit_name],
            capture_output=True,
            timeout=15,
            stdin=subprocess.DEVNULL,
            env=systemd_user_bus_env(),
            check=False,
        )
        if result.returncode != 0:
            stderr = (result.stderr or b"").decode(errors="replace").strip()
            if any(marker in stderr.lower() for marker in ("not loaded", "not found", "does not exist")):
                return True
            logger.debug("systemctl --user stop %s exited %d: %s", unit_name, result.returncode, stderr)
            return False
        return True
    except Exception as exc:
        logger.debug("systemctl --user stop %s failed: %s", unit_name, exc)
        return False
