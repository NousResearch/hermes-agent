"""Supervision of one llama-server in router mode.

The router process is ours (restart with backoff on crash); router children are its problem — child
failures surface via GET /models exit_code, never auto-retried here. Learned on real hardware:
health-200 is NOT readiness — every readiness claim requires a touch generation (temp-0, expected
token, generous budget, reasoning_content scanned); always dial 127.0.0.1 — resolving localhost adds
~2s per request on Windows via IPv6 fallback.
"""

from __future__ import annotations

from contextlib import suppress
from functools import lru_cache
import json
import logging
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from hermes_cli.local_runtime.binaries import runtimes_root
from hermes_cli.local_runtime.endpoint import child_query
from hermes_cli.local_runtime.processes import server_child_env, spawn_server
from hermes_cli.local_runtime.router_log import RouterLog
from hermes_cli.process_identity import release_process_group_once_empty, stop_owned_group_survivors

logger = logging.getLogger(__name__)

TOUCH_PROMPT = "Reply with exactly one word: the capital of France."
TOUCH_EXPECT = "paris"
_RESTART_BACKOFF_S = (1, 5, 15, 60)
_RESIDENT = ("loaded", "ready")

# Chosen once and reused across restarts: sessions persist the resolved base_url as a snapshot, and
# every resume path re-resolves llamacpp-alias sessions to the live endpoint (a stale port is
# recoverable, but a stable one keeps external tooling pointed at the right place). Deliberately NOT
# 8080 so we never collide with a user's own llama-server/Ollama-adjacent stack.
_DEFAULT_PORT = 18434


def state_path() -> Path:
    """Endpoint state for other Hermes processes (provider resolution routes llamacpp-alias
    requests at the managed server from this)."""
    return runtimes_root() / "server.json"


def _quiet(fn) -> None:
    """Best-effort call; a child that vanished mid-walk is not an error."""
    with suppress(Exception):
        fn()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _stable_port() -> int:
    """The stable default port, or an ephemeral one only when something else already listens
    there (a leftover managed server would have been cleaned up by stop())."""
    try:
        with socket.socket() as s:
            s.bind(("127.0.0.1", _DEFAULT_PORT))
            return _DEFAULT_PORT
    except OSError:
        logger.warning(
            "port %d busy; managed llama-server falling back to an ephemeral "
            "port — resumed sessions follow the live endpoint", _DEFAULT_PORT)
        return _free_port()


def api_key_path() -> Path:
    """Where the endpoint key lives on disk; handed to llama-server via --api-key-file."""
    return runtimes_root() / ".api_key"


def _stable_api_key() -> str:
    """One key for the life of the install, persisted beside the runtimes.

    Endpoint identity must survive restarts as a UNIT — sessions persist base_url + api_key, so a
    per-boot key strands every resumed session on HTTP 401 exactly as a per-boot port would on
    connection errors.
    """
    key_path = api_key_path()
    with suppress(OSError):
        existing = key_path.read_text(encoding="utf-8-sig").strip()
        if len(existing) >= 16:
            # Keys persisted before the file was created owner-only keep their umask mode.
            with suppress(OSError):
                os.chmod(key_path, 0o600)
            return existing
    key = secrets.token_urlsafe(24)
    try:
        from utils import atomic_write_text

        # mkstemp creates the temp file 0600, so the key is never readable at the process umask.
        atomic_write_text(key_path, key, tmp_prefix=f".{key_path.name}_", mode=0o600)
    except OSError as exc:
        logger.warning("could not persist api key (%s); sessions will need "
                       "a re-pick after restart", exc)
    return key


@lru_cache(maxsize=16)
def _engine_help(executable: Path) -> str:
    result = subprocess.run([str(executable), "--help"], capture_output=True,
                            text=True, encoding="utf-8", errors="replace", check=True,
                            timeout=15, cwd=str(executable.parent))
    return result.stdout + result.stderr


@lru_cache(maxsize=16)
def _direct_io_args(executable: Path) -> tuple[str, ...]:
    """Select the loading option supported by this engine, including older pinned builds."""
    help_text = _engine_help(executable)
    if "--load-mode" in help_text:
        return ("--load-mode", "dio")
    return ("-dio",) if "--direct-io" in help_text else ()


def _api_key_file_supported(executable: Path) -> bool:
    """Older pinned builds predate --api-key-file; a failed probe falls back to argv.

    Deliberately uncached: ``_engine_help`` caches only a successful probe, so a transient
    ``--help`` failure is retried on the next spawn instead of pinning the key in argv."""
    try:
        return "--api-key-file" in _engine_help(executable)
    except (OSError, subprocess.SubprocessError):
        return False


def _mask_argv_secrets(cmd: list[str]) -> list[str]:
    """Mask the --api-key value (separate or `=`-joined) for the spawn log; it must never reach disk."""
    masked = list(cmd)
    for i, arg in enumerate(masked):
        if arg == "--api-key" and i + 1 < len(masked):
            masked[i + 1] = "***"
        elif arg.startswith("--api-key="):
            masked[i] = "--api-key=***"
    return masked


class LlamaServerSupervisor:
    """Own one llama-server router process for the life of a Hermes session."""

    # A model that has gone quiet gets its VRAM back after this long. A constant, not a knob:
    # long enough that an active conversation never trips it, short enough that a wandered-off
    # session frees ~20 GiB within the hour. No exemptions: demand reloads anything the user
    # comes back to.
    IDLE_UNLOAD_S = 15 * 60

    def __init__(self, binary: Path, models_dir: Path, *,
                 models_max: int = 4, port: int | None = None,
                 extra_args: list[str] | None = None,
                 log_path: Path | None = None,
                 preset_path: Path | None = None):
        # The exact engine binary (PM store path, backend-selected), handed
        # in by boot — the supervisor never discovers binaries itself: a
        # legacy-directory scan could resurrect bytes pm did not pin.
        self.binary = Path(binary)
        self.models_dir = Path(models_dir)
        self.models_max = models_max
        self.port = port or _stable_port()
        self.api_key = _stable_api_key()
        self.extra_args = list(extra_args or [])
        self.log_path = log_path or (self.models_dir.parent / "logs" / "llama-server.log")
        self.preset_path = preset_path
        self.router_log = RouterLog(self.log_path)
        self._recycle_lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self._job = None
        self.primary_model: str | None = None
        self._restarts = 0
        self._stopping = False
        self._stop_event = threading.Event()
        self._lifecycle_lock = threading.RLock()
        self._state: dict | None = None
        self._watchdog: threading.Thread | None = None
        self._log_handle = None
        self._idle_since: dict[str, float] = {}
        self._idle_totals: dict[str, tuple[str, ...]] = {}
        # Launch budget the preset file was last planned against (bootstrap.refit_idle_presets).
        self._refit_budget: tuple[int, int | None] | None = None

    # ── endpoints ────────────────────────────────────────────

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def _url(self, route: str) -> str:
        return f"http://127.0.0.1:{self.port}{route}"

    def _open(self, route: str, body: dict | None = None, timeout_s: int = 30,
              *, json_type: bool = True):
        headers = {"Authorization": f"Bearer {self.api_key}"}
        if json_type:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self._url(route), headers=headers,
                                     data=json.dumps(body).encode() if body is not None else None)
        return urllib.request.urlopen(req, timeout=timeout_s)

    def _request(self, route: str, body: dict | None = None, timeout_s: int = 30) -> dict:
        with self._open(route, body, timeout_s) as r:
            raw = r.read()
            return json.loads(raw) if raw else {}

    # ── lifecycle ────────────────────────────────────────────

    def _spawn(self) -> None:
        exe = self.binary
        key_path = api_key_path()
        try:
            # llama-server reads each line of the file verbatim (no BOM/whitespace strip), so the
            # file is used only when its bytes ARE the key; a hand-edited copy (CRLF, BOM, spaces)
            # falls back to argv rather than locking every client out with 401.
            key_on_disk = key_path.read_bytes() in {self.api_key.encode(), self.api_key.encode() + b"\n"}
        except OSError:
            key_on_disk = False  # persistence failed earlier: nothing on disk to point at
        # The file keeps the key out of argv (visible to `ps`) and out of the spawn line below.
        if key_on_disk and _api_key_file_supported(exe):
            key_args = ("--api-key-file", str(key_path))
        else:
            key_args = ("--api-key", self.api_key)
        cmd = [
            str(exe),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            *key_args,
            "--models-max", str(self.models_max),
            # Residency contract: a chat request to a staged-but-unloaded model loads it (slow
            # first token) instead of a bare 400/404 after an eject.
            "--models-autoload",
            "--metrics",          # opt-in flag; supervisor telemetry needs it
            "--slots",            # /slots endpoint is also opt-in; is_idle reads it
            "--no-ui",
            "--jinja",
            # Direct I/O on model load bypasses the page cache so a multi-GB load doesn't evict
            # half the OS cache — measured faster on NVMe, and our router bounces reload often.
            *_direct_io_args(exe),
        ]
        if self.preset_path and self.preset_path.exists():
            cmd += ["--models-preset", str(self.preset_path)]
        else:
            cmd += ["--models-dir", str(self.models_dir)]
        cmd += self.extra_args
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if self._log_handle is not None:
            # The crash-restart loop calls _spawn repeatedly; each restart would leak one fd.
            _quiet(self._log_handle.close)
        self._log_handle = open(self.log_path, "a", encoding="utf-8", errors="replace")
        self._log_handle.write(f"\n# spawn: {_mask_argv_secrets(cmd)}\n")
        self._log_handle.flush()
        # An older router's children are not this one's: attribute from here on.
        self.router_log.restart(self._log_handle.tell())
        # list-args, never a shell: spaced paths (user homes) must survive. owned: the router
        # tree dies with this process on every OS, however this process dies (#126631).
        self.proc, self._job = spawn_server(cmd, owned=True, stdout=self._log_handle, stderr=subprocess.STDOUT,
                                             cwd=str(exe.parent), env=server_child_env(os.environ))
        logger.info("llama-server router spawned pid=%s port=%s", self.proc.pid, self.port)
        # State goes down at SPAWN, not after health: endpoint resolution treats a
        # live-pid-but-not-yet-healthy server as "starting" rather than "unconfigured", so a
        # readiness probe racing the boot doesn't throw the app back to onboarding.
        self._write_state()

    def start(self, timeout_s: int = 120) -> None:
        with self._lifecycle_lock:
            self._stopping = False
            self._stop_event.clear()
            self._spawn()
        self._wait_health(timeout_s)
        self._watchdog = threading.Thread(target=self._watch, daemon=True, name="llamacpp-supervisor")
        self._watchdog.start()

    def _write_state(self) -> None:
        import os
        import psutil
        from gateway.status import get_process_start_time
        from utils import atomic_json_write

        proc = psutil.Process(self.proc.pid)
        # create_time stays for runtimes that predate start_time.
        self._state = {"base_url": self.base_url, "api_key": self.api_key,
                       "pid": proc.pid, "create_time": proc.create_time(),
                       "start_time": get_process_start_time(proc.pid),
                       "executable": proc.exe(), "owner_pid": os.getpid(),
                       "owner_create_time": psutil.Process().create_time(),
                       "owner_start_time": get_process_start_time(os.getpid())}
        path = state_path()
        from hermes_constants import mkdir_under_hermes_home
        mkdir_under_hermes_home(path.parent)
        atomic_json_write(path, self._state, mode=0o600)

    def _wait_health(self, timeout_s: int) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._stop_event.is_set():
                raise RuntimeError("llama-server startup cancelled")
            if self.proc and self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited rc={self.proc.returncode} during startup "
                                   f"(log: {self.log_path})")
            with suppress(urllib.error.URLError, OSError, TimeoutError):
                with urllib.request.urlopen(self._url("/health"), timeout=3) as r:
                    if r.status == 200:
                        return
            time.sleep(1)
        raise TimeoutError(f"llama-server not healthy after {timeout_s}s (log: {self.log_path})")

    def _watch(self) -> None:
        """Restart the router (not its children) on crash, with backoff."""
        from hermes_cli.local_runtime.bootstrap import _cross_process_boot_lock, retire_supervisor
        from hermes_cli.local_runtime.endpoint import _state_endpoint

        while not self._stopping:
            proc = self.proc
            if proc is None:
                return
            rc = proc.poll()
            if rc is None:
                time.sleep(2)
                continue
            if self._stopping:
                return
            # An already-empty group is released now, not after the backoff: its number is free for
            # reuse meanwhile, and the survivor stop below would then signal a stranger's group.
            release_process_group_once_empty(proc.pid, proc=proc, timeout=0)
            backoff = _RESTART_BACKOFF_S[min(self._restarts, len(_RESTART_BACKOFF_S) - 1)]
            logger.warning("llama-server exited rc=%s; restart #%s in %ss", rc, self._restarts + 1, backoff)
            if self._stop_event.wait(backoff):
                return
            self._restarts += 1
            try:
                # An engine update may be swapping the folder this would start from.
                with _cross_process_boot_lock() as held, self._lifecycle_lock:
                    if self._stopping:
                        return
                    if _state_endpoint() is not None:  # another Hermes serves by now
                        retire_supervisor(self)
                        return
                    if held is False:
                        continue
                    # The crashed router's group: stop what is left of it and release its number
                    # before the replacement registers its own (survivors stay covered).
                    stop_owned_group_survivors(proc.pid, proc=proc)
                    self._reap_orphaned_children()
                    self._spawn()
                self._wait_health(120)
                if self.primary_model:
                    self.ensure_model_ready(self.primary_model)
            except Exception as exc:
                logger.error("llama-server restart failed: %s", exc)

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._stopping = True
            self._stop_event.set()
            try:
                if self.proc and self.proc.poll() is None:
                    self._terminate_tree(self.proc)
            finally:
                if self._job is not None:
                    self._job.close()
                    self._job = None
            if self.proc is not None:
                # A router that crashed (the watcher's restart backoff) can leave its model children
                # running in its group: stop them, then release the group only once it is empty, so
                # a tree we failed to kill stays covered by the owner-death supervisor.
                stop_owned_group_survivors(self.proc.pid, proc=self.proc)
            # Retain state: deleting it could race a replacement publication.
            if self._log_handle:
                self._log_handle.close()
                self._log_handle = None

    @staticmethod
    def _terminate_tree(proc: subprocess.Popen, *, verified_root: bool = False) -> None:
        """Terminate the router AND its model children.

        Each child holds gigabytes of VRAM; terminating only the router (TerminateProcess on
        Windows does no cleanup) orphans them with the weights still resident. Enumerate children
        FIRST (the parent must be alive to walk them), terminate all, escalate to kill.
        """
        children: list = []
        timeouts = (subprocess.TimeoutExpired,)
        with suppress(ImportError):
            import psutil

            timeouts += (psutil.TimeoutExpired,)
            if verified_root:
                # Recovery retains the birth identity; never rebuild it from a PID.
                children = proc.children(recursive=True)
                if not proc.is_running():
                    raise psutil.NoSuchProcess(proc.pid)
            else:
                with suppress(psutil.Error):
                    children = psutil.Process(proc.pid).children(recursive=True)
        try:
            for child in children:
                _quiet(child.terminate)
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except timeouts:
                proc.kill()
        finally:
            for child in children:
                _quiet(lambda: child.is_running() and child.kill())

    def _reap_orphaned_children(self) -> None:
        """Kill model children orphaned by a router crash, before respawn.

        A dead parent can't be walked, so match by identity: any process running OUR
        llama-server binary whose parent is gone is an orphan of a previous router. Its VRAM must
        come back before the new router loads models next to the ghosts.
        """
        if self._job is not None:
            self._job.close()
            self._job = None
            return
        if sys.platform == "win32":
            return  # Unrecorded processes are not ours merely because the binary matches.
        try:
            import psutil

            exe = str(self.binary)
        except Exception:
            return
        own_pid = self.proc.pid if self.proc is not None else None
        for p in psutil.process_iter(["exe", "ppid"]):
            with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                ppid = p.info.get("ppid") or 0
                if (p.info.get("exe") != exe or p.pid == own_pid
                        or (ppid and psutil.pid_exists(ppid))):
                    continue
                logger.warning("reaping orphaned llama-server child pid=%s", p.pid)
                p.kill()

    # ── model management (router endpoints) ──────────────────

    def models(self, timeout_s: int = 30) -> dict:
        """{model_id: status_value} from GET /models."""
        return {m["id"]: m.get("status", {}).get("value", "unknown")
                for m in self._request("/models", timeout_s=timeout_s).get("data", [])}

    def load_model(self, model_id: str, timeout_s: int = 600) -> None:
        self._request("/models/load", {"model": model_id}, timeout_s=timeout_s)

    def reload_presets(self) -> None:
        """Have the router re-read the preset file (GET /models?reload=1). It applies new launch
        flags to models that aren't loaded and unloads any loaded model whose flags changed, so
        callers rewrite the file only while nothing is loaded."""
        self._request("/models?reload=1", timeout_s=10)

    def unload_model(self, model_id: str) -> None:
        """Free the child's VRAM now (POST /models/unload; bogus name -> 400). Momentary: never
        touches primary_model — the declaration is durable, an eject is not."""
        self._request("/models/unload", {"model": model_id}, timeout_s=120)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            try:
                if self.models().get(model_id) not in (*_RESIDENT, "unloading"):
                    return
            except Exception:
                return
            time.sleep(0.3)

    def recycle_model(self, model_id: str, failed_generation: int, *, timeout_s: int = 600) -> int:
        """Replace the child instance ``failed_generation`` and return the model's newer generation.
        A child whose backend is in error state cannot recover in place: only a fresh process gets a
        fresh backend. Sessions sharing the router share one replacement: whoever arrives after the
        instance moved on rides the newer one. Raises when the old child is not observed gone or
        no replacement comes up, so a caller never retries against the child it condemned."""
        with self._recycle_lock:
            current = self.router_log.generation(model_id)
            if current != failed_generation:
                return current
            self._retire_child(model_id, failed_generation)
            self._idle_since.pop(model_id, None)
            self._idle_totals.pop(model_id, None)
            replacement = self._await_replacement(model_id, failed_generation, timeout_s)
            logger.warning("recycled %s worker (generation %d): backend was in error state", model_id, replacement)
            return replacement

    def _retire_child(self, model_id: str, generation: int, *, timeout_s: int = 30) -> None:
        """Unload and wait for proof the child is gone. ``/models/unload`` returns before the child
        exits, and ``unload_model`` gives up quietly, so neither is that proof."""
        try:
            self._request("/models/unload", {"model": model_id}, timeout_s=120)
        except urllib.error.HTTPError as exc:
            logger.info("unload of %s refused (HTTP %s); checking whether it is already gone", model_id, exc.code)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline and not self._stop_event.is_set():
            with suppress(OSError, ValueError):
                if (self.models().get(model_id) not in (*_RESIDENT, "loading", "unloading")
                        or self.router_log.generation(model_id) > generation):
                    return
            time.sleep(0.2)
        raise RuntimeError(f"the old worker for {model_id} was still resident after {timeout_s}s")

    def _await_replacement(self, model_id: str, generation: int, timeout_s: int) -> int:
        """Load (also asynchronous in the router) and wait for a newer child to report loaded."""
        try:
            self.load_model(model_id, timeout_s=timeout_s)
        except urllib.error.HTTPError as exc:
            # Another request's autoload can win the race; the wait below decides.
            logger.info("load of %s refused (HTTP %s); waiting for the running load", model_id, exc.code)
        deadline = time.monotonic() + timeout_s
        idle_polls = 0
        while time.monotonic() < deadline and not self._stop_event.is_set():
            with suppress(OSError, ValueError):
                status = self.models().get(model_id)
                current = self.router_log.generation(model_id)
                if status in _RESIDENT and current > generation:
                    return current
                # A child that exits during load drops back to "unloaded" and stays there.
                idle_polls = idle_polls + 1 if status == "unloaded" else 0
                if idle_polls >= 25:
                    break
            time.sleep(0.2)
        raise RuntimeError(f"the replacement worker for {model_id} did not load")

    def sweep_idle(self, now: float | None = None) -> list[str]:
        """Unload models idle past IDLE_UNLOAD_S; returns their ids. Idle = no busy slots and no
        queued work, tracked per model across calls; a model seen busy, or whose token counters
        moved since the sweep before (a reply that fit between two sweeps), restarts its clock. A
        failed telemetry probe is neither idle nor busy: the clock is kept, so a flaky probe
        cannot pin a resident model (and its VRAM) indefinitely."""
        now = time.monotonic() if now is None else now
        unloaded: list[str] = []
        try:
            statuses = self.models()
        except Exception:
            return unloaded
        for model_id, status in statuses.items():
            if status not in _RESIDENT:
                self._idle_since.pop(model_id, None)
                self._idle_totals.pop(model_id, None)
                continue
            probe = self._probe_idle(model_id, sweep_at=now)
            if probe is None:
                logger.info("idle probe for %s failed; keeping idle clock (idle %ds)", model_id,
                            int(now - self._idle_since.get(model_id, now)))
                continue
            if probe is False:
                self._idle_since.pop(model_id, None)
                continue
            first_idle = self._idle_since.setdefault(model_id, now)
            if now - first_idle < self.IDLE_UNLOAD_S:
                continue
            try:
                self.unload_model(model_id)
                self._idle_since.pop(model_id, None)
                unloaded.append(model_id)
                logger.info("idle-unloaded %s (idle %ds)", model_id, int(now - first_idle))
            except Exception as exc:
                logger.warning("idle unload of %s failed: %s", model_id, exc)
        return unloaded

    def touch_generate(self, model_id: str, timeout_s: int = 300) -> bool:
        """The readiness proof. Generous budget + reasoning_content scan — small token budgets
        false-fail reasoning models, which spend their first tokens thinking."""
        try:
            resp = self._request("/v1/chat/completions", {
                "model": model_id, "messages": [{"role": "user", "content": TOUCH_PROMPT}],
                "max_tokens": 512, "temperature": 0}, timeout_s=timeout_s)
            msg = resp["choices"][0]["message"]
            blob = (msg.get("content") or "") + " " + (msg.get("reasoning_content") or "")
            return TOUCH_EXPECT in blob.lower()
        except Exception as exc:
            logger.warning("touch generation failed for %s: %s", model_id, exc)
            return False

    def ensure_model_ready(self, model_id: str, timeout_s: int = 600) -> bool:
        """Load if needed, then prove readiness with a touch generation."""
        status = self.models().get(model_id)
        if status is None:
            raise KeyError(f"model {model_id} not present in models dir")
        if status not in _RESIDENT:
            self.load_model(model_id, timeout_s=timeout_s)
        return self.touch_generate(model_id)

    # ── telemetry ────────────────────────────────────────────

    def is_idle(self, model_id: str | None = None) -> bool:
        """No processing requests and no busy slots. Router quirk: /slots and /metrics are
        per-child and require ?model= (bare calls 400). With ``model_id`` checks that one child;
        without, every loaded child."""
        return self._probe_idle(model_id) is True

    def _observe_totals(self, model_id: str, text: str, now: float) -> None:
        # A whole generation can fit between idle snapshots. Only sweeps consume
        # these per-child counters so a separate idle check cannot hide a turn.
        counters = ("llamacpp:prompt_tokens_total ", "llamacpp:tokens_predicted_total ")
        totals = tuple(sorted(line for line in text.splitlines() if line.startswith(counters)))
        if totals:
            previous = self._idle_totals.get(model_id)
            self._idle_totals[model_id] = totals
            if previous is not None and previous != totals:
                self._idle_since[model_id] = now

    def _probe_idle(self, model_id: str | None = None, *, sweep_at: float | None = None) -> bool | None:
        """Tri-state idle probe for the sweeper: True = confirmed idle, False = confirmed
        busy, None = the probe itself failed. The sweeper must never mistake a dead probe
        for activity — that resets the idle clock and pins the model's VRAM. A model that
        isn't loaded is idle: the router answers 400 for it (the reads don't autoload)."""
        try:
            loaded = ([model_id] if model_id is not None
                      else [m for m, status in self.models().items() if status in _RESIDENT])
            for mid in loaded:
                try:
                    slots = self._request(f"/slots?{child_query(mid)}")
                except urllib.error.HTTPError as exc:
                    if exc.code == 400:
                        continue
                    raise
                if any(s.get("is_processing") for s in slots):
                    return False
                with self._open(f"/metrics?{child_query(mid)}", timeout_s=10, json_type=False) as r:
                    text = r.read().decode()
                if sweep_at is not None:
                    self._observe_totals(mid, text, sweep_at)
                for line in text.splitlines():
                    if (line.startswith("llamacpp:requests_processing")
                            and float(line.split()[-1]) != 0.0):
                        return False
            return True
        except Exception:
            return None
