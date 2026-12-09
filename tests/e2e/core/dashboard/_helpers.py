"""Lane-private harness for the dashboard (``hermes dashboard``) E2E suite.

Every scenario drives the REAL web server as a child process: ``python -m hermes_cli.main dashboard
--no-open --skip-build --port 0`` with HOME=<tmp>/home and HERMES_HOME=<tmp>/home/.hermes (profiles
resolve under $HOME, never the real install), every credential env var stripped, the LLM vendor
replaced by ``tests.fakes.fake_llm_provider.FakeLLMServer``. The client side speaks only what the SPA
speaks: it spends the one-use launch link ``hermes dashboard`` prints (``/webapp/launch#ticket=``) for
the session token, exactly as the launch page does, sends it as ``X-Hermes-Session-Token`` on REST and ``?token=`` on WebSocket upgrades, and appends
``?profile=<name>`` exactly like the profile switcher in ``web/src/lib/api.ts``.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx
import hermes_yaml as yaml

from tests.fakes.fake_llm_provider import FakeLLMServer

from . import _reaper

REPO_ROOT = Path(__file__).resolve().parents[4]
TOKEN_HEADER = "X-Hermes-Session-Token"
PROVIDER_KEY_ENV = "DASH_PROVIDER_KEY"  # same NAME in every profile's .env, distinct VALUE

_STRIP_SUFFIXES = ("_API_KEY", "_TOKEN", "_BASE_URL", "_SECRET", "_ACCESS_KEY", "_KEY_ID", "_KEY")
_STRIP_PREFIXES = ("HERMES_", "OPENAI", "ANTHROPIC", "OPENROUTER", "AWS_", "AZURE_", "GOOGLE_", "GEMINI",
                   "PYTEST_", "NOUS_", "XAI_", "LLM_", "CUSTOM_", "TERMINAL_", "DASH_")
_LAUNCH_RE = re.compile(r"/webapp/launch#ticket=([A-Za-z0-9_-]{43})")
_READY_RE = re.compile(r"HERMES_DASHBOARD_READY port=(\d+)")


def real_user_home() -> Path:
    import pwd
    return Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()  # windows-footgun: ok — Linux-only suite, never reached on Windows


def poll(pred: Callable[[], Any], timeout: float, what: str, interval: float = 0.05) -> Any:
    deadline = time.monotonic() + timeout
    while True:
        got = pred()
        if got:
            return got
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out after {timeout}s waiting for {what}")
        time.sleep(interval)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def hermetic_env(home: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    """Child env: fake HOME (profile-root anchor) + HERMES_HOME under it, nothing credential-shaped."""
    home = home.resolve()
    assert home != real_user_home() and not str(home).startswith(str(real_user_home() / ".hermes" / "profiles")), home
    env = {k: v for k, v in os.environ.items()
           if not (k.endswith(_STRIP_SUFFIXES) or k.startswith(_STRIP_PREFIXES))}
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy",
                "XDG_STATE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME",
                "DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR"):
        env.pop(var, None)
    env.update(
        HOME=str(home),
        HERMES_HOME=str(home / ".hermes"),
        XDG_STATE_HOME=str(home / ".local" / "state"),
        PYTHONPATH=str(REPO_ROOT),
        NO_COLOR="1",
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
        # The live-DB guard treats $HOME/.hermes/state.db of a pytest descendant as production;
        # this HOME is the test's own tmp dir (asserted above).
        HERMES_STATE_DB_GUARD_BYPASS="1",
        HERMES_DISABLE_LAZY_INSTALLS="1",
    )
    env.update(extra or {})
    return env


# Profiles ------------------------------------------------------------------------------------------


@dataclass
class Profile:
    """One profile home with its own provider and random canaries (a hit is never a coincidence)."""

    name: str
    home: Path  # the profile's HERMES_HOME
    tag: str = field(default_factory=lambda: secrets.token_hex(5))
    srv: FakeLLMServer | None = None

    @property
    def provider_key(self) -> str:
        return f"sk-dash-{self.name}-{self.tag}"

    @property
    def model(self) -> str:
        return f"model-{self.name}-{self.tag}"

    @property
    def marker(self) -> str:
        return f"cfgmark-{self.name}-{self.tag}"

    @property
    def db(self) -> Path:
        return self.home / "state.db"

    def canaries(self) -> dict[str, str]:
        return {"provider_key": self.provider_key, "model": self.model, "marker": self.marker}

    def config(self) -> dict[str, Any]:
        return yaml.safe_load((self.home / "config.yaml").read_text(encoding="utf-8")) or {}


@dataclass
class Sandbox:
    root: Path
    profiles: dict[str, Profile]
    _released: bool = False

    @property
    def home(self) -> Path:
        return self.root / "home"

    @property
    def hermes_home(self) -> Path:
        return self.home / ".hermes"

    def env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        return hermetic_env(self.home, extra)

    def finish(self, *also: _reaper.Finder) -> None:
        """Stop the providers, then wait for every sandbox process (HOME in this sandbox, plus
        whatever ``also`` reports) to exit on its own; see ``_reaper``. Survivors past the
        deadline are killed and fail the test as a leak, AFTER all cleanup has run. Call from a
        fixture finalizer: a teardown error is reported on its own and never merges into a strict
        xfail's call outcome."""
        try:
            for p in self.profiles.values():
                if p.srv is not None:
                    p.srv.stop()
            self._stop_gateways()
            leaks = _reaper.reap(_reaper.with_home(self.home), *also)
        finally:
            if not self._released:
                self._released = True
                _reaper.release_orphans()
        if leaks:
            raise SandboxLeak(f"{len(leaks)} sandbox process(es) outlived the test by "
                              f"{_reaper.REAP_TIMEOUT:.0f}s and were killed:\n  " + "\n  ".join(leaks))


    def _stop_gateways(self) -> None:
        """Under the attach model a TUI starts the gateway daemon (setsid, outside the dashboard's
        process group), which outlives its viewer by design: stop it the way a user would."""
        for home in (self.hermes_home, *sorted((self.hermes_home / "profiles").glob("*"))):
            if (home / "gateway.pid").exists():
                with contextlib.suppress(Exception):
                    subprocess.run([sys.executable, "-m", "hermes_cli.main", "gateway", "stop"],
                                   env=self.env({"HERMES_HOME": str(home)}), cwd=str(self.home),
                                   capture_output=True, timeout=60, check=False)


class SandboxLeak(AssertionError):
    """A process spawned inside the sandbox was still running after teardown's deadline."""


def write_profile_home(p: Profile, extra_config: dict[str, Any] | None = None) -> None:
    assert p.srv is not None
    p.home.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {
        "model": {"provider": "custom", "base_url": p.srv.base_url, "default": p.model,
                  "key_env": PROVIDER_KEY_ENV, "context_length": 128000},
        "agent": {"api_max_retries": 1},
        "compression": {"enabled": False},
        "updates": {"check": False},
        "dash_canary": {"marker": p.marker},
    }
    cfg.update(extra_config or {})
    (p.home / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (p.home / ".env").write_text(f"{PROVIDER_KEY_ENV}={p.provider_key}\n", encoding="utf-8")


def _select_test_dependencies(sb: Sandbox) -> None:
    from tests.e2e.core._pm_dependencies import select_test_dependencies

    select_test_dependencies(sb.hermes_home, REPO_ROOT)


def make_sandbox(root: Path, names: tuple[str, ...] = ("default",),
                 responder: Callable[[Profile], Any] | None = None) -> Sandbox:
    """Launch profile at HOME/.hermes, the rest under profiles/<name>; each owns a started provider
    that accepts only its own key, so every recorded request proves WHO sent it."""
    hermes_home = root / "home" / ".hermes"
    profiles: dict[str, Profile] = {}
    _reaper.adopt_orphans()  # before any spawn: every detached descendant stays reapable
    for name in names:
        home = hermes_home if name == "default" else hermes_home / "profiles" / name
        p = Profile(name=name, home=home)
        script = responder(p) if responder else None
        p.srv = FakeLLMServer(script, default_text=f"reply-from-{p.name}-{p.tag}", api_key=p.provider_key)
        p.srv.start()
        write_profile_home(p)
        profiles[name] = p
    sb = Sandbox(root=root, profiles=profiles)
    _select_test_dependencies(sb)
    _assert_profiles_root_under(sb)
    (root / "web_dist").mkdir(exist_ok=True)
    (root / "web_dist" / "index.html").write_text(
        "<!doctype html><html><head><title>hermes</title></head><body><div id=root></div></body></html>",
        encoding="utf-8")
    return sb


def _assert_profiles_root_under(sb: Sandbox) -> None:
    """The profile root is HOME-anchored: prove it resolves inside the sandbox before any write."""
    probe = subprocess.run(
        [sys.executable, "-c", "from hermes_cli.profiles import _get_profiles_root as r; print(r())"],
        env=sb.env(), cwd=str(sb.home), capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr[-2000:]
    got = Path(probe.stdout.strip().splitlines()[-1]).resolve()
    assert str(got).startswith(str(sb.root.resolve())), f"profiles root escaped the sandbox: {got}"


# The dashboard process -----------------------------------------------------------------------------


def kill_group(proc: subprocess.Popen, sig: int | None = None) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL if sig is None else sig)  # windows-footgun: ok — Linux-only suite, never reached on Windows
    except (ProcessLookupError, PermissionError):
        pass


class Dashboard:
    """``hermes dashboard`` bound to 127.0.0.1:<ephemeral>, token from its printed launch link."""

    def __init__(self, sb: Sandbox, log_path: Path, extra_env: dict[str, str] | None = None,
                 argv: tuple[str, ...] = ()) -> None:
        self.sb = sb
        self.log_path = log_path
        self._log = open(log_path, "a", encoding="utf-8")
        env = sb.env({"HERMES_WEB_DIST": str(sb.root / "web_dist"), **(extra_env or {})})
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "hermes_cli.main", "dashboard", "--no-open", "--skip-build",
             "--host", "127.0.0.1", "--port", "0", *argv],
            cwd=str(sb.home), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True,
        )
        port_box: list[int] = []
        ticket_box: list[str] = []

        def pump() -> None:
            assert self.proc.stdout is not None
            for line in self.proc.stdout:
                self._log.write(line)
                self._log.flush()
                m = _READY_RE.search(line)
                if m and not port_box:
                    port_box.append(int(m.group(1)))
                link = _LAUNCH_RE.search(line)
                if link and not ticket_box:
                    ticket_box.append(link.group(1))
        threading.Thread(target=pump, daemon=True, name="dash-stdout").start()
        self.port = poll(lambda: port_box[0] if port_box else (self.proc.poll() is not None and -1), 120,
                         "hermes dashboard to report its port")
        assert self.port > 0, f"hermes dashboard exited rc={self.proc.returncode}:\n{self.log_tail()}"
        self.base = f"http://127.0.0.1:{self.port}"
        self.http = httpx.Client(base_url=self.base, timeout=60.0, trust_env=False)
        ticket = poll(lambda: ticket_box[0] if ticket_box else None, 30, "hermes dashboard to print its launch link")
        spent = self.http.post("/webapp/window-session", headers={"Origin": self.base, "X-Hermes-Window-Ticket": ticket})
        assert spent.status_code == 200, f"the printed launch link did not sign in: {spent.status_code} {spent.text}"
        self.token = spent.json()["token"]

    def log_tail(self, n: int = 4000) -> str:
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace")[-n:]
        except OSError:
            return ""

    # REST with the SPA's credential
    def request(self, method: str, path: str, profile: str | None = None, **kw: Any) -> httpx.Response:
        params = dict(kw.pop("params", None) or {})
        if profile is not None:
            params["profile"] = profile
        headers = {TOKEN_HEADER: self.token, **(kw.pop("headers", None) or {})}
        return self.http.request(method, path, params=params, headers=headers, **kw)

    def ok(self, method: str, path: str, profile: str | None = None, **kw: Any) -> Any:
        r = self.request(method, path, profile, **kw)
        assert r.status_code == 200, f"{method} {path} profile={profile}: {r.status_code} {r.text[:600]}"
        return r.json()

    def ws_url(self, path: str, **query: str | None) -> str:
        from urllib.parse import urlencode
        q = urlencode({k: v for k, v in query.items() if v is not None})
        return f"ws://127.0.0.1:{self.port}{path}{'?' + q if q else ''}"

    def close(self) -> None:
        try:
            self.http.close()
        except Exception:
            pass
        kill_group(self.proc, signal.SIGTERM)
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            kill_group(self.proc)
            self.proc.wait(timeout=10)
        kill_group(self.proc)  # anything left in the group (tui children, gateways)
        self._log.close()


def group_members(pgid: int) -> dict[_reaper.Identity, str]:
    """Live members of a process group (the dashboard runs as its own group leader), by identity."""
    return {(pid, int(fields[19])): _reaper.cmdline(pid)
            for pid, fields in _reaper.all_stats().items() if int(fields[2]) == pgid}


# State readers -------------------------------------------------------------------------------------


def db_rows(db: Path, sql: str, args: tuple = ()) -> list[tuple]:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
    try:
        return conn.execute(sql, args).fetchall()
    finally:
        conn.close()


def run_py(sb: Sandbox, code: str, *args: str, hermes_home: Path | None = None,
           timeout: float = 120.0) -> subprocess.CompletedProcess:
    extra = {"HERMES_HOME": str(hermes_home)} if hermes_home else None
    return subprocess.run([sys.executable, "-c", code, *args], env=sb.env(extra), cwd=str(sb.home),
                          capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL, check=False)


SEED_SESSIONS = """
import sys
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
prefix, n = sys.argv[1], int(sys.argv[2])
db = open_persistence(profile_scope())
for i in range(n):
    sid = f"{prefix}-{i:04d}"
    seed_session(db, sid, "cli", model="seed")
    seed_messages(db, sid, {"role": "user", "content": f"hello {sid}"},
                  {"role": "assistant", "content": f"answer {sid}"})
db.close()
print("seeded", n)
"""


def seed_sessions(sb: Sandbox, p: Profile, prefix: str, n: int) -> None:
    r = run_py(sb, SEED_SESSIONS, prefix, str(n), hermes_home=p.home)
    assert r.returncode == 0, r.stderr[-2000:]


def json_blob(obj: Any) -> str:
    return json.dumps(obj, default=str)
