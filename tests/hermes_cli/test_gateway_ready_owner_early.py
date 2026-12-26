"""``gateway ensure``/``attach`` answer a current, ready owner before the rest of the CLI's startup.

A real control socket serves every case. The early answer must be the full command's, byte for byte;
whatever the full command would wait for, start, replace, refuse or repair must reach it.
"""
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import pytest

from gateway.control_socket import GatewayControlServer
from gateway.runtime_bootstrap import TicketStore
from hermes_cli import default_plugins, gateway_runtime_cli as cli, plugin_catalog, version_info
from pm.environments import install_state_dir

REPO = Path(__file__).resolve().parents[2]
SHA = version_info.code_sha()  # the suite's seeded identity
pytestmark = pytest.mark.platforms("linux", "macos")


class Owner:
    """A ready owner's control socket for *home* on its own loop; ``identify`` may be edited per test."""

    def __init__(self, home, sha):
        self.home = home
        self.answer = lambda: self.identify
        self.identify = {
            "runtime_protocol": 1, "state": "ready", "served_profiles": [{"home": str(home), "profile_id": str(home)}],
            "capabilities": ["session-authority-v1"], "authority_epoch": 1, "instance_id": "owner",
            "api_origin": "http://127.0.0.1:8765", "supervisor": "none", "code_sha": sha}
        self.server = GatewayControlServer(home, verb_handlers={"identify": lambda: self.answer()})
        self.server.ticket_store = self.tickets = TicketStore("owner", frozenset({str(home)}))
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        assert self._run(self.server.start())

    def _run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(10)

    def redeem(self, ticket):
        return self.tickets.redeem(ticket, profile_id=str(self.home), purpose="interactive")["profile_id"] == str(self.home)

    def stop(self):
        self._run(self.server.stop())
        self.loop.call_soon_threadsafe(self.loop.stop)


def _settle(sha, **results):
    record = install_state_dir(REPO) / "bootstrap" / "default.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({"identity": sha, "results": results}), encoding="utf-8")


@pytest.fixture
def home(request, monkeypatch):
    # Short and symlink-free: the socket path must fit sun_path (see test_gateway_attach).
    root = Path(tempfile.mkdtemp(prefix="h-")).resolve()
    request.addfinalizer(lambda: shutil.rmtree(root, ignore_errors=True))
    home = root / "home"
    home.mkdir(mode=0o700)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(root / "managed"))
    return home


@pytest.fixture
def owner(home, request):
    _settle(SHA)
    owner = Owner(home, SHA)
    request.addfinalizer(owner.stop)
    return owner


def _early(capsys, *argv):
    """The early answer's JSON, or None when it leaves the command to the full startup."""
    try:
        cli.answer_ready_owner_early(["gateway", *(argv or ("ensure", "--json"))])
    except SystemExit as exc:
        assert exc.code == 0
        return json.loads(capsys.readouterr().out)
    assert capsys.readouterr().out == ""
    return None


@pytest.mark.parametrize("argv", [
    ("ensure",), ("ensure", "--json"), ("ensure", "--no-replace", "--json", "--timeout", "5"), ("attach", "--json"),
    ("attach", "--start"), ("attach", "--timeout", "30", "--recover")])
def test_a_ready_current_owner_is_answered(owner, capsys, argv):
    answer = _early(capsys, *argv)
    assert answer["state"] == "ready" and answer["endpoint"]["profile_id"] == str(owner.home)
    if argv[0] == "attach":
        assert owner.redeem(answer["ticket"])


@pytest.mark.parametrize("argv", [
    ("ensure", "--timeout"), ("ensure", "--timeout", "nan"), ("ensure", "--timeout", "0"), ("ensure", "--timeout", "x"),
    ("ensure", "--timeout=5"), ("ensure", "--start"), ("ensure", "--json", "--json"), ("ensure", "-h"),
    ("attach", "--start", "--recover"), ("attach", "--no-replace"), ("attach", "extra")])
def test_every_other_spelling_is_the_parsers(owner, capsys, argv):
    assert _early(capsys, *argv) is None


@pytest.mark.parametrize("change", [
    {"code_sha": "f" * 40}, {"code_sha": None}, {"state": "starting"}, {"state": "draining"},
    {"state": "draining", "drain_reason": "restart_wait"}, {"state": "draining", "drain_reason": "idle_exit"},
    {"runtime_protocol": 0}, {"sessions_only": True}, {"served_profiles": [{"home": "/other", "profile_id": "/other"}]},
    {"served_profiles": []}, {"capabilities": []}, {"api_origin": "http://192.0.2.1:8765"},
    {"api_origin": "http://127.0.0.1:8765/redirect"}, {"instance_id": ""}, {"authority_epoch": 0}])
@pytest.mark.parametrize("verb", ["ensure", "attach"])
def test_an_owner_that_is_not_plainly_ready_and_current_is_left_to_the_full_command(owner, capsys, change, verb):
    owner.identify.update(change)
    assert _early(capsys, verb, "--json") is None


def _default_plugins_settled(home, monkeypatch):
    """*home* may fetch, and recorded every default plugin its catalog copy names."""
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)  # the suite's kill switch: every home denied
    (home / "cache").mkdir(exist_ok=True)
    (home / "cache" / "plugin-catalog.json").write_text("{}", encoding="utf-8")
    (home / "config.yaml").write_text("_default_plugins_installed: [google]\n", encoding="utf-8")
    default_plugins._write_settled(default_plugins._state(home, "settled"), default_plugins._identity(), "h",
                                   default_names=["google"], live_cache_sig=plugin_catalog.live_cache_signature())


def _new_catalog(home):
    (home / "cache" / "plugin-catalog.json").write_text('{"entries": []}', encoding="utf-8")


def _expired_catalog(home):
    os.utime(home / "cache" / "plugin-catalog.json", (1, 1))


@pytest.mark.parametrize("arrange", [
    _new_catalog, _expired_catalog, lambda home: (home / "config.yaml").write_text("a: [\n", encoding="utf-8"),
    lambda home: (home / "config.yaml").write_text("{}\n", encoding="utf-8"),
], ids=["new-catalog", "expired-catalog", "unreadable-config", "unrecorded-default"])
@pytest.mark.parametrize("argv", [("ensure", "--json"), ("attach", "--json")])
def test_a_default_plugin_the_startup_would_install_is_left_to_the_full_command(owner, capsys, monkeypatch, arrange, argv):
    _default_plugins_settled(owner.home, monkeypatch)
    assert _early(capsys, *argv) is not None  # answered until arranged
    arrange(owner.home)
    assert _early(capsys, *argv) is None


def _unfinished_maintenance(home):
    _settle(SHA, install_default_plugins={"ok": False, "owed": True})


def _live_update(home):
    from hermes_cli.update_lock import process_create_time
    (home / ".hermes-update-in-progress").write_text(f"{os.getpid()}\n0\nct:{process_create_time():.3f}\n", encoding="utf-8")


@pytest.mark.parametrize("arrange", [
    lambda home: _settle("e" * 40), _unfinished_maintenance, _live_update,
    lambda home: (install_state_dir(REPO) / "bootstrap" / "default.json").unlink(),
    lambda home: (home / ".container-mode").write_text("backend=docker\n", encoding="utf-8"),
    lambda home: (home / ".env").write_text("HERMES_CONFIG_BACKEND=remote\n", encoding="utf-8"),
    lambda home: (home / ".env").write_text("HERMES_CONFIG_BACKEND=remote\n", encoding="utf-16"),
    lambda home: (home / ".op.env").write_text("HERMES_CONFIG_BACKEND=remote\n", encoding="utf-8"),
    lambda home: (home / "gateway.sock").chmod(0o666),
    lambda home: home.chmod(0o777),
], ids=["new-revision", "owed-step", "update", "no-record", "container", "remote-config",
        "remote-config-utf16", "remote-config-op-env", "open-socket", "open-home"])
def test_a_home_the_startup_still_has_work_or_a_say_in_is_left_to_the_full_command(owner, capsys, arrange):
    assert _early(capsys) is not None  # answered until arranged
    arrange(owner.home)
    assert _early(capsys) is None


@pytest.mark.parametrize("argv", [("ensure", "--json"), ("attach", "--json")])
def test_an_ignored_user_config_is_the_full_commands_refusal(owner, capsys, monkeypatch, argv):
    assert _early(capsys, *argv) is not None  # answered until the setting is inherited
    monkeypatch.setenv("HERMES_IGNORE_USER_CONFIG", "1")
    assert _early(capsys, *argv) is None


def test_no_owner_and_a_silent_owner_are_left_to_the_full_command(home, capsys, request, monkeypatch):
    _settle(SHA)
    assert _early(capsys) is None
    owner = Owner(home, SHA)
    request.addfinalizer(owner.stop)
    gate = threading.Event()
    request.addfinalizer(gate.set)
    owner.answer = lambda: gate.wait(20) and owner.identify
    monkeypatch.setattr(cli, "_EARLY_TIMEOUT", 0.2)
    assert _early(capsys) is None


def test_an_owner_replaced_before_the_ticket_is_left_to_the_full_command(owner, capsys, monkeypatch):
    from hermes_cli import gateway_runtime
    real = gateway_runtime.ready_owner

    def replaced_after(*args, **kwargs):
        seen = real(*args, **kwargs)
        owner.identify["authority_epoch"] = 2
        return seen
    monkeypatch.setattr(gateway_runtime, "ready_owner", replaced_after)
    assert _early(capsys, "attach", "--json") is None


def test_the_real_cli_prints_what_the_full_command_prints_without_its_startup(home, request):
    sha = version_info.installed_commit_sha()
    if sha is None:
        pytest.skip("needs a git checkout")
    _settle(sha)
    owner = Owner(home, sha)
    request.addfinalizer(owner.stop)

    def run(*argv):
        done = subprocess.run([sys.executable, "-X", "importtime", "-m", "hermes_cli.main", *argv], cwd=REPO, text=True,
                              env={**os.environ, "HERMES_HOME": str(home), "PYTHONPATH": str(REPO)}, timeout=120,
                              capture_output=True, stdin=subprocess.DEVNULL, check=False)
        assert done.returncode == 0, done.stderr[-2000:]
        return done.stdout, {line.rsplit("|", 1)[-1].strip() for line in done.stderr.splitlines() if "|" in line}

    early, light = run("--profile", "default", "gateway", "ensure", "--json", "--timeout", "30")
    full, heavy = run("--profile", "default", "gateway", "ensure", "--json", "--timeout=30")  # the parser's spelling
    assert early == full and json.loads(early)["client_code_sha"] == sha
    skipped = {"hermes_cli.config", "hermes_cli.profiles", "hermes_cli.gateway_runtime_service", "truststore", "asyncio"}
    assert skipped <= heavy and not skipped & light

    early, light = run("gateway", "attach", "--json")
    full, heavy = run("gateway", "attach", "--json", "--timeout=60")
    first, second = json.loads(early), json.loads(full)
    assert owner.redeem(first.pop("ticket")) and owner.redeem(second.pop("ticket"))
    assert first.pop("protocols") and second.pop("protocols") and first == second
    assert "hermes_cli.config" in heavy and "hermes_cli.config" not in light
