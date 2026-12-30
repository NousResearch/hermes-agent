"""``/reload`` (``reload_env``) keeps config.yaml's ``terminal.*`` settings in force.

``terminal.*`` reaches the terminal tool through env vars bridged from config.yaml once per process.
``reload_env`` drops known keys missing from ``.env`` (``TERMINAL_ENV``, ``TERMINAL_SSH_KEY``,
``TERMINAL_SSH_PORT`` among them), so it must re-assert the config bridge afterwards, exactly as the
startup dotenv load does, or the backend silently falls back to ``local``.
"""

import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from hermes_cli import env_loader
from hermes_cli.config import get_env_path, reload_env
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tools import terminal_tool

_SSH_CONFIG = (
    "terminal:\n  backend: ssh\n  ssh_host: sentinel-host\n  ssh_user: sentinel-user\n"
    "  ssh_port: 2222\n  ssh_key: /tmp/sentinel-key\n"
)


@pytest.fixture(autouse=True)
def _fresh_terminal_env(monkeypatch):
    monkeypatch.setattr(env_loader, "_LAUNCH_ENVIRON", None, raising=False)
    monkeypatch.setattr(env_loader, "_LOADED_DOTENV_KEYS", set())
    monkeypatch.setattr(terminal_tool, "_terminal_config_bridge_attempted", False)
    for name in [n for n in os.environ if n.startswith("TERMINAL_")]:
        monkeypatch.delenv(name)


def test_config_only_ssh_backend_survives_reload_env():
    env_path = get_env_path()
    (env_path.parent / "config.yaml").write_text(_SSH_CONFIG, encoding="utf-8")
    env_path.write_text("SENTINEL_UNRELATED=1\n", encoding="utf-8")
    assert terminal_tool._get_env_config()["env_type"] == "ssh"  # first lookup bridges config.yaml

    reload_env()

    config = terminal_tool._get_env_config()
    assert config["env_type"] == "ssh"
    assert (config["ssh_host"], config["ssh_port"], config["ssh_key"]) == ("sentinel-host", 2222, "/tmp/sentinel-key")
    assert reload_env() == 0  # dropping and re-asserting a bridged key is no change to report


def test_reload_env_keeps_config_backend_over_a_stale_dotenv_value():
    env_path = get_env_path()
    (env_path.parent / "config.yaml").write_text(_SSH_CONFIG, encoding="utf-8")
    env_path.write_text("", encoding="utf-8")
    assert terminal_tool._get_env_config()["env_type"] == "ssh"

    env_path.write_text("TERMINAL_ENV=local\n", encoding="utf-8")  # e.g. left by an older `hermes setup`
    reload_env()

    assert terminal_tool._get_env_config()["env_type"] == "ssh"


@pytest.mark.parametrize(("gateway_run", "expected"), [
    (None, "/home/me/project"),  # a CLI before its first chat turn
    (types.SimpleNamespace(_gateway_runner_ref=lambda: None), "/home/me/project"),  # chat() imported gateway.run
    (types.SimpleNamespace(_gateway_runner_ref=object), "/srv/workdir"),  # a gateway runner lives here
], ids=["cli", "cli-after-a-turn", "gateway"])
def test_reload_env_leaves_terminal_cwd_to_its_owner(monkeypatch, gateway_run, expected):
    """Without a gateway runner in the process, TERMINAL_CWD is the folder the CLI selected (its launch dir for a
    local backend, ``-w``, ``/resume``): ``/reload`` must not move it, or the next ``/new`` session, to
    ``terminal.cwd``, even after a chat turn imported ``gateway.run``. With a runner the config bridge owns it."""
    if gateway_run is None:
        monkeypatch.delitem(sys.modules, "gateway.run", raising=False)
    else:
        monkeypatch.setitem(sys.modules, "gateway.run", gateway_run)
    env_path = get_env_path()
    (env_path.parent / "config.yaml").write_text("terminal:\n  backend: local\n  cwd: /srv/workdir\n", encoding="utf-8")
    env_path.write_text("", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_CWD", "/home/me/project")

    reload_env()

    assert os.environ["TERMINAL_CWD"] == expected


def test_reload_env_still_applies_a_terminal_cwd_line_in_dotenv(monkeypatch):
    env_path = get_env_path()
    (env_path.parent / "config.yaml").write_text("terminal:\n  backend: local\n", encoding="utf-8")
    env_path.write_text("TERMINAL_CWD=/srv/from-dotenv\n", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_CWD", "/home/me/project")

    reload_env()

    assert os.environ["TERMINAL_CWD"] == "/srv/from-dotenv"


@pytest.mark.parametrize("runner", [None, object], ids=["cli", "gateway"])
def test_a_session_folder_survives_later_dotenv_loads_and_the_terminal_bridge(monkeypatch, tmp_path, runner):
    """``terminal.cwd`` is the launch default: the launch .env load bridges it, but a folder the session
    claimed afterwards (``-w``, ``/resume``) survives every later .env load (MCP startup, ``/reload mcp``) and
    the terminal tool's first-use bridge. A process running a gateway runner never claims, so it keeps
    following config.yaml."""
    from hermes_cli.terminal_env import claim_session_cwd

    monkeypatch.setitem(sys.modules, "gateway.run", types.SimpleNamespace(_gateway_runner_ref=lambda: runner))
    monkeypatch.setenv("TERMINAL_CWD", "")
    monkeypatch.delenv("TERMINAL_CWD")  # restored to unset after the test
    env_path = get_env_path()
    (env_path.parent / "config.yaml").write_text("terminal:\n  backend: local\n  cwd: /srv/workdir\n", encoding="utf-8")
    env_path.write_text("", encoding="utf-8")
    env_loader.load_hermes_dotenv(hermes_home=env_path.parent)
    assert os.environ["TERMINAL_CWD"] == "/srv/workdir"  # the launch load applies config.yaml's default

    worktree = str(tmp_path / "worktree")
    claim_session_cwd(worktree)  # what `hermes chat -w` does once the worktree exists
    env_loader.load_hermes_dotenv(hermes_home=env_path.parent)
    terminal_tool._ensure_terminal_env_bridged()

    assert os.environ["TERMINAL_CWD"] == (worktree if runner is None else "/srv/workdir")


_PROCESS_SCRIPT = """
import os, sys
sys.path.insert(0, sys.argv[1])
for step in sys.argv[2:]:
    verb, _, arg = step.partition("=")
    if verb in ("launch", "reload"):  # hermes_cli.main's launch load; MCP startup, /reload mcp, run_agent import
        from hermes_cli.env_loader import load_hermes_dotenv
        load_hermes_dotenv()
    elif verb == "claim":  # `hermes chat -w` publishing its worktree
        from hermes_cli.terminal_env import claim_session_cwd
        claim_session_cwd(arg)
    elif verb in ("resume", "startup_resume"):  # mid-chat /resume, or `hermes chat --resume`, of a chat from this folder
        from hermes_cli.cli_session_mixin import CLISessionMixin
        from hermes_cli.gateway_session_store import GatewaySessionStore
        from types import SimpleNamespace
        store = GatewaySessionStore.__new__(GatewaySessionStore)
        store.current = {"info": {"cwd": arg}}  # where the gateway runs the chat; its row says the launch folder
        CLISessionMixin._restore_session_cwd(SimpleNamespace(_session_db=store), {"cwd": os.getcwd()}, quiet=True,
                                             mid_chat=verb == "resume")
    elif verb == "cli_config":  # cli.py's import-time load_cli_config()
        from hermes_cli.cli_config_load import load_cli_config
        load_cli_config()
    elif verb == "config":
        open(os.path.join(os.environ["HERMES_HOME"], "config.yaml"), "w").write(arg)
    elif verb == "route":  # a multiplexed backend inside a routed profile's turn
        from hermes_constants import set_hermes_home_override
        set_hermes_home_override(arg)
    elif verb == "gateway_import":  # `hermes gateway run`, `cli.py --gateway`, or a CLI's first chat turn
        from gateway import run  # noqa: F401
    elif verb == "tui_cwd":  # the TUI/Desktop backend's /cwd (one process, several sessions)
        import tui_gateway.server
        tui_gateway.server._methods["config.set"](1, {"key": "cwd", "value": arg})
    elif verb == "reload_env":  # /reload
        from hermes_cli.config import reload_env
        reload_env()
    elif verb == "foreign":  # another profile's child env (web_server_chat._resolve_chat_argv)
        from hermes_cli.config import apply_terminal_config_to_env
        child = apply_terminal_config_to_env(env={}, config={"terminal": {"backend": arg, "cwd": "/" + arg}}, override=True)
        os.write(1, ("FOREIGN=" + child.get("TERMINAL_CWD", "") + os.linesep).encode())
os.write(1, ("TERMINAL_CWD=" + os.environ.get("TERMINAL_CWD", "") + os.linesep).encode())  # fd 1: the TUI server rebinds sys.stdout
"""


@pytest.mark.parametrize("case", [
    "claimed-worktree-beats-a-dotenv-line",  # a stale .env TERMINAL_CWD line cannot move a -w session
    "gateway-run-with-a-dotenv-line",  # `hermes gateway run` starts in terminal.cwd, as on main
    "backend-switch-drops-the-claim",  # the new backend gets its own configured folder
    "cli-gateway-local-launch-dir",  # `cli.py --gateway`: the import bridges terminal.cwd over the launch dir
    "routed-first-import-bridges-the-launch-home",  # multiplexed lazy import inside a routed turn
    "foreign-profile-envs-keep-their-folder-and-the-claim-survives",  # serve spawning other profiles' chats
    "reload-env-keeps-the-claim-over-a-dotenv-line",  # /reload under a claim
    "ssh-resume-is-not-claimed",  # a host folder resumed under SSH: the next bridge restores terminal.cwd
    "resume-of-the-original-chat-leaves-the-worktree",  # -w, /resume a chat from the launch folder, reload
    "resume-of-a-worktree-chat-returns-to-its-worktree",  # its row also says the launch folder
    "startup-resume-keeps-the-worktree",  # `-w --resume` of that same chat stays in its worktree
    "ssh-resume-in-the-launch-folder-keeps-the-remote-folder",  # nothing local replaces a remote folder
    "tui-cwd-never-claims",  # a multi-session backend's /cwd follows a later terminal.cwd change
])
def test_whose_folder_wins_across_launch_reload_and_gateway_import(tmp_path, case):
    """Real processes, real import order. A claim exists only in a single-session CLI process, for a folder on
    this host (local backend); it wins over every later bridge and .env load. Every unclaimed path (gateway
    startup, routed overrides, backend switches, SSH/docker, the multi-session TUI backend) ends where main does."""
    home, routed, launch_dir, wt = (tmp_path / n for n in ("home", "routed", "launch", "wt"))
    for d in (home, routed, launch_dir, wt):
        d.mkdir()
    local_cfg = f"terminal:\n  backend: local\n  cwd: {home / 'cfg'}\n"
    (home / "config.yaml").write_text(local_cfg, encoding="utf-8")
    (home / ".env").write_text(f"TERMINAL_CWD={home / 'old'}\n" if "dotenv" in case else "", encoding="utf-8")
    (routed / "config.yaml").write_text(f"terminal:\n  cwd: {routed / 'work'}\n", encoding="utf-8")
    docker_cfg = "terminal:\n  backend: docker\n  cwd: /workspace/project\n"
    ssh_cfg = "terminal:\n  backend: ssh\n  ssh_host: example.invalid\n  cwd: /remote/project\n"
    steps, expected = {
        "claimed-worktree-beats-a-dotenv-line": (["launch", f"claim={wt}", "reload", "gateway_import"], wt),
        "gateway-run-with-a-dotenv-line": (["launch", "gateway_import"], home / "cfg"),
        "backend-switch-drops-the-claim": (["launch", f"claim={wt}", f"config={docker_cfg}", "reload"],
                                           "/workspace/project"),
        "cli-gateway-local-launch-dir": (["launch", "cli_config", "gateway_import"], home / "cfg"),
        "routed-first-import-bridges-the-launch-home": ([f"route={routed}", "gateway_import"], home / "cfg"),
        "foreign-profile-envs-keep-their-folder-and-the-claim-survives": (
            ["launch", f"claim={wt}", "foreign=local", "foreign=docker", "reload"], wt),
        "reload-env-keeps-the-claim-over-a-dotenv-line": (["launch", f"claim={wt}", "reload_env"], wt),
        "ssh-resume-is-not-claimed": ([f"config={ssh_cfg}", "launch", f"claim={wt}", "reload"], "/remote/project"),
        "resume-of-the-original-chat-leaves-the-worktree": (
            ["launch", f"claim={wt}", f"resume={launch_dir}", "reload"], launch_dir),
        "resume-of-a-worktree-chat-returns-to-its-worktree": (
            ["launch", f"claim={launch_dir}", f"resume={wt}", "reload"], wt),
        "startup-resume-keeps-the-worktree": (["launch", f"claim={wt}", f"startup_resume={launch_dir}", "reload"], wt),
        "ssh-resume-in-the-launch-folder-keeps-the-remote-folder": (
            [f"config={ssh_cfg}", "launch", f"resume={launch_dir}"], "/remote/project"),
        "tui-cwd-never-claims": (["launch", f"tui_cwd={wt}", f"config={local_cfg}", "reload"], home / "cfg"),
    }[case]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TERMINAL_", "HERMES_"))}
    env.update(HERMES_HOME=str(home), HOME=str(tmp_path))
    root = str(Path(__file__).resolve().parents[2])
    result = subprocess.run([sys.executable, "-c", _PROCESS_SCRIPT, root, *steps], cwd=launch_dir, env=env,
                            capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert [line for line in lines if line.startswith("FOREIGN=")] == (
        ["FOREIGN=/local", "FOREIGN=/docker"] if "foreign" in case else [])
    assert lines[-1] == f"TERMINAL_CWD={expected}"


def test_reload_env_under_a_routed_home_does_not_bridge_that_profile_into_process_env(tmp_path):
    routed = tmp_path / "routed"
    routed.mkdir()
    (routed / "config.yaml").write_text("terminal:\n  backend: docker\n", encoding="utf-8")
    (routed / ".env").write_text("", encoding="utf-8")

    token = set_hermes_home_override(str(routed))
    try:
        reload_env()
    finally:
        reset_hermes_home_override(token)

    assert os.environ.get("TERMINAL_ENV") != "docker"


def test_terminal_lookup_while_reload_reads_config_yaml_still_sees_the_configured_backend(monkeypatch):
    """The bridge's config.yaml read can wait on the config lock; a terminal lookup in that window
    (the gateway reloads off-thread) must not resolve a backend the reload has dropped or not settled yet."""
    from hermes_cli import config as config_mod

    env_path = get_env_path()
    (env_path.parent / "config.yaml").write_text(_SSH_CONFIG, encoding="utf-8")
    env_path.write_text("TERMINAL_ENV=local\n", encoding="utf-8")  # stale value config.yaml overrides
    assert terminal_tool._get_env_config()["env_type"] == "ssh"
    real_bridge, seen = config_mod.apply_terminal_config_to_env, []

    def bridge_with_concurrent_lookup(**kwargs):
        seen.append(terminal_tool._get_env_config()["env_type"])
        return real_bridge(**kwargs)

    monkeypatch.setattr(config_mod, "apply_terminal_config_to_env", bridge_with_concurrent_lookup)
    reload_env()

    assert seen == ["ssh"]
    assert terminal_tool._get_env_config()["env_type"] == "ssh"


def test_reload_env_counts_a_terminal_setting_changed_only_in_config_yaml():
    env_path = get_env_path()
    config_path = env_path.parent / "config.yaml"
    config_path.write_text(_SSH_CONFIG + "  timeout: 60\n", encoding="utf-8")
    env_path.write_text("", encoding="utf-8")
    assert terminal_tool._get_env_config()["timeout"] == 60
    assert reload_env() == 0

    config_path.write_text(_SSH_CONFIG + "  timeout: 120\n", encoding="utf-8")

    assert reload_env() == 1
    assert terminal_tool._get_env_config()["timeout"] == 120


def test_one_reload_applies_a_dotenv_value_config_yaml_terminal_settings_reference(monkeypatch):
    env_path = get_env_path()
    (env_path.parent / "config.yaml").write_text(
        'terminal:\n  backend: ssh\n  ssh_host: "${SENTINEL_REF_HOST}"\n', encoding="utf-8")
    env_path.write_text("SENTINEL_REF_HOST=old.invalid\n", encoding="utf-8")
    monkeypatch.setenv("SENTINEL_REF_HOST", "old.invalid")  # as loaded from .env at startup
    assert terminal_tool._get_env_config()["ssh_host"] == "old.invalid"

    env_path.write_text("SENTINEL_REF_HOST=new.invalid\n", encoding="utf-8")

    assert reload_env() == 2  # the .env value and the terminal setting it feeds
    assert terminal_tool._get_env_config()["ssh_host"] == "new.invalid"
    assert reload_env() == 0


@pytest.mark.platforms("windows")
def test_reload_env_matches_mixed_case_dotenv_and_terminal_ref_on_windows(monkeypatch):
    env_path = get_env_path()
    (env_path.parent / "config.yaml").write_text(
        'terminal:\n  backend: ssh\n  ssh_host: "${sentinel_Ref_host}"\n', encoding="utf-8")
    monkeypatch.setenv("SENTINEL_REF_HOST", "old.invalid")
    assert terminal_tool._get_env_config()["ssh_host"] == "old.invalid"

    env_path.write_text("Sentinel_Ref_Host=new.invalid\n", encoding="utf-8")
    assert reload_env() == 2
    assert os.environ["SENTINEL_REF_HOST"] == "new.invalid"
    assert terminal_tool._get_env_config()["ssh_host"] == "new.invalid"
    assert reload_env() == 0


@pytest.mark.platforms("posix")
def test_reload_env_keeps_differently_cased_names_separate_on_posix(monkeypatch):
    env_path = get_env_path()
    (env_path.parent / "config.yaml").write_text(
        'terminal:\n  backend: ssh\n  ssh_host: "${SENTINEL_REF_HOST}"\n', encoding="utf-8")
    monkeypatch.setenv("SENTINEL_REF_HOST", "upper.invalid")
    monkeypatch.delenv("sentinel_ref_host", raising=False)
    assert terminal_tool._get_env_config()["ssh_host"] == "upper.invalid"

    env_path.write_text("sentinel_ref_host=lower.invalid\n", encoding="utf-8")
    assert reload_env() == 1
    assert os.environ["sentinel_ref_host"] == "lower.invalid"
    assert terminal_tool._get_env_config()["ssh_host"] == "upper.invalid"
