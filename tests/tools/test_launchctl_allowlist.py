"""Operator allowlist for direct launchctl bootstrap of independent LaunchAgents."""
import json

import pytest

from tools import terminal_tool_guards

LABEL = "com.example.model-server"
OTHER_LABEL = "com.example.other"
PLIST_NAME = f"{LABEL}.plist"
BOOTSTRAP = f"launchctl bootstrap gui/501 ~/Library/LaunchAgents/{PLIST_NAME}"


def _block(monkeypatch, tmp_path, command, allowlist, home=None):
    from gateway import systemd_scope

    monkeypatch.setattr(systemd_scope, "_is_supervised_gateway_process", lambda: True)
    home = home or tmp_path
    monkeypatch.setenv("HOME", str(home))
    agents = home / "Library" / "LaunchAgents"
    agents.mkdir(parents=True, exist_ok=True)
    for name in (PLIST_NAME, f"{OTHER_LABEL}.plist"):
        plist = agents / name
        if not plist.exists() and not plist.is_symlink():
            plist.write_text("<plist/>", encoding="utf-8")
    monkeypatch.setattr(
        terminal_tool_guards,
        "load_config_readonly",
        lambda: {"terminal": {"launchctl_allowlist": allowlist}},
    )
    return terminal_tool_guards.gateway_lifecycle_block(
        command=command, env=None, env_type="local", cwd=str(tmp_path), workdir=None,
        session_key="launchctl-allowlist-test",
    )


def _assert_blocked(blocked):
    assert blocked is not None
    assert json.loads(blocked)["exit_code"] == 1


def test_allowlisted_bootstrap_is_permitted(monkeypatch, tmp_path):
    allowed = [LABEL]
    assert _block(monkeypatch, tmp_path, BOOTSTRAP, allowed) is None
    absolute = f"launchctl bootstrap gui/501 {tmp_path}/Library/LaunchAgents/{PLIST_NAME}"
    assert _block(monkeypatch, tmp_path, absolute, allowed) is None
    # Restarting an allowlisted agent may sit beside ordinary commands such as a supervisor pkill.
    command = f"pkill -f 'python3.*-m server.server'; sleep 2; {BOOTSTRAP}"
    assert _block(monkeypatch, tmp_path, command, allowed) is None


def test_empty_or_unlisted_allowlist_blocks(monkeypatch, tmp_path):
    _assert_blocked(_block(monkeypatch, tmp_path, BOOTSTRAP, []))
    _assert_blocked(_block(monkeypatch, tmp_path, BOOTSTRAP, [OTHER_LABEL]))


def test_submit_stays_blocked_even_when_label_allowlisted(monkeypatch, tmp_path):
    _assert_blocked(_block(
        monkeypatch, tmp_path,
        f"launchctl submit -l {LABEL} -- /bin/true",
        [LABEL],
    ))


def test_only_launch_agents_plists_and_literal_targets_are_exempt(monkeypatch, tmp_path):
    allowed = [LABEL]
    outside = tmp_path / PLIST_NAME
    outside.write_text("<plist/>", encoding="utf-8")
    for command in (
        f"launchctl bootstrap gui/501 {outside}",
        f"launchctl bootstrap gui/501 ~/Library/LaunchAgents/../{PLIST_NAME}",
        f"launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/{PLIST_NAME}",
        f"launchctl bootstrap gui/501 $HOME/Library/LaunchAgents/{PLIST_NAME}",
        f"launchctl bootstrap gui/501 ~/Library/LaunchAgents/{OTHER_LABEL}.plist",
        f"{BOOTSTRAP} --extra",
    ):
        _assert_blocked(_block(monkeypatch, tmp_path, command, allowed))


def test_gateway_labels_and_script_laundering_stay_blocked(monkeypatch, tmp_path):
    agents = tmp_path / "Library" / "LaunchAgents"
    agents.mkdir(parents=True, exist_ok=True)
    (agents / "ai.hermes.gateway.plist").write_text("<plist/>", encoding="utf-8")
    _assert_blocked(_block(
        monkeypatch, tmp_path,
        "launchctl bootstrap gui/501 ~/Library/LaunchAgents/ai.hermes.gateway.plist",
        ["ai.hermes.gateway"],
    ))
    script = tmp_path / "start-helper.sh"
    script.write_text(f"{BOOTSTRAP}\n", encoding="utf-8")
    _assert_blocked(_block(monkeypatch, tmp_path, f"bash {script}", [LABEL]))
    _assert_blocked(_block(
        monkeypatch, tmp_path, f"{BOOTSTRAP} && hermes gateway restart", [LABEL],
    ))


def test_allowlist_is_local_backend_only(monkeypatch):
    monkeypatch.setattr(
        terminal_tool_guards, "load_config_readonly",
        lambda: {"terminal": {"launchctl_allowlist": [LABEL]}},
    )
    allowed = terminal_tool_guards._launchctl_bootstrap_allowlist(BOOTSTRAP, "local")
    assert allowed == frozenset({LABEL})
    assert terminal_tool_guards._launchctl_bootstrap_allowlist(BOOTSTRAP, "ssh") == frozenset()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("target_label", ["ai.hermes.gateway", OTHER_LABEL])
def test_symlinked_plist_is_blocked(monkeypatch, tmp_path, target_label):
    agents = tmp_path / "Library" / "LaunchAgents"
    agents.mkdir(parents=True, exist_ok=True)
    (agents / f"{target_label}.plist").write_text("<plist/>", encoding="utf-8")
    (agents / PLIST_NAME).symlink_to(f"{target_label}.plist")
    _assert_blocked(_block(monkeypatch, tmp_path, BOOTSTRAP, [LABEL]))


@pytest.mark.platforms("posix")
def test_symlinked_launch_agents_directory_is_permitted(monkeypatch, tmp_path):
    real_agents = tmp_path / "real-launch-agents"
    real_agents.mkdir()
    library = tmp_path / "Library"
    library.mkdir()
    (library / "LaunchAgents").symlink_to(real_agents, target_is_directory=True)
    assert _block(monkeypatch, tmp_path, BOOTSTRAP, [LABEL]) is None


@pytest.mark.platforms("posix")
def test_symlinked_home_is_permitted(monkeypatch, tmp_path):
    real_home = tmp_path / "real-home"
    real_home.mkdir()
    linked_home = tmp_path / "linked-home"
    linked_home.symlink_to(real_home, target_is_directory=True)
    assert _block(monkeypatch, tmp_path, BOOTSTRAP, [LABEL], home=linked_home) is None
