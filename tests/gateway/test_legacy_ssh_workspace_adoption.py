"""A classic dashboard session on an ssh profile reopens on the gateway in its own remote folder.

The dashboard never probed this host for an ssh session's folder: the row's cwd named a directory on the
remote. Adoption keeps it as the ssh terminal's cwd (``remote_cwd``), never as a host workspace, and a
resume refresh keeps it over the profile's ``terminal.cwd`` until a Move to project replaces it.
"""
import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session

MAC = "/Users/someone/repos/it's a repo"  # spaces and an apostrophe: the shell wrapper quotes it


def _profile(home, terminal):
    home.mkdir(exist_ok=True)
    (home / "config.yaml").write_text(json.dumps({"terminal": terminal}), encoding="utf-8")  # JSON is YAML


@pytest.fixture
def ssh_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    _profile(home, {"backend": "ssh", "cwd": "/srv/default", "ssh_host": "mac", "ssh_user": "someone"})
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


@pytest.mark.parametrize("raw,ok", [
    ("/Users/a", True), ("~", True), ("~/repos/x", True), (MAC, True),
    ("", False), ("repos/x", False), ("//host/share", False), ("~bob/x", False), (" /x", False),
    ("/x\n", False), ("/x\x00y", False), ("C:\\Users\\a", False), (None, False),
])
def test_remote_workspace_shape(raw, ok):
    from gateway.session_policy import remote_workspace_shape
    assert remote_workspace_shape(raw) is ok


def test_remote_cwd_is_the_ssh_terminal_cwd_and_never_a_host_folder(ssh_home):
    from gateway.session_policy import build_policy, policy_scope, restore_policy, workspace_ready
    from tools.terminal_tool import _get_env_config

    policy = build_policy({"source": "gui", "model": "m"}, {}, remote_cwd=MAC)
    assert policy.remote_cwd == MAC
    assert json.loads(policy.terminal_json)["TERMINAL_CWD"] == MAC  # over the profile's /srv/default
    assert policy.cwd != MAC and workspace_ready(policy)  # host anchor: a real directory on this host
    assert MAC not in policy.request_json  # owner-side provenance stays out of the viewer-visible echo
    restored = restore_policy(asdict(policy))
    assert restored == policy
    with policy_scope(restored):  # a turn binds: no workspace_unavailable, and the shell starts there
        assert _get_env_config()["cwd"] == MAC


@pytest.mark.parametrize("terminal", [{"backend": "local"}, {"backend": "docker", "cwd": "/workspace"}])
def test_remote_cwd_needs_an_ssh_terminal(tmp_path, monkeypatch, terminal):
    from gateway.session_policy import build_policy
    from persistence.core.errors import AuthorityRefusal
    _profile(tmp_path / "home", terminal)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    with pytest.raises(AuthorityRefusal) as refused:
        build_policy({"source": "gui", "model": "m"}, {}, remote_cwd=MAC)
    assert (refused.value.reason, refused.value.field) == ("invalid_params", "cwd")


def test_remote_cwd_is_no_create_field(ssh_home):
    from gateway.session_policy import build_policy
    from persistence.core.errors import AuthorityRefusal
    with pytest.raises(AuthorityRefusal):
        build_policy({"source": "cli", "model": "m", "remote_cwd": MAC}, {})


def test_restore_refuses_a_malformed_remote_cwd_and_adopts_a_receipt_without_one(ssh_home):
    from gateway.session_policy import build_policy, restore_policy
    from persistence.core.errors import AuthorityRefusal
    stored = asdict(build_policy({"source": "gui", "model": "m"}, {}, remote_cwd=MAC))
    with pytest.raises(AuthorityRefusal) as refused:
        restore_policy({**stored, "remote_cwd": "relative/path"})
    assert refused.value.field == "remote_cwd"
    older = {key: value for key, value in stored.items() if key != "remote_cwd"}
    assert restore_policy(older).remote_cwd is None


def test_refresh_keeps_the_adopted_folder_until_the_backend_or_a_move_replaces_it(ssh_home, tmp_path):
    from gateway.session_policy import build_policy
    from gateway.session_policy_refresh import refreshed_policy
    from tools.terminal_scope import build_profile_terminal_scope

    policy = build_policy({"source": "gui", "model": "m"}, {}, remote_cwd=MAC)
    live = json.loads((ssh_home / "config.yaml").read_text())

    def cwd_after(picked=(), terminal=None):
        terminal = build_profile_terminal_scope(ssh_home) if terminal is None else terminal
        return json.loads(refreshed_policy(policy, live, terminal, picked=picked)[0].terminal_json)["TERMINAL_CWD"]

    assert cwd_after() == MAC  # not the profile's /srv/default
    assert cwd_after(picked={"workspace"}) == policy.cwd  # a committed Move to project wins
    _profile(ssh_home, {"backend": "ssh", "cwd": "/srv/other", "ssh_host": "mac", "ssh_user": "someone"})
    assert cwd_after() == MAC  # the same target's profile cwd changed: still the session's own folder
    for host in ({"backend": "local"}, {"backend": "docker", "docker_mount_cwd_to_workspace": True}):
        _profile(ssh_home, host)
        assert cwd_after() == policy.cwd  # a host backend never binds the remote path
        local = refreshed_policy(policy, live, build_profile_terminal_scope(ssh_home))[0]
        assert local.remote_cwd is None  # ...and the pin ends rather than lingering
    _profile(ssh_home, {"backend": "ssh", "cwd": "/srv/other", "ssh_host": "mac", "ssh_user": "someone"})
    back = refreshed_policy(local, live, build_profile_terminal_scope(ssh_home))[0]
    assert json.loads(back.terminal_json)["TERMINAL_CWD"] == "/srv/other"  # never a stale reappearance


@pytest.mark.asyncio
async def test_move_to_project_clears_the_remote_folder(ssh_home, tmp_path, monkeypatch):
    from gateway import session_mutation_policy
    from gateway.session_policy import build_policy
    monkeypatch.setattr(session_mutation_policy, "_rebind", lambda authority, prepared, old, policy, **extra: policy)
    policy = build_policy({"source": "gui", "model": "m"}, {}, remote_cwd=MAC)
    project = tmp_path / "project"
    project.mkdir()
    moved = await session_mutation_policy.prepare_workspace(
        None, None, {"cwd": str(project)}, {"snapshot": {"receipt": {"policy": asdict(policy)}}})
    assert (moved.cwd, moved.remote_cwd) == (str(project), None)
    assert json.loads(moved.terminal_json)["TERMINAL_CWD"] == str(project)


def test_classification(ssh_home, tmp_path):
    from gateway.session_local_migration import legacy_remote_workspace
    from tools.terminal_scope import build_profile_terminal_scope

    def classify(params, classified=None):
        out = legacy_remote_workspace(params, build_profile_terminal_scope(ssh_home))
        return out[:2]

    base = {"model": "m", "source": "gui"}
    assert classify({**base, "cwd": MAC}) == (base, MAC)
    assert classify({**base, "source": "tui", "cwd": "~/repos"}) == ({**base, "source": "tui"}, "~/repos")
    collision = tmp_path / "same-on-both"
    collision.mkdir()  # the host has a folder of that name: the row still names the remote one
    assert classify({**base, "cwd": str(collision)}) == (base, str(collision))
    # A path in Hermes's own host tree was the launch directory, never a workspace (classic resume drops it).
    assert classify({**base, "cwd": str(ssh_home)}) == (base, None)
    assert legacy_remote_workspace({**base, "cwd": str(ssh_home)}, build_profile_terminal_scope(ssh_home))[2] is True
    assert legacy_remote_workspace({**base, "cwd": MAC}, build_profile_terminal_scope(ssh_home))[2] is True
    assert legacy_remote_workspace(windows := {**base, "cwd": "C:\\x"}, build_profile_terminal_scope(ssh_home))[2] is False
    windows = {**base, "cwd": "C:\\Users\\someone"}
    assert classify(windows) == (windows, None)  # no ssh shell takes it: unchanged
    assert classify(base) == (base, None)
    # ACP persisted its editor's HOST workspace and the CLI its host launch folder: host rules, even on ssh,
    # whether the folder lies outside Hermes's tree or inside it.
    for source in ("acp", "cli", "oneshot", "tool"):
        for cwd in (str(collision), str(ssh_home), MAC):
            row = {**base, "source": source, "cwd": cwd}
            assert classify(row) == (row, None)
    _profile(ssh_home, {"backend": "local"})
    assert classify({**base, "cwd": MAC}) == ({**base, "cwd": MAC}, None)  # host rules apply


def test_host_anchor_never_follows_the_ssh_cwd_onto_a_colliding_host_folder(tmp_path, monkeypatch):
    from gateway.session_policy import build_policy
    collide = tmp_path / "srv" / "work"
    collide.mkdir(parents=True)  # the profile's remote cwd AND the saved folder both exist on this host too
    daemon = tmp_path / "daemon"
    daemon.mkdir()
    monkeypatch.chdir(daemon)
    _profile(tmp_path / "home", {"backend": "ssh", "cwd": str(collide), "ssh_host": "mac"})
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TERMINAL_CWD", str(collide))
    policy = build_policy({"source": "gui", "model": "m"}, {}, remote_cwd=str(collide))
    assert policy.cwd == str(daemon)  # host consumers anchor on the daemon's own directory, not the namesake
    assert json.loads(policy.terminal_json)["TERMINAL_CWD"] == str(collide)  # the remote shell starts there


def test_adoption_binds_the_terminal_snapshot_it_classified(ssh_home):
    from gateway.session_policy import build_policy
    from tools.terminal_scope import build_profile_terminal_scope
    snapshot = build_profile_terminal_scope(ssh_home)
    _profile(ssh_home, {"backend": "local"})  # edited between classification and binding
    policy = build_policy({"source": "gui", "model": "m"}, {}, remote_cwd=MAC, terminal_scope=snapshot)
    assert json.loads(policy.terminal_json)["TERMINAL_ENV"] == "ssh"
    assert json.loads(policy.terminal_json)["TERMINAL_CWD"] == MAC


def test_credential_identity_ignores_the_remote_folder(ssh_home, monkeypatch):
    """A reference stamped before the field existed (or read back by a release without it) still matches."""
    from dataclasses import asdict as real_asdict
    from gateway import session_policy_credentials as credentials
    from gateway.session_policy import build_policy
    plain = build_policy({"source": "gui", "model": "m"}, {})
    adopted = build_policy({"source": "gui", "model": "m"}, {}, remote_cwd=MAC)
    current = credentials.policy_identity(plain)
    monkeypatch.setattr(credentials, "asdict",
                        lambda policy: {k: v for k, v in real_asdict(policy).items() if k != "remote_cwd"})
    assert credentials.policy_identity(plain) == current  # what an older gateway hashed for the same policy
    assert credentials.policy_identity(adopted) == credentials.policy_identity(replace(adopted, remote_cwd=None))


def test_a_changed_ssh_target_never_inherits_the_old_folder(ssh_home):
    from gateway.session_policy import build_policy
    from gateway.session_policy_refresh import refreshed_policy
    from tools.terminal_scope import build_profile_terminal_scope
    policy = build_policy({"source": "gui", "model": "m"}, {}, remote_cwd=MAC)
    live = json.loads((ssh_home / "config.yaml").read_text())

    def refresh(policy):
        return refreshed_policy(policy, live, build_profile_terminal_scope(ssh_home), picked=())[0]

    for changed in ({"ssh_host": "other-mac"}, {"ssh_user": "someone-else"}, {"ssh_port": 2222}):
        _profile(ssh_home, {"backend": "ssh", "cwd": "/srv/default", "ssh_host": "mac", "ssh_user": "someone",
                            **changed})
        moved = refresh(policy)
        assert json.loads(moved.terminal_json)["TERMINAL_CWD"] == "/srv/default"  # the new target's own cwd
    # Back on the first machine after a refresh committed the other target: the old pin does not come back.
    _profile(ssh_home, {"backend": "ssh", "cwd": "/srv/default", "ssh_host": "mac", "ssh_user": "someone"})
    assert moved.remote_cwd is None
    assert json.loads(refresh(moved).terminal_json)["TERMINAL_CWD"] == "/srv/default"
    assert json.loads(refresh(policy).terminal_json)["TERMINAL_CWD"] == MAC  # same target: pin holds


@pytest.mark.asyncio
async def test_classic_ssh_row_reopens_and_keeps_its_folder_across_refresh(ssh_home, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_policy_refresh import commit_refresh
    from gateway.session_local_title import resolve_titled_session

    config = {"platform_toolsets": {"cli": [], "gui": []}}
    monkeypatch.setattr(run, "_load_gateway_config", lambda *_: config)
    store = SessionStore(ssh_home / "sessions", GatewayConfig())
    db = store.persistence
    seed_session(db, "old-ssh", "desktop", model="old-model", cwd=MAC, title="Mac work")
    seed_messages(db, "old-ssh", {"role": "user", "content": "OLD_QUESTION"},
                  {"role": "assistant", "content": "OLD_ANSWER"})
    db.sessions.end("old-ssh", "cli_exit")
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False)
    authority = await initialize_session_authority(runner, profile_id=str(ssh_home), instance_id="first")
    caps = frozenset({"session:create", "session:read", "session:submit", "session:control"})
    native = SessionActor("native", str(ssh_home), caps, "native-socket")
    authority._native_legacy_transports = {native.transport_id: native}

    ref = resolve_titled_session(authority, native, "old-ssh")
    snapshot = await authority.attach(native, ref)  # was invalid_params field=cwd
    assert [m["content"] for m in snapshot.history] == ["OLD_QUESTION", "OLD_ANSWER"]
    assert session_row(db, "old-ssh")["cwd"] == MAC  # history grouping keeps the row's folder
    policy = runner.adapters[Platform.LOCAL].policies[ref.session_id]
    assert policy.remote_cwd == MAC and policy.cwd != MAC
    assert json.loads(policy.terminal_json)["TERMINAL_CWD"] == MAC

    await commit_refresh(authority, ref)  # what session.resume runs for a control-capable attach
    stored = db.bindings.receipt(ref.session_id).policy
    assert stored["remote_cwd"] == MAC
    assert json.loads(stored["terminal_json"])["TERMINAL_CWD"] == MAC
    authority.sessions.clear()  # reopen from the receipt
    await authority.attach(native, ref)
    assert json.loads(runner.adapters[Platform.LOCAL].policies[ref.session_id].terminal_json)["TERMINAL_CWD"] == MAC


def test_a_case_only_ssh_user_change_is_another_account(ssh_home):
    from gateway.session_policy import build_policy
    from gateway.session_policy_refresh import refreshed_policy
    from tools.terminal_scope import build_profile_terminal_scope
    _profile(ssh_home, {"backend": "ssh", "cwd": "/srv/default", "ssh_host": "Mac", "ssh_user": "CaseUser"})
    policy = build_policy({"source": "gui", "model": "m"}, {}, remote_cwd="~/project")
    live = json.loads((ssh_home / "config.yaml").read_text())

    def refreshed():
        return refreshed_policy(policy, live, build_profile_terminal_scope(ssh_home), picked=())[0]

    _profile(ssh_home, {"backend": "ssh", "cwd": "/srv/default", "ssh_host": "mac", "ssh_user": "CaseUser"})
    assert json.loads(refreshed().terminal_json)["TERMINAL_CWD"] == "~/project"  # host names fold case
    _profile(ssh_home, {"backend": "ssh", "cwd": "/srv/default", "ssh_host": "Mac", "ssh_user": "caseuser"})
    moved = refreshed()
    assert json.loads(moved.terminal_json)["TERMINAL_CWD"] == "/srv/default" and moved.remote_cwd is None


@pytest.mark.asyncio
async def test_a_dropped_launch_dir_binds_the_classified_snapshot_and_the_named_anchor(tmp_path, monkeypatch):
    """A classic ssh row holding Hermes's own launch dir: the cwd is dropped, the same terminal snapshot binds and
    the host anchor is the daemon's directory, never a host folder sharing the ssh default cwd's spelling."""
    from gateway import run, session_local_migration
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local_title import resolve_titled_session
    from tools import terminal_scope

    home = tmp_path / "home"
    collide = tmp_path / "srv" / "default"
    collide.mkdir(parents=True)  # the ssh profile's default cwd also exists on this host
    daemon = tmp_path / "daemon"
    daemon.mkdir()
    monkeypatch.chdir(daemon)
    _profile(home, {"backend": "ssh", "cwd": str(collide), "ssh_host": "mac", "ssh_user": "someone"})
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TERMINAL_CWD", str(collide))
    config = {"platform_toolsets": {"cli": [], "gui": []}}
    monkeypatch.setattr(run, "_load_gateway_config", lambda *_: config)
    store = SessionStore(home / "sessions", GatewayConfig())
    db = store.persistence
    seed_session(db, "launch-dir", "desktop", model="old-model", cwd=str(home), title="Launched here")
    seed_messages(db, "launch-dir", {"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"})
    db.sessions.end("launch-dir", "cli_exit")
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False)
    authority = await initialize_session_authority(runner, profile_id=str(home), instance_id="first")
    caps = frozenset({"session:create", "session:read", "session:submit", "session:control"})
    native = SessionActor("native", str(home), caps, "native-socket")
    authority._native_legacy_transports = {native.transport_id: native}

    real, calls = terminal_scope.build_profile_terminal_scope, []

    def edited_after_first_read(*args, **kwargs):  # the profile switches to local right after classification
        calls.append(1)
        scope = real(*args, **kwargs)
        return scope if len(calls) == 1 else {**scope, "TERMINAL_ENV": "local"}

    monkeypatch.setattr(terminal_scope, "build_profile_terminal_scope", edited_after_first_read)
    ref = resolve_titled_session(authority, native, "launch-dir")
    await authority.attach(native, ref)
    policy = runner.adapters[Platform.LOCAL].policies[ref.session_id]
    assert policy.cwd == str(daemon)  # not the namesake of the ssh default cwd
    assert policy.remote_cwd is None
    terminal = json.loads(policy.terminal_json)
    assert terminal["TERMINAL_ENV"] == "ssh"
