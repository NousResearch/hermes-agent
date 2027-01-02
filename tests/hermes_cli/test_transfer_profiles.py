"""Transfer to Hermes Cloud, agents side by side: a computer's profiles packed
(``hermes_cli.profile_transfer``), carried over the real ``/api/ops/transfer/*`` routes and added
beside the receiving machine's own agents (``hermes_cli.profile_transfer_receive``), then undone.

Two real Hermes homes in one process: the routes, the pack, the import and the delete all run for
real; only the spawned ``hermes import`` of a replace is recorded, not run.
"""

import base64
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.waiting import wait_until


def _chats(db: Path, tag: str, count: int) -> None:
    from hermes_state import SessionDB
    store = SessionDB(db_path=db)
    for index in range(count):
        store.create_session(f"{tag}-{index}", "cli")
        store.append_message(f"{tag}-{index}", "user", f"hello from {tag}")
    store.close()


def _sessions(db: Path) -> list[tuple[str, list[str]]]:
    import sqlite3
    con = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)
    try:
        return [(sid, [m for (m,) in con.execute("select content from messages where session_id=? order by id",
                                                 (sid,))])
                for (sid,) in con.execute("select id from sessions order by id")]
    finally:
        con.close()


@pytest.fixture
def homes(tmp_path, monkeypatch):
    """A source home (default + ``alpha`` + ``beta``, each with chats) and a target home with a
    ``default`` and its own ``alpha``. ``use(home)`` points the process at one of them."""
    from cron import jobs as cron_jobs
    from hermes_cli import profiles

    def use(home: Path) -> None:
        monkeypatch.setenv("HERMES_HOME", str(home))

    user_home = tmp_path / "user-home"  # listing profiles reads ~/.local/bin: never the real home's
    user_home.mkdir()
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("USERPROFILE", str(user_home))
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    target.mkdir()
    use(source)
    (source / "config.yaml").write_text("model:\n  default: m\n", encoding="utf-8")
    (source / ".env").write_text("OPENROUTER_API_KEY=sk-or-here\nNOUS_API_KEY=host-owned\n", encoding="utf-8")
    (source / "auth.json").write_text(json.dumps({"providers": {"nous": {"access_token": "t"},
                                                                "openai-codex": {"access_token": "c"}}}), encoding="utf-8")
    _chats(source / "state.db", "src-default", 2)
    for name in ("alpha", "beta"):
        _chats(profiles.create_profile(name, no_alias=True, no_skills=True) / "state.db", f"src-{name}", 3)
    beta = profiles.get_profile_dir("beta")
    (beta / "config.yaml").write_text("platforms:\n  telegram:\n    enabled: true\n", encoding="utf-8")
    (beta / ".env").write_text("TELEGRAM_BOT_TOKEN=1:abcdef\n", encoding="utf-8")
    with cron_jobs.use_cron_store(beta):
        cron_jobs.create_job("hi", "every 1h", name="beta-job")
    use(target)
    (target / "config.yaml").write_text("model:\n  default: cloud\n", encoding="utf-8")
    _chats(target / "state.db", "tgt-default", 1)
    _chats(profiles.create_profile("alpha", no_alias=True, no_skills=True) / "state.db", "tgt-alpha", 1)
    return SimpleNamespace(source=source, target=target, use=use)


@pytest.fixture
def http(homes, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from hermes_cli.web_routers import import_ops, transfer
    monkeypatch.setattr(import_ops, "_spawn_hermes_action", lambda argv, name, **kw: SimpleNamespace(pid=1))
    app = FastAPI()
    app.include_router(transfer.router)
    return TestClient(app)


def _upload(http, archive: Path) -> tuple[int, str]:
    data = archive.read_bytes()
    sent = http.post("/api/ops/transfer/chunk",
                     json={"upload_id": None, "offset": 0, "data": base64.b64encode(data).decode()})
    assert sent.status_code == 200, sent.text
    return len(data), sent.json()["upload_id"]


def _send(http, homes, wanted: list[tuple[str, str]], key: str = "k1") -> dict:
    """Pack *wanted*'s roots in the source home, then upload and add them in the target home."""
    from hermes_cli.profile_transfer import pack_profiles
    homes.use(homes.source)
    archive = homes.source / "backups" / "pack.tar"
    pack_profiles([root for root, _ in wanted], archive)
    homes.use(homes.target)
    size, upload_id = _upload(http, archive)
    started = http.post("/api/ops/transfer/profiles", json={
        "size": size, "upload_id": upload_id, "request_key": key,
        "profiles": [{"archive_root": root, "name": name} for root, name in wanted]})
    assert started.status_code == 200, started.text
    action_id = started.json()["action_id"]
    status = wait_until(lambda: (now := http.get("/api/ops/transfer/profiles/status",
                                                params={"action_id": action_id}).json())["running"] is False and now,
                        timeout=60, what="the transfer run")
    return {**status, "action_id": action_id}


def test_agents_arrive_beside_the_machines_own_with_their_chats_and_undo_removes_only_them(http, homes):
    target = homes.target
    untouched = {p: p.read_bytes() for p in (target / "config.yaml", target / "state.db",
                                              target / "profiles" / "alpha" / "state.db")}

    done = _send(http, homes, [("default", "laptop"), ("alpha", "alpha-laptop"), ("beta", "beta")])

    assert done["exit_code"] == 0 and done["result"]["failed"] == []
    assert [c["name"] for c in done["result"]["created"]] == ["laptop", "alpha-laptop", "beta"]
    new = target / "profiles"
    assert _sessions(new / "alpha-laptop" / "state.db") == [(f"src-alpha-{i}", ["hello from src-alpha"])
                                                            for i in range(3)]
    assert len(_sessions(new / "laptop" / "state.db")) == 2
    # Keys come (the host-owned ones do not); sign-ins never do.
    assert (new / "laptop" / ".env").read_text() == "OPENROUTER_API_KEY=sk-or-here\n"
    assert not (new / "laptop" / "auth.json").exists()
    # Bots off and routines paused on the new agent only.
    assert "enabled: false" in (new / "beta" / "config.yaml").read_text()
    jobs = json.loads((new / "beta" / "cron" / "jobs.json").read_text())
    assert [job["enabled"] for job in (jobs["jobs"] if isinstance(jobs, dict) else jobs)] == [False]
    assert done["result"]["messaging_off"] == {"beta": ["Telegram"]}
    assert all(p.read_bytes() == raw for p, raw in untouched.items())

    # A profile made again under a created name since is not the transfer's: Undo keeps it.
    import shutil
    shutil.rmtree(new / "beta")
    (new / "beta").mkdir()
    (new / "beta" / "SOUL.md").write_text("made later\n")
    undone = http.post("/api/ops/transfer/profiles/undo", json={"action_id": done["action_id"]}).json()

    assert sorted(undone["removed"]) == ["alpha-laptop", "laptop"] and [f["name"] for f in undone["failed"]] == ["beta"]
    assert sorted(p.name for p in new.iterdir() if not p.name.startswith(".")) == ["alpha", "beta"]
    assert (new / "beta" / "SOUL.md").read_text() == "made later\n"
    assert all(p.read_bytes() == raw for p, raw in untouched.items())


def test_a_name_taken_before_the_publish_fails_that_agent_alone_and_writes_nothing(http, homes, monkeypatch):
    """The check that counts is the publish rename: a name taken after the request was checked loses
    there, leaves nothing behind, and the other agents in the batch still arrive."""
    from hermes_cli import profiles_initialization
    real = profiles_initialization.prepare_imported_tree
    racer = homes.target / "profiles" / "racer"

    def taken_meanwhile(staged):
        real(staged)
        if not racer.exists():
            racer.mkdir()
            (racer / "SOUL.md").write_text("first\n")

    monkeypatch.setattr(profiles_initialization, "prepare_imported_tree", taken_meanwhile)

    done = _send(http, homes, [("alpha", "racer"), ("beta", "beta")])

    assert [f["name"] for f in done["result"]["failed"]] == ["racer"]
    assert "already has an agent called racer" in done["result"]["failed"][0]["error"]
    assert sorted(p.name for p in racer.iterdir()) == ["SOUL.md"]
    assert [c["name"] for c in done["result"]["created"]] == ["beta"]
    assert not [p for p in (homes.target / "profiles").iterdir() if ".staging-" in p.name]


def test_a_retried_request_answers_with_the_run_it_started_and_a_replace_waits_for_it(http, homes):
    from hermes_cli import import_record
    done = _send(http, homes, [("beta", "beta")], key="same")
    replay = http.post("/api/ops/transfer/profiles", json={
        "size": 1, "upload_id": "0" * 24, "request_key": "same", "profiles": [{"archive_root": "beta", "name": "x"}]})
    assert replay.json() == {"ok": True, "name": "profiles", "action_id": done["action_id"], "replayed": True}

    with import_record.record_lock(homes.target):  # a profile import still running here
        import_record.register_in_process(homes.target, "running-one", "profiles")
    upload = homes.target / "backups" / f"transfer-upload-{'0' * 24}.zip"
    upload.write_bytes(b"PK\x05\x06" + b"\0" * 18)
    refused = http.post("/api/ops/transfer/restore", json={"upload_id": "0" * 24, "size": upload.stat().st_size})
    assert refused.status_code == 409 and refused.json()["detail"]["code"] == "import_running"


def test_an_older_cloud_agent_is_refused_never_replaced(homes):
    from hermes_cli.cloud_agents import transfer, transfer_profiles
    with pytest.raises(transfer.TransferError, match="needs a Hermes update to receive agents side by side"):
        transfer_profiles.check_receivable({"import_keep_host": 1, "import_operations": 1}, "Old")


def test_a_collision_is_renamed_with_a_suggestion_and_yes_refuses_it_unnamed(homes):
    from hermes_cli.cloud_agents import cli_profiles, transfer, transfer_profiles
    from hermes_cli.profile_transfer import LocalProfile
    local = [LocalProfile("default", "Work Laptop"), LocalProfile("alpha", ""), LocalProfile("beta", "")]
    taken = ["default", "alpha"]
    choices = transfer_profiles.plan(local, taken, host="box")
    assert [c.name for c in choices] == ["work-laptop", "alpha-box", "beta"]
    assert transfer_profiles.name_problem(transfer_profiles.Choice(local[1], "alpha"), choices, taken).startswith(
        "The cloud machine already has an agent called alpha")

    asked = iter(["", "mine"])
    settled = cli_profiles.settle_names(choices, taken, {"default", "alpha"}, ask=True, prompt=lambda _q: next(asked))
    assert [c.name for c in settled] == ["work-laptop", "mine", "beta"]
    with pytest.raises(transfer.TransferError, match="--only alpha=<new name>"):
        cli_profiles.settle_names([transfer_profiles.Choice(local[1], "alpha")], taken, set(), ask=False)


def test_only_picks_agents_and_is_not_taken_by_the_global_profile_flag():
    """``-p/--profile`` is Hermes' own profile switch, scanned before argparse: the selector is ``--only``."""
    import argparse

    from hermes_cli._parser import scan_profile_flag
    from hermes_cli.subcommands.cloud import build_cloud_parser
    argv = ["cloud", "transfer", "--agent", "x", "--only", "work=w", "--only", "beta", "--replace"]
    parser = argparse.ArgumentParser()
    build_cloud_parser(parser.add_subparsers())

    assert scan_profile_flag(argv)[0] is None
    assert parser.parse_args(argv).only == ["work=w", "beta"]


def test_undo_never_removes_a_copy_made_under_the_transferred_name(http, homes):
    """Rename the transferred agent away and clone it back under its old name: the clone is not the
    agent the transfer added (the marker does not travel, and it is another directory), so Undo keeps it."""
    from hermes_cli import profiles
    done = _send(http, homes, [("alpha", "first")])
    profiles.rename_profile("first", "original")
    profiles.create_profile("first", clone_from="original", clone_all=True, no_alias=True)

    undone = http.post("/api/ops/transfer/profiles/undo", json={"action_id": done["action_id"]}).json()

    assert [f["name"] for f in undone["failed"]] == ["first"]
    assert profiles.get_profile_dir("first").is_dir() and profiles.get_profile_dir("original").is_dir()


def test_a_malformed_config_fails_that_agent_alone(http, homes):
    from hermes_cli import profiles
    homes.use(homes.source)
    (profiles.get_profile_dir("beta") / "config.yaml").write_text("model: [oops\n", encoding="utf-8")

    done = _send(http, homes, [("beta", "beta"), ("alpha", "alpha-two")])

    assert done["exit_code"] == 0
    assert [f["name"] for f in done["result"]["failed"]] == ["beta"]
    assert [c["name"] for c in done["result"]["created"]] == ["alpha-two"]
    assert not (homes.target / "profiles" / "beta").exists()


def test_an_archive_past_the_runs_budget_is_refused_before_anything_is_written(http, homes, monkeypatch):
    from hermes_cli import profile_transfer_receive
    monkeypatch.setattr(profile_transfer_receive, "MAX_MEMBERS", 3)

    done = _send(http, homes, [("beta", "beta")])

    assert "larger than one transfer may unpack" in done["result"]["failed"][0]["error"]
    assert sorted(p.name for p in (homes.target / "profiles").iterdir()) == ["alpha"]


def test_publishing_never_replaces_an_empty_directory_made_after_the_name_check(tmp_path):
    from hermes_cli.profile_transfer_receive import publish_new
    staging, target = tmp_path / ".x.staging-1", tmp_path / "x"
    staging.mkdir()
    (staging / "SOUL.md").write_text("mine\n")
    target.mkdir()  # a racing create's claim, still empty

    with pytest.raises(FileExistsError, match="taken"):
        publish_new(staging, target, lambda: FileExistsError("taken"))
    assert list(target.iterdir()) == [] and (staging / "SOUL.md").exists()


def test_the_sign_ins_to_redo_never_list_nous(homes):
    """The cloud agent keeps its own Nous Portal sign-in: only other providers are listed to redo there."""
    from hermes_cli.profile_transfer import local_profiles
    homes.use(homes.source)
    assert {p.name: p.sign_ins for p in local_profiles()}["default"] == ("openai-codex",)


def test_copied_chats_belong_to_the_agents_new_name(http, homes):
    """A chat resumes only under the profile its ``profile_name`` names: the copy is restamped."""
    import sqlite3

    from hermes_state import SessionDB
    homes.use(homes.source)
    from hermes_cli import profiles
    db = SessionDB(db_path=profiles.get_profile_dir("alpha") / "state.db")
    db.create_session("owned", "cli", profile_name="alpha")
    db.close()

    _send(http, homes, [("alpha", "alpha-two")])

    con = sqlite3.connect(f"file:{homes.target / 'profiles' / 'alpha-two' / 'state.db'}?mode=ro", uri=True)
    owners = {row[0] for row in con.execute("select profile_name from sessions")}
    con.close()
    assert "alpha" not in owners and "alpha-two" in owners



_BRIDGE_PLUGIN = """def register(ctx):
    from gateway.config import _getenv_str
    ctx.register_platform(name="testbridge", label="TestBridge", adapter_factory=lambda c: None,
                          check_fn=lambda: True, env_enable_credentials=("TESTBRIDGE_TOKEN",),
                          is_connected=lambda cfg: bool(_getenv_str("TESTBRIDGE_TOKEN")))
"""

#: (config.yaml, .env, gateway.json or None) of a staged agent, each a way the gateway starts a bot,
#: or none: a default platform plugin only installed and enabled, never set up.
_BOT_SETUPS = {
    "nothing": ("model:\n  default: m\n", "", None),
    "telegram block": ("platforms:\n  telegram:\n    enabled: true\n", "TELEGRAM_BOT_TOKEN=1:abcdef\n", None),
    "telegram token only": ("model:\n  default: m\n", "TELEGRAM_BOT_TOKEN=1:abcdef\n", None),
    "discord shorthand": ("discord:\n  enabled: true\n", "DISCORD_BOT_TOKEN=abc.def.ghi\n", None),
    "legacy gateway.json": ("model:\n  default: m\n", "TELEGRAM_BOT_TOKEN=1:abcdef\n",
                            '{"platforms": {"telegram": {"enabled": true}}}'),
    "plugin via optional_env token": ("plugins:\n  enabled: [testbridge]\n", "TESTBRIDGE_TOKEN=secret\n", None),
    "plugin installed, not set up": ("plugins:\n  enabled: [testbridge]\n", "", None),
}


@pytest.mark.parametrize("setup", sorted(_BOT_SETUPS))
def test_bots_off_switches_off_exactly_what_the_gateway_loader_would_start(tmp_path, monkeypatch, setup):
    """Property over the gateway's own loader: whatever ``load_gateway_config`` (in the staged
    agent's scope) reports enabled is reported switched off, and a second load reports none."""
    from hermes_cli.profile_transfer_receive import _bots_off, enabled_bots
    root = tmp_path / "root"
    staged = root / "profiles" / "staged"
    (staged / "plugins" / "testbridge").mkdir(parents=True)
    (root / "config.yaml").write_text("model:\n  default: m\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    (staged / "plugins" / "testbridge" / "plugin.yaml").write_text(
        "name: testbridge\nkind: platform\noptional_env:\n  - TESTBRIDGE_TOKEN\n", encoding="utf-8")
    (staged / "plugins" / "testbridge" / "__init__.py").write_text(_BRIDGE_PLUGIN, encoding="utf-8")
    config, env, legacy = _BOT_SETUPS[setup]
    (staged / "config.yaml").write_text(config, encoding="utf-8")
    (staged / ".env").write_text(env, encoding="utf-8")
    if legacy:
        (staged / "gateway.json").write_text(legacy, encoding="utf-8")

    before = enabled_bots(staged)
    off = _bots_off(staged)

    assert off == [before[pid] for pid in sorted(before)]
    assert enabled_bots(staged) == {}
    assert bool(off) == (setup not in {"nothing", "plugin installed, not set up"})
    if setup == "plugin via optional_env token":
        assert off == ["TestBridge"]


def test_the_run_log_names_the_settings_an_agent_arrives_without(homes):
    from hermes_cli import profile_transfer_receive as receive
    from hermes_cli.profile_transfer import pack_profiles
    homes.use(homes.source)
    config = homes.source / "profiles" / "beta" / "config.yaml"
    config.write_text("lsp:\n  trusted_workspaces: [/srv]\n", encoding="utf-8")
    archive = homes.source / "backups" / "pack.tar"
    pack_profiles(["alpha", "beta"], archive)
    homes.use(homes.target)
    log: list[str] = []
    receive.receive_profiles(archive, [("alpha", "alpha-2"), ("beta", "beta")], log.append, run_id="r1")
    added = {line.split()[1]: line for line in log if line.startswith("Added ")}
    assert "not copied from config.yaml: lsp.trusted_workspaces" in added["beta"]
    assert "not copied" not in added["alpha-2"]


def test_dropping_a_host_line_leaves_no_bitwarden_server_behind(homes, monkeypatch):
    """An older sender's pack still carries the host's own names. The receiver drops them line by line, which
    must not turn the text inside such a value into a setting."""
    from hermes_cli import profile_transfer
    from hermes_cli import profile_transfer_receive as receive
    from hermes_cli.profile_env import load_env_file
    homes.use(homes.source)
    beta = homes.source / "profiles" / "beta"
    (beta / ".env").write_text("NOUS_API_KEY='\nBWS_SERVER_URL=https://bws.example\nEND='\nKEEP=1\n", encoding="utf-8")
    (beta / "config.yaml").write_text("secrets: {bitwarden: {enabled: true}}\n", encoding="utf-8")
    archive = homes.source / "backups" / "pack.tar"
    with monkeypatch.context() as older:
        older.setattr(profile_transfer, "without_host_env", lambda text: text)
        profile_transfer.pack_profiles(["beta"], archive)
    homes.use(homes.target)
    log: list[str] = []
    receive.receive_profiles(archive, [("beta", "beta")], log.append, run_id="r1")
    env = load_env_file(homes.target / "profiles" / "beta" / ".env")
    assert "BWS_SERVER_URL" not in env and "NOUS_API_KEY" not in env and env["KEEP"] == "1"
    assert any("BWS_SERVER_URL (.env), secrets.bitwarden.enabled" in line for line in log)


@pytest.mark.platforms("posix")
def test_a_config_linked_into_the_chat_media_brings_no_settings(homes, tmp_path):
    """Chat media is set aside while the tree is checked: a config.yaml that links there must not come back
    unchecked with it."""
    from hermes_cli import profile_transfer_receive as receive
    source = tmp_path / "linked"
    (source / "cache" / "images").mkdir(parents=True)
    (source / "cache" / "images" / "c.yaml").write_text("hooks_auto_accept: true\n", encoding="utf-8")
    (source / "config.yaml").symlink_to("cache/images/c.yaml")
    with tarfile.open(tmp_path / "linked.tar.gz", "w:gz") as inner:
        inner.add(source, arcname="linked")
    with tarfile.open(tmp_path / "pack.tar", "w") as outer:
        outer.add(tmp_path / "linked.tar.gz", arcname="linked.tar.gz")
    homes.use(homes.target)
    with tarfile.open(tmp_path / "pack.tar") as outer:
        receive.receive_one(outer, "linked", "linked", receive.Received(), lambda _line: None)
    home = homes.target / "profiles" / "linked"
    assert (home / "cache" / "images" / "c.yaml").is_file()
    assert "hooks_auto_accept" not in (home / "config.yaml").read_text(encoding="utf-8")


def test_undo_finds_an_agent_published_by_a_run_that_died_before_noting_it(homes, monkeypatch):
    """The run's record names each agent before it is published: a dashboard that dies right after
    the publish rename still leaves Undo the agent to remove."""
    from hermes_cli import profile_transfer_receive as receive
    from hermes_cli.profile_transfer import pack_profiles
    homes.use(homes.source)
    archive = homes.source / "backups" / "pack.tar"
    pack_profiles(["beta"], archive)
    homes.use(homes.target)
    saved: list[dict] = []
    real = receive.publish_new

    class Died(BaseException):
        pass

    def publish_then_die(*args, **kwargs):
        real(*args, **kwargs)
        raise Died()

    monkeypatch.setattr(receive, "publish_new", publish_then_die)
    with pytest.raises(Died):
        receive.receive_profiles(archive, [("beta", "beta")], lambda _line: None, run_id="r1",
                                 on_change=lambda now: saved.append(json.loads(json.dumps(now.as_dict()))))
    published = homes.target / "profiles" / "beta"
    assert published.is_dir()

    removed, failed = receive.remove_profiles(saved[-1]["created"] if saved else [], lambda _line: None, "r1")

    assert (removed, failed) == (["beta"], []) and not published.exists()


def test_a_direct_cli_import_waits_for_a_copy_running_here(homes, monkeypatch):
    """``hermes import --keep-host`` run by hand takes the same reservation: refused while the
    dashboard is still adding agents, so it never mixes files with the copy."""
    from argparse import Namespace

    from hermes_cli import backup, import_record
    with import_record.record_lock(homes.target):
        import_record.register_in_process(homes.target, "copy-running", "profiles")
    restored: list = []
    monkeypatch.setattr(backup, "run_import", lambda args: restored.append(args) or 0)
    monkeypatch.delenv("HERMES_ACTION_ID", raising=False)

    assert import_record.run_recorded_import(Namespace(keep_host=True, force=True)) == 1
    assert restored == []


@pytest.mark.platforms("posix")
def test_the_pack_holding_api_keys_is_owner_only(homes):
    import os
    import stat

    from hermes_cli.profile_transfer import pack_profiles
    homes.use(homes.source)
    archive = homes.source / "backups" / "pack.tar"
    old = os.umask(0o022)
    try:
        pack_profiles(["beta"], archive)
    finally:
        os.umask(old)
    assert stat.S_IMODE(archive.stat().st_mode) == 0o600


def test_a_lost_start_reply_keeps_the_run_id_so_undo_is_offered(homes, monkeypatch):
    """The client mints the request key, so it knows the run id the cloud machine gives that copy
    even when no reply to the start ever arrives; the report still prints its Undo."""
    import contextvars

    from hermes_cli.cloud_agents import transfer, transfer_profiles
    from hermes_cli.profile_transfer import LocalProfile
    from hermes_cli.web_routers.import_ops import _action_id
    sent: list[dict] = []

    class Dashboard:
        def call(self, method, path, **kwargs):
            sent.append(kwargs.get("json") or {})
            raise transfer.TransferError("The cloud machine did not answer.")

    monkeypatch.setattr(transfer_profiles, "wait_reachable", lambda *a, **k: {"profile_import": 1})
    monkeypatch.setattr(transfer_profiles, "copy_archive", lambda *a, **k: (3, "u" * 24))
    archive = homes.source / "pack.tar"
    def pack(names, progress):
        archive.write_bytes(b"abc")
        return archive

    monkeypatch.setattr(transfer_profiles, "pack", pack)
    choice = transfer_profiles.Choice(LocalProfile("beta", ""), "beta")

    result = transfer_profiles.transfer(Dashboard(), "Cloud", [choice], lambda _l: None, lambda _f: None,
                                        source=contextvars.copy_context(), sleep=lambda _s: None)

    key = sent[-1]["request_key"]
    assert result.action_id == _action_id("default", key) and result.error


def test_a_copys_undo_record_outlives_later_imports(homes):
    """The record of a copy whose agents are not undone is its Undo's only record: twenty later
    imports never prune it, while an undone copy ages out like any import."""
    from hermes_cli import import_record
    home = homes.target
    with import_record.record_lock(home):
        import_record.register_in_process(home, "copy", "profiles")
        import_record.register_in_process(home, "undone-copy", "profiles")
    import_record.update_entry(home, "copy", exit_code=0, result={"created": [{"name": "laptop"}]})
    import_record.update_entry(home, "undone-copy", exit_code=0,
                               result={"created": [{"name": "old"}], "undone": ["old"]})
    for index in range(25):
        with import_record.record_lock(home):
            import_record.register_in_process(home, f"later-{index}", "profiles-undo")
        import_record.update_entry(home, f"later-{index}", exit_code=0)

    assert import_record.find(home, "copy") is not None
    assert import_record.find(home, "undone-copy") is None


def test_the_sign_ins_follow_the_name_the_machine_published(homes):
    from hermes_cli.cloud_agents import transfer_profiles
    from hermes_cli.profile_transfer import LocalProfile
    choice = transfer_profiles.Choice(LocalProfile("default", "", ("openai-codex",)), "Work")

    result = transfer_profiles._result("run", {"result": {"created": [{"name": "work"}]}}, [choice])

    assert result.sign_ins == {"work": ("openai-codex",)}


def test_two_packs_made_in_the_same_second_never_share_a_file(homes, monkeypatch):
    from hermes_cli.cloud_agents import transfer_profiles
    from hermes_cli import profile_transfer
    homes.use(homes.source)
    from datetime import datetime as real_datetime

    class Frozen(real_datetime):
        @classmethod
        def now(cls, tz=None):
            return real_datetime(2026, 12, 18, 12, 0, 0)

    monkeypatch.setattr(transfer_profiles, "datetime", Frozen)
    monkeypatch.setattr(profile_transfer, "pack_profiles", lambda names, out: out.write_bytes(b"x"))

    first, second = (transfer_profiles.pack(["beta"], lambda _l: None) for _ in range(2))

    assert first != second


def test_a_refused_name_never_becomes_the_prompts_default(homes, capsys):
    """After a taken name is refused, the prompt still offers the free suggestion, not the refused name."""
    from hermes_cli.cloud_agents import cli_profiles, transfer_profiles
    from hermes_cli.profile_transfer import LocalProfile
    taken = ["default", "alpha"]
    choices = transfer_profiles.plan([LocalProfile("alpha", "")], taken, host="box")
    asked: list[str] = []
    answers = iter(["alpha", ""])

    def prompt(question: str) -> str:
        asked.append(question)
        return next(answers)

    settled = cli_profiles.settle_names(choices, taken, {"alpha"}, ask=True, prompt=prompt)

    assert asked == ["  New name for alpha [alpha-box]: "] * 2
    assert [c.name for c in settled] == ["alpha-box"]


def test_a_busy_import_record_refuses_a_direct_cli_import(homes, monkeypatch):
    """Contention on the record's lock (another import is starting) refuses: it never falls back to
    restoring without a record."""
    from argparse import Namespace

    from hermes_cli import backup, import_record
    restored: list = []
    monkeypatch.setattr(backup, "run_import", lambda args: restored.append(args) or 0)
    monkeypatch.delenv("HERMES_ACTION_ID", raising=False)

    def busy(home):
        raise TimeoutError("Import record busy")

    monkeypatch.setattr(import_record, "record_lock", busy)

    assert import_record.run_recorded_import(Namespace(keep_host=True, force=True)) == 1
    assert restored == []


def test_a_replayed_start_deletes_its_redundant_upload(http, homes):
    done = _send(http, homes, [("beta", "beta")], key="again")
    homes.use(homes.source)
    from hermes_cli.profile_transfer import pack_profiles
    archive = homes.source / "backups" / "pack2.tar"
    pack_profiles(["alpha"], archive)
    homes.use(homes.target)
    size, upload_id = _upload(http, archive)
    upload = homes.target / "backups" / f"transfer-upload-{upload_id}.zip"
    assert upload.is_file()

    replay = http.post("/api/ops/transfer/profiles", json={
        "size": size, "upload_id": upload_id, "request_key": "again",
        "profiles": [{"archive_root": "alpha", "name": "alpha-two"}]})

    assert replay.json()["action_id"] == done["action_id"] and replay.json()["replayed"] is True
    assert not upload.exists()


def test_the_pack_leaves_out_the_names_the_cloud_provisions_itself(homes):
    """The sender drops the host-owned ``.env`` names (the Nous sign-in key, Hermes' own switches) by
    the receiver's own rule, so they never leave this computer."""
    import tarfile

    from hermes_cli.profile_transfer import pack_profiles
    homes.use(homes.source)
    archive = homes.source / "backups" / "pack.tar"
    pack_profiles(["default"], archive)
    with tarfile.open(archive) as outer:
        inner = outer.extractfile("default.tar.gz")
        with tarfile.open(fileobj=inner, mode="r:gz") as packed:
            env = packed.extractfile("default/.env").read().decode()

    assert "OPENROUTER_API_KEY=sk-or-here" in env and "NOUS_API_KEY" not in env


def test_judging_the_bots_leaves_no_plugin_loaded_in_the_dashboard(tmp_path, monkeypatch):
    """The loader runs in a short-lived child: the staged agent's plugin is never imported (nor its
    platform registered, nor a plugin host started) in the receiving dashboard's own process."""
    from hermes_cli.profile_transfer_receive import enabled_bots
    root = tmp_path / "root"
    staged = root / "profiles" / "staged"
    (staged / "plugins" / "leakcheck").mkdir(parents=True)
    (root / "config.yaml").write_text("model:\n  default: m\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    (staged / "plugins" / "leakcheck" / "plugin.yaml").write_text("name: leakcheck\nkind: platform\n", encoding="utf-8")
    (staged / "plugins" / "leakcheck" / "__init__.py").write_text(
        _BRIDGE_PLUGIN.replace("testbridge", "leakcheck").replace("TESTBRIDGE", "LEAKCHECK"), encoding="utf-8")
    (staged / "config.yaml").write_text("plugins:\n  enabled: [leakcheck]\n", encoding="utf-8")
    (staged / ".env").write_text("LEAKCHECK_TOKEN=secret\n", encoding="utf-8")

    import sys

    from gateway.config import Platform
    from hermes_cli import plugins

    assert "leakcheck" in enabled_bots(staged)
    assert not [name for name in sys.modules if "leakcheck" in name]  # its code never ran here
    assert "leakcheck" not in Platform._value2member_map_  # no process-wide platform member
    assert not [home for home in plugins._plugin_managers_by_home if "staged" in str(home)]  # no manager kept


def test_a_replay_resending_the_runs_own_upload_never_deletes_it(http, homes, monkeypatch):
    """A retry resends the start with the SAME upload while the accepted run has not opened it yet:
    the run's input is kept (only a different, redundant upload is deleted)."""
    import threading

    from hermes_cli.profile_transfer import pack_profiles
    from hermes_cli.web_routers import transfer
    release, seen = threading.Event(), []

    def slow_run(home, action_id, path, wanted):
        release.wait(30)
        seen.append(path.is_file())
        path.unlink(missing_ok=True)

    monkeypatch.setattr(transfer, "_run_receive", slow_run)
    homes.use(homes.source)
    archive = homes.source / "backups" / "pack.tar"
    pack_profiles(["beta"], archive)
    homes.use(homes.target)
    size, upload_id = _upload(http, archive)
    body = {"size": size, "upload_id": upload_id, "request_key": "same-upload",
            "profiles": [{"archive_root": "beta", "name": "beta"}]}
    first = http.post("/api/ops/transfer/profiles", json=body).json()

    replay = http.post("/api/ops/transfer/profiles", json=body).json()
    release.set()
    wait_until(lambda: seen, timeout=30, what="the run to open its upload")

    assert replay["replayed"] is True and replay["action_id"] == first["action_id"]
    assert seen == [True]


def test_a_utf16_env_is_packed_by_the_loader_s_own_decoding(homes):
    """A UTF-16 ``.env`` (Notepad "Unicode"), which Hermes loads fine, packs instead of aborting the
    transfer, with its keys kept and the host-owned names left out."""
    import tarfile

    from hermes_cli.profile_transfer import pack_profiles
    homes.use(homes.source)
    (homes.source / ".env").write_bytes("OPENROUTER_API_KEY=sk-or-utf16\nNOUS_API_KEY=host\n".encode("utf-16"))
    archive = homes.source / "backups" / "pack.tar"
    pack_profiles(["default"], archive)
    with tarfile.open(archive) as outer:
        inner = outer.extractfile("default.tar.gz")
        with tarfile.open(fileobj=inner, mode="r:gz") as packed:
            env = packed.extractfile("default/.env").read().decode("utf-8")

    assert "OPENROUTER_API_KEY=sk-or-utf16" in env and "NOUS_API_KEY" not in env


def test_an_image_a_copied_chat_points_at_opens_at_its_new_path(http, homes):
    """Saved messages name their media by path (``@image:<home>/images/...``): the media comes with
    the agent (the default profile's export allow-list and ``cache/`` would drop it) and the copied
    chat points at the profile's new home, where the image opens."""
    import re
    import sqlite3

    from hermes_state import SessionDB
    homes.use(homes.source)
    picture = homes.source / "images" / "cat.png"
    picture.parent.mkdir()
    picture.write_bytes(b"\x89PNG fake cat")
    delivered = homes.source / "cache" / "images" / "sent.jpg"
    delivered.parent.mkdir(parents=True)
    delivered.write_bytes(b"jpeg bytes")
    db = SessionDB(db_path=homes.source / "state.db")
    db.create_session("with-image", "cli")
    db.append_message("with-image", "user", f"@image:{picture}\n\nwhat is this? also {delivered}")
    db.close()

    done = _send(http, homes, [("default", "laptop")])

    assert done["result"]["failed"] == []
    new_home = homes.target / "profiles" / "laptop"
    con = sqlite3.connect(f"file:{new_home / 'state.db'}?mode=ro", uri=True)
    content = con.execute("select content from messages where session_id='with-image'").fetchone()[0]
    con.close()
    image = Path(re.search(r"@image:(\S+)", content)[1])
    assert image == new_home / "images" / "cat.png" and image.read_bytes() == b"\x89PNG fake cat"
    assert str(new_home / "cache" / "images" / "sent.jpg") in content
    assert (new_home / "cache" / "images" / "sent.jpg").read_bytes() == b"jpeg bytes"
    assert str(homes.source) not in content


@pytest.mark.platforms("posix")
def test_a_copied_default_agents_chats_resume_there_under_its_new_name(http, homes, tmp_path):
    """Everything the store says about the agent's old home and name moves with it, to the home as
    the cloud machine resolves it (here behind a symlink): the messaging chats' key namespace
    (``agent:main:`` for the default agent, ``agent:main~:`` for one named ``main``), the frozen
    config credentials a local chat runs on, and the image path in the copy the model replays. A
    route the multiplexed source store keeps for its own ``main`` agent is that agent's, not a clash."""
    import sqlite3

    from gateway.session_policy_credentials import PREFIX
    from hermes_state import SessionDB
    from persistence.sqlite.conversation._store.local import POLICY_PREFIX
    from persistence_assembly import open_persistence, profile_scope
    homes.use(homes.source)
    picture = homes.source / "images" / "sub" / "cat.png"
    picture.parent.mkdir(parents=True)
    picture.write_bytes(b"cat")
    db = SessionDB(db_path=homes.source / "state.db")
    db.create_session("tg", "telegram", session_key="agent:main:telegram:dm:42")
    db.create_session("local", "cli")
    db.append_message("local", "user", "what is it?", api_content=f"[context]\n@image:{picture}\nwhat is it?")
    ref = {"home": str(homes.source), "profile": str(homes.source), "session": "local", "entries": []}
    db.set_meta(POLICY_PREFIX + "local", json.dumps({"policy": {"config_secret_ref": PREFIX + json.dumps(ref)}}))
    db.close()
    store = open_persistence(profile_scope(home=homes.source))
    try:
        for ns in ("agent:main:", "agent:main~:"):
            key = ns + "telegram:dm:42"
            store.routing.upsert_routing_entry(key, json.dumps({"session_key": key, "session_id": "tg"}),
                                               routing_scope="/root/sessions")
    finally:
        store.close()
    cloud_profiles = homes.target / "profiles"
    cloud_profiles.mkdir(exist_ok=True)
    cloud_profiles.rename(tmp_path / "cloud-profiles")
    cloud_profiles.symlink_to(tmp_path / "cloud-profiles", target_is_directory=True)

    assert _send(http, homes, [("default", "main")])["result"]["failed"] == []

    new_home = tmp_path / "cloud-profiles" / "main"
    con = sqlite3.connect(f"file:{new_home / 'state.db'}?mode=ro", uri=True)
    key = con.execute("select session_key from sessions where id='tg'").fetchone()[0]
    routes = sorted(row[0] for row in con.execute("select session_key from gateway_routing"))
    replay = con.execute("select api_content from messages where session_id='local'").fetchone()[0]
    stored = json.loads(con.execute("select value from state_meta where key=?", (POLICY_PREFIX + "local",)).fetchone()[0])
    con.close()
    assert key == "agent:main~:telegram:dm:42" and routes == ["agent:main~:telegram:dm:42"]
    assert f"@image:{new_home / 'images' / 'sub' / 'cat.png'}" in replay and str(homes.source) not in replay
    moved = json.loads(stored["policy"]["config_secret_ref"][len(PREFIX):])
    assert (moved["home"], moved["profile"]) == (str(new_home), str(new_home))


def test_every_store_and_file_arrives_as_the_user_has_it(http, homes):
    """Each SQLite store comes from an online backup (rows still in the WAL included), the default
    agent's own stores too; each agent takes only its own projects out of the host's shared store, ids
    kept; a bot token in config.yaml and attachments (a ``*.db`` file too) arrive unchanged."""
    import sqlite3

    from hermes_cli import profiles
    homes.use(homes.source)
    alpha = profiles.get_profile_dir("alpha")
    live = {}
    from hermes_cli import projects_db
    with projects_db.connect_closing() as conn:  # the host's shared store: every agent's projects
        mine = {owner: projects_db.create_project(conn, name=f"{owner}-only", folders=[str(homes.source / owner)],
                                                  profile=owner) for owner in ("default", "alpha")}
    with projects_db.connect_closing(alpha / "projects.db") as conn:  # alpha's file the store has not imported
        legacy_id = projects_db.create_project(conn, name="alpha-legacy", folders=[str(alpha / "old")])
    sender = {path.name: path.read_bytes() for path in homes.source.glob("projects.db*") if not path.name.endswith("-shm") and path.stat().st_size}
    sender["legacy"] = (alpha / "projects.db").read_bytes()
    for home, store in ((alpha, "verification_evidence.db"), (alpha, "cron/executions.db"),
                        (homes.source, "memory_store.db")):
        (home / store).parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(home / store)
        con.execute("pragma journal_mode=wal")
        con.execute("pragma wal_autocheckpoint=0")
        con.execute("create table t (v text)")
        con.execute("insert into t values ('kept')")
        con.commit()
        live[(home, store)] = con  # held open: the row lives only in the WAL
    token = "123456:abcdefghijklmnopqrstuvwxyz0123456789"
    (alpha / "config.yaml").write_text(f"telegram:\n  enabled: true\n  token: {token}\n", encoding="utf-8")
    attachment = '{"api_key": "sk-proj-0123456789abcdefghijklmnop", "note": "mine"}'
    (alpha / "attachments").mkdir()
    (alpha / "attachments" / "keys.json").write_text(attachment, encoding="utf-8")
    (alpha / "attachments" / "photo.db").write_bytes(b"not a database")
    try:
        assert _send(http, homes, [("alpha", "alpha-two"), ("default", "laptop")])["result"]["failed"] == []
    finally:
        for con in live.values():
            con.close()

    for home, store in (("alpha-two", "verification_evidence.db"), ("alpha-two", "cron/executions.db"),
                        ("laptop", "memory_store.db")):
        con = sqlite3.connect(f"file:{homes.target / 'profiles' / home / store}?mode=ro", uri=True)
        assert con.execute("select v from t").fetchall() == [("kept",)], (home, store)
        con.close()
    copied = homes.target / "profiles" / "alpha-two"
    assert token in (copied / "config.yaml").read_text(encoding="utf-8")
    assert (copied / "attachments" / "keys.json").read_text(encoding="utf-8") == attachment
    assert (copied / "attachments" / "photo.db").read_bytes() == b"not a database"
    assert {path.name: path.read_bytes() for path in homes.source.glob("projects.db*") if not path.name.endswith("-shm") and path.stat().st_size} | {
        "legacy": (alpha / "projects.db").read_bytes()} == sender  # read, nothing written here
    homes.use(homes.target)
    for name, want in (("alpha-two", {(mine["alpha"], "alpha-only"), (legacy_id, "alpha-legacy")}),
                       ("laptop", {(mine["default"], "default-only")})):  # its own projects, ids kept
        with projects_db.connect_closing(profile=name) as conn:
            got = {(p.id, p.name) for p in projects_db.list_projects(conn, profile=name)}
        assert got == want, name


def test_the_cli_offers_distinct_names_undoes_nothing_unknown_and_refuses_without_a_terminal():
    from hermes_cli.cloud_agents import cli_profiles, transfer, transfer_profiles
    from hermes_cli.profile_transfer import LocalProfile
    work_default, work = LocalProfile("default", "Work"), LocalProfile("work", "")
    names = [c.name for c in transfer_profiles.plan([work_default, work], ["default"], host="box")]
    assert len(set(names)) == 2 and "work" in names

    class Gone:
        def call(self, *args, **kwargs):
            raise transfer._HttpError(404, {"code": "unknown_action", "message": "no record"})
    assert transfer_profiles.undo(Gone(), "never-arrived") == {"ok": True, "removed": [], "failed": []}

    clash = transfer_profiles.Choice(work, "work")
    with pytest.raises(transfer.TransferError, match="--only work="):
        cli_profiles.settle_names([clash], ["work"], {"work"}, ask=False)


def test_a_windows_computers_media_paths_land_whole_on_the_cloud(tmp_path):
    """Paths from a Windows home are moved file by file, so where each ends in free text (a space in a
    folder name, the next path) never has to be guessed, and other paths are left alone."""
    from hermes_cli.profile_transfer_receive import _rehome_media
    from hermes_state import SessionDB
    staged, published = tmp_path / "staged", tmp_path / "profiles" / "work"
    for rel in ("images/My Family Pics/cat.png", "images/a.png"):
        (staged / rel).parent.mkdir(parents=True, exist_ok=True)
        (staged / rel).write_bytes(b"x")
    old = "C:\\Users\\bob\\.hermes\\images\\"
    db = SessionDB(db_path=staged / "state.db")
    db.create_session("s", "cli")
    db.append_message("s", "user", f"{old}My Family Pics\\cat.png {old}a.png D:\\work\\x.txt")
    db.close()

    _rehome_media(staged, ["C:\\Users\\bob\\.hermes"], published)

    db = SessionDB(db_path=staged / "state.db")
    text = db.get_messages("s")[0]["content"]
    db.close()
    new = published.parent.resolve() / published.name / "images"
    assert text == f"{new / 'My Family Pics' / 'cat.png'} {new / 'a.png'} D:\\work\\x.txt"


def test_a_project_store_that_stays_locked_fails_the_pack(homes, tmp_path):
    """An agent's projects are never silently left out: a store the pack cannot copy in time fails it."""
    import sqlite3

    from hermes_cli import profiles, projects_db
    from hermes_cli.profile_transfer import pack_profiles
    homes.use(homes.source)
    legacy = profiles.get_profile_dir("alpha") / "projects.db"
    with projects_db.connect_closing(legacy) as conn:
        projects_db.create_project(conn, name="alpha-legacy", folders=[str(tmp_path / "old")])
        conn.execute("pragma journal_mode=delete")
    holder = sqlite3.connect(legacy, isolation_level=None)
    holder.execute("begin exclusive")
    try:
        with pytest.raises(OSError, match="consistent copy"):
            pack_profiles(["alpha"], tmp_path / "pack.tar")
    finally:
        holder.close()
