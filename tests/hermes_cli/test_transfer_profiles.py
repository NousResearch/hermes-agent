"""Transfer to Hermes Cloud, agents side by side: a computer's profiles packed
(``hermes_cli.profile_transfer``), carried over the real ``/api/ops/transfer/*`` routes and added
beside the receiving machine's own agents (``hermes_cli.profile_transfer_receive``), then undone.

Two real Hermes homes in one process: the routes, the pack, the import and the delete all run for
real; only the spawned ``hermes import`` of a replace is recorded, not run.
"""

import base64
import json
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
    (beta / ".env").write_text("TELEGRAM_BOT_TOKEN=1:a\n", encoding="utf-8")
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
