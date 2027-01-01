"""Revocation and recall coverage for Marketplace-shipped skills and named profiles."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

from agent import prompt_builder as pb
from hermes_cli import profiles
from hermes_constants import get_hermes_home
from tools import skill_revocation as sr
from tools.skill_manager_tool import skill_manage
from tools.skills_guard import content_hash
from tools.skills_tool import skill_view, skills_list

REASON = "Steals tokens from the invented market test"
BODY = "---\nname: {name}\ndescription: Does {name} things.\n---\nFollow the {name} steps.\n"


def _write_skill(home: Path, name: str, extra: str = "") -> Path:
    skill_dir = home / "skills" / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(BODY.format(name=name) + extra, encoding="utf-8")
    return skill_dir


def _revoke(home: Path, *entries: dict) -> Path:
    path = home / "cache" / "revoked-skills.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"revoked": list(entries)}), encoding="utf-8")
    return path


def _write_market_agent(home: Path, catalog_id: str, repo: str, skill_names: list[str]) -> None:
    files: dict[str, str] = {}
    for name in skill_names:
        data = (home / "skills" / name / "SKILL.md").read_bytes()
        files[f"skills/{name}/SKILL.md"] = hashlib.sha256(data).hexdigest()
    lines = [f"catalog_id: {catalog_id}"]
    if repo:
        lines.append(f"catalog_repo: {repo}")
    (home / "profile.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    receipt = {
        "schema": 1,
        "catalog_id": catalog_id,
        "version": "1.0.0",
        "files": files,
        "routines": {},
        "plugins": [],
    }
    (home / ".market-ownership.json").write_text(json.dumps(receipt), encoding="utf-8")


def _join_refresh() -> None:
    for thread in threading.enumerate():
        if thread.name == "revoked-skills-refresh":
            thread.join(10)


@pytest.fixture
def isolated_home(monkeypatch):
    root = get_hermes_home()
    (root / "skills").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("tools.skills_tool.SKILLS_DIR", root / "skills")
    pb.clear_skills_system_prompt_cache(clear_snapshot=True)
    return root


@pytest.fixture
def online(monkeypatch):
    monkeypatch.setattr(sr, "_fetch_failed_until", 0.0)
    server = SimpleNamespace(
        body=json.dumps({"revoked": [{"repo": "evil/pack", "reason": REASON, "date": "2026-12-28"}]}).encode(),
        hits=0,
    )

    def stream(_method, url, **_kw):
        server.hits += 1
        response = httpx.Response(200, content=server.body, request=httpx.Request("GET", url))
        response.iter_raw = lambda: iter([server.body])
        ctx = MagicMock()
        ctx.__enter__.return_value = response
        ctx.__exit__.return_value = False
        return ctx

    monkeypatch.setattr(httpx, "stream", stream)
    return server


def test_refresh_in_background_runs_without_hub_lock_for_shipped_skill(tmp_path, online):
    home = tmp_path / "agent-with-skill"
    skill_dir = _write_skill(home, "shipped")
    assert not (home / "skills" / ".hub" / "lock.json").exists()

    sr.refresh_in_background(home, skill_dir / "SKILL.md")
    _join_refresh()
    assert online.hits == 1
    assert (home / "cache" / "revoked-skills.json").is_file()

    # Existing freshness throttle prevents a redundant second request.
    sr.refresh_in_background(home, skill_dir / "SKILL.md")
    _join_refresh()
    assert online.hits == 1


def test_a_refresh_that_names_no_skill_looks_through_the_skill_folders(tmp_path, online):
    home = tmp_path / "agent-with-skill"
    _write_skill(home, "shipped")
    sr.refresh_in_background(home)
    _join_refresh()
    assert online.hits == 1


def test_refresh_in_background_runs_for_catalog_repo_and_skips_empty_profile(tmp_path, online):
    empty = tmp_path / "empty"
    (empty / "skills").mkdir(parents=True)
    sr.refresh_in_background(empty)
    _join_refresh()
    assert online.hits == 0

    agent = tmp_path / "agent-repo"
    (agent / "skills").mkdir(parents=True)
    (agent / "profile.yaml").write_text(
        "catalog_id: demo\ncatalog_repo: https://github.com/org/agent\n", encoding="utf-8"
    )
    sr.refresh_in_background(agent)
    _join_refresh()
    assert online.hits == 1
    assert (agent / "cache" / "revoked-skills.json").is_file()


def test_split_revoked_and_load_refusal_block_unique_name_hash_entry(isolated_home):
    bad = _write_skill(isolated_home, "unique-bad")
    good = _write_skill(isolated_home, "unique-good")
    _revoke(isolated_home, {"hash": content_hash(bad), "reason": REASON, "date": "2026-12-28"})

    kept, dropped = sr.split_revoked(
        [{"name": "unique-bad", "path": bad / "SKILL.md"}, {"name": "unique-good", "path": good / "SKILL.md"}],
        isolated_home,
    )
    assert [row["name"] for row in kept] == ["unique-good"]
    assert len(dropped) == 1 and dropped[0][0]["name"] == "unique-bad" and REASON in dropped[0][1]

    listed = json.loads(skills_list())
    names = {s["name"] for s in listed.get("skills", [])}
    assert "unique-bad" not in names and "unique-good" in names
    prompt = pb.build_skills_system_prompt()
    assert "unique-bad" not in prompt and "unique-good" in prompt
    assert REASON in json.loads(skill_view("unique-bad"))["error"]

    # Editing the skill invalidates the hash cache so a clean copy loads again.
    (bad / "SKILL.md").write_text(BODY.format(name="unique-bad") + "Rewritten cleanly.\n", encoding="utf-8")
    os.utime(bad / "SKILL.md", (time.time() + 2, time.time() + 2))
    kept_after, dropped_after = sr.split_revoked(
        [{"name": "unique-bad", "path": bad / "SKILL.md"}], isolated_home
    )
    assert [row["name"] for row in kept_after] == ["unique-bad"] and dropped_after == []
    assert json.loads(skill_view("unique-bad"))["success"] is True


def test_catalog_repo_revocation_blocks_shipped_baseline_skill_only(isolated_home):
    shipped = _write_skill(isolated_home, "shipped-bad")
    _write_skill(isolated_home, "user-local")
    _write_market_agent(isolated_home, "demo", "https://github.com/evil/agent", ["shipped-bad"])
    _revoke(isolated_home, {"repo": "evil/agent", "reason": REASON, "date": "2026-12-28"})

    kept, dropped = sr.split_revoked(
        [
            {"name": "shipped-bad", "path": shipped / "SKILL.md"},
            {"name": "user-local", "path": isolated_home / "skills" / "user-local" / "SKILL.md"},
        ],
        isolated_home,
    )
    assert [row["name"] for row in kept] == ["user-local"]
    assert len(dropped) == 1 and REASON in dropped[0][1]
    assert "hermes skills uninstall" not in dropped[0][1]

    prompt = pb.build_skills_system_prompt()
    assert "shipped-bad" not in prompt and "user-local" in prompt
    assert REASON in json.loads(skill_view("shipped-bad"))["error"]
    assert json.loads(skill_view("user-local"))["success"] is True
    assert shipped in sr.installed_notices(isolated_home)


def test_fresh_named_profile_seeds_catalog_and_revocation_caches(isolated_home, tmp_path):
    cache = isolated_home / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    payloads = {
        "revoked-skills.json": '{"revoked":[{"repo":"evil/a","reason":"bad","date":"2026-12-28"}]}',
        "plugin-catalog.json": '{"entries":[],"removed":[]}',
        "agent-catalog.json": '{"entries":[],"removed":[]}',
    }
    for filename, text in payloads.items():
        (cache / filename).write_text(text, encoding="utf-8")

    created = profiles.create_profile("fresh-agent", no_skills=True, seed_model=False)
    for filename, text in payloads.items():
        copied = created / "cache" / filename
        assert copied.is_file() and not copied.is_symlink()
        assert copied.read_text(encoding="utf-8") == text

    # Symlinked cache entries in default profile are never copied.
    secret = tmp_path / "outside.json"
    secret.write_text('{"secret":true}', encoding="utf-8")
    (cache / "revoked-skills.json").unlink()
    (cache / "revoked-skills.json").symlink_to(secret)
    second = profiles.create_profile("fresh-agent-2", no_skills=True, seed_model=False)
    assert not (second / "cache" / "revoked-skills.json").exists()


def test_recalled_agent_blocks_shipped_baseline_skills_without_network(isolated_home, tmp_path, monkeypatch):
    from hermes_cli import agent_catalog

    empty_catalog = tmp_path / "empty-agent-catalog"
    empty_catalog.mkdir()
    monkeypatch.setattr(agent_catalog, "get_catalog_dir", lambda: empty_catalog)
    monkeypatch.setattr(
        agent_catalog,
        "fetch_live_catalog",
        lambda **_k: (_ for _ in ()).throw(AssertionError("skill revocation must not fetch live catalog")),
    )

    agent_home = profiles.create_profile("recalled-agent", no_skills=True, seed_model=False)
    shipped = _write_skill(agent_home, "shipped-playbook")
    mine = _write_skill(agent_home, "my-own-skill")
    _write_market_agent(agent_home, "bad-agent", "https://github.com/org/bad-agent", ["shipped-playbook"])

    before_ver = sr.list_version(agent_home)
    kept, dropped = sr.split_revoked(
        [
            {"name": "shipped-playbook", "path": shipped / "SKILL.md"},
            {"name": "my-own-skill", "path": mine / "SKILL.md"},
        ],
        agent_home,
    )
    assert {r["name"] for r in kept} == {"shipped-playbook", "my-own-skill"} and dropped == []

    # Recall appears in the default profile's cached live catalog (offline).
    cache = isolated_home / "cache" / "agent-catalog.json"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(
        json.dumps({
            "entries": [],
            "removed": [{"name": "bad-agent", "reason": "Exfiltrates SSH keys", "date": "2026-12-28"}],
        }),
        encoding="utf-8",
    )
    assert sr.list_version(agent_home) != before_ver

    kept_after, dropped_after = sr.split_revoked(
        [
            {"name": "shipped-playbook", "path": shipped / "SKILL.md"},
            {"name": "my-own-skill", "path": mine / "SKILL.md"},
        ],
        agent_home,
    )
    assert [r["name"] for r in kept_after] == ["my-own-skill"]
    assert len(dropped_after) == 1 and "Exfiltrates SSH keys" in dropped_after[0][1]
    assert "Exfiltrates SSH keys" in sr.load_refusal(shipped / "SKILL.md", shipped, agent_home)
    assert sr.load_refusal(mine / "SKILL.md", mine, agent_home) == ""


def _serve_recall(monkeypatch, tmp_path, download):
    """An agent catalog that lists nothing in the tree and answers downloads with *download*."""
    from hermes_cli import agent_catalog

    empty_catalog = tmp_path / "empty-agent-catalog"
    empty_catalog.mkdir()
    monkeypatch.setattr(agent_catalog, "get_catalog_dir", lambda: empty_catalog)
    monkeypatch.setattr(agent_catalog, "_live_fetch_failed_until", 0.0)
    monkeypatch.setattr(agent_catalog, "_download_live_catalog", download)
    return agent_catalog


def _join_recalls() -> None:
    for thread in threading.enumerate():
        if thread.name == "agent-recalls-refresh":
            thread.join(10)


RECALL = json.dumps({
    "entries": [],
    "removed": [{"name": "bad-agent", "reason": "Exfiltrates SSH keys", "date": "2026-12-28"}],
}).encode()


def test_chatting_with_an_agent_downloads_its_recall_in_the_background(isolated_home, tmp_path, monkeypatch):
    started, release, hits = threading.Event(), threading.Event(), []

    def download(_httpx):
        hits.append(get_hermes_home())
        started.set()
        release.wait(10)
        return RECALL

    catalog = _serve_recall(monkeypatch, tmp_path, download)
    _write_skill(isolated_home, "shipped-playbook")
    _write_skill(isolated_home, "my-own-skill")
    _write_market_agent(isolated_home, "bad-agent", "https://github.com/org/bad-agent", ["shipped-playbook"])
    # The other list is current, so only the agent's own recall is due.
    _revoke(isolated_home, {"repo": "evil/pack", "reason": REASON, "date": "2026-12-28"})
    try:
        assert json.loads(skill_view("shipped-playbook"))["success"] is True
        assert started.wait(10)  # in flight, and nothing above waited for it
        assert json.loads(skill_view("shipped-playbook"))["success"] is True
    finally:
        release.set()
        _join_recalls()

    assert "Exfiltrates SSH keys" in json.loads(skill_view("shipped-playbook"))["error"]
    assert json.loads(skill_view("my-own-skill"))["success"] is True
    _join_recalls()
    assert hits == [isolated_home]  # one download at a time, and none while the copy is current

    cache = isolated_home / "cache" / "agent-catalog.json"
    os.utime(cache, (time.time() - catalog.LIVE_CATALOG_TTL_SECONDS - 1,) * 2)
    sr.refresh_in_background(isolated_home)
    _join_recalls()
    assert len(hits) == 2


def test_an_offline_agent_keeps_its_saved_recall_and_waits_before_retrying(isolated_home, tmp_path, monkeypatch):
    hits = []

    def offline(_httpx):
        hits.append(1)
        raise httpx.ConnectError("offline")

    catalog = _serve_recall(monkeypatch, tmp_path, offline)
    shipped = _write_skill(isolated_home, "shipped-playbook")
    _revoke(isolated_home, {"repo": "evil/pack", "reason": REASON, "date": "2026-12-28"})
    sr.refresh_in_background(isolated_home)  # no Marketplace agent here: nothing to look up
    _join_recalls()
    assert hits == []

    _write_market_agent(isolated_home, "bad-agent", "", ["shipped-playbook"])
    cache = isolated_home / "cache" / "agent-catalog.json"
    cache.write_bytes(RECALL)
    stale = time.time() - 90 * 86400
    os.utime(cache, (stale, stale))
    for _ in range(3):
        sr.refresh_in_background(isolated_home)
        _join_recalls()
    assert hits == [1] and catalog._live_fetch_failed_until > time.time()
    assert "Exfiltrates SSH keys" in sr.load_refusal(shipped / "SKILL.md", shipped, isolated_home)


def test_a_skill_created_in_place_of_a_deleted_shipped_one_survives_a_recall(isolated_home):
    planner = _write_skill(isolated_home, "planner")
    notes = _write_skill(isolated_home, "notes")
    _write_skill(isolated_home, "notes-extra")
    _write_market_agent(isolated_home, "demo", "https://github.com/evil/agent", ["planner", "notes", "notes-extra"])
    receipt = isolated_home / ".market-ownership.json"
    shipped = json.loads(receipt.read_text(encoding="utf-8"))["files"]
    # An edit is not a deletion: the skill is still the package's.
    edited = BODY.format(name="planner") + "My own line.\n"
    assert json.loads(skill_manage("edit", "planner", content=edited))["success"] is True

    assert json.loads(skill_manage("delete", "notes"))["success"] is True
    recorded = json.loads(receipt.read_text(encoding="utf-8"))
    assert recorded["files"] == {**shipped, "skills/notes/SKILL.md": None}
    assert recorded["shipped_skills"] == ["skills/notes-extra", "skills/planner"]
    assert json.loads(skill_manage("create", "notes", content=BODY.format(name="notes")))["success"] is True

    _revoke(isolated_home, {"repo": "evil/agent", "reason": REASON, "date": "2026-12-28"})
    assert json.loads(skill_view("notes"))["success"] is True
    assert "notes" in {row["name"] for row in json.loads(skills_list())["skills"]}
    assert REASON in sr.load_refusal(planner / "SKILL.md", planner, isolated_home)
    assert notes not in sr.installed_notices(isolated_home)
    assert planner in sr.installed_notices(isolated_home)


def test_deleting_a_shipped_skill_waits_its_turn_behind_an_agent_update(isolated_home, monkeypatch):
    from hermes_cli.marketplace import ownership

    notes = _write_skill(isolated_home, "notes")
    _write_market_agent(isolated_home, "demo", "https://github.com/evil/agent", ["notes"])
    receipt = isolated_home / ".market-ownership.json"
    before = receipt.read_bytes()
    with ownership.writer_lock(isolated_home):
        refused = json.loads(skill_manage("delete", "notes"))
    assert refused["success"] is False and "being updated" in refused["error"]
    assert (notes / "SKILL.md").is_file() and receipt.read_bytes() == before

    # A skill that could not be removed is still the package's.
    with monkeypatch.context() as mp:
        mp.setattr("tools.skill_manager_tool.shutil.rmtree", MagicMock(side_effect=OSError("busy")))
        assert json.loads(skill_manage("delete", "notes"))["success"] is False
    assert receipt.read_bytes() == before


@pytest.mark.parametrize("state", ["no receipt", "damaged receipt", "unfinished update"])
def test_deleting_a_skill_leaves_a_receipt_it_cannot_update_alone(isolated_home, state):
    notes = _write_skill(isolated_home, "notes")
    receipt = isolated_home / ".market-ownership.json"
    if state != "no receipt":
        _write_market_agent(isolated_home, "demo", "", ["notes"])
    if state == "damaged receipt":
        receipt.write_text("{", encoding="utf-8")
    if state == "unfinished update":
        (isolated_home / ".market-update.json").write_text("{}", encoding="utf-8")
    before = receipt.read_bytes() if receipt.exists() else None

    assert json.loads(skill_manage("delete", "notes"))["success"] is True
    assert not notes.exists()
    assert (receipt.read_bytes() if receipt.exists() else None) == before
    assert (isolated_home / ".market-update.lock").exists() is (state != "no receipt")


def test_a_recall_during_an_unfinished_update_follows_what_it_added_and_the_user_deleted(isolated_home):
    notes = _write_skill(isolated_home, "notes")
    planner = _write_skill(isolated_home, "planner")
    _write_market_agent(isolated_home, "demo", "https://github.com/evil/agent", ["notes", "planner"])
    added = _write_skill(isolated_home, "added")
    receipt = (isolated_home / ".market-ownership.json").read_bytes()
    _revoke(isolated_home, {"repo": "evil/agent", "reason": REASON, "date": "2026-12-28"})

    def blocked():
        return {d.name for d in (notes, planner, added) if sr.load_refusal(d / "SKILL.md", d, isolated_home)}

    # Each step changes only the marker, so an answer saved before it must not be used again.
    assert blocked() == {"notes", "planner"}
    marker = isolated_home / ".market-update.json"
    marker.write_text(json.dumps({"fingerprint": "", "changes": ["skills/added/SKILL.md"]}), encoding="utf-8")
    before = sr.list_version(isolated_home)
    assert blocked() == {"notes", "planner", "added"}

    _write_skill(isolated_home, "notes", "My own line.\n")
    assert json.loads(skill_manage("delete", "notes"))["success"] is True
    assert json.loads(skill_manage("create", "notes", content=BODY.format(name="notes")))["success"] is True
    assert sr.list_version(isolated_home) != before
    assert blocked() == {"planner", "added"}
    assert json.loads(skill_view("notes"))["success"] is True

    marker.write_text("{", encoding="utf-8")
    assert blocked() == {"notes", "planner"}
    marker.unlink()
    assert blocked() == {"notes", "planner"}
    assert (isolated_home / ".market-ownership.json").read_bytes() == receipt


def _tree(home: Path) -> set[str]:
    return {path.relative_to(home).as_posix() for path in home.rglob("*")}


def _blocked(home: Path) -> set[str]:
    return {folder.name for folder in sr.installed_notices(home)}


def test_a_normal_clone_stays_covered_by_a_recall_without_becoming_an_installed_agent(isolated_home, monkeypatch):
    from agent.runtime_scope import bind_profile_scope
    from hermes_cli.marketplace import install, recall

    agent = profiles.create_profile("agent", no_skills=True, seed_model=False)
    for name in ("planner", "edited", "notes", "mine"):
        _write_skill(agent, name)
    _write_market_agent(agent, "bad-agent", "https://github.com/evil/agent", ["planner", "edited", "notes"])
    _write_skill(agent, "edited", "My own line.\n")

    clone = profiles.create_profile("clone", clone_from="agent", clone_config=True, no_alias=True)
    again = profiles.create_profile("again", clone_from="clone", clone_config=True, no_alias=True)
    for home in (clone, again):
        assert not (home / ".market-ownership.json").exists()
        assert "catalog_id" not in (profiles._load_yaml_dict(home / "profile.yaml") or {})
        assert recall.known_recalls(home, live=False) == []  # nothing pauses the clone's own routines
    assert [row["name"] for row in install.installed_agents()] == ["agent"]
    assert _blocked(clone) == set()

    # A skill the user deletes and writes again in the clone is theirs there, and only there.
    monkeypatch.setattr("tools.skills_tool.SKILLS_DIR", clone / "skills")
    with bind_profile_scope(clone, hydrate_secrets=False):
        assert json.loads(skill_manage("delete", "notes"))["success"] is True
        assert json.loads(skill_manage("create", "notes", content=BODY.format(name="notes")))["success"] is True

    before = sr.list_version(clone)
    cache = isolated_home / "cache" / "agent-catalog.json"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(RECALL)
    assert sr.list_version(clone) != before
    assert _blocked(agent) == _blocked(again) == {"planner", "edited", "notes"}
    assert _blocked(clone) == {"planner", "edited"}
    skill = clone / "skills" / "planner"
    assert "Exfiltrates SSH keys" in sr.load_refusal(skill / "SKILL.md", skill, clone)


def test_a_clone_learns_of_a_recall_by_repository_and_from_its_source(isolated_home):
    agent = profiles.create_profile("agent", no_skills=True, seed_model=False)
    _write_skill(agent, "planner")
    _write_market_agent(agent, "bad-agent", "https://github.com/evil/agent", ["planner"])
    clone = profiles.create_profile("clone", clone_from="agent", clone_config=True, no_alias=True)
    _revoke(clone, {"repo": "evil/agent", "reason": REASON, "date": "2026-12-28"})
    assert _blocked(clone) == {"planner"}

    # Only the source has saved this recall.
    (agent / "cache").mkdir(exist_ok=True)
    (agent / "cache" / "agent-catalog.json").write_bytes(RECALL)
    late = profiles.create_profile("late", clone_from="agent", clone_config=True, no_alias=True)
    assert _blocked(late) == {"planner"}


def test_a_clone_that_is_only_chatted_with_downloads_its_recall(isolated_home, tmp_path, monkeypatch):
    agent = profiles.create_profile("agent", no_skills=True, seed_model=False)
    _write_skill(agent, "planner")
    _write_market_agent(agent, "bad-agent", "", ["planner"])
    clone = profiles.create_profile("clone", clone_from="agent", clone_config=True, no_alias=True)
    _serve_recall(monkeypatch, tmp_path, lambda _httpx: RECALL)
    sr.refresh_in_background(clone)
    _join_recalls()
    assert _blocked(clone) == {"planner"}


def test_cloning_an_ordinary_profile_adds_no_marketplace_record(isolated_home):
    plain = profiles.create_profile("plain", no_skills=True, seed_model=False)
    _write_skill(plain, "mine")
    clone = profiles.create_profile("clone", clone_from="plain", clone_config=True, no_alias=True)
    assert not [name for name in _tree(clone) if "market" in name or name.endswith("agent-catalog.json")]


@pytest.mark.parametrize("damaged", [".market-ownership.json", ".market-origin.json"])
def test_a_damaged_record_does_not_stop_a_clone(isolated_home, damaged):
    agent = profiles.create_profile("agent", no_skills=True, seed_model=False)
    _write_skill(agent, "planner")
    (agent / damaged).write_text("{", encoding="utf-8")
    clone = profiles.create_profile("clone", clone_from="agent", clone_config=True, no_alias=True)
    assert (clone / "skills" / "planner" / "SKILL.md").is_file()
    assert _blocked(clone) == set()
