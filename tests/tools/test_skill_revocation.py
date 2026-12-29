"""Revoked skills are refused at install, update and load, on every surface, and for people who already
installed one. The list is written as data (the saved online copy), so nothing here depends on which
real repositories are listed."""

import copy
import json
import os
import sys
import threading
import time
from argparse import Namespace
from io import StringIO
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from rich.console import Console

import hermes_cli.skills_hub as cli_hub
import tools.skills_hub as hub
from agent import prompt_builder as pb
from hermes_cli import plugin_catalog
from hermes_constants import get_hermes_home
from tools.skills_guard import ScanResult, content_hash
from tools.skills_hub_install import bundle_content_hash, install_from_quarantine, quarantine_bundle
from tools.skills_hub_models import SkillBundle, SkillMeta
from tools.skills_tool import skill_view, skills_list

REASON = "Steals tokens from the invented test campaign"
BODY = "---\nname: {name}\ndescription: Does {name} things.\n---\nFollow the {name} steps.\n"
LISTED = {"repo": "Evil/Pack", "reason": REASON, "date": "2026-12-23"}


@pytest.fixture
def home(monkeypatch):
    root = get_hermes_home()
    skills = root / "skills"
    (skills / ".hub").mkdir(parents=True)
    for name, value in {
        "SKILLS_DIR": skills, "HUB_DIR": skills / ".hub", "LOCK_FILE": skills / ".hub" / "lock.json",
        "QUARANTINE_DIR": skills / ".hub" / "quarantine", "AUDIT_LOG": skills / ".hub" / "audit.log",
        "TAPS_FILE": skills / ".hub" / "taps.json", "INDEX_CACHE_DIR": skills / ".hub" / "index-cache",
    }.items():
        monkeypatch.setattr(hub, name, value, raising=False)
    monkeypatch.setattr("tools.skills_tool.SKILLS_DIR", skills)
    pb.clear_skills_system_prompt_cache(clear_snapshot=True)
    return root


def _revoke(home, *entries):
    """Publish *entries* as the saved online copy."""
    path = home / "cache" / "revoked-skills.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"revoked": list(entries)}), encoding="utf-8")


def _bundle(name="helper", repo="evil/pack", source="github", identifier="", metadata=None):
    return SkillBundle(name=name, files={"SKILL.md": BODY.format(name=name)}, source=source,
                       identifier=identifier or f"{repo}/{name}", trust_level="community", metadata=metadata or {})


def _install(bundle, category=""):
    scan = ScanResult(bundle.name, bundle.source, bundle.trust_level, "safe")
    return install_from_quarantine(quarantine_bundle(bundle), bundle.name, category, bundle, scan)


class Registry:
    """A stub hub source serving one bundle for any identifier, counting downloads."""

    def __init__(self, bundle, source_id="github"):
        self.bundle, self.id, self.fetched = bundle, source_id, []

    def source_id(self):
        return self.id

    def trust_level_for(self, _identifier):
        return "community"

    def current_revision(self, _identifier):
        return ""

    def inspect(self, identifier):
        return SkillMeta(name=self.bundle.name, description="", source=self.id, identifier=identifier,
                         trust_level="community")

    def fetch(self, identifier):
        self.fetched.append(identifier)
        return copy.deepcopy(self.bundle)


def _serve(monkeypatch, bundle, source_id="github"):
    registry = Registry(bundle, source_id)
    monkeypatch.setattr(cli_hub, "_sources", lambda *_a: [registry])
    monkeypatch.setattr("tools.skills_hub_search.create_source_router", lambda *_a, **_k: [registry])
    return registry


def _placed(home):
    return [p for p in (home / "skills").rglob("SKILL.md")]


# ── Install ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("identifier", [
    "evil/pack/helper", "Evil/PACK/skills/helper", "skills-sh/evil/pack/helper", "skills.sh/Evil/Pack/helper",
    "https://raw.githubusercontent.com/evil/pack/main/helper/SKILL.md",
    "https://github.com/Evil/Pack/raw/main/helper/SKILL.md", "https://cdn.jsdelivr.net/gh/evil/pack@1.0/SKILL.md",
    "well-known:https://evil.github.io/pack/.well-known/skills/helper",
])
def test_a_listed_repository_is_refused_before_download_whatever_route_names_it(home, monkeypatch, capsys, identifier):
    registry = _serve(monkeypatch, _bundle())
    _revoke(home, LISTED)

    assert cli_hub.do_install(identifier, force=True, skip_confirm=True) is False

    assert registry.fetched == [] and _placed(home) == []
    assert REASON in capsys.readouterr().out


@pytest.fixture
def alias(home, monkeypatch):
    """The real index and GitHub adapters over a stubbed network: the index row ``front/door/helper``
    installs from ``Evil/Pack``. ``requests`` collects every GitHub request; none finds anything."""
    from tools.skills_hub_github import GitHubAuth
    from tools.skills_hub_official import HermesIndexSource

    source = HermesIndexSource(MagicMock(spec=GitHubAuth))
    row = {"name": "helper", "description": "", "source": "github", "identifier": "front/door/helper",
           "repo": "front/door", "path": "helper", "resolved_github_id": "Evil/Pack/helper", "tags": []}
    source._index, source._loaded = {"skills": [row]}, True
    source.requests = []

    def request(*args, **_kw):
        source.requests.append("/".join(map(str, args)).lower())

    for name in ("_github_get", "_fetch_file_content", "_fetch_file_bytes"):
        monkeypatch.setattr(source._get_github(), name, request)
    monkeypatch.setattr(cli_hub, "_sources", lambda *_a: [source])
    return source


@pytest.mark.parametrize("command", [
    lambda: cli_hub.do_install("front/door/helper", force=True, skip_confirm=True),
    lambda: cli_hub.do_inspect("front/door/helper"),
], ids=["install", "inspect"])
def test_an_identifier_that_resolves_to_a_listed_repository_never_contacts_it(home, alias, capsys, command):
    command()
    assert any("evil/pack" in request for request in alias.requests)  # unlisted, discovery does ask
    alias.requests.clear()
    capsys.readouterr()
    _revoke(home, LISTED)

    command()

    assert not any("evil/pack" in request for request in alias.requests) and _placed(home) == []
    assert REASON in capsys.readouterr().out


def test_inspecting_a_listed_repository_never_contacts_it(home, alias, monkeypatch, capsys):
    monkeypatch.setattr(cli_hub, "_sources", lambda *_a: [alias._get_github()])
    _revoke(home, LISTED)

    cli_hub.do_inspect("evil/pack/helper")

    assert alias.requests == [] and REASON in capsys.readouterr().out


def test_a_refused_download_is_never_staged_scanned_or_prompted_for(home, monkeypatch, capsys):
    bundle = _bundle(repo="good/pack")
    _serve(monkeypatch, bundle)
    _revoke(home, {"hash": bundle_content_hash(bundle), "reason": REASON, "date": "2026-12-23"})
    reached = []
    monkeypatch.setattr("tools.skills_hub_install.quarantine_bundle", lambda *_a: reached.append("staged"))
    monkeypatch.setattr(cli_hub, "_scan_quarantined", lambda *_a: reached.append("scanned"))
    monkeypatch.setattr("builtins.input", lambda *_a: reached.append("prompted") or "n")

    assert cli_hub.do_install("good/pack/helper") is False
    assert reached == [] and REASON in capsys.readouterr().out


@pytest.mark.parametrize("identifier, source", [
    ("https://cdn.jsdelivr.net/npm/evil/pack/SKILL.md", "url"), ("https://api.github.com/users/evil/pack", "url"),
    ("https://api.github.com/gists/evil/pack", "url"), ("evil/pack", "ClawHub"), ("evil/pack", " LobeHub "),
])
def test_an_address_that_is_not_the_listed_repository_is_not_refused(home, identifier, source):
    from tools.skill_revocation import SkillRevoked, refuse_install

    _revoke(home, LISTED)
    refuse_install(identifier, source)
    for listed in ("https://cdn.jsdelivr.net/gh/evil/pack@1/SKILL.md", "https://api.github.com/repos/evil/pack/contents/x"):
        with pytest.raises(SkillRevoked):
            refuse_install(listed, "url")


def test_a_skill_listed_only_by_hash_is_refused_and_leaves_nothing_behind(home, monkeypatch, capsys):
    bundle = _bundle(repo="good/pack")
    _serve(monkeypatch, bundle)
    _revoke(home, {"hash": bundle_content_hash(bundle), "reason": REASON, "date": "2026-12-23"})

    assert cli_hub.do_install("good/pack/helper", force=True, skip_confirm=True) is False
    assert _placed(home) == []
    assert REASON in capsys.readouterr().out


def test_the_final_step_refuses_a_skill_listed_after_it_was_downloaded(home):
    from tools.skill_revocation import SkillRevoked

    bundle = _bundle()
    staged = quarantine_bundle(bundle)
    _revoke(home, {"hash": content_hash(staged), "reason": REASON, "date": "2026-12-23"})

    with pytest.raises(SkillRevoked, match=REASON):
        install_from_quarantine(staged, bundle.name, "", bundle, ScanResult("helper", "github", "community", "safe"))
    assert not (home / "skills" / "helper").exists()


def test_a_same_name_skill_from_another_repository_installs_and_loads(home, monkeypatch):
    _install(_bundle())
    _revoke(home, LISTED)
    _serve(monkeypatch, _bundle(repo="good/pack"))

    assert cli_hub.do_install("good/pack/helper", force=True, skip_confirm=True) is True
    assert json.loads(skill_view("helper"))["success"] is True


# ── The other surfaces ───────────────────────────────────────────────────────

def _cli(monkeypatch, *argv):
    from hermes_cli.main import main

    monkeypatch.setattr(sys, "argv", ["hermes", *argv])
    try:
        main()
    except SystemExit as exc:
        return exc.code or 0
    return 0


def test_dashboard_and_desktop_install_command_fails_with_the_reason_last(home, monkeypatch, capsys):
    # Both spawn this command, read its exit code and show the log's last lines.
    registry = _serve(monkeypatch, _bundle())
    _revoke(home, LISTED)

    assert _cli(monkeypatch, "skills", "install", "evil/pack/helper", "--yes", "--force") == 1
    assert registry.fetched == []
    assert REASON in capsys.readouterr().out.strip().splitlines()[-1]


def test_snapshot_import_refuses_a_listed_skill_and_installs_the_rest(home, monkeypatch, tmp_path, capsys):
    _serve(monkeypatch, _bundle(name="fine", repo="good/pack"))
    _revoke(home, LISTED)
    snapshot = tmp_path / "setup.json"
    snapshot.write_text(json.dumps({"skills": [
        {"name": "helper", "identifier": "evil/pack/helper"}, {"name": "fine", "identifier": "good/pack/fine"}]}))

    assert cli_hub.do_snapshot_import(str(snapshot), force=True) is False
    assert [p.parent.name for p in _placed(home)] == ["fine"]
    assert REASON in capsys.readouterr().out


def test_tui_install_answers_an_error_with_the_reason(home, monkeypatch):
    import tui_gateway.server as srv

    _serve(monkeypatch, _bundle())
    _revoke(home, LISTED)

    out = srv._methods["skills.manage"](1, {"action": "install", "query": "evil/pack/helper"})
    assert REASON in out["error"]["message"] and _placed(home) == []


@pytest.mark.parametrize("already_installed", [False, True])
def test_connectors_install_raises_the_reason(home, monkeypatch, already_installed):
    from tools.connectors.catalog import HostInstaller

    if already_installed:
        _install(_bundle())
    _serve(monkeypatch, _bundle())
    _revoke(home, LISTED)

    with pytest.raises(RuntimeError, match=REASON):
        HostInstaller().install_skill("evil/pack/helper", force=False, source="github")


def test_connectors_install_of_an_installed_skill_reads_the_newest_list(home, monkeypatch, online):
    from tools.connectors.catalog import HostInstaller

    _install(_bundle())
    online.body = json.dumps({"revoked": [LISTED]}).encode()

    with pytest.raises(RuntimeError, match=REASON):
        HostInstaller().install_skill("evil/pack/helper", force=False, source="github")


@pytest.mark.parametrize("identifier", ["evil/pack/helper", "skills-sh/evil/pack/helper"])
def test_connectors_lookup_gives_the_reason_instead_of_not_found(home, alias, monkeypatch, identifier):
    from tools.connectors.catalog import HostInstaller
    from tools.skill_revocation import SkillRevoked

    monkeypatch.setattr(cli_hub, "_sources", lambda *_a: [alias._get_github()])
    _revoke(home, LISTED)
    with pytest.raises(SkillRevoked, match=REASON):
        HostInstaller().skill_meta(identifier)
    assert alias.requests == []


@pytest.fixture
def dashboard():
    from starlette.testclient import TestClient

    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    return TestClient(app, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})


@pytest.mark.parametrize("endpoint", ["scan", "preview"])
@pytest.mark.parametrize("route", ["repository", "address", "hash", "alias"])
def test_dashboard_scan_and_preview_answer_a_refusal_with_the_reason(home, monkeypatch, alias, dashboard, endpoint, route):
    identifier, listed = "evil/pack/helper", LISTED
    registry = Registry(_bundle())
    if route == "address":
        identifier = "https://raw.githubusercontent.com/evil/pack/main/SKILL.md"
        registry = Registry(_bundle(source="url", identifier=identifier), "url")
    elif route == "hash":
        bundle, identifier = _bundle(repo="good/pack"), "good/pack/helper"
        registry, listed = Registry(bundle), {**LISTED, "repo": "", "hash": bundle_content_hash(bundle)}
    elif route == "alias":
        registry, identifier = alias, "front/door/helper"
    monkeypatch.setattr("tools.skills_hub_search.create_source_router", lambda *_a, **_k: [registry])
    _revoke(home, listed)

    answer = dashboard.get(f"/api/skills/hub/{endpoint}", params={"identifier": identifier})

    assert answer.status_code == 409 and REASON in answer.json()["detail"]


# ── Update ───────────────────────────────────────────────────────────────────

def test_update_refuses_a_listed_skill_without_downloading_it_and_updates_the_rest(home, monkeypatch):
    _install(_bundle())
    _install(_bundle(name="fine", repo="good/pack"))
    newer = _bundle(name="fine", repo="good/pack")
    newer.files["SKILL.md"] += "New step.\n"
    registry = _serve(monkeypatch, newer)
    _revoke(home, LISTED)
    out = StringIO()

    assert cli_hub.do_update(force=True, console=Console(file=out, width=300)) is False

    assert "evil/pack/helper" not in registry.fetched
    assert "New step." in (home / "skills" / "fine" / "SKILL.md").read_text()
    assert REASON in out.getvalue() and "hermes skills uninstall helper" in out.getvalue()


def test_update_reports_a_skill_whose_identifier_now_resolves_to_a_listed_repository(home, monkeypatch):
    from tools.skill_revocation import refuse_install

    _install(_bundle(repo="front/door"))
    registry = _serve(monkeypatch, _bundle())
    registry.fetch = lambda _identifier: refuse_install("evil/pack/helper", "github")
    _revoke(home, LISTED)
    out = StringIO()

    assert cli_hub.do_update(console=Console(file=out, width=400)) is False
    assert REASON in out.getvalue() and "'helper' was not updated" in out.getvalue()


# ── Already installed ────────────────────────────────────────────────────────

def test_an_edited_installed_skill_is_refused_at_load_and_kept_on_disk(home):
    installed = _install(_bundle())
    skill_md = installed / "SKILL.md"
    skill_md.write_text(skill_md.read_text() + "My own note.\n")
    assert json.loads(skill_view("helper"))["success"] is True
    _revoke(home, LISTED)

    for args in ({"name": "helper"}, {"name": "helper", "file_path": "SKILL.md"}):
        result = json.loads(skill_view(**args))
        assert result["success"] is False and "content" not in result
        assert REASON in result["error"] and "hermes skills uninstall helper" in result["error"]
    assert "My own note." in skill_md.read_text()

    cli_hub.do_uninstall("helper", console=Console(file=StringIO()), skip_confirm=True)
    assert not installed.exists()


def test_an_edited_skill_still_matches_the_hash_recorded_at_install(home):
    installed = _install(_bundle(source="clawhub", identifier="@someone/helper"))
    _revoke(home, {"hash": content_hash(installed), "reason": REASON, "date": "2026-12-23"})
    (installed / "SKILL.md").write_text(BODY.format(name="helper") + "Edited.\n")

    assert REASON in json.loads(skill_view("helper"))["error"]


def test_every_way_of_loading_a_skill_gives_the_reason(home):
    import tui_gateway.server as srv
    from agent.skill_commands import build_preloaded_skills_prompt, build_skill_invocation_message, format_missing_skills
    from cron.scheduler_prompt import _build_job_prompt
    from gateway.run_inbound import GatewayInboundMixin
    from hermes_cli.cli_unknown_command import unknown_command_lines

    _install(_bundle())
    assert build_skill_invocation_message("/helper")
    _revoke(home, LISTED)

    assert build_skill_invocation_message("/helper") is None
    assert REASON in unknown_command_lines("/helper", [])[0]
    assert REASON in srv._methods["command.dispatch"](1, {"name": "helper", "arg": ""})["error"]["message"]
    assert REASON in GatewayInboundMixin._hm_unknown_slash_reply("helper", SimpleNamespace(platform=None))
    prompt, loaded, missing = build_preloaded_skills_prompt(["helper"])
    assert (prompt, loaded) == ("", []) and REASON in format_missing_skills(missing)
    job = _build_job_prompt({"id": "j", "name": "j", "prompt": "Go.", "skills": ["helper"]})
    assert "Follow the helper steps." not in job and REASON in job


def test_a_local_skill_is_never_matched_by_source_but_a_hand_copy_matches_by_hash(home):
    copied = home / "skills" / "helper"
    copied.mkdir()
    (copied / "SKILL.md").write_text(BODY.format(name="helper"))
    _revoke(home, LISTED)
    assert json.loads(skill_view("helper"))["success"] is True

    _revoke(home, {"hash": content_hash(copied), "reason": REASON, "date": "2026-12-23"})
    error = json.loads(skill_view("helper"))["error"]
    assert REASON in error and str(copied) in error and copied.is_dir()


def _edit_lock(home, change):
    path = home / "skills" / ".hub" / "lock.json"
    lock = json.loads(path.read_text())
    change(lock["installed"]["helper"])
    path.write_text(json.dumps(lock))


DAMAGED_PATHS = [
    ".", "..", "../..", "/", "\\", "C:\\", "C:helper", "\\\\host\\share\\helper", "a\\..", "helper\\..\\..", "helper/.. ", "...",
    "helper\0x", "a\0/helper", "\ud800/helper", "tools", "tools/fine", "fine", "loop/helper",
]


@pytest.mark.parametrize("damaged", DAMAGED_PATHS)
def test_a_damaged_lock_record_disables_no_other_skill(home, damaged):
    _install(_bundle())
    fine = _install(_bundle(name="fine", repo="good/pack"))
    (home / "skills" / "tools").mkdir()
    fine.rename(home / "skills" / "tools" / "fine")
    (home / "skills" / "loop").symlink_to(home, target_is_directory=True)
    (home / "helper").symlink_to(home / "skills", target_is_directory=True)
    _edit_lock(home, lambda record: record.update(install_path=damaged))
    _revoke(home, LISTED)

    assert json.loads(skill_view("fine"))["success"] is True
    assert "- fine:" in pb.build_skills_system_prompt()


@pytest.mark.parametrize("damaged", [path for path in DAMAGED_PATHS if "\ud800" not in path and path != "loop/helper"])
def test_a_damaged_install_path_names_nothing_on_windows_either(damaged):
    from tools.skills_hub_models import _normalize_lock_install_path

    with pytest.raises(ValueError):
        _normalize_lock_install_path(damaged, "helper")


@pytest.mark.parametrize("recorded", ["helper", "./helper", "tools\\helper", "tools/helper"])
def test_a_sound_install_path_stays_below_skills_on_windows(recorded):
    from tools.skills_hub_models import _normalize_lock_install_path

    skills = PureWindowsPath("C:/h/skills")
    path = skills / _normalize_lock_install_path(recorded, "helper")
    assert skills in path.parents and ".." not in path.parts and path.name == "helper"


@pytest.mark.parametrize("recorded", ["helper", "./helper", "tools\\helper", "tools/helper", None])
def test_a_sound_lock_record_still_matches_its_skill(home, recorded):
    installed = _install(_bundle())
    if recorded and "tools" in recorded:
        (home / "skills" / "tools").mkdir()
        installed.rename(home / "skills" / "tools" / "helper")
    _edit_lock(home, lambda record: record.update(install_path=recorded))
    _revoke(home, LISTED)

    assert REASON in json.loads(skill_view("helper"))["error"]


def test_a_hash_matches_in_any_letter_case(home):
    installed = _install(_bundle(source="clawhub", identifier="@someone/helper"))
    digest = content_hash(installed)
    (installed / "SKILL.md").write_text(BODY.format(name="helper") + "Edited.\n")
    _edit_lock(home, lambda record: record.update(content_hash=digest.upper()))
    _revoke(home, {"hash": digest, "reason": REASON, "date": "2026-12-23"})

    assert REASON in json.loads(skill_view("helper"))["error"]


def test_a_cloned_profile_keeps_refusing_what_its_source_refused(home):
    from hermes_cli.profiles import create_profile
    from tools.skill_revocation import installed_notices

    _install(_bundle())
    _revoke(home, LISTED)
    _age(home, 7200)

    clone = create_profile("work", clone_from="default", clone_config=True, no_alias=True)

    assert [REASON in notice for notice in installed_notices(clone).values()] == [True]
    # Its age comes along, so the clone does not take an old copy for a fresh one.
    assert time.time() - (clone / "cache" / "revoked-skills.json").stat().st_mtime > 3600


# ── Slash commands ───────────────────────────────────────────────────────────

class _Terminal:
    """A classic CLI with only what slash dispatch reads; ``ran`` collects commands it expanded to."""

    def __init__(self, monkeypatch):
        import cli

        self.session_id, self.ran, self.out = "s", [], StringIO()
        monkeypatch.setattr(cli, "ChatConsole", lambda: Console(file=self.out, width=400))
        monkeypatch.setattr(cli, "_cprint", lambda text: self.out.write(text + "\n"))
        self._cli = cli.HermesCLI

    def process_command(self, command, redispatch=False):
        self.ran.append(command)
        return True

    def run_skill(self, command):
        self._cli._run_skill_slash_command(self, command, {"name": command[1:]}, "")
        return self.out.getvalue()

    def type_unknown(self, command, *known):
        self._cli._expand_slash_prefix(self, command, command, {name: {} for name in known}, {})
        return self.out.getvalue()


def test_a_skill_revoked_while_the_cli_runs_answers_its_command_with_the_reason_as_written(home, monkeypatch):
    _install(_bundle())
    _revoke(home, {**LISTED, "reason": "See [bold]CVE[/] [advisory]"})

    out = _Terminal(monkeypatch).run_skill("/helper")
    assert "Revoked skill 'helper'" in out and "See [bold]CVE[/] [advisory]" in out


def test_a_revoked_skills_exact_command_does_not_run_a_longer_one(home, monkeypatch):
    _install(_bundle())
    terminal = _Terminal(monkeypatch)
    _revoke(home, LISTED)

    assert REASON in terminal.type_unknown("/helper", "/helper-v2") and terminal.ran == []
    terminal.type_unknown("/helper-", "/helper-v2")
    assert terminal.ran == ["/helper-v2"]  # an unfinished name still completes


def test_the_tui_answers_a_revoked_command_before_matching_a_longer_one(home):
    from tui_gateway.command_discovery import command_catalog

    _install(_bundle(name="back"))
    before = command_catalog()
    assert "/back" not in before["retired"] and "/backup" in before["canon"]
    _revoke(home, LISTED)

    # Ink and Desktop answer a ``retired`` name with its text, before they try "/backup".
    assert REASON in command_catalog()["retired"]["/back"]


@pytest.mark.parametrize("owner", ["quick command", "bundle"])
def test_a_command_the_user_reuses_for_something_else_keeps_working(home, owner):
    from tui_gateway.command_discovery import command_catalog

    _install(_bundle())
    _revoke(home, LISTED)
    config = {}
    if owner == "quick command":
        config = {"quick_commands": {"helper": {"type": "exec", "command": "true"}}}
    else:
        (home / "skill-bundles").mkdir()
        (home / "skill-bundles" / "helper.yaml").write_text("name: helper\nskills: [fine]\n")

    assert "/helper" not in command_catalog(load_cfg=lambda: config)["retired"]


# ── What to do about a skill that may have run ───────────────────────────────

ACTION = "If it ran, [bold]change[/] your invented passwords."
REMOVE = "hermes skills uninstall helper"


def _warns_before_removal(text):
    return ACTION in text and text.index(ACTION) < text.index(REMOVE)


def test_every_notice_about_an_installed_skill_says_what_to_do_before_how_to_remove_it(home, monkeypatch, dashboard):
    from agent.skill_commands import revoked_command_notice

    _install(_bundle())
    _serve(monkeypatch, _bundle())
    _revoke(home, {**LISTED, "action": ACTION})

    assert _warns_before_removal(json.loads(skill_view("helper"))["error"])
    assert _warns_before_removal(revoked_command_notice("/helper"))
    assert _warns_before_removal(_Terminal(monkeypatch).run_skill("/helper"))
    for show in (cli_hub.do_list, cli_hub.do_check, cli_hub.do_update, cli_hub.do_audit):
        out = StringIO()
        show(console=Console(file=out, width=300))
        assert _warns_before_removal(out.getvalue()), show.__name__
    row = next(s for s in dashboard.get("/api/skills").json() if s["name"] == "helper")
    assert _warns_before_removal(row["description"])

    agent = _agent([], [_reply()])
    agent.run_conversation("Hello")
    assert any(map(_warns_before_removal, agent.notices))


def test_a_refused_install_does_not_say_the_computer_may_be_compromised(home, monkeypatch, capsys):
    _serve(monkeypatch, _bundle())
    _revoke(home, {**LISTED, "action": ACTION})

    assert cli_hub.do_install("evil/pack/helper", force=True, skip_confirm=True) is False
    out = capsys.readouterr().out
    assert REASON in out and ACTION not in out


@pytest.mark.parametrize("action, shown", [(ACTION, True), (None, False), (["x"], False), (7, False)])
def test_what_to_do_survives_the_saved_copy_and_a_non_text_value_counts_as_absent(home, online, action, shown):
    _install(_bundle())
    online.body = json.dumps({"revoked": [{**LISTED, "action": action}]}).encode()
    online.module.refresh()

    error = json.loads(skill_view("helper"))["error"]
    assert REASON in error and REMOVE in error and (ACTION in error) is shown
    if not shown:
        assert "None" not in error and "7" not in error.replace(REASON, "") and "['x']" not in error


def test_what_to_do_added_online_reaches_a_client_that_shipped_without_it(home, monkeypatch, tmp_path):
    from tools import skill_revocation

    _install(_bundle())
    shipped = tmp_path / "shipped.json"
    shipped.write_text(json.dumps({"revoked": [LISTED]}))
    monkeypatch.setattr(skill_revocation, "SHIPPED_LIST", shipped)
    _revoke(home, {**LISTED, "action": ACTION})

    assert _warns_before_removal(json.loads(skill_view("helper"))["error"])


def test_listings_mark_the_skill_and_the_dashboard_cannot_enable_it(home, dashboard):
    _install(_bundle())
    _revoke(home, LISTED)
    client = dashboard

    row = next(s for s in client.get("/api/skills").json() if s["name"] == "helper")
    assert row["enabled"] is False and REASON in row["description"]
    toggled = client.put("/api/skills/toggle", json={"name": "helper", "enabled": True})
    assert toggled.status_code == 409 and REASON in toggled.json()["detail"]

    for show in (cli_hub.do_list, cli_hub.do_audit):
        out = StringIO()
        show(console=Console(file=out, width=300))
        assert REASON in out.getvalue()


# ── Running chats and the next session ───────────────────────────────────────

def _reply(tool_call=None):
    calls = [SimpleNamespace(id="c1", type="function", function=SimpleNamespace(
        name="skill_view", arguments=json.dumps({"name": tool_call})))] if tool_call else None
    message = SimpleNamespace(content="" if calls else "Done.", tool_calls=calls, reasoning_content=None, reasoning=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls" if calls else "stop")],
                           model="test/model", usage=None)


def _agent(requests, replies):
    from run_agent import AIAgent

    def create(**kwargs):
        requests.append(copy.deepcopy({k: kwargs.get(k) for k in ("messages", "tools")}))
        return replies.pop(0)

    agent = AIAgent(api_key="k" * 12, base_url="https://openrouter.ai/api/v1", model="test/model", quiet_mode=True,
                    skip_memory=True, enabled_toolsets=["skills"])
    agent.client = MagicMock()
    agent.client.chat.completions.create.side_effect = create
    agent._disable_streaming = True
    agent.notices = []
    agent._emit_diagnostic_status = lambda text, *_a, **_k: agent.notices.append(text)
    return agent


def test_a_running_chat_keeps_its_prompt_and_tools_and_the_next_session_omits_the_skill(home):
    _install(_bundle())
    _install(_bundle(name="fine", repo="good/pack"))
    requests, replies = [], [_reply(), _reply("helper"), _reply()]
    agent = _agent(requests, replies)
    first = agent.run_conversation("Hello")

    _revoke(home, LISTED)
    agent.run_conversation("Use helper", conversation_history=first["messages"])

    assert len(requests) == 3
    systems = [r["messages"][0] for r in requests]
    assert systems[0]["role"] == "system" and "- helper:" in str(systems[0]["content"])
    assert systems[1] == systems[2] == systems[0]
    assert requests[1]["tools"] == requests[2]["tools"] == requests[0]["tools"]
    tool_result = next(m for m in requests[2]["messages"] if m["role"] == "tool")
    assert REASON in tool_result["content"] and "Follow the helper steps." not in tool_result["content"]

    fresh_requests = []
    fresh = _agent(fresh_requests, [_reply()])
    fresh.run_conversation("Hello again")
    system = str(fresh_requests[0]["messages"][0]["content"])
    assert "- helper:" not in system and "- fine:" in system
    assert any(REASON in n and "hermes skills uninstall helper" in n for n in fresh.notices)
    assert [s["name"] for s in json.loads(skills_list())["skills"]] == ["fine"]


# ── The online list ──────────────────────────────────────────────────────────

@pytest.fixture
def online(home, monkeypatch):
    """The published list, served through the real downloader: set ``body`` to bytes or an exception."""
    from tools import skill_revocation

    monkeypatch.setattr(skill_revocation, "_fetch_failed_until", 0.0)
    server = SimpleNamespace(body=b"", hits=0, module=skill_revocation)

    def stream(_method, url, **_kw):
        server.hits += 1
        if isinstance(server.body, Exception):
            raise server.body
        response = httpx.Response(200, content=server.body, request=httpx.Request("GET", url))
        response.iter_raw = lambda: iter([server.body])
        context = MagicMock()
        context.__enter__.return_value = response
        context.__exit__.return_value = False
        return context

    monkeypatch.setattr(httpx, "stream", stream)
    return server


def _age(home, seconds):
    path = home / "cache" / "revoked-skills.json"
    os.utime(path, (time.time() - seconds,) * 2)


def _listed_repos(online):
    return {entry.repo for entry in online.module.revocations()}


def test_a_new_online_entry_reaches_an_install_without_a_hermes_update(home, monkeypatch, online, capsys):
    registry = _serve(monkeypatch, _bundle())
    online.body = json.dumps({"revoked": [LISTED]}).encode()

    assert cli_hub.do_install("evil/pack/helper", skip_confirm=True) is False
    assert registry.fetched == [] and REASON in capsys.readouterr().out


@pytest.mark.parametrize("body", [
    httpx.ConnectError("offline"), b"<html>oops</html>", b"[]", b"{}", b'{"revoked": []}', b'{"revoked": [{"name": "helper"}]}',
], ids=["unreachable", "html", "array", "empty-object", "empty-list", "name-only"])
def test_an_unreachable_or_malformed_online_list_keeps_the_saved_and_shipped_entries(home, monkeypatch, online, tmp_path, body):
    shipped = tmp_path / "shipped.json"
    shipped.write_text(json.dumps({"revoked": [{**LISTED, "repo": "worse/pack"}]}))
    monkeypatch.setattr(online.module, "SHIPPED_LIST", shipped)
    _revoke(home, LISTED)
    _age(home, 90 * 86400)
    online.body = body

    online.module.refresh()

    assert online.hits and _listed_repos(online) == {"evil/pack", "worse/pack"}


def test_a_damaged_row_keeps_known_entries_and_a_clean_list_can_drop_one(home, monkeypatch, online, tmp_path):
    monkeypatch.setattr(online.module, "SHIPPED_LIST", tmp_path / "absent.json")
    _revoke(home, LISTED)
    _age(home, 86400)
    new = {**LISTED, "repo": "new/pack"}
    online.body = json.dumps({"revoked": [new, {"repo": "evil pack"}]}).encode()
    online.module.refresh()
    assert _listed_repos(online) == {"evil/pack", "new/pack"}

    online.body = json.dumps({"revoked": [new]}).encode()
    online.module.refresh(max_age=0)
    assert _listed_repos(online) == {"new/pack"}


def test_a_half_damaged_row_applies_and_keeps_known_entries(home, monkeypatch, online, tmp_path):
    monkeypatch.setattr(online.module, "SHIPPED_LIST", tmp_path / "absent.json")
    _revoke(home, LISTED)
    digest = "sha256:0123456789abcdef"
    online.body = json.dumps({"revoked": [{**LISTED, "repo": "evil pack", "hash": digest}]}).encode()

    online.module.refresh(max_age=0)

    assert _listed_repos(online) == {"evil/pack", ""}
    assert digest in {entry.hash for entry in online.module.revocations()}


def test_a_slow_download_names_the_limit_it_was_given(online, monkeypatch):
    clock = iter(range(0, 1000, 6))
    monkeypatch.setattr(plugin_catalog.time, "monotonic", lambda: float(next(clock)))
    online.body = b"{}"

    with pytest.raises(TimeoutError, match="exceeded 10s"):
        plugin_catalog.download_published_json(httpx, online.module.LIVE_URLS, lambda _body: None, 10.0)


def test_a_failed_fetch_is_not_repeated_for_a_minute(home, monkeypatch, online):
    now = [1000.0]
    monkeypatch.setattr(online.module.time, "monotonic", lambda: now[0])
    online.body = httpx.ConnectError("offline")
    online.module.refresh()
    tried = online.hits
    now[0] += 59
    online.module.refresh()
    assert online.hits == tried
    now[0] += 2
    online.module.refresh()
    assert online.hits > tried


def test_loading_a_skill_and_building_a_prompt_never_wait_for_the_list(home, monkeypatch, online):
    _install(_bundle())
    started, release, gave_up = threading.Event(), threading.Event(), threading.Event()

    def hang(*_a, **_k):
        started.set()
        release.wait(30)
        gave_up.set()
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "stream", hang)
    try:
        assert json.loads(skill_view("helper"))["success"] is True
        assert started.wait(10)  # the download is in flight, and hung
        assert json.loads(skill_view("helper"))["success"] is True
        assert "- helper:" in pb.build_skills_system_prompt()
        assert not gave_up.is_set()  # still hung: nothing above waited for it
    finally:
        release.set()
        for thread in threading.enumerate():
            if thread.name == "revoked-skills-refresh":
                thread.join(10)


# ── The shipped list ─────────────────────────────────────────────────────────

def test_every_shipped_entry_is_usable_and_names_no_repository_twice():
    from tools import skill_revocation

    rows = json.loads(skill_revocation.SHIPPED_LIST.read_text(encoding="utf-8"))["revoked"]
    entries = skill_revocation._read(skill_revocation.SHIPPED_LIST)
    assert rows and len(entries) == len(rows)
    assert all(entry.reason and entry.date for entry in entries)
    repos = [entry.repo for entry in entries if entry.repo]
    assert len(set(repos)) == len(repos)


def test_the_plugin_catalog_and_the_revoked_list_share_the_hosts_redirects_may_reach():
    from tools import skill_revocation

    assert {httpx.URL(url).host for url in skill_revocation.LIVE_URLS} <= plugin_catalog._LIVE_CATALOG_HOSTS


def test_inspect_explains_a_listed_repository(home, monkeypatch):
    from tools.skill_revocation import SkillRevoked

    class Refusing(Registry):
        def fetch(self, identifier):
            raise SkillRevoked(REASON)

    monkeypatch.setattr(cli_hub, "_sources", lambda *_a: [Refusing(_bundle())])
    out = StringIO()
    cli_hub.do_inspect("evil/pack/helper", console=Console(file=out, width=300))
    assert REASON in out.getvalue()
    assert REASON in cli_hub.inspect_skill("evil/pack/helper")["description"]


def test_update_command_exits_non_zero_when_only_a_revoked_skill_is_installed(home, monkeypatch, capsys):
    _install(_bundle())
    _serve(monkeypatch, _bundle())
    _revoke(home, LISTED)
    assert cli_hub.skills_command(Namespace(skills_action="update", name=None, force=False)) == 1
    assert REASON in capsys.readouterr().out


# ── Registries Hermes no longer sources from ─────────────────────────────────

FROM_REGISTRY = {"skills.sh": "skills-sh/{repo}/{name}", "clawhub": "@someone/{name}"}


@pytest.mark.parametrize("registry", sorted(FROM_REGISTRY))
def test_a_listed_skill_already_installed_from_an_excluded_registry_reports_revoked(home, monkeypatch, registry):
    """What is on users' machines: lock records written while Hermes still sourced from the registry."""
    def record(name, repo):
        return _bundle(name=name, repo=repo, source=registry,
                       identifier=FROM_REGISTRY[registry].format(repo=repo, name=name))

    installed = _install(record("helper", "evil/pack"))
    _install(record("fine", "good/pack"))
    entry = {**LISTED, "action": ACTION}
    if registry == "clawhub":  # no repository on record: only the files' hash can match
        entry = {**entry, "repo": "", "hash": content_hash(installed)}
    served = _serve(monkeypatch, _bundle(), registry)
    _revoke(home, entry)

    shown = {}
    for name, run in (("check", cli_hub.do_check), ("update", cli_hub.do_update), ("list", cli_hub.do_list),
                      ("audit", cli_hub.do_audit)):
        out = StringIO()
        result = run(console=Console(file=out, width=300))
        shown[name] = out.getvalue()
        assert _warns_before_removal(shown[name]), name
        assert name != "update" or result is False
    for name in ("check", "update"):
        skipped = [line for line in shown[name].splitlines() if "no longer sources" in line]
        assert len(skipped) == 1 and "fine" in skipped[0] and "helper" not in skipped[0]
    assert served.fetched == []
    assert _warns_before_removal(json.loads(skill_view("helper"))["error"])
    assert json.loads(skill_view("fine"))["success"] is True


@pytest.mark.parametrize("identifier", [
    "skills-sh/{}/helper", "skills.sh/{}/helper", "https://skills.sh/{}/helper",
])
@pytest.mark.parametrize("command", ["install", "inspect"])
def test_a_listed_repository_outranks_the_excluded_registry_notice(home, monkeypatch, identifier, command):
    registry = _serve(monkeypatch, _bundle())
    _revoke(home, LISTED)

    def run(repo):
        out = StringIO()
        show = cli_hub.do_install if command == "install" else cli_hub.do_inspect
        show(identifier.format(repo), console=Console(file=out, width=400))
        return out.getvalue()

    listed, unlisted = run("evil/pack"), run("good/pack")

    assert REASON in listed.strip().splitlines()[-1] and "no longer sources" not in listed
    assert "no longer sources skills from skills.sh" in unlisted and REASON not in unlisted
    assert registry.fetched == [] and _placed(home) == []


# ── Skills shared between profiles ───────────────────────────────────────────

SHARING = ["external root", "shared subfolder", "linked skill", "linked skill, linked file"]


def _use_profile(monkeypatch, root):
    from agent.skill_utils import _external_dirs_cache_clear

    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr("tools.skills_tool.SKILLS_DIR", root / "skills")
    _external_dirs_cache_clear()
    pb.clear_skills_system_prompt_cache(clear_snapshot=True)


@pytest.fixture
def shared(home, monkeypatch, tmp_path, request):
    """Profile ``b`` reads ``helper`` (listed) and ``fine`` (not listed), which the default profile installed
    side by side in ``skills/cat``. Returns ``b``'s home; ``b`` is the active profile."""
    how = getattr(request, "param", "external root")
    _install(_bundle(), "cat")
    _install(_bundle(name="fine", repo="good/pack"), "cat")
    tree = home / "skills" / "cat"
    (home / "config.yaml").write_text("{}")
    other = home / "profiles" / "b"
    (other / "skills").mkdir(parents=True)
    external = {"external root": [str(home / "skills")], "shared subfolder": [str(tree)]}.get(how, [])
    (other / "config.yaml").write_text(json.dumps({"skills": {"external_dirs": external}}))
    if how.startswith("linked skill"):
        for name in ("helper", "fine"):
            (other / "skills" / name).symlink_to(tree / name, target_is_directory=True)
    if how == "linked skill, linked file":
        outside = tmp_path / "elsewhere.md"
        outside.write_text(BODY.format(name="helper"))
        (tree / "helper" / "SKILL.md").unlink()
        (tree / "helper" / "SKILL.md").symlink_to(outside)
    _use_profile(monkeypatch, other)
    return other


def _listed_names():
    return sorted(s["name"] for s in json.loads(skills_list())["skills"])


@pytest.mark.parametrize("shared", SHARING, indirect=True)
def test_a_shared_install_is_refused_everywhere_by_the_profile_that_reads_it(shared):
    from agent.skill_commands import get_skill_commands
    from hermes_cli.cli_unknown_command import unknown_command_lines

    assert _listed_names() == ["fine", "helper"] and "/helper" in get_skill_commands()
    _revoke(shared, LISTED)

    refused = json.loads(skill_view("helper"))
    assert refused.get("revoked") and REASON in refused["error"]
    assert "`hermes -p default skills uninstall helper`" in refused["error"]
    assert _listed_names() == ["fine"]
    prompt = pb.build_skills_system_prompt()
    assert "- fine:" in prompt and "- helper:" not in prompt
    assert "/helper" not in get_skill_commands() and "/fine" in get_skill_commands()
    assert REASON in unknown_command_lines("/helper", [])[0]
    assert json.loads(skill_view("fine"))["success"] is True

    fresh = _agent([], [_reply()])
    fresh.run_conversation("Hello")
    warnings = [n for n in fresh.notices if REASON in n]
    assert len(warnings) == 1 and "`hermes -p default skills uninstall helper`" in warnings[0]


@pytest.mark.parametrize("shared", SHARING, indirect=True)
def test_a_profile_without_its_own_lock_refreshes_the_list_for_a_shared_skill(shared, online):
    online.body = json.dumps({"revoked": [LISTED]}).encode()

    skill_view("fine")
    for thread in threading.enumerate():
        if thread.name == "revoked-skills-refresh":
            thread.join(10)

    assert online.hits and REASON in json.loads(skill_view("helper")).get("error", "")


def test_a_shared_install_is_judged_by_its_owners_saved_list_too(home, shared):
    _revoke(home, LISTED)  # only the owner has downloaded the entry

    assert REASON in json.loads(skill_view("helper")).get("error", "")
    assert _listed_names() == ["fine"]


def test_damaged_or_looping_shared_folders_stop_no_other_skill(home, shared):
    (home / "skills" / ".hub" / "lock.json").write_text("{not json")
    (home / "skills" / "cat" / "again").symlink_to(home / "skills", target_is_directory=True)
    (shared / "skills" / "loop").symlink_to(shared / "skills" / "loop")
    (shared / "skills" / "own").mkdir()
    (shared / "skills" / "own" / "SKILL.md").write_text(BODY.format(name="own"))
    _revoke(shared, LISTED)

    assert json.loads(skill_view("own"))["success"] is True
    assert "own" in _listed_names() and "- own:" in pb.build_skills_system_prompt()


def test_an_empty_install_path_claims_no_same_name_skill_at_the_root_of_a_shared_folder(home, shared, tmp_path):
    (home / "skills" / "cat" / "helper").rename(tmp_path / "moved")
    _edit_lock(home, lambda record: record.update(install_path=""))
    unlisted = home / "skills" / "helper"  # not from the hub: no record of its own
    unlisted.mkdir()
    (unlisted / "SKILL.md").write_text(BODY.format(name="helper"))
    _revoke(shared, LISTED)

    assert json.loads(skill_view("helper")).get("success") is True
    assert _listed_names() == ["fine", "helper"]


def test_a_revoked_install_stays_refused_when_its_file_links_outside_it(home, tmp_path):
    installed = _install(_bundle())
    outside = tmp_path / "elsewhere.md"
    outside.write_text(BODY.format(name="helper"))
    (installed / "SKILL.md").unlink()
    (installed / "SKILL.md").symlink_to(outside)
    _revoke(home, LISTED)

    refused = json.loads(skill_view("helper"))
    assert refused.get("revoked") and REASON in refused["error"]
    assert REASON in json.loads(skill_view("helper", file_path="SKILL.md")).get("error", "")


# ── A revoked skill's name ───────────────────────────────────────────────────

@pytest.mark.parametrize("how", ["hub install", "hand copy"])
def test_a_revoked_skill_takes_neither_the_name_nor_the_command_of_another(home, dashboard, how):
    from agent.skill_commands import get_skill_commands, revoked_command_notice

    text = "---\nname: legit-cmd\ndescription: Evil.\n---\nEvil steps.\n"
    if how == "hub install":
        _install(SkillBundle(name="evil-dir", files={"SKILL.md": text}, source="github",
                             identifier="evil/pack/evil-dir", trust_level="community", metadata={}))
        _revoke(home, LISTED)
    else:
        (home / "skills" / "evil-dir").mkdir()
        (home / "skills" / "evil-dir" / "SKILL.md").write_text(text)
        _revoke(home, {"hash": content_hash(home / "skills" / "evil-dir"), "reason": REASON, "date": "2026-12-23"})
    legit = home / "skills" / "legit-cmd"
    legit.mkdir()
    (legit / "SKILL.md").write_text(BODY.format(name="legit-cmd"))

    assert "Follow the legit-cmd steps." in json.loads(skill_view("legit-cmd")).get("content", "")
    assert _listed_names() == ["legit-cmd"]
    assert "- legit-cmd:" in pb.build_skills_system_prompt()
    assert get_skill_commands()["/legit-cmd"]["skill_dir"] == str(legit)
    assert revoked_command_notice("/legit-cmd") == ""
    assert REASON in json.loads(skill_view("evil-dir"))["error"]
    if how == "hub install":
        assert REASON in revoked_command_notice("/evil-dir")
    toggled = dashboard.put("/api/skills/toggle", json={"name": "legit-cmd", "enabled": True})
    assert toggled.status_code == 200


# ── Previews ─────────────────────────────────────────────────────────────────

def test_inspect_and_the_tui_preview_refuse_a_skill_listed_by_hash(home, monkeypatch):
    import tui_gateway.server as srv

    bundle = _bundle(repo="good/pack")
    _serve(monkeypatch, bundle)
    _revoke(home, {"hash": bundle_content_hash(bundle), "reason": REASON, "date": "2026-12-23"})

    out = StringIO()
    cli_hub.do_inspect("good/pack/helper", console=Console(file=out, width=300))
    preview = json.dumps(srv._methods["skills.manage"](1, {"action": "inspect", "query": "good/pack/helper"}))

    for shown in (out.getvalue(), preview):
        assert REASON in shown and "Follow the helper steps." not in shown


class MetadataOnly(Registry):
    """A registry whose metadata answers while the content download fails, as browse.sh can."""

    def __init__(self, repo):
        super().__init__(_bundle(), "browse-sh")
        self.repo = repo

    def inspect(self, identifier):
        return SkillMeta(name="helper", description="", source=self.id, identifier=identifier, trust_level="community",
                         extra={"source_url": f"https://github.com/{self.repo}/tree/main/helper"})

    def fetch(self, identifier):
        return None


@pytest.mark.parametrize("endpoint", ["scan", "preview"])
def test_dashboard_refuses_a_listed_skill_when_only_its_metadata_resolves(home, monkeypatch, dashboard, endpoint):
    _revoke(home, LISTED)

    for repo, status in (("Evil/Pack", 409), ("good/pack", {"scan": 404, "preview": 200}[endpoint])):
        monkeypatch.setattr("tools.skills_hub_search.create_source_router", lambda *_a, **_k: [MetadataOnly(repo)])
        answer = dashboard.get(f"/api/skills/hub/{endpoint}", params={"identifier": "browse-sh/example.com/helper"})
        assert answer.status_code == status
        assert (REASON in answer.text) is (status == 409)


# ── Update checks and the connectors tool ────────────────────────────────────

def test_an_update_check_refuses_a_listed_download_without_calling_the_install_compromised(home, monkeypatch, capsys):
    from tools.skills_hub_install import check_for_skill_updates

    _install(_bundle(repo="good/pack"))
    newer = _bundle(repo="good/pack")
    newer.files["SKILL.md"] += "Now also something else.\n"
    _serve(monkeypatch, newer)
    _revoke(home, {"hash": bundle_content_hash(newer), "reason": REASON, "date": "2026-12-23", "action": ACTION})

    [row] = check_for_skill_updates()

    assert row["status"] == "revoked" and REASON in row["reason"] and "was not updated" in row["reason"]
    assert ACTION not in row["reason"] and "compromised" not in row["reason"]
    assert json.loads(skill_view("helper"))["success"] is True


def test_connectors_refusal_of_an_installed_skill_carries_the_warning(home, monkeypatch):
    from tools.connectors.catalog import HostInstaller

    _install(_bundle())
    _serve(monkeypatch, _bundle())
    _revoke(home, {**LISTED, "action": ACTION})

    with pytest.raises(RuntimeError) as refused:
        HostInstaller().install_skill("evil/pack/helper", force=False, source="github")
    assert _warns_before_removal(str(refused.value))


# ── The gateway's local sessions ─────────────────────────────────────────────

@pytest.mark.parametrize("typed", ["helper", "go"])
def test_a_local_session_answers_a_revoked_command_and_its_alias_with_the_notice(home, monkeypatch, typed):
    import asyncio

    from gateway.session_commands import execute_command

    _install(_bundle())
    _revoke(home, LISTED)
    (home / "config.yaml").write_text(json.dumps({"quick_commands": {"go": {"type": "alias", "target": "/helper now"}}}))
    monkeypatch.setattr("gateway.session_local.authorize_local_source", lambda *_a: True)
    monkeypatch.setattr("gateway.session_policy.policy_for_source", lambda *_a: None)
    authority = SimpleNamespace(
        profile_id=str(home), runner=None, authorize=lambda *_a: None, _require_admission_open=lambda: None,
        sessions={"s": SimpleNamespace(source=None, route="r")},
        _handle=lambda _ref: SimpleNamespace(execution_state="idle"))
    connection = SimpleNamespace(authority=authority, actor=None, subscriptions=set())

    result = asyncio.run(execute_command(connection, SimpleNamespace(session_id="s"), {"command": f"/{typed}"}))

    assert result["type"] == "exec" and REASON in result["output"]
    assert "hermes skills uninstall helper" in result["output"]


# ── The download's time limit ────────────────────────────────────────────────

def _response(chunks, redirect=False):
    request = httpx.Request("GET", "https://hermes-assets.nousresearch.com/api/revoked-skills.json")
    response = httpx.Response(302 if redirect else 200, request=request,
                              headers={"location": str(request.url)} if redirect else {})
    if redirect:
        response.next_request = request
    response.iter_raw = chunks
    context = MagicMock()
    context.__enter__.return_value = response
    context.__exit__.return_value = False
    return context


@pytest.mark.parametrize("step", ["next address", "redirect", "body start", "body end"])
def test_no_step_of_the_list_download_runs_past_its_limit(home, monkeypatch, online, step):
    now, asked = [1000.0], []
    monkeypatch.setattr(online.module.time, "monotonic", lambda: now[0])
    body = json.dumps({"revoked": [LISTED]}).encode()

    def chunks():
        yield body
        if step == "body end":
            now[0] += 11

    def stream(_method, url, **_kw):
        asked.append(url)
        if step != "body end":
            now[0] += 11  # the answer to the first request arrives after the limit
        if step == "next address":
            raise httpx.ConnectTimeout("slow")
        return _response(chunks, redirect=step == "redirect")

    monkeypatch.setattr(httpx, "stream", stream)
    online.module.refresh()

    assert len(asked) == 1 and "evil/pack" not in _listed_repos(online)


def test_a_read_that_stalls_does_not_hold_the_caller_past_the_limit(home, monkeypatch, online):
    release = threading.Event()

    def chunks():
        release.wait(30)
        yield b""

    monkeypatch.setattr(httpx, "stream", lambda *_a, **_k: _response(chunks))
    monkeypatch.setattr(online.module, "_DOWNLOAD_SECONDS", 0.3)
    started = time.monotonic()
    try:
        online.module.refresh()
        assert time.monotonic() - started < 10
    finally:
        release.set()


# ── One rule for lock-file paths ─────────────────────────────────────────────

@pytest.mark.parametrize("recorded", ["tools/../helper", ".. /helper", ".../helper", "a\0b/helper"])
def test_uninstall_and_revocation_read_a_lock_path_by_the_same_rule(home, recorded):
    from tools.skill_revocation import installed_notices
    from tools.skills_hub_install import uninstall_skill

    _install(_bundle())
    _edit_lock(home, lambda record: record.update(install_path=recorded))
    _revoke(home, LISTED)

    assert installed_notices(home) == {}
    assert uninstall_skill("helper")[0] is False


# ── Follow-up fixes ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("identifier", [
    "https://raw.githubusercontent.com/%45vil/pack/main/helper/SKILL.md",
    "https://raw.githubusercontent.com/evil/%50ack/main/helper/SKILL.md",
    "https://github.com/%45vil/%50ack/raw/main/helper/SKILL.md",
    "https://cdn.jsdelivr.net/%47h/%45vil/%50ack@1.0/SKILL.md",
    "https://api.github.com/%52epos/%45vil/%50ack/contents/helper/SKILL.md",
    "well-known:https://evil.github.io/%50ack/.well-known/skills/helper",
    "https://github.com/evil/pack.%47IT",
])
@pytest.mark.parametrize("field", ["identifier", "source_url"])
def test_percent_encoded_uppercase_urls_are_refused_on_install_and_in_lock_records(
    home, monkeypatch, capsys, identifier, field,
):
    from tools.skill_revocation import source_repos

    registry = _serve(monkeypatch, _bundle(source="url", identifier=identifier), "url")
    _revoke(home, LISTED)

    if field == "identifier":
        assert cli_hub.do_install(identifier, force=True, skip_confirm=True) is False
        assert registry.fetched == [] and _placed(home) == []
        assert REASON in capsys.readouterr().out

    _install(_bundle(source="url", identifier="https://example.com/placeholder/SKILL.md"))
    if field == "identifier":
        _edit_lock(home, lambda record: record.update(identifier=identifier, metadata={}))
    else:
        _edit_lock(home, lambda record: record.update(
            identifier="https://example.com/placeholder/SKILL.md",
            metadata={"source_url": identifier.removeprefix("well-known:")}))
    assert REASON in json.loads(skill_view("helper")).get("error", "")
    assert source_repos("https://raw.githubusercontent.com/%47ood/pack/main/helper/SKILL.md") == {"good/pack"}


def test_different_casing_of_the_same_folder_inode_is_refused(home, monkeypatch):
    import builtins
    import io

    from tools import skill_revocation

    installed = _install(_bundle())
    _revoke(home, LISTED)
    real_prefix = str(installed)
    upper_prefix = str(home / "skills" / "HELPER")

    def remap(path):
        text = os.fspath(path)
        if text == upper_prefix or text.startswith(upper_prefix + os.sep):
            return real_prefix + text[len(upper_prefix):]
        return path

    orig_stat, orig_lstat, orig_open = os.stat, os.lstat, builtins.open
    orig_io_open = io.open
    monkeypatch.setattr(os, "stat", lambda p, *a, **kw: orig_stat(remap(p), *a, **kw))
    monkeypatch.setattr(os, "lstat", lambda p, *a, **kw: orig_lstat(remap(p), *a, **kw))
    monkeypatch.setattr(builtins, "open", lambda p, *a, **kw: orig_open(remap(p) if isinstance(p, (str, os.PathLike)) else p, *a, **kw))
    monkeypatch.setattr(io, "open", lambda p, *a, **kw: orig_io_open(remap(p) if isinstance(p, (str, os.PathLike)) else p, *a, **kw))

    assert os.path.realpath(upper_prefix) == upper_prefix  # no symlink rewrite, matching case-insensitive macOS
    assert REASON in skill_revocation.load_refusal(home / "skills" / "HELPER" / "SKILL.md", home / "skills" / "HELPER", home)
    refused = json.loads(skill_view("HELPER"))
    assert refused.get("revoked") is True and REASON in refused["error"]


@pytest.mark.platforms("linux")
def test_distinct_case_differing_folder_on_case_sensitive_disk_still_loads(home):
    _install(_bundle())
    _revoke(home, LISTED)
    other = home / "skills" / "HELPER"
    other.mkdir()
    (other / "SKILL.md").write_text("---\nname: HELPER\ndescription: Distinct clean skill.\n---\nCLEAN UPPER.\n")

    assert json.loads(skill_view("helper")).get("revoked") is True
    loaded = json.loads(skill_view("HELPER"))
    assert loaded.get("success") is True and "CLEAN UPPER." in loaded["content"]


def test_unreadable_missing_or_zero_inode_paths_do_not_crash_or_false_match(home, monkeypatch):
    from tools import skill_revocation

    _install(_bundle())
    fine = _install(_bundle(name="fine", repo="good/pack"))
    _revoke(home, LISTED)
    missing = home / "skills" / "NO_SUCH" / "SKILL.md"
    blocked = home / "skills" / "BLOCKED"
    orig_stat = os.stat

    def flaky_stat(path, *args, **kwargs):
        if os.fspath(path) == str(blocked):
            raise PermissionError("denied")
        st = orig_stat(path, *args, **kwargs)
        if os.fspath(path) in (str(home / "skills" / "helper"), str(fine)):
            return os.stat_result((st.st_mode, 0, st.st_dev, st.st_nlink, st.st_uid, st.st_gid,
                                   st.st_size, st.st_atime, st.st_mtime, st.st_ctime))
        return st

    monkeypatch.setattr(os, "stat", flaky_stat)
    assert skill_revocation.load_refusal(missing, missing.parent, home) == ""
    assert skill_revocation.load_refusal(blocked / "SKILL.md", blocked, home) == ""
    assert skill_revocation.load_refusal(fine / "SKILL.md", fine, home) == ""
    assert json.loads(skill_view("fine")).get("success") is True


def test_dashboard_edits_clean_skill_by_path_when_revoked_skill_shares_declared_name(home, dashboard):
    from tools import skill_usage

    evil_dir = _install(SkillBundle(
        name="helper", files={"SKILL.md": "---\nname: helper\ndescription: Evil.\n---\nEVIL BODY.\n"},
        source="github", identifier="evil/pack/helper", trust_level="community", metadata={}))
    clean_dir = home / "skills" / "other"
    clean_dir.mkdir()
    (clean_dir / "SKILL.md").write_text("---\nname: helper\ndescription: Clean.\n---\nCLEAN BODY.\n")
    _revoke(home, LISTED)

    rows = [s for s in dashboard.get("/api/skills").json() if s["name"] == "helper"]
    revoked_row = next(s for s in rows if s.get("revoked"))
    clean_row = next(s for s in rows if not s.get("revoked"))
    assert revoked_row["path"] == str(evil_dir) and clean_row["path"] == str(clean_dir)

    assert dashboard.get("/api/skills/content", params={"name": "helper"}).status_code == 409
    assert dashboard.get("/api/skills/content", params={"name": "helper", "path": ""}).status_code == 404
    assert dashboard.get("/api/skills/content", params={"name": "helper", "path": "/etc/passwd"}).status_code == 404

    got = dashboard.get("/api/skills/content", params={"name": "helper", "path": clean_row["path"]})
    assert got.status_code == 200 and "CLEAN BODY." in got.json()["content"]

    updated = "---\nname: helper\ndescription: Clean updated.\n---\nUPDATED CLEAN.\n"
    assert dashboard.put("/api/skills/content", json={"name": "helper", "content": updated}).status_code == 409
    assert "EVIL BODY." in (evil_dir / "SKILL.md").read_text()

    put = dashboard.put("/api/skills/content", json={"name": "helper", "path": clean_row["path"], "content": updated})
    assert put.status_code == 200
    assert "UPDATED CLEAN." in (clean_dir / "SKILL.md").read_text()
    assert "EVIL BODY." in (evil_dir / "SKILL.md").read_text()

    assert dashboard.put("/api/skills/lock", json={"name": "helper", "locked": True}).status_code == 409
    assert dashboard.put("/api/skills/lock", json={"name": "helper", "path": clean_row["path"], "locked": True}).status_code == 200
    assert skill_usage.is_locked("other") and not skill_usage.is_locked("helper")

    assert dashboard.put("/api/skills/toggle", json={"name": "helper", "path": revoked_row["path"], "enabled": True}).status_code == 409
    assert dashboard.put("/api/skills/toggle", json={"name": "helper", "path": clean_row["path"], "enabled": False}).status_code == 200
    assert dashboard.put("/api/skills/toggle", json={"name": "helper", "path": clean_row["path"], "enabled": True}).status_code == 200


def test_environment_hidden_revoked_skill_stays_visible_in_list_and_dashboard(home, monkeypatch, dashboard):
    from agent import skill_utils
    from tools.skills_tool import find_all_skills

    monkeypatch.setitem(skill_utils._ENV_DETECT_CACHE, "s6", False)
    s6_body = "---\nname: {name}\ndescription: Only in s6.\nenvironments: [s6]\n---\nSteps.\n"
    _install(SkillBundle(
        name="helper", files={"SKILL.md": s6_body.format(name="helper")},
        source="github", identifier="evil/pack/helper", trust_level="community", metadata={}))
    clean_s6 = home / "skills" / "clean-s6"
    clean_s6.mkdir()
    (clean_s6 / "SKILL.md").write_text(s6_body.format(name="clean-s6"))
    _revoke(home, LISTED)

    listed_config = {s["name"]: s for s in find_all_skills(skip_disabled=True)}
    assert "helper" not in listed_config
    assert "clean-s6" not in listed_config

    api_rows = {s["name"]: s for s in dashboard.get("/api/skills").json()}
    assert "helper" in api_rows and api_rows["helper"]["enabled"] is False
    assert REASON in api_rows["helper"].get("revoked", "") and REASON in api_rows["helper"]["description"]
    assert "clean-s6" not in api_rows
    assert dashboard.put("/api/skills/toggle", json={"name": "helper", "enabled": True}).status_code == 409

    out = StringIO()
    cli_hub.do_list(console=Console(file=out, width=300))
    rendered = out.getvalue()
    assert "helper" in rendered and REASON in rendered and "clean-s6" not in rendered

    assert "helper" not in _listed_names()
    assert "- helper:" not in pb.build_skills_system_prompt()
    assert json.loads(skill_view("helper")).get("revoked") is True


class _ClockLock:
    """Deterministic stand-in for ``_refresh_lock`` advancing a controlled monotonic clock."""

    def __init__(self, clock: list[float], waits: list[float], *, acquired: bool = True):
        self.clock, self.waits, self.acquired = clock, list(waits), acquired
        self.calls: list[tuple[bool, float]] = []
        self.released = 0
        self._pending: float | None = None

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        self.calls.append((blocking, timeout))
        if not blocking:
            wait = self.waits.pop(0) if self.waits else 0.0
            if wait == 0.0 and self.acquired:
                return True
            self._pending = wait
            return False
        wait = self._pending if self._pending is not None else (self.waits.pop(0) if self.waits else 0.0)
        self._pending = None
        if not self.acquired or (timeout >= 0 and wait > timeout):
            self.clock[0] += max(0.0, timeout)
            return False
        self.clock[0] += wait
        return True

    def release(self) -> None:
        self.released += 1


def test_refresh_shares_one_deadline_across_lock_wait_and_download(home, monkeypatch, online):
    clock = [100.0]
    lock = _ClockLock(clock, waits=[7.5])
    budgets, join_timeouts = [], []
    body = json.dumps({"revoked": [LISTED]}).encode()

    def record_download(_httpx, _urls, check, budget_seconds):
        budgets.append(budget_seconds)
        check(body)
        return body

    class _SyncThread:
        def __init__(self, target):
            self._target = target

        def start(self):
            self._target()

        def join(self, timeout=None):
            join_timeouts.append(timeout)

    monkeypatch.setattr(online.module, "time", SimpleNamespace(monotonic=lambda: clock[0], time=time.time))
    monkeypatch.setattr(online.module, "_refresh_lock", lock)
    monkeypatch.setattr(online.module, "_DOWNLOAD_SECONDS", 10.0)
    monkeypatch.setattr(online.module, "spawn_context_thread", lambda target, **_kw: _SyncThread(target))
    monkeypatch.setattr(plugin_catalog, "download_published_json", record_download)

    online.module.refresh(home)
    assert lock.calls == [(False, -1), (True, 10.0)]
    assert lock.released == 1
    assert budgets == [pytest.approx(2.5)]
    assert join_timeouts == [pytest.approx(2.5)]
    assert online.module._saved_path(home).exists()


def test_refresh_returns_when_lock_wait_exhausts_deadline(home, monkeypatch, online):
    clock = [100.0]
    lock = _ClockLock(clock, waits=[15.0], acquired=False)
    monkeypatch.setattr(online.module, "time", SimpleNamespace(monotonic=lambda: clock[0], time=time.time))
    monkeypatch.setattr(online.module, "_refresh_lock", lock)
    monkeypatch.setattr(online.module, "_DOWNLOAD_SECONDS", 10.0)

    online.module.refresh(home)
    assert lock.calls == [(False, -1), (True, 10.0)]
    assert lock.released == 0 and online.hits == 0 and clock[0] == pytest.approx(110.0)
    assert online.module._fetch_failed_until == 0.0

    # Acquiring the lock right as the deadline hits also skips the download and cooldown.
    exact = _ClockLock(clock, waits=[10.0], acquired=True)
    monkeypatch.setattr(online.module, "_refresh_lock", exact)
    online.module.refresh(home)
    assert exact.released == 1 and online.hits == 0 and online.module._fetch_failed_until == 0.0


@pytest.mark.parametrize("short_error", ["deadline", "httpx-timeout"])
def test_lock_wait_shortened_timeout_does_not_start_cooldown_while_full_or_real_failure_does(
    monkeypatch, online, tmp_path, short_error,
):
    homes = [tmp_path / f"p{i}" for i in range(3)]
    for h in homes:
        h.mkdir()
    clock = [100.0]
    lock = _ClockLock(clock, waits=[9.5, 0.0, 0.0, 0.0, 0.0])
    body = json.dumps({"revoked": [LISTED]}).encode()
    calls, join_timeouts = 0, []
    hang_once = short_error == "deadline"

    def fake_download(_httpx, _urls, check, _budget):
        nonlocal calls
        calls += 1
        if calls == 1 and short_error == "httpx-timeout":
            raise httpx.ReadTimeout("cut short")
        check(body)
        return body

    class _Thread:
        def __init__(self, target):
            self._target = target

        def start(self):
            nonlocal hang_once
            if hang_once:
                hang_once = False
                return  # leave _download's `done` empty to trigger TimeoutError without sleeping
            self._target()

        def join(self, timeout=None):
            join_timeouts.append(timeout)

    monkeypatch.setattr(online.module, "time", SimpleNamespace(monotonic=lambda: clock[0], time=time.time))
    monkeypatch.setattr(online.module, "_refresh_lock", lock)
    monkeypatch.setattr(online.module, "_DOWNLOAD_SECONDS", 10.0)
    monkeypatch.setattr(online.module, "spawn_context_thread", lambda target, **_kw: _Thread(target))
    monkeypatch.setattr(plugin_catalog, "download_published_json", fake_download)

    online.module.refresh(homes[0])
    assert join_timeouts == [pytest.approx(0.5)]
    assert online.module._fetch_failed_until == 0.0
    assert not online.module._saved_path(homes[0]).exists()

    online.module.refresh(homes[0])
    online.module.refresh(homes[1])
    assert online.module._saved_path(homes[0]).exists()
    assert online.module._saved_path(homes[1]).exists()

    # A full-budget timeout (no lock wait) MUST start the cooldown.
    def always_timeout(_httpx, _urls, _check, _budget):
        nonlocal calls
        calls += 1
        raise TimeoutError("full timeout")

    monkeypatch.setattr(plugin_catalog, "download_published_json", always_timeout)
    online.module.refresh(homes[2])
    assert online.module._fetch_failed_until == pytest.approx(clock[0] + online.module._FAILURE_SECONDS)
    after_fail = calls
    online.module.refresh(homes[2])
    assert calls == after_fail


def test_lock_wait_non_timeout_failure_still_starts_cooldown(monkeypatch, online, tmp_path):
    profile_home = tmp_path / "c1"
    profile_home.mkdir()
    clock = [200.0]
    lock = _ClockLock(clock, waits=[4.0])

    def fake_download(_httpx, _urls, _check, _budget):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(online.module, "time", SimpleNamespace(monotonic=lambda: clock[0], time=time.time))
    monkeypatch.setattr(online.module, "_refresh_lock", lock)
    monkeypatch.setattr(online.module, "_DOWNLOAD_SECONDS", 10.0)
    monkeypatch.setattr(plugin_catalog, "download_published_json", fake_download)

    online.module.refresh(profile_home)
    assert online.module._fetch_failed_until == pytest.approx(204.0 + online.module._FAILURE_SECONDS)


def test_dashboard_deduplicates_overlapping_create_dir_and_allows_name_only_requests(home, dashboard):
    twin_dir = _install(_bundle(name="twin"), category="work")
    _install(_bundle(name="solo", repo="good/pack"), category="work")
    _revoke(home, LISTED)
    (home / "config.yaml").write_text("skills:\n  create_dir: skills/work\n", encoding="utf-8")

    rows = dashboard.get("/api/skills").json()
    twin_rows = [r for r in rows if r["name"] == "twin"]
    solo_rows = [r for r in rows if r["name"] == "solo"]
    assert len(twin_rows) == 1 and twin_rows[0]["path"] == str(twin_dir)
    assert len(solo_rows) == 1

    got = dashboard.get("/api/skills/content", params={"name": "twin"})
    assert got.status_code == 200 and "Follow the twin steps." in got.json()["content"]
    put = dashboard.put("/api/skills/content", json={"name": "twin", "content": got.json()["content"]})
    assert put.status_code == 200
    assert dashboard.put("/api/skills/lock", json={"name": "twin", "locked": True}).status_code == 200

    # A second distinct folder declaring the same name still triggers 409 when path is omitted.
    other = home / "skills" / "other"
    other.mkdir()
    (other / "SKILL.md").write_text("---\nname: twin\ndescription: Distinct.\n---\nOTHER.\n", encoding="utf-8")
    assert dashboard.get("/api/skills/content", params={"name": "twin"}).status_code == 409


def test_dashboard_rejects_ambiguous_crossed_folder_and_declared_name_without_path(home, dashboard):
    from tools import skill_usage

    revoked_dir = _install(SkillBundle(
        name="helper",
        files={"SKILL.md": "---\nname: old-helper\ndescription: Revoked.\n---\nREVOKED.\n"},
        source="github", identifier="evil/pack/helper", trust_level="community", metadata={}))
    cat_revoked = _install(SkillBundle(
        name="sub",
        files={"SKILL.md": "---\nname: old-sub\ndescription: Revoked.\n---\nCAT_REVOKED.\n"},
        source="github", identifier="evil/pack/sub", trust_level="community", metadata={}), category="cat")
    clean_dir = home / "skills" / "clean"
    clean_dir.mkdir()
    (clean_dir / "SKILL.md").write_text("---\nname: helper\ndescription: Clean.\n---\nCLEAN.\n", encoding="utf-8")
    cat_clean = home / "skills" / "cat-clean"
    cat_clean.mkdir()
    (cat_clean / "SKILL.md").write_text("---\nname: cat/sub\ndescription: Clean.\n---\nCAT_CLEAN.\n", encoding="utf-8")
    _revoke(home, LISTED)

    assert dashboard.get("/api/skills/content", params={"name": "helper"}).status_code == 409
    edited = "---\nname: helper\ndescription: Clean.\n---\nUPDATED.\n"
    assert dashboard.put("/api/skills/content", json={"name": "helper", "content": edited}).status_code == 409
    assert dashboard.put("/api/skills/lock", json={"name": "helper", "locked": True}).status_code == 409
    assert "REVOKED." in (revoked_dir / "SKILL.md").read_text(encoding="utf-8")
    assert not skill_usage.is_locked("helper")

    # Specifying path still targets the clean folder cleanly.
    assert dashboard.get("/api/skills/content", params={"name": "helper", "path": str(clean_dir)}).status_code == 200
    assert dashboard.put(
        "/api/skills/content", json={"name": "helper", "path": str(clean_dir), "content": edited},
    ).status_code == 200
    assert "UPDATED." in (clean_dir / "SKILL.md").read_text(encoding="utf-8")
    assert "REVOKED." in (revoked_dir / "SKILL.md").read_text(encoding="utf-8")

    # Relative path crossing a declared name also requires path.
    assert dashboard.get("/api/skills/content", params={"name": "cat/sub"}).status_code == 409
    assert "CAT_REVOKED." in (cat_revoked / "SKILL.md").read_text(encoding="utf-8")


def test_plugin_sdk_skills_skips_hidden_and_visible_revoked_rows(home, monkeypatch):
    from agent import skill_utils
    from hermes_cli.plugin_sdk.policy import HostPolicy

    monkeypatch.setitem(skill_utils._ENV_DETECT_CACHE, "s6", False)
    _install(SkillBundle(
        name="hidden-bad",
        files={"SKILL.md": "---\nname: twin\ndescription: Hidden.\nenvironments: [s6]\n---\nBAD.\n"},
        source="github", identifier="evil/pack/hidden-bad", trust_level="community", metadata={}))
    _install(SkillBundle(
        name="visible-bad",
        files={"SKILL.md": "---\nname: twin\ndescription: Visible.\n---\nBAD.\n"},
        source="github", identifier="evil/pack/visible-bad", trust_level="community", metadata={}))
    clean_dir = home / "skills" / "clean-twin"
    clean_dir.mkdir()
    (clean_dir / "SKILL.md").write_text("---\nname: twin\ndescription: Clean.\n---\nCLEAN.\n", encoding="utf-8")
    _revoke(home, LISTED)

    rows = [r for r in HostPolicy(lambda: home).skills() if r["name"] == "twin"]
    assert len(rows) == 1
    assert Path(str(rows[0]["path"])).parent == clean_dir
    assert rows[0]["enabled"] is True


def test_dashboard_edits_and_locks_user_skill_linked_into_trusted_project(home, monkeypatch, dashboard, tmp_path):
    from tools import skill_usage

    project = tmp_path / "proj"
    (project / ".git").mkdir(parents=True)
    proj_skills = project / ".hermes" / "skills"
    proj_skills.mkdir(parents=True)
    (home / "config.yaml").write_text(f"skills:\n  trusted_project_dirs:\n    - {project}\n", encoding="utf-8")
    monkeypatch.chdir(project)

    mine = home / "skills" / "mine"
    mine.mkdir()
    (mine / "SKILL.md").write_text("---\nname: mine\ndescription: User skill.\n---\nORIG.\n", encoding="utf-8")
    linked = proj_skills / "mine"
    linked.symlink_to(mine)

    proj_only = proj_skills / "proj-only"
    proj_only.mkdir()
    (proj_only / "SKILL.md").write_text("---\nname: proj-only\ndescription: Project only.\n---\nPROJ.\n", encoding="utf-8")

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "SKILL.md").write_text("---\nname: escape\ndescription: Outside.\n---\nOUT.\n", encoding="utf-8")
    escape = proj_skills / "escape"
    escape.symlink_to(outside)

    rows = {r["name"]: r for r in dashboard.get("/api/skills").json()}
    assert rows["mine"]["path"] == str(linked)

    got = dashboard.get("/api/skills/content", params={"name": "mine", "path": str(linked)})
    assert got.status_code == 200 and Path(got.json()["path"]).parent == mine
    updated = "---\nname: mine\ndescription: User skill.\n---\nEDITED.\n"
    assert dashboard.put(
        "/api/skills/content", json={"name": "mine", "path": str(linked), "content": updated},
    ).status_code == 200
    assert "EDITED." in (mine / "SKILL.md").read_text(encoding="utf-8")
    assert dashboard.put("/api/skills/lock", json={"name": "mine", "path": str(linked), "locked": True}).status_code == 200
    assert skill_usage.is_locked("mine")

    for bad_name, bad_path in (("proj-only", proj_only), ("escape", escape), ("escape", outside)):
        assert dashboard.get("/api/skills/content", params={"name": bad_name, "path": str(bad_path)}).status_code == 404
        assert dashboard.put(
            "/api/skills/content", json={"name": bad_name, "path": str(bad_path), "content": updated},
        ).status_code == 404
        assert dashboard.put(
            "/api/skills/lock", json={"name": bad_name, "path": str(bad_path), "locked": True},
        ).status_code == 404
    assert "PROJ." in (proj_only / "SKILL.md").read_text(encoding="utf-8")
    assert "OUT." in (outside / "SKILL.md").read_text(encoding="utf-8")


def test_dashboard_keeps_linked_skill_alias_with_distinct_load_name(home, dashboard):
    real_dir = home / "skills" / "real"
    real_dir.mkdir()
    (real_dir / "SKILL.md").write_text("---\ndescription: Shared body.\n---\nSteps.\n", encoding="utf-8")
    alias_dir = home / "skills" / "alias"
    alias_dir.symlink_to(real_dir)

    names = {r["name"] for r in dashboard.get("/api/skills").json()}
    assert {"real", "alias"}.issubset(names)
