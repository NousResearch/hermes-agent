"""`hermes skills snapshot import` must not report success for a snapshot it did not restore.

Regression for #107640: unattended imports answer every `Confirm [y/N]:` with no,
printed `Snapshot import complete.` and exited 0 while `hermes skills list` showed zero
hub skills. The contract: `do_snapshot_import` reports whether every identified skill is
installed afterwards, and the `hermes skills` router turns that into the exit status a
recovery script reads. `do_install` keeps its own contract: None for a declined prompt and
for a skill that is already installed.
"""

import json
from io import StringIO
from types import SimpleNamespace

import pytest
from rich.console import Console

from hermes_cli import skills_hub
from hermes_cli.skills_hub import do_install, do_snapshot_import, skills_command
from tools.skills_hub_models import SkillBundle


def _console() -> tuple[Console, StringIO]:
    buffer = StringIO()
    return Console(file=buffer, force_terminal=False, width=200), buffer


def _import_exit_code(snapshot) -> int | None:
    """What `hermes skills snapshot import <file>` exits with (None is 0)."""
    return skills_command(SimpleNamespace(
        skills_action="snapshot", snapshot_action="import", input=str(snapshot), force=False))


def _snapshot(tmp_path, identifiers):
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps({
        "taps": [],
        "skills": [{"identifier": ident, "name": ident.rsplit("/", 1)[-1], "category": ""}
                   for ident in identifiers],
    }), encoding="utf-8")
    return path


@pytest.mark.parametrize("first_present", [False, True])
def test_snapshot_import_reports_unrestored_skills_and_the_cli_exits_nonzero(
    monkeypatch, tmp_path, first_present
):
    present = {"official/a/alpha": first_present, "official/b/beta": False}
    installed = []

    def fake_install(identifier, category="", force=False, console=None, **_kwargs):
        installed.append(identifier)
        return present[identifier]

    monkeypatch.setattr(skills_hub, "do_install", fake_install)
    snapshot = _snapshot(tmp_path, list(present))
    original_snapshot = snapshot.read_bytes()
    console, out = _console()

    assert do_snapshot_import(str(snapshot), console=console) is False
    assert installed == list(present), "every identified skill is still attempted"
    text = out.getvalue()
    assert f"{int(first_present)} of 2" in text
    missing = ", ".join(identifier for identifier, restored in present.items() if not restored)
    assert f"Not installed (cancelled, blocked, unavailable, files missing or name already taken): {missing}" in text
    assert "Snapshot import complete" not in text

    assert _import_exit_code(snapshot) == 1

    console, out = _console()
    assert skills_hub.handle_skills_slash(f"/skills snapshot import {snapshot}", console=console) is None
    assert "Snapshot import failed" in out.getvalue()

    present["official/a/alpha"] = True
    present["official/b/beta"] = True
    console, out = _console()
    assert do_snapshot_import(str(snapshot), console=console) is True
    assert "2 skill(s) restored" in out.getvalue()
    assert _import_exit_code(snapshot) is None
    assert snapshot.read_bytes() == original_snapshot


@pytest.mark.parametrize("contents, expected", [
    (None, False),
    ("{", False),
    ('{"skills": [], "taps": []}', True),
    ('\ufeff{"skills": [], "taps": []}', True),
])
def test_snapshot_import_input_failures_and_empty_snapshot_exit_status(tmp_path, contents, expected):
    snapshot = tmp_path / "snapshot.json"
    if contents is not None:
        snapshot.write_text(contents, encoding="utf-8")
    console, _out = _console()
    assert do_snapshot_import(str(snapshot), console=console) is expected
    assert _import_exit_code(snapshot) == (None if expected else 1)


def test_snapshot_import_counts_an_available_built_in_skill_as_restored(monkeypatch, tmp_path):
    import tools.skills_hub as hub
    import tools.skills_sync_bundled_ops as bundled_ops

    monkeypatch.setattr(hub, "ensure_hub_dirs", lambda: None)
    monkeypatch.setattr(bundled_ops, "bundled_skill_for_install", lambda identifier: identifier)
    monkeypatch.setattr(bundled_ops, "ensure_bundled_skill", lambda name: {
        "ok": True, "action": "present", "path": "", "message": ""})
    console, out = _console()

    assert do_snapshot_import(str(_snapshot(tmp_path, ["delta"])), console=console) is True
    assert "already available" in out.getvalue()
    assert "1 skill(s) restored" in out.getvalue()


@pytest.mark.parametrize("registry, installed, files_at, wanted, restored", [
    pytest.param("github", "owner/repo/gamma", "gamma", "owner/repo/gamma", True, id="same-skill"),
    pytest.param("github", "owner/repo/gamma", None, "owner/repo/gamma", False, id="files-deleted"),
    pytest.param("github", "owner/repo/gamma", "mine/gamma", "owner/repo/gamma", False, id="files-deleted-namesake-left"),
    pytest.param("github", "other/repo/gamma", "gamma", "owner/repo/gamma", False, id="other-source"),
    pytest.param("clawhub", "@bob/gamma", "gamma", "@alice/gamma", False, id="other-clawhub-owner"),
])
def test_snapshot_import_counts_only_the_same_installed_hub_skill_as_restored(
    monkeypatch, tmp_path, registry, installed, files_at, wanted, restored
):
    import tools.skills_hub as hub
    import tools.skills_hub_search as hub_search

    class _Source:
        def source_id(self):
            return registry

        def inspect(self, identifier):
            return SimpleNamespace(extra={}, identifier=identifier, name="gamma", path="gamma")

        def fetch(self, identifier):
            return SkillBundle(
                name="gamma", files={"SKILL.md": "---\nname: gamma\ndescription: ok\n---\n# body\n"},
                source=registry, identifier=identifier, trust_level="community")

    monkeypatch.setattr(hub_search, "create_source_router", lambda auth: [_Source()])
    hub.HubLockFile().record_install(
        name="gamma", source=registry, identifier=installed, trust_level="community", scan_verdict="safe",
        skill_hash="hash", install_path="gamma", files=["SKILL.md"])
    if files_at:
        (hub.SKILLS_DIR / files_at).mkdir(parents=True)
        (hub.SKILLS_DIR / files_at / "SKILL.md").write_text("---\nname: gamma\n---\n", encoding="utf-8")
    before = hub.HubLockFile().list_installed()
    out = StringIO()
    console = Console(file=out, force_terminal=False, width=1000)

    assert do_snapshot_import(str(_snapshot(tmp_path, [wanted])), console=console) is restored
    assert "already installed" in out.getvalue()
    assert ("1 skill(s) restored" if restored else "0 of 1 skill(s) restored") in out.getvalue()
    # Uninstalling frees the name of a skill whose files are gone, but would delete another skill that owns it.
    files_missing = installed == wanted and not restored
    assert (f"{hub.SKILLS_DIR / 'gamma' / 'SKILL.md'} does not exist" in out.getvalue()) is files_missing
    assert ("hermes skills uninstall gamma" in out.getvalue()) is files_missing
    assert hub.HubLockFile().list_installed() == before


def test_do_install_reports_a_cancelled_a_confirmed_and_a_repeated_install(monkeypatch, tmp_path):
    import tools.skills_guard as guard
    import tools.skills_hub as hub
    import tools.skills_hub_install as hub_install
    import tools.skills_hub_search as hub_search
    from hermes_cli.observability import shared_metrics_events

    class _Source:
        def source_id(self):
            return "github"

        def inspect(self, identifier):
            return type("Meta", (), {"extra": {}, "identifier": identifier, "name": "gamma", "path": "gamma"})()

        def fetch(self, identifier):
            return type("Bundle", (), {
                "name": "gamma", "files": {"SKILL.md": "---\ndescription: ok\n---\n# body\n"},
                "source": "github", "identifier": identifier, "trust_level": "community", "metadata": {},
            })()

    quarantine = tmp_path / "skills" / ".hub" / "quarantine" / "gamma"
    quarantine.mkdir(parents=True)
    installs = []
    events = []
    installed_entry = None

    class _Lock:
        def get_installed(self, name):
            return installed_entry

        def by_identifier(self):
            return {}

    def record_install(*, kind, source, name, outcome, failure_class=None, registry=None, error=None):
        events.append({"kind": kind, "source": source, "name": name, "outcome": outcome,
                       "failure_class": failure_class, "registry": registry, "error": error})

    monkeypatch.setattr(shared_metrics_events, "record_extension_install", record_install)

    def _install_from_quarantine(q_path, name, category, bundle, result):
        nonlocal installed_entry
        installs.append(name)
        target = tmp_path / "skills" / name
        target.mkdir(parents=True, exist_ok=True)
        installed_entry = {"install_path": name}
        return target

    def _quarantine_bundle(bundle):
        quarantine.mkdir(parents=True, exist_ok=True)
        return quarantine

    monkeypatch.setattr(hub, "SKILLS_DIR", tmp_path / "skills")
    monkeypatch.setattr(hub, "ensure_hub_dirs", lambda: None)
    monkeypatch.setattr(hub, "HubLockFile", _Lock)
    monkeypatch.setattr(hub_search, "create_source_router", lambda auth: [_Source()])
    monkeypatch.setattr(hub_install, "quarantine_bundle", _quarantine_bundle)
    monkeypatch.setattr(hub_install, "install_from_quarantine", _install_from_quarantine)
    monkeypatch.setattr(guard, "scan_skill", lambda skill_path, source="community", **_kwargs: guard.ScanResult(
        skill_name="gamma", source=source, trust_level="community", verdict="safe"))
    monkeypatch.setattr(guard, "format_scan_report", lambda result: "scan ok")
    monkeypatch.setattr(guard, "should_allow_install", lambda result, force=False: (True, "ok"))
    monkeypatch.setattr(skills_hub, "_finish_change", lambda *args, **kwargs: None)
    monkeypatch.setattr(skills_hub, "_announce_blueprint", lambda *args, **kwargs: None)

    monkeypatch.setattr(skills_hub, "input", lambda prompt="": "n", raising=False)
    console, _out = _console()

    assert do_install("owner/repo/gamma", console=console) is None
    assert installs == [], "a cancelled prompt installs nothing"
    assert events == [], "cancelled installs emit no install metric"
    snapshot = _snapshot(tmp_path, ["owner/repo/gamma"])
    assert do_snapshot_import(str(snapshot), console=console) is False
    assert _import_exit_code(snapshot) == 1
    assert skills_hub.skills_command(SimpleNamespace(
        skills_action="install", identifier="owner/repo/gamma", category="", force=False,
    )) is None, "ordinary install cancellation keeps upstream's successful exit status"
    assert installs == []
    assert events == []
    monkeypatch.setattr(skills_hub, "input", lambda prompt="": "y")
    quarantine.mkdir(parents=True, exist_ok=True)
    assert do_install("owner/repo/gamma", console=console) is True
    assert installs == ["gamma"]
    assert events == [{"kind": "skill", "source": "hub", "name": "gamma", "outcome": "success",
                       "failure_class": None, "registry": "github", "error": None}]
    assert do_install("owner/repo/gamma", console=console) is None
    assert installs == ["gamma"], "an existing skill is not reinstalled without force"
    assert len(events) == 1, "an existing skill emits no duplicate install metric"
