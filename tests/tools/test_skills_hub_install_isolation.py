"""Concurrent Skills Hub installs/scans stay isolated (#138805): each quarantine is its own tree,
the quarantine root cannot be redirected, and one profile runs one install at a time."""

import threading
from types import SimpleNamespace

import pytest

import hermes_cli.skills_hub as cli_hub
import tools.skills_hub as hub
from agent.skill_utils import EXCLUDED_SKILL_DIRS, iter_skill_index_files, parse_frontmatter
from tools import skill_revocation
from tools.skills_guard import ScanResult
from tools.skills_hub_install import (
    bundle_content_hash, discard_quarantine, hub_install_lock, install_from_quarantine, quarantine_bundle,
    uninstall_skill,
)
from tools.skills_hub_models import SkillBundle
from tools.skills_hub_sources import UrlSource, WellKnownSkillSource


@pytest.fixture
def hub_dirs(tmp_path, monkeypatch):
    skills_dir = tmp_path / "skills"
    hub_dir = skills_dir / ".hub"
    for name, value in {
        "SKILLS_DIR": skills_dir, "HUB_DIR": hub_dir, "LOCK_FILE": hub_dir / "lock.json",
        "QUARANTINE_DIR": hub_dir / "quarantine", "AUDIT_LOG": hub_dir / "audit.log",
        "TAPS_FILE": hub_dir / "taps.json", "INDEX_CACHE_DIR": hub_dir / "index-cache",
    }.items():
        monkeypatch.setattr(hub, name, value, raising=False)
    return skills_dir, hub_dir


def _bundle(body: str = "---\nname: demo\n---\n") -> SkillBundle:
    return SkillBundle(name="demo", files={"SKILL.md": body}, source="official",
                       identifier="official/demo", trust_level="builtin")


@pytest.mark.parametrize("name", [*sorted(EXCLUDED_SKILL_DIRS), " .HuB/ ", "NODE_MODULES."])
def test_reserved_skill_name_rejected_before_staging(hub_dirs, name):
    _, hub_dir = hub_dirs
    bundle = _bundle()
    bundle.name = name

    with pytest.raises(ValueError, match="Reserved skill name"):
        quarantine_bundle(bundle)
    assert not hub_dir.exists()


@pytest.fixture
def reserved_remote(monkeypatch):
    def get(url, **kwargs):
        if url.endswith("/index.json"):
            return SimpleNamespace(status_code=200, json=lambda: {"skills": [{"name": "venv"}]})
        assert url.endswith("/venv/SKILL.md")
        return SimpleNamespace(status_code=200, text="# Environment docs\n")

    monkeypatch.setattr(hub, "_guarded_http_get", get)
    monkeypatch.setattr(cli_hub, "_sources", lambda: [UrlSource(), WellKnownSkillSource()])


def test_reserved_url_name_accepts_override(hub_dirs, reserved_remote):
    skills, _ = hub_dirs
    url = "https://example.org/venv/SKILL.md"
    assert cli_hub.do_install(url, name_override="docs-env", skip_confirm=True)
    assert list(iter_skill_index_files(skills, "SKILL.md")) == [skills / "docs-env" / "SKILL.md"]
    meta = UrlSource().inspect(url)
    assert meta is not None and meta.extra["awaiting_name"]


def _review(version: str) -> str:
    return f'---\r\nname: "review"\r\ndescription: {version}\r\nmetadata:\r\n  name: inner\r\n---\r\n# {version}\r\n'


def test_given_name_wins_over_the_skills_own_name_from_install_to_removal(hub_dirs, monkeypatch):
    skills, _ = hub_dirs
    pages = {"https://example.org/a/SKILL.md": _review("a1"), "https://example.org/b/SKILL.md": _review("b1")}
    monkeypatch.setattr(hub, "_guarded_http_get", lambda url, **kw: SimpleNamespace(status_code=200, text=pages[url]))
    monkeypatch.setattr(cli_hub, "_sources", lambda: [UrlSource()])
    monkeypatch.setattr("tools.skills_hub_search.create_source_router", lambda auth=None: [UrlSource()])
    other, url = pages

    def on_disk():
        return {p.parent.name: p.read_bytes().decode() for p in iter_skill_index_files(skills, "SKILL.md")}

    def status():
        from tools.skills_hub_install import check_for_skill_updates
        return {row["name"]: row["status"] for row in check_for_skill_updates()}

    assert cli_hub.do_install(other, skip_confirm=True)
    assert cli_hub.do_install(url, name_override="my-review", skip_confirm=True, force=True)
    renamed = _review("b1").replace('name: "review"', "name: my-review")
    assert on_disk() == {"review": _review("a1"), "my-review": renamed}  # without --name: the published bytes
    assert status() == {"review": "up_to_date", "my-review": "up_to_date"}

    pages[url] = _review("b2")
    assert status() == {"review": "up_to_date", "my-review": "update_available"}
    assert cli_hub.do_update() is None
    assert on_disk() == {"review": _review("a1"), "my-review": renamed.replace("b1", "b2")}

    # The revoked list names published content, so the changed name must not hide the skill from it.
    published = bundle_content_hash(SkillBundle("review", {"SKILL.md": _review("b2")}, "url", url, "community"))
    listed = [skill_revocation.Revocation("bad", "2026-01-01", hash=published)]
    assert [skill_revocation.match_installed(hub.HubLockFile().get_installed(name), listed) is not None
            for name in ("review", "my-review")] == [False, True]

    assert uninstall_skill("my-review")[0]
    assert on_disk() == {"review": _review("a1")}


@pytest.mark.parametrize("extra, loaded_as", [("", ["my-review"]), ("  name: inner\n", [])])
def test_given_name_is_the_one_the_loader_reads_from_broken_yaml(hub_dirs, monkeypatch, extra, loaded_as):
    """The loader reads a header that is not valid YAML line by line; a name it would not use is refused."""
    skills, _ = hub_dirs
    page = f"---\nname: review\ndescription: Review this change: check tests\n{extra}---\n# Review\n"
    monkeypatch.setattr(hub, "_guarded_http_get", lambda url, **kw: SimpleNamespace(status_code=200, text=page))
    monkeypatch.setattr(cli_hub, "_sources", lambda: [UrlSource()])
    installed = cli_hub.do_install("https://example.org/a/SKILL.md", name_override="my-review", skip_confirm=True)
    assert bool(installed) is bool(loaded_as)
    assert [parse_frontmatter(p.read_text())[0]["name"] for p in iter_skill_index_files(skills, "SKILL.md")] == loaded_as


# "on" would be read back as a boolean, not a name; the skill list cuts a name after 64 characters.
@pytest.mark.parametrize("given", ["BAD NAME", "on", "a" * 65])
def test_unusable_given_name_is_refused_instead_of_ignored(hub_dirs, monkeypatch, given):
    skills, _ = hub_dirs
    monkeypatch.setattr(hub, "_guarded_http_get", lambda url, **kw: SimpleNamespace(status_code=200, text=_review("a")))
    monkeypatch.setattr(cli_hub, "_sources", lambda: [UrlSource()])
    assert cli_hub.do_install("https://example.org/a/SKILL.md", name_override=given, skip_confirm=True) is False
    assert list(iter_skill_index_files(skills, "SKILL.md")) == []


def test_reserved_well_known_name_reports_reason(hub_dirs, reserved_remote, capsys):
    skills, _ = hub_dirs
    identifier = "well-known:https://example.org/.well-known/skills/venv"
    assert cli_hub.do_install(identifier, skip_confirm=True) is False
    assert "Reserved skill name" in capsys.readouterr().out
    assert not (skills / "venv").exists()


def test_reserved_install_name_preserves_archive(hub_dirs):
    skills_dir, _ = hub_dirs
    bundle = _bundle()
    staged = quarantine_bundle(bundle)
    archive = skills_dir / ".archive"
    archive.mkdir()
    marker = archive / "marker"
    marker.write_bytes(b"saved")
    result = ScanResult(bundle.name, bundle.source, bundle.trust_level, "safe")

    with pytest.raises(ValueError, match="Reserved skill name"):
        install_from_quarantine(staged, ".archive", "", bundle, result)
    assert marker.read_bytes() == b"saved"
    assert (staged / "SKILL.md").is_file()


def test_concurrent_quarantines_of_one_name_never_share_a_tree(hub_dirs):
    first = quarantine_bundle(_bundle("---\nname: demo\n---\nfirst\n"))
    second = quarantine_bundle(_bundle("---\nname: demo\n---\nsecond\n"))

    assert first != second
    # The scanner names its result after the directory, so the bundle keeps its own name.
    assert first.name == second.name == "demo"
    assert (first / "SKILL.md").read_text(encoding="utf-8").endswith("first\n")
    assert (second / "SKILL.md").read_text(encoding="utf-8").endswith("second\n")

    discard_quarantine(first)
    assert not first.parent.exists()
    assert (second / "SKILL.md").exists()


@pytest.mark.require_symlinks
def test_symlinked_quarantine_root_is_refused(hub_dirs, tmp_path):
    _skills_dir, hub_dir = hub_dirs
    redirected = tmp_path / "redirected"
    redirected.mkdir()
    hub_dir.mkdir(parents=True)
    (hub_dir / "quarantine").symlink_to(redirected, target_is_directory=True)

    with pytest.raises(ValueError, match="quarantine directory"):
        quarantine_bundle(_bundle())
    assert not list(redirected.iterdir())


def test_install_from_quarantine_leaves_no_staging_dir(hub_dirs):
    _skills_dir, hub_dir = hub_dirs
    q_path = quarantine_bundle(_bundle())
    result = type("Scan", (), {"verdict": "safe", "scan_provenance": None})()

    install_dir = install_from_quarantine(q_path, "demo", "", _bundle(), result)

    assert (install_dir / "SKILL.md").exists()
    assert list((hub_dir / "quarantine").iterdir()) == []


def test_same_profile_install_queues_behind_the_running_one(hub_dirs, monkeypatch):
    """Profile create spawns one install per hub skill at once: each must wait its turn, not fail."""
    import tools.skills_hub_install as hub_install

    calls: list = []
    monkeypatch.setattr(cli_hub, "_install_skill", lambda *a, **k: calls.append(a) or (None, None, True))
    held, release, queued_at_lock = threading.Event(), threading.Event(), threading.Event()
    real_lock = hub_install.hub_install_lock

    def lock_seen_by_queued():
        if threading.current_thread() is queued:
            queued_at_lock.set()
        return real_lock()

    def other_install():
        with hub_install_lock():
            held.set()
            release.wait(10)

    holder = threading.Thread(target=other_install)
    holder.start()
    results: list = []
    queued = threading.Thread(target=lambda: results.append(cli_hub.do_install("official/demo", skip_confirm=True)))
    try:
        assert held.wait(10)
        monkeypatch.setattr(hub_install, "hub_install_lock", lock_seen_by_queued)
        queued.start()
        assert queued_at_lock.wait(10)  # reached the lock, so the window below exercises it
        queued.join(2.0)
        assert queued.is_alive() and calls == []  # waiting on the lock, not installing alongside
        release.set()
        queued.join(10)
    finally:
        release.set()
        holder.join(10)

    assert results == [True]
    assert len(calls) == 1


def test_scan_error_still_removes_the_staging_dir(hub_dirs, monkeypatch):
    _skills_dir, hub_dir = hub_dirs
    bundle = _bundle()
    bundle.metadata = {}
    source = type("Source", (), {"source_id": lambda self: "official"})()
    monkeypatch.setattr(cli_hub, "_sources", lambda: [source])
    monkeypatch.setattr(cli_hub, "_resolve_source_meta_and_bundle", lambda *_a: (None, bundle, source))
    monkeypatch.setattr(cli_hub, "_record_skill_install", lambda *a, **k: None)

    def _boom(*_a, **_k):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_hub, "_scan_quarantined", _boom)

    with pytest.raises(KeyboardInterrupt):
        cli_hub.do_install("official/demo", skip_confirm=True)
    assert list((hub_dir / "quarantine").iterdir()) == []


@pytest.mark.parametrize("exc", [OSError("disk full"), KeyboardInterrupt()], ids=["write-error", "interrupt"])
def test_failed_quarantine_write_leaves_no_partial_tree(hub_dirs, monkeypatch, exc):
    _skills_dir, hub_dir = hub_dirs
    bundle = SkillBundle(name="demo", files={"SKILL.md": "---\nname: demo\n---\n", "b.txt": "x"},
                         source="official", identifier="official/demo", trust_level="builtin")
    real_write = type(hub_dir).write_text

    def write_then_fail(self, *a, **k):
        if self.name == "b.txt":
            raise exc
        return real_write(self, *a, **k)

    monkeypatch.setattr(type(hub_dir), "write_text", write_then_fail)
    with pytest.raises(type(exc)):
        quarantine_bundle(bundle)
    assert list((hub_dir / "quarantine").iterdir()) == []
