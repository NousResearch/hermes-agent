"""Concurrent Skills Hub installs/scans stay isolated (#138805): each quarantine is its own tree,
the quarantine root cannot be redirected, and one profile runs one install at a time."""

import threading

import pytest

import hermes_cli.skills_hub as cli_hub
import tools.skills_hub as hub
from tools.skills_hub_install import (
    discard_quarantine, hub_install_lock, install_from_quarantine, quarantine_bundle,
)
from tools.skills_guard import ScanResult
from tools.skills_hub_models import SkillBundle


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


_V1 = "---\nname: demo\ndescription: Demo skill.\n---\noriginal body\n"


def _install_v1():
    """A clean hub install of ``demo`` in the sandboxed profile's skills dir, where the skill
    tools (and so a /skills approve replay) resolve it too."""
    result = type("Scan", (), {"verdict": "safe", "scan_provenance": None})()
    return install_from_quarantine(quarantine_bundle(_bundle(_V1)), "demo", "", _bundle(_V1), result)


def test_update_keeps_an_approved_edit_that_lands_during_the_fetch(monkeypatch):
    """The local-edit check runs before the slow fetch/scan; a /skills approve landing in that
    window must survive the update instead of being rmtree-replaced."""
    import tools.skills_hub_install as hub_install
    from tools.skill_manager_tool import apply_skill_pending

    install_dir = _install_v1()
    recorded = hub.HubLockFile().get_installed("demo")["content_hash"]
    source = type("Source", (), {"source_id": lambda self: "official"})()
    v2 = _bundle(_V1.replace("original body", "upstream v2"))
    v2.metadata = {}
    monkeypatch.setattr(hub_install, "check_for_skill_updates", lambda **_k: [{
        "name": "demo", "identifier": "official/demo", "source": "official", "status": "update_available"}])
    monkeypatch.setattr(cli_hub, "_sources", lambda: [source])
    monkeypatch.setattr(cli_hub, "_resolve_source_meta_and_bundle", lambda *_a: (None, v2, source))

    def scan_while_approval_lands(_c, _q_path, *_a, **_k):
        out = apply_skill_pending({"action": "patch", "name": "demo",
                                   "old_string": "original body", "new_string": "approved edit"})
        assert '"success": true' in out
        return ScanResult(skill_name="demo", source="official", trust_level="builtin", verdict="safe")

    monkeypatch.setattr(cli_hub, "_scan_quarantined", scan_while_approval_lands)
    monkeypatch.setattr(cli_hub, "_print_tier1_advisory", lambda *_a: None)

    assert cli_hub.do_update() is False
    assert "approved edit" in (install_dir / "SKILL.md").read_text(encoding="utf-8")
    assert hub.HubLockFile().get_installed("demo")["content_hash"] == recorded


@pytest.mark.require_symlinks
def test_replacement_waits_for_the_skill_lock_and_malformed_bundles_never_remove_it(tmp_path):
    """Final validation + rmtree + record run under the same per-skill lock an approval holds, and
    a bundle refused for a symlink leaves the installed copy untouched."""
    from tools.skill_manager_tool import _skill_mutation_lock

    install_dir = _install_v1()
    result = type("Scan", (), {"verdict": "safe", "scan_provenance": None})()
    v2 = _bundle(_V1.replace("original body", "upstream v2"))

    bad = quarantine_bundle(v2)
    (bad / "leak").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="symlink"):
        install_from_quarantine(bad, "demo", "", v2, result)
    assert "original body" in (install_dir / "SKILL.md").read_text(encoding="utf-8")

    held, release, done = threading.Event(), threading.Event(), threading.Event()

    def approval():
        with _skill_mutation_lock("demo"):
            held.set()
            release.wait(10)

    holder = threading.Thread(target=approval)
    holder.start()
    replaced = threading.Thread(target=lambda: (install_from_quarantine(
        quarantine_bundle(v2), "demo", "", v2, result), done.set()))
    try:
        assert held.wait(10)
        replaced.start()
        assert not done.wait(2.0)  # queued behind the approval, not replacing alongside it
        assert "original body" in (install_dir / "SKILL.md").read_text(encoding="utf-8")
        release.set()
        assert done.wait(10)
    finally:
        release.set()
        holder.join(10)
        replaced.join(10)
    assert "upstream v2" in (install_dir / "SKILL.md").read_text(encoding="utf-8")
