"""Official skill installs must not die on a user-created category symlink.

Desktop Install cannot pass ``--category``. It derives ``research`` from
``official/research/searxng-search``. When ``skills/research`` is a symlink,
the path check used to refuse the install. The symlink guard stays — uninstall
must not ``rmtree`` through it — but an auto-derived category falls back to a
real directory under ``skills/`` unless the skill already exists behind the
symlink.
"""

import os
from contextlib import contextmanager
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

import hermes_cli.skills_hub as cli_hub
import tools.skills_hub as hub
import tools.skills_hub_install as hub_install
from tools.skills_guard import ScanResult
from tools.skills_hub_models import SkillBundle
from tools.skills_hub_official import OptionalSkillSource


def _bundle(name: str = "searxng-search", identifier: str = "official/research/searxng-search"):
    return SkillBundle(
        name=name, files={"SKILL.md": f"---\nname: {name}\n---\n"},
        source="official", identifier=identifier, trust_level="builtin",
    )


@contextmanager
def _session():
    yield


def _symlink_layout(tmp_path: Path, external_name: str = "external-research", *, relative_target: bool = False):
    skills = tmp_path / "skills"
    skills.mkdir()
    external = tmp_path / external_name
    external.mkdir(parents=True)
    target = Path("..") / external_name if relative_target else external
    (skills / "research").symlink_to(target, target_is_directory=True)
    return skills, external


def _stub_install_env(monkeypatch, tmp_path: Path, bundle, *, on_scan=None):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(hub, "skills_hub_http_session", _session)
    monkeypatch.setattr(cli_hub, "_sources", list)
    monkeypatch.setattr(cli_hub, "_pinned_sources", lambda *a, **k: [])
    monkeypatch.setattr(
        cli_hub, "_resolve_source_meta_and_bundle",
        lambda identifier, sources: (None, bundle, OptionalSkillSource()),
    )

    def _scan(*args, **kwargs):
        if on_scan:
            on_scan()
        return ScanResult(skill_name=bundle.name, source="official", trust_level="builtin", verdict="safe")

    monkeypatch.setattr(cli_hub, "_scan_quarantined", _scan)
    monkeypatch.setattr(cli_hub, "_print_tier1_advisory", lambda *a, **k: None)
    monkeypatch.setattr(cli_hub, "_announce_blueprint", lambda *a, **k: None)
    monkeypatch.setattr(cli_hub, "_finish_change", lambda *a, **k: None)


@pytest.mark.require_symlinks
def test_path_refusal_names_the_symlink_and_scopes_category_hint(tmp_path, monkeypatch):
    _skills, external = _symlink_layout(tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    # Without explicit --category (e.g. uninstall or existing-behind-symlink refusal),
    # do NOT suggest omitting --category.
    with pytest.raises(ValueError, match=r"research is a symlink to") as exc_default:
        hub_install._resolve_lock_install_path("research/searxng-search", "searxng-search")
    msg_default = str(exc_default.value)
    assert msg_default.startswith("Unsafe install path: research/searxng-search")
    assert "external-research" in msg_default or "symlink to" in msg_default
    assert "--category" not in msg_default

    # With explicit --category, name the workaround.
    with pytest.raises(ValueError, match=r"Omit --category") as exc_explicit:
        hub_install._resolve_lock_install_path(
            "research/searxng-search", "searxng-search", explicit_category=True,
        )
    assert "Omit --category" in str(exc_explicit.value)
    assert not (external / "searxng-search").exists()


@pytest.mark.require_symlinks
@pytest.mark.skipif(os.name != "posix", reason="target needs POSIX separators and literal colons")
def test_uninstall_refusal_prints_symlink_target_literally(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    target = "ext-[/red]-research:fire:"
    skills, external = _symlink_layout(tmp_path, external_name=target, relative_target=True)
    marker = external / "qmd" / "SKILL.md"
    marker.parent.mkdir()
    marker.write_bytes(b"keep me")
    lock = hub.HubLockFile()
    lock.record_install("qmd", "official", "official/research/qmd", "builtin", "safe",
                        "test-hash", "research/qmd", ["SKILL.md"])
    entry = lock.get_installed("qmd")

    buf = StringIO()
    console = Console(file=buf, force_terminal=False, highlight=False, width=80)
    assert cli_hub.do_uninstall("qmd", console, skip_confirm=True) is False
    text = buf.getvalue()
    assert "Error: Refusing to uninstall 'qmd'" in text
    assert f"research is a symlink to ../{target}" in text
    assert "--category" not in text
    assert (skills / "research").is_symlink()
    assert marker.read_bytes() == b"keep me"
    assert lock.get_installed("qmd") == entry


@pytest.mark.require_symlinks
def test_explicit_category_is_not_rewritten(tmp_path, monkeypatch):
    skills, _external = _symlink_layout(tmp_path)
    category, reason = hub_install.avoid_symlinked_category(
        "research", explicit=True, skills_dir=skills, skill_name="searxng-search",
    )
    assert category == "research"
    assert reason is None


@pytest.mark.require_symlinks
def test_auto_category_keeps_refusal_when_skill_exists_behind_symlink(tmp_path):
    skills, external = _symlink_layout(tmp_path)
    existing = external / "qmd"
    existing.mkdir()
    (existing / "SKILL.md").write_text("---\nname: qmd\n---\n", encoding="utf-8")

    # Installing flat would shadow the working skill behind the symlink with
    # "Ambiguous skill name 'qmd'". Keep the category so the path guard refuses.
    category, reason = hub_install.avoid_symlinked_category(
        "research", explicit=False, skills_dir=skills, skill_name="qmd",
    )
    assert category == "research"
    assert reason is None


@pytest.mark.require_symlinks
def test_auto_category_symlink_installs_flat_and_escapes_rich_markup(monkeypatch, tmp_path):
    # Target containing Rich closing tag "[/red]" must not raise MarkupError.
    skills, external = _symlink_layout(tmp_path, external_name="ext-[/red]-research", relative_target=True)
    _stub_install_env(monkeypatch, tmp_path, _bundle())

    buf = StringIO()
    bundle, outcome, installed = cli_hub._install_skill(
        "official/research/searxng-search", "", False,
        Console(file=buf, force_terminal=False, highlight=False, width=80), True,
        False, "", None,
    )
    text = buf.getvalue()
    assert installed is True
    assert outcome == "success"
    assert bundle.name == "searxng-search"
    assert (skills / bundle.name / "SKILL.md").read_text(encoding="utf-8") == bundle.files["SKILL.md"]
    assert hub.HubLockFile().get_installed(bundle.name)["install_path"] == bundle.name
    assert "research is a symlink" in text
    assert "Installing at 'searxng-search'" in text
    assert not (external / "searxng-search").exists()


def test_fallback_warning_quotes_control_characters_and_markup(monkeypatch, tmp_path):
    bundle = _bundle("bad\n:name", "official/re\nsearch/qmd")
    _stub_install_env(monkeypatch, tmp_path, bundle)
    monkeypatch.setattr(hub_install, "avoid_symlinked_category", lambda *a, **k: ("", "link\n[/red]:fire:"))
    buf = StringIO()
    cli_hub._install_skill("official/research/qmd", "", False, Console(file=buf, width=200), True, False, "", None)
    assert (r"Warning: not installing into 're\nsearch' because link\n[/red]:fire:. "
            r"Installing at 'bad\n:name' instead.") in buf.getvalue()


@pytest.mark.require_symlinks
@pytest.mark.parametrize("during_scan, force", [(False, False), (True, False), (False, True)])
def test_auto_category_preserves_unmanaged_flat_files(monkeypatch, tmp_path, during_scan, force):
    skills, external = _symlink_layout(tmp_path)
    dest = skills / "qmd"
    dest.mkdir()
    notes = dest / "notes.txt"

    def write_notes():
        notes.write_text("keep me", encoding="utf-8")

    if not during_scan:
        write_notes()
    _stub_install_env(monkeypatch, tmp_path, _bundle("qmd", "official/research/qmd"),
                      on_scan=write_notes if during_scan else None)

    buf = StringIO()
    _, outcome, installed = cli_hub._install_skill(
        "official/research/qmd", "", force, Console(file=buf, force_terminal=False), True, False, "", None,
    )
    assert notes.read_text(encoding="utf-8") == "keep me"
    assert installed is False
    assert outcome == "failed"
    assert "fallback directory 'qmd' must be empty" in buf.getvalue()
    assert not (dest / "SKILL.md").exists()
    assert not (external / "qmd").exists()
    assert hub.HubLockFile().get_installed("qmd") is None
    assert not any(hub._quarantine_dir().iterdir())


@pytest.mark.require_symlinks
def test_auto_category_can_reinstall_a_managed_flat_skill(monkeypatch, tmp_path):
    skills, _external = _symlink_layout(tmp_path)
    bundle = _bundle("qmd", "official/research/qmd")
    _stub_install_env(monkeypatch, tmp_path, bundle)
    dest = skills / "qmd"
    dest.mkdir()
    console = Console(file=StringIO())
    _, _, installed = cli_hub._install_skill(bundle.identifier, "", False, console, True, False, "", None)
    assert installed is True
    bundle.files["SKILL.md"] = "---\nname: qmd\n---\nUpdated\n"
    _, _, installed = cli_hub._install_skill(bundle.identifier, "", True, console, True, False, "", None)
    assert installed is True
    assert (dest / "SKILL.md").read_text(encoding="utf-8") == bundle.files["SKILL.md"]


@pytest.mark.require_symlinks
def test_reinstall_update_stays_flat_even_after_category_becomes_real_dir(monkeypatch, tmp_path):
    skills = tmp_path / "skills"
    skills.mkdir()
    # Category is now a real directory (symlink was later replaced by a real folder).
    (skills / "research").mkdir()
    _stub_install_env(monkeypatch, tmp_path, _bundle("qmd", "official/research/qmd"))

    buf = StringIO()
    _bundle_out, _outcome, installed = cli_hub._install_skill(
        "official/research/qmd", "", False,
        Console(file=buf, force_terminal=False, highlight=False), True,
        False, "qmd", None, reinstall_existing=True,
    )
    assert installed is True
    assert (skills / "qmd" / "SKILL.md").is_file()
    assert hub.HubLockFile().get_installed("qmd")["install_path"] == "qmd"
    assert not (skills / "research" / "qmd").exists()


@pytest.mark.require_symlinks
@pytest.mark.parametrize("first_category", ["", "web", "web/docs"])
def test_force_without_category_reuses_recorded_destination(tmp_path, monkeypatch, first_category):
    skills, external = _symlink_layout(tmp_path)
    bundle = _bundle("qmd", "official/research/qmd")
    _stub_install_env(monkeypatch, tmp_path, bundle)
    console = Console(file=StringIO())
    assert cli_hub._install_skill(bundle.identifier, first_category, False, console, True, False, "", None)[2]
    destination = skills / first_category / bundle.name
    if not first_category:
        (skills / "research").unlink()
        (skills / "research").mkdir()
    bundle.files["SKILL.md"] = "---\nname: qmd\n---\nUpdated\n"
    assert cli_hub._install_skill(bundle.identifier, "", True, console, True, False, "", None)[2]
    assert list(skills.rglob("SKILL.md")) == [destination / "SKILL.md"]
    assert (destination / "SKILL.md").read_text(encoding="utf-8") == bundle.files["SKILL.md"]
    assert hub.HubLockFile().get_installed("qmd")["install_path"] == destination.relative_to(skills).as_posix()
    assert cli_hub.do_uninstall("qmd", console, skip_confirm=True, invalidate_cache=False)
    assert not destination.exists()
    assert not (external / "qmd").exists()


@pytest.mark.require_symlinks
@pytest.mark.parametrize("category", ["research", "research/docs"])
@pytest.mark.parametrize("directory, declared", [("qmd", "other"), ("other", "qmd")])
def test_nested_loader_match_refuses_flat_fallback(tmp_path, monkeypatch, category, directory, declared):
    skills, external = _symlink_layout(tmp_path)
    nested = external / "tools" / directory
    nested.mkdir(parents=True)
    original = f"---\nname: {declared}\n---\nLocal copy\n"
    (nested / "SKILL.md").write_text(original, encoding="utf-8")
    bundle = _bundle("qmd", f"official/{category}/qmd")
    _stub_install_env(monkeypatch, tmp_path, bundle)
    console = Console(file=StringIO())
    assert cli_hub._install_skill(bundle.identifier, "", False, console, True, False, "", None)[2] is False
    assert not (skills / "qmd").exists()
    assert (nested / "SKILL.md").read_text(encoding="utf-8") == original
    assert hub.HubLockFile().get_installed("qmd") is None


@pytest.mark.require_symlinks
@pytest.mark.parametrize("during_fetch", [False, True])
def test_update_refusal_does_not_suggest_a_category_flag(tmp_path, monkeypatch, during_fetch):
    skills, external = _symlink_layout(tmp_path, external_name="ext-[/red]", relative_target=True)
    bundle = _bundle("qmd", "official/research/qmd")
    _stub_install_env(monkeypatch, tmp_path, bundle)
    monkeypatch.setattr("tools.skill_revocation.refresh", lambda: None)
    assert cli_hub.do_install(bundle.identifier, category="web", console=Console(file=StringIO()), skip_confirm=True)
    entry = hub.HubLockFile().get_installed("qmd")

    def redirect():
        (skills / "web").rename(skills / "saved")
        (skills / "web").symlink_to((skills / "research").readlink(), target_is_directory=True)

    def fetch(self, identifier):
        if not during_fetch:
            pytest.fail("an invalid install must not trigger a fetch")
        redirect()
        bundle.files["SKILL.md"] += "Updated\n"
        return bundle

    monkeypatch.setattr(OptionalSkillSource, "fetch", fetch)
    if not during_fetch:
        redirect()
    output = StringIO()
    assert cli_hub.do_update("qmd", console=Console(file=output), force=during_fetch) is False
    target = str((skills / "web").readlink()).replace("\\", "\\\\")
    assert f"web is a symlink to {target}" in output.getvalue()
    assert "--category" not in output.getvalue()
    assert "No updates available" not in output.getvalue()
    assert hub.HubLockFile().get_installed("qmd") == entry
    assert not (external / "qmd").exists()


@pytest.mark.require_symlinks
def test_force_rechecks_the_recorded_parent_before_reinstall(tmp_path, monkeypatch):
    skills, external = _symlink_layout(tmp_path)
    bundle = _bundle("qmd", "official/research/qmd")
    _stub_install_env(monkeypatch, tmp_path, bundle)
    console = Console(file=StringIO())
    assert cli_hub._install_skill(bundle.identifier, "web", False, console, True, False, "", None)[2]
    (skills / "web").rename(skills / "saved")
    (skills / "web").symlink_to(external, target_is_directory=True)
    entry = hub.HubLockFile().get_installed("qmd")
    assert cli_hub._install_skill(bundle.identifier, "", True, console, True, False, "", None)[2] is False
    assert hub.HubLockFile().get_installed("qmd") == entry
    assert not (external / "qmd").exists()
    assert not (skills / "qmd").exists()


@pytest.mark.require_symlinks
def test_invalid_path_refusal_prints_unwrapped_single_line(monkeypatch, tmp_path):
    _symlink_layout(
        tmp_path, external_name="very-long-external-research-dir", relative_target=True,
    )
    _stub_install_env(monkeypatch, tmp_path, _bundle())

    buf = StringIO()
    _bundle_out, outcome, installed = cli_hub._install_skill(
        "official/research/searxng-search", "research", False,
        Console(file=buf, force_terminal=False, highlight=False, width=80), True,
        False, "", None,
    )
    assert installed is False
    assert outcome == "failed"
    blocked_lines = [line for line in buf.getvalue().splitlines() if line.startswith("Installation blocked:")]
    assert len(blocked_lines) == 1
    assert "very-long-external-research-dir" in blocked_lines[0]
    assert "Omit --category" in blocked_lines[0]
