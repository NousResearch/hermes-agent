"""Official skill installs must not die on a user-created category symlink.

Desktop Install cannot pass ``--category``. It derives ``research`` from
``official/research/searxng-search``. When ``skills/research`` is a symlink,
the path check used to refuse the install. The symlink guard stays — uninstall
must not ``rmtree`` through it — but an auto-derived category falls back to a
real directory under ``skills/`` unless the skill already exists behind the
symlink.
"""

from contextlib import contextmanager
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

import hermes_cli.skills_hub as cli_hub
import tools.skills_hub as hub
import tools.skills_hub_install as hub_install
from tools.skills_guard import ScanResult
from tools.skills_hub_official import OptionalSkillSource


def _bundle(name: str = "searxng-search", identifier: str = "official/research/searxng-search"):
    return type("Bundle", (), {
        "name": name,
        "files": {"SKILL.md": f"---\nname: {name}\n---\n"},
        "source": "official",
        "identifier": identifier,
        "trust_level": "builtin",
        "metadata": {},
    })()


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


def _stub_install_env(monkeypatch, tmp_path: Path, skills: Path, bundle, on_install):
    monkeypatch.setattr(hub, "SKILLS_DIR", skills)
    monkeypatch.setattr(hub, "ensure_hub_dirs", lambda: None)
    monkeypatch.setattr(hub, "skills_hub_http_session", _session)
    monkeypatch.setattr(hub, "HubLockFile", lambda: type("Lock", (), {
        "get_installed": lambda self, name: None,
    })())
    monkeypatch.setattr(cli_hub, "_sources", list)
    monkeypatch.setattr(cli_hub, "_pinned_sources", lambda *a, **k: [])
    monkeypatch.setattr(
        cli_hub, "_resolve_source_meta_and_bundle",
        lambda identifier, sources: (None, bundle, OptionalSkillSource()),
    )
    monkeypatch.setattr(hub_install, "quarantine_bundle", lambda b: tmp_path / "q")
    monkeypatch.setattr(cli_hub, "_scan_quarantined", lambda *a, **k: ScanResult(
        skill_name=bundle.name, source="official", trust_level="builtin", verdict="safe",
    ))
    monkeypatch.setattr(cli_hub, "_print_tier1_advisory", lambda *a, **k: None)
    monkeypatch.setattr(cli_hub, "_announce_blueprint", lambda *a, **k: None)
    monkeypatch.setattr(cli_hub, "_finish_change", lambda *a, **k: None)
    monkeypatch.setattr(hub_install, "install_from_quarantine", on_install)


@pytest.mark.require_symlinks
def test_path_refusal_names_the_symlink_and_scopes_category_hint(tmp_path, monkeypatch):
    skills, external = _symlink_layout(tmp_path)
    monkeypatch.setattr(hub, "SKILLS_DIR", skills)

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
    skills, external = _symlink_layout(tmp_path, external_name="ext-[/red]-research")
    seen = {}

    def _install(q, name, category, bundle, result):
        seen["category"] = category
        seen["name"] = name
        dest = skills / name
        dest.mkdir()
        return dest

    _stub_install_env(monkeypatch, tmp_path, skills, _bundle(), _install)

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
    assert seen == {"category": "", "name": "searxng-search"}
    assert "research is a symlink" in text
    assert "Installing at 'searxng-search'" in text
    assert not (external / "searxng-search").exists()


@pytest.mark.require_symlinks
def test_reinstall_update_stays_flat_even_after_category_becomes_real_dir(monkeypatch, tmp_path):
    skills = tmp_path / "skills"
    skills.mkdir()
    # Category is now a real directory (symlink was later replaced by a real folder).
    (skills / "research").mkdir()
    seen = {}

    def _install(q, name, category, bundle, result):
        seen["category"] = category
        seen["name"] = name
        dest = skills / name
        dest.mkdir(exist_ok=True)
        return dest

    _stub_install_env(monkeypatch, tmp_path, skills, _bundle("qmd", "official/research/qmd"), _install)

    buf = StringIO()
    _bundle_out, _outcome, installed = cli_hub._install_skill(
        "official/research/qmd", "", False,
        Console(file=buf, force_terminal=False, highlight=False), True,
        False, "qmd", None, reinstall_existing=True,
    )
    assert installed is True
    assert seen == {"category": "", "name": "qmd"}
    assert not (skills / "research" / "qmd").exists()


@pytest.mark.require_symlinks
def test_invalid_path_refusal_prints_unwrapped_single_line(monkeypatch, tmp_path):
    skills, _external = _symlink_layout(
        tmp_path, external_name="very-long-external-research-dir", relative_target=True,
    )
    _stub_install_env(monkeypatch, tmp_path, skills, _bundle(), lambda *a, **k: skills / "never")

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
