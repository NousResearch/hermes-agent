"""Tests for agent/skill_utils.py."""

import json

import os

import pytest

from agent.skill_utils import (
    _ENV_DETECT_CACHE,
    get_disabled_skill_names,
    get_external_skills_dirs,
    is_excluded_skill_path,
    is_skill_support_path,
    iter_skill_index_files,
    parse_config_string_list,
    parse_frontmatter,
    resolve_skill_config_values,
)












def test_skill_config_helpers_share_one_config_parse(tmp_path, monkeypatch):
    """Repeated skill config helpers should parse config.yaml only once."""
    from agent import skill_utils

    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    external = tmp_path / "external-skills"
    external.mkdir()
    config_path = hermes_home / "config.yaml"
    config_path.write_text(
        f"""
skills:
  disabled:
    - hidden-skill
  external_dirs:
    - {external}
  config:
    wiki:
      path: ~/wiki
""".strip(),
        encoding="utf-8",
    )
    import utils
    parse_count = 0
    real_load = utils.fast_safe_load

    def counting_load(stream):
        nonlocal parse_count
        parse_count += 1
        return real_load(stream)

    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    skill_utils._external_dirs_cache_clear()
    # The file config backend parses through utils.fast_safe_load.
    monkeypatch.setattr(utils, "fast_safe_load", counting_load)

    assert get_disabled_skill_names() == {"hidden-skill"}
    assert get_external_skills_dirs() == [external.resolve()]
    assert resolve_skill_config_values([
        {"key": "wiki.path", "description": "Wiki path"}
    ])["wiki.path"].endswith("/wiki")
    assert parse_count == 1


def _write_disabled_config(home, disabled: str) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        f"skills:\n  disabled:\n    - {disabled}\n", encoding="utf-8"
    )


class TestMultiprofileSkillConfigCache:
    """#141610: a multiplexed watcher rotates through up to ~32 published profile
    scopes plus the ambient one; one profile's cache miss must not evict every
    other profile's unchanged entry."""

    @staticmethod
    def _patch_config_parser(monkeypatch, parse):
        """Route config.yaml parses through *parse(text)*: the backend parses with
        ``utils.fast_safe_load`` on the open file."""
        import utils

        real = utils.fast_safe_load
        monkeypatch.setattr(utils, "fast_safe_load", lambda stream: parse(stream.read(), real))

    @staticmethod
    def _load_under(home) -> list:
        from agent import skill_utils
        from hermes_constants import (
            reset_hermes_home_override,
            set_hermes_home_override,
        )

        token = set_hermes_home_override(str(home))
        try:
            return skill_utils._load_skill_config()["skills"]["disabled"]
        finally:
            reset_hermes_home_override(token)

    def test_watcher_rotation_reparses_no_unchanged_config(self, tmp_path, monkeypatch):
        homes = [tmp_path / f"scope-{i:02d}" for i in range(33)]
        for i, home in enumerate(homes):
            _write_disabled_config(home, f"skill-{i:02d}")
        parse_count = 0

        def counting_parse(text, real):
            nonlocal parse_count
            parse_count += 1
            return real(text)

        self._patch_config_parser(monkeypatch, counting_parse)

        for _ in range(3):
            for i, home in enumerate(homes):
                assert self._load_under(home) == [f"skill-{i:02d}"]

        assert parse_count == 33

    def test_editing_one_profile_reparses_only_that_profile(
        self, tmp_path, monkeypatch
    ):
        first, second = tmp_path / "first", tmp_path / "second"
        _write_disabled_config(first, "old-disabled")
        _write_disabled_config(second, "second-disabled")
        parse_count = 0

        def counting_parse(text, real):
            nonlocal parse_count
            parse_count += 1
            return real(text)

        self._patch_config_parser(monkeypatch, counting_parse)
        assert self._load_under(first) == ["old-disabled"]
        assert self._load_under(second) == ["second-disabled"]

        # A different length changes st_size, so the signature must change even on
        # filesystems whose mtime granularity misses a quick rewrite.
        (first / "config.yaml").write_text(
            "skills:\n  disabled:\n    - new-disabled-name\n", encoding="utf-8"
        )
        assert self._load_under(first) == ["new-disabled-name"]
        assert self._load_under(second) == ["second-disabled"]
        assert parse_count == 3


class TestUnparsableConfigKeepsLastGood:
    """#148812: a config.yaml caught mid-write (truncate-then-write, half-synced file) used to
    read as ``{}``, so every disabled skill came back and trusted project dirs looked untrusted
    until the next good parse. The skill readers now keep the last good config."""

    BROKEN = "skills:\n  disabled: [airtable,\n"

    @staticmethod
    def _write_good(home) -> None:
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text(
            f"skills:\n  disabled: [airtable, notion]\n  trusted_project_dirs: [{home / 'repo'}]\n",
            encoding="utf-8",
        )

    def test_same_process_keeps_last_good_skill_config(self, tmp_path, monkeypatch, capsys):
        from agent.skill_utils import is_project_root_trusted

        home = tmp_path / ".hermes"
        self._write_good(home)
        monkeypatch.setenv("HERMES_HOME", str(home))
        assert get_disabled_skill_names() == {"airtable", "notion"}
        assert is_project_root_trusted(home / "repo")

        (home / "config.yaml").write_text(self.BROKEN, encoding="utf-8")

        assert get_disabled_skill_names() == {"airtable", "notion"}
        assert is_project_root_trusted(home / "repo")
        # The one warning says what is actually in force, not "running on default settings".
        warning = capsys.readouterr().err
        assert "settings it loaded before the edit" in warning, warning

    def test_fresh_process_recovers_from_the_last_good_copy(self, tmp_path):
        import os
        import subprocess
        import sys
        from pathlib import Path

        home = tmp_path / ".hermes"
        self._write_good(home)
        env = {**os.environ, "HERMES_HOME": str(home)}
        read = [sys.executable, "-c",
                "from agent.skill_utils import get_disabled_skill_names as g; print(sorted(g()))"]
        # A Hermes process loads its config at start, which keeps the good copy a later one recovers.
        start = [sys.executable, "-c", "from hermes_cli.config import load_config; load_config()"]
        repo = Path(__file__).resolve().parents[2]
        subprocess.run(start, cwd=repo, env=env, capture_output=True, text=True, timeout=120, check=True)
        good = subprocess.run(read, cwd=repo, env=env, capture_output=True, text=True, timeout=120, check=False)
        assert good.stdout.strip() == "['airtable', 'notion']", good.stderr

        (home / "config.yaml").write_text(self.BROKEN, encoding="utf-8")
        broken = subprocess.run(read, cwd=repo, env=env, capture_output=True, text=True, timeout=120, check=False)
        assert broken.stdout.strip().splitlines()[-1] == "['airtable', 'notion']", broken.stderr
        assert "your last good settings" in broken.stderr, broken.stderr


def test_configured_home_paths_expand_against_the_tool_home(tmp_path, monkeypatch):
    """#12260: a configured ``${HOME}`` / ``~`` skill path resolves against the HOME tools see, so
    the config must reach the skill reader unexpanded (the shared expanding loaders resolve
    ``${HOME}`` against the control process first)."""
    from agent import skill_utils

    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        "skills:\n  config:\n    wiki:\n      path: ${HOME}/wiki\n    notes:\n      path: ~/notes\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HOME", str(tmp_path / "control-home"))
    monkeypatch.setattr(skill_utils, "get_subprocess_home", lambda: str(tmp_path / "tool-home"))

    resolved = resolve_skill_config_values([{"key": "wiki.path"}, {"key": "notes.path"}])

    assert resolved == {"wiki.path": str(tmp_path / "tool-home" / "wiki"),
                        "notes.path": str(tmp_path / "tool-home" / "notes")}


class TestParseConfigStringList:
    """#86661: `hermes config set` and JSON-mode editor saves store lists as
    quoted strings (e.g. '["a","b"]'). Treating such a string as a single name
    made curated disabled lists silently filter nothing."""

    def test_python_literal_array_string_parses(self):
        # `hermes config set` can persist single-quoted Python-literal forms.
        assert parse_config_string_list("['skill-a']") == ["skill-a"]

    def test_scalar_string_means_one_name(self):
        # #13026: a scalar string still names a single entry.
        assert parse_config_string_list("skill-a") == ["skill-a"]

    def test_real_list_passes_through(self):
        assert parse_config_string_list(["skill-a", "skill-b"]) == [
            "skill-a",
            "skill-b",
        ]
        assert parse_config_string_list(("skill-a",)) == ["skill-a"]

    def test_none_returns_empty(self):
        assert parse_config_string_list(None) == []

    def test_malformed_json_falls_back_to_single_name(self):
        assert parse_config_string_list('["skill-a"') == ['["skill-a"']

    def test_empty_array_string_returns_empty(self):
        assert parse_config_string_list("[]") == []


class TestDisabledSkillsJsonArrayString:
    """The skills.disabled setting must honor a JSON-array string form, not
    treat the whole string as one dead skill name (#86661)."""

    def test_get_disabled_skill_names_parses_json_array_string(
        self, tmp_path, monkeypatch
    ):
        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        (hermes_home / "config.yaml").write_text(
            "skills:\n  disabled: '[\"skill-a\",\"skill-b\"]'\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        assert get_disabled_skill_names() == {"skill-a", "skill-b"}


@pytest.mark.parametrize("platform_value, expected", [
    ("{telegram: [skill-b]}", {"skill-a", "skill-b"}),
    ("[skill-b]", {"skill-a"}),
    ("skill-b", {"skill-a"}),
])
def test_managed_scope_disabled_skills_apply_when_the_profile_sets_none(tmp_path, monkeypatch, platform_value, expected):
    """A skill the managed config disables stays disabled in the skill index, as load_config()
    and the skill_view gate report it, while the profile's own config.yaml sets no skills."""
    from hermes_cli import managed_scope
    from hermes_cli.config import load_config
    from tools.skills_tool import _is_skill_disabled

    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text(
        f"skills:\n  disabled: [skill-a]\n  platform_disabled: {platform_value}\n", encoding="utf-8")
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text("skills: {}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    managed_scope.invalidate_managed_cache()
    try:
        assert load_config()["skills"]["disabled"] == ["skill-a"]
        assert _is_skill_disabled("skill-a")
        assert get_disabled_skill_names() == {"skill-a"}
        monkeypatch.setenv("HERMES_PLATFORM", "telegram")
        assert get_disabled_skill_names() == expected
        assert get_disabled_skill_names("telegram") == expected
    finally:
        managed_scope.invalidate_managed_cache()



def test_skill_config_home_vars_use_subprocess_home(tmp_path, monkeypatch):
    """``~`` / ``$HOME`` / ``${HOME}`` defaults resolve against the HOME tools receive, not the
    control process HOME; other variables keep normal expansion (#12260)."""
    from agent import skill_utils

    # A backslash in the home path must not be read as a regex-replacement escape.
    hermes_home = tmp_path / "da\\ta"
    subprocess_home = hermes_home / "home"
    subprocess_home.mkdir(parents=True)
    (hermes_home / "config.yaml").write_text("", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("HOME", str(hermes_home))
    monkeypatch.setenv("TERMINAL_HOME_MODE", "profile")
    monkeypatch.setenv("PROJECT_ROOT", "/proj")
    monkeypatch.setenv("LEAF", "leaf")

    resolved = resolve_skill_config_values([
        {"key": "wiki.home_var", "default": "$HOME/wiki"},
        {"key": "wiki.braced_home", "default": "${HOME}/notes"},
        {"key": "wiki.tilde", "default": "~/scratch"},
        {"key": "wiki.other_var", "default": "${PROJECT_ROOT}/cache"},
        {"key": "wiki.tilde_var", "default": "~/$LEAF"},
    ])

    assert resolved["wiki.home_var"] == str(subprocess_home / "wiki")
    assert resolved["wiki.braced_home"] == str(subprocess_home / "notes")
    assert resolved["wiki.tilde"] == str(subprocess_home / "scratch")
    assert resolved["wiki.other_var"] == "/proj/cache"
    assert resolved["wiki.tilde_var"] == str(subprocess_home / "leaf")


def test_speculative_skill_walk_is_bounded_and_stoppable(tmp_path):
    for subdir in ("a", "b"):
        (tmp_path / subdir).mkdir()
        (tmp_path / subdir / "SKILL.md").touch()
    assert len(list(iter_skill_index_files(tmp_path, "SKILL.md", limit=1))) == 1
    assert not list(iter_skill_index_files(tmp_path, "SKILL.md", stopping=lambda: True))
    assert len(list(iter_skill_index_files(tmp_path, "SKILL.md"))) == 2


def test_speculative_skill_walk_limits_wide_directories(tmp_path, monkeypatch):
    import os
    from contextlib import contextmanager

    for i in range(100):
        (tmp_path / str(i)).touch()
    scanned = []
    scandir = os.scandir

    @contextmanager
    def counted(path):
        with scandir(path) as entries:
            yield (entry for entry in entries if not scanned.append(entry.name))

    with monkeypatch.context() as patch:
        patch.setattr(os, 'scandir', counted)
        assert not list(iter_skill_index_files(tmp_path, "SKILL.md", limit=1))
        assert len(scanned) == 32
        scanned.clear()
        assert not list(iter_skill_index_files(tmp_path, "SKILL.md", limit=1, stopping=lambda: len(scanned) >= 3))
        assert len(scanned) == 3


def test_speculative_skill_walk_limits_sparse_descent(tmp_path):
    deep = tmp_path.joinpath(*(['empty'] * 10))
    deep.mkdir(parents=True)
    skill = deep / "SKILL.md"
    skill.touch()
    assert not list(iter_skill_index_files(tmp_path, "SKILL.md", limit=1))
    assert list(iter_skill_index_files(tmp_path, "SKILL.md")) == [skill]


def test_iter_skill_index_files_prunes_skill_support_dirs(tmp_path):
    """Archived package SKILL.md files under support dirs are not active skills."""
    real = tmp_path / "umbrella"
    real.mkdir()
    (real / "SKILL.md").write_text("---\nname: umbrella\n---\n", encoding="utf-8")

    package = real / "references" / "old-skill-package"
    package.mkdir(parents=True)
    (package / "SKILL.md").write_text("---\nname: old-skill\n---\n", encoding="utf-8")
    (package / "DESCRIPTION.md").write_text(
        "---\ndescription: archived package\n---\n", encoding="utf-8"
    )

    script_package = real / "scripts" / "helper-skill"
    script_package.mkdir(parents=True)
    (script_package / "SKILL.md").write_text("---\nname: helper\n---\n", encoding="utf-8")

    found = list(iter_skill_index_files(tmp_path, "SKILL.md"))
    desc_found = list(iter_skill_index_files(tmp_path, "DESCRIPTION.md"))

    assert found == [real / "SKILL.md"]
    assert desc_found == []
    assert is_skill_support_path(package / "SKILL.md") is True
    assert is_excluded_skill_path(package / "SKILL.md") is True


def test_iter_skill_index_files_keeps_support_named_categories(tmp_path):
    """A category named scripts/templates/assets/references is still valid."""
    scripts_skill = tmp_path / "scripts" / "bash-helper"
    scripts_skill.mkdir(parents=True)
    (scripts_skill / "SKILL.md").write_text(
        "---\nname: bash-helper\n---\n", encoding="utf-8"
    )

    templates_skill = tmp_path / "templates" / "deck-template"
    templates_skill.mkdir(parents=True)
    (templates_skill / "SKILL.md").write_text(
        "---\nname: deck-template\n---\n", encoding="utf-8"
    )

    found = list(iter_skill_index_files(tmp_path, "SKILL.md"))

    assert found == [scripts_skill / "SKILL.md", templates_skill / "SKILL.md"]
    assert is_skill_support_path(scripts_skill / "SKILL.md") is False
    assert is_excluded_skill_path(scripts_skill / "SKILL.md") is False


def test_skill_support_path_uses_explicit_discovery_root_not_cwd(tmp_path, monkeypatch):
    discovery_root = tmp_path / "site-packages" / "skills"
    umbrella = discovery_root / "category" / "umbrella"
    nested = umbrella / "references" / "archived" / "SKILL.md"
    nested.parent.mkdir(parents=True)
    (umbrella / "SKILL.md").write_text("---\nname: umbrella\n---\n", encoding="utf-8")
    nested.write_text("---\nname: archived\n---\n", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    relative = nested.relative_to(discovery_root)
    assert is_skill_support_path(relative, root=discovery_root) is True
    assert is_excluded_skill_path(relative, root=discovery_root) is True


@pytest.mark.require_symlinks
def test_iter_skill_index_files_prunes_symlink_loops_and_keeps_siblings(tmp_path):
    """Symlink cycles (self-loop and mutual cycle) must not repeat; sibling links stay discoverable."""
    skills = tmp_path / "skills"
    skills.mkdir()
    # Self-loop: skills/a/self -> skills/a
    a = skills / "a"
    a.mkdir()
    (a / "SKILL.md").write_text("---\nname: a\n---\n", encoding="utf-8")
    (a / "self").symlink_to(a, target_is_directory=True)
    # Mutual cycle outside the tree: x/to_y -> y, y/to_x -> x
    ext_x, ext_y = tmp_path / "ext_x", tmp_path / "ext_y"
    ext_x.mkdir()
    ext_y.mkdir()
    (ext_x / "SKILL.md").write_text("---\nname: x\n---\n", encoding="utf-8")
    (ext_y / "SKILL.md").write_text("---\nname: y\n---\n", encoding="utf-8")
    (ext_x / "to_y").symlink_to(ext_y, target_is_directory=True)
    (ext_y / "to_x").symlink_to(ext_x, target_is_directory=True)
    (skills / "x").symlink_to(ext_x, target_is_directory=True)
    # Sibling symlinks to the same shared skill (not a cycle)
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "SKILL.md").write_text("---\nname: shared\n---\n", encoding="utf-8")
    for cat in ("cat1", "cat2"):
        (skills / cat).mkdir()
        (skills / cat / "shared").symlink_to(shared, target_is_directory=True)

    found = list(iter_skill_index_files(skills, "SKILL.md"))
    assert found == sorted([
        skills / "a" / "SKILL.md",
        skills / "cat1" / "shared" / "SKILL.md",
        skills / "cat2" / "shared" / "SKILL.md",
        skills / "x" / "SKILL.md",
        skills / "x" / "to_y" / "SKILL.md",
    ])


def test_iter_skill_index_files_skips_unreadable_redirect(tmp_path, monkeypatch):
    """A directory link the process cannot traverse (e.g. Windows WinError 448)
    must be pruned without aborting the walk; readable siblings stay indexed."""
    from agent import skill_utils

    skills = tmp_path / "skills"
    plain = skills / "plain"
    plain.mkdir(parents=True)
    (plain / "SKILL.md").write_text("---\nname: plain\n---\n", encoding="utf-8")
    blocked = skills / "blocked"
    blocked.mkdir()
    (blocked / "SKILL.md").write_text("---\nname: blocked\n---\n", encoding="utf-8")

    real_realpath = os.path.realpath
    blocked_key = os.path.normcase(os.path.abspath(str(blocked)))

    def fake_is_redirect(entry):
        return os.path.normcase(os.path.abspath(entry.path)) == blocked_key

    def fake_realpath(path, *args, **kwargs):
        if os.path.normcase(os.path.abspath(str(path))) == blocked_key:
            raise OSError(448, "untrusted mount point", str(path))
        return real_realpath(path, *args, **kwargs)

    monkeypatch.setattr(skill_utils, "_is_redirect", fake_is_redirect)
    monkeypatch.setattr(skill_utils.os.path, "realpath", fake_realpath)

    found = list(iter_skill_index_files(skills, "SKILL.md"))
    assert found == [plain / "SKILL.md"]


class TestNormalizeSkillLookupName:
    def test_relative_path_unchanged(self, tmp_path, monkeypatch):
        from agent.skill_utils import normalize_skill_lookup_name

        # Relative identifiers early-return before any root lookup.
        assert normalize_skill_lookup_name("foo/bar") == "foo/bar"


    def test_absolute_via_symlink_uses_lexical_relative_path(self, tmp_path, monkeypatch):
        from agent.skill_utils import normalize_skill_lookup_name

        skills_dir = tmp_path / "skills"
        skills_dir.mkdir()
        external = tmp_path / "external" / "my-skill"
        external.mkdir(parents=True)
        link = skills_dir / "my-skill"
        try:
            link.symlink_to(external)
        except OSError:
            pytest.skip("Symlinks not supported")
        monkeypatch.setattr("tools.skills_tool.SKILLS_DIR", skills_dir)
        assert normalize_skill_lookup_name(str(link)) == "my-skill"



# ── parse_frontmatter: UTF-8 BOM tolerance ─────────────────────────────────


class TestParseFrontmatterBOM:
    """A UTF-8 BOM (U+FEFF) on a Windows-saved SKILL.md must not defeat
    frontmatter parsing.

    Notepad and PowerShell ``>`` prepend a BOM when saving UTF-8;
    ``read_text(encoding="utf-8")`` (what ``_parse_skill_file`` uses) keeps
    it, so the bytes handed to ``parse_frontmatter`` start with a BOM ahead of
    the ``---`` fence. Before the fix the ``startswith("---")`` check returned
    False and the whole frontmatter was silently dropped — the skill loaded
    nameless, platform gating fell open, and env-var/config setup never fired.
    """

    SKILL = (
        "---\n"
        "name: my-skill\n"
        "description: Does a thing.\n"
        "platforms: [macos]\n"
        "metadata:\n"
        "  hermes:\n"
        "    config:\n"
        "      - key: my.key\n"
        "        description: A configured value\n"
        "---\n\n"
        "# My Skill\n\nBody text.\n"
    )

    def test_bom_frontmatter_matches_plain(self):
        plain_fm, plain_body = parse_frontmatter(self.SKILL)
        bom_fm, bom_body = parse_frontmatter("\ufeff" + self.SKILL)
        assert bom_fm == plain_fm
        assert bom_body == plain_body
        assert bom_fm["name"] == "my-skill"
        assert bom_fm["description"] == "Does a thing."


class TestBOMToleranceSiblingSites:
    """The BOM fix must cover every independent frontmatter parser, not just
    the canonical ``parse_frontmatter`` — several modules reimplement the
    ``---`` fence check locally."""

    SKILL = "---\nname: bom-skill\ndescription: Saved by Notepad\n---\n\n# Body\n"


    def test_prompt_builder_strips_bom_frontmatter(self):
        # A BOM'd context file (AGENTS.md etc.) must not leak raw
        # frontmatter into the system prompt.
        from agent.prompt_builder import _strip_yaml_frontmatter

        out = _strip_yaml_frontmatter("\ufeff---\nfoo: bar\n---\nBody text\n")
        assert out.strip() == "Body text"

    def test_blueprints_split_frontmatter_bom(self):
        # str.lstrip() does NOT strip U+FEFF (it is not whitespace), so the
        # pre-existing lstrip() in _split_frontmatter never covered it.
        from cron.skill_blueprints import _split_frontmatter

        fm = _split_frontmatter("\ufeff---\nname: bp\n---\nbody")
        assert fm is not None
        assert fm.get("name") == "bp"


# parse_frontmatter — date/time coercion
#
# SafeLoader turns an unquoted ``date: 2025-12-01`` into a ``datetime.date``,
# which is not JSON serializable. Since agentskills.io defines ``metadata:`` as
# arbitrary key-value, a spec-valid SKILL.md can carry such a value, and every
# downstream ``json.dumps`` of skill metadata (e.g. skill_view) then fails with
# "Object of type date is not JSON serializable". Coerce temporal values to ISO
# strings at parse time so frontmatter stays JSON-safe.


def test_parse_frontmatter_coerces_nested_metadata_dates():
    content = (
        "---\n"
        "name: demo\n"
        "metadata:\n"
        "  released: 2025-12-01\n"
        "  when: 2025-12-01 09:30:00\n"
        "  releases:\n"
        "    2025-12-01: launched\n"
        "---\nbody\n"
    )
    fm, _ = parse_frontmatter(content)
    assert fm["metadata"]["released"] == "2025-12-01"
    assert fm["metadata"]["when"] == "2025-12-01T09:30:00"
    assert fm["metadata"]["releases"] == {"2025-12-01": "launched"}
    json.dumps(fm)  # must not raise


def test_parse_frontmatter_keeps_yaml_aliases_shared():
    levels = "".join(f"a{i}: &a{i} [*a{i - 1}, *a{i - 1}]\n" for i in range(1, 40))
    fm, _ = parse_frontmatter(f"---\nname: demo\na0: &a0 [2025-12-01]\n{levels}---\nbody\n")
    assert fm["a39"][0] is fm["a39"][1]  # one copy per node; copying per use would never finish
    assert fm["a0"] == ["2025-12-01"]


# Broken frontmatter: fail open, but never fail silent


def _index_warnings(caplog, skills):
    from agent import prompt_builder as pb

    with caplog.at_level("WARNING"):
        pb._build_skills_system_prompt_inner(skills, [], None, None, None)
    return [r.getMessage() for r in caplog.records]


@pytest.mark.parametrize("content", [
    "---\nname: x\ndescription: y\n\n# Body, no closing fence\n",
    "---\n- just\n- a list\n---\nbody",
])
def test_listed_skill_with_broken_frontmatter_warns_with_its_path(caplog, tmp_path, monkeypatch, content):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    skill = tmp_path / "skills" / "broken" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text(content, encoding="utf-8")
    assert any(str(skill) in m and "no usable description" in m for m in _index_warnings(caplog, tmp_path / "skills"))


def test_no_warning_for_valid_cut_or_unlisted_skills(caplog, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("skills:\n  disabled: [off]\n", encoding="utf-8")
    for name, header in {"ok": "description: fine", "off": "category: x",
                         "other-os": "platforms: [no-such-os]", "other-env": "environments: [s6]"}.items():
        skill = tmp_path / "skills" / name / "SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text(f"---\nname: {name}\n{header}\n---\nBody\n", encoding="utf-8")
    monkeypatch.setitem(_ENV_DETECT_CACHE, "s6", False)
    with caplog.at_level("WARNING"):
        assert parse_frontmatter("# Just a heading\n\nBody.\n")[0] == {}
        # skills_list and others pass the first 4000 chars, which can end inside a long valid header.
        parse_frontmatter(("---\nname: ok\nnotes: " + "x" * 5000 + "\n---\nBody\n")[:4000])
    assert _index_warnings(caplog, tmp_path / "skills") == []
