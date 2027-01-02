from argparse import Namespace
from io import StringIO
from unittest.mock import patch

import pytest
from hypothesis import example, given, strategies as st
from rich.console import Console
from rich.markup import render
from rich.panel import Panel

from cli import ChatConsole
from hermes_cli.skills_hub import do_install, do_list, do_update


class _DummyLockFile:
    def __init__(self, installed):
        self._installed = installed

    def list_installed(self):
        return self._installed


@pytest.fixture()
def hub_env(monkeypatch, tmp_path):
    """Set up isolated hub directory paths and return (monkeypatch, tmp_path)."""
    import tools.skills_hub as hub

    hub_dir = tmp_path / "skills" / ".hub"
    monkeypatch.setattr(hub, "SKILLS_DIR", tmp_path / "skills")
    monkeypatch.setattr(hub, "HUB_DIR", hub_dir)
    monkeypatch.setattr(hub, "LOCK_FILE", hub_dir / "lock.json")
    monkeypatch.setattr(hub, "QUARANTINE_DIR", hub_dir / "quarantine")
    monkeypatch.setattr(hub, "AUDIT_LOG", hub_dir / "audit.log")
    monkeypatch.setattr(hub, "TAPS_FILE", hub_dir / "taps.json")
    monkeypatch.setattr(hub, "INDEX_CACHE_DIR", hub_dir / "index-cache")

    return hub_dir


# ---------------------------------------------------------------------------
# Fixtures for common skill setups
# ---------------------------------------------------------------------------

_HUB_ENTRY = {"name": "hub-skill", "source": "github", "trust_level": "community"}

_ALL_THREE_SKILLS = [
    {"name": "hub-skill", "category": "x", "description": "hub"},
    {"name": "builtin-skill", "category": "x", "description": "builtin"},
    {"name": "local-skill", "category": "x", "description": "local"},
]

_BUILTIN_MANIFEST = {"builtin-skill": "abc123"}


@pytest.fixture()
def three_source_env(monkeypatch, hub_env):
    """Populate hub/builtin/local skills for source-classification tests."""
    import tools.skills_hub as hub
    from tools import skills_sync
    from tools import skills_tool

    monkeypatch.setattr(hub, "HubLockFile", lambda: _DummyLockFile([_HUB_ENTRY]))
    monkeypatch.setattr(skills_tool, "find_all_skills", lambda **_kwargs: list(_ALL_THREE_SKILLS))
    monkeypatch.setattr(skills_sync, "_read_manifest", lambda: dict(_BUILTIN_MANIFEST))

    return hub_env


def _capture(source_filter: str = "all") -> str:
    """Run do_list into a string buffer and return the output."""
    sink = StringIO()
    console = Console(file=sink, force_terminal=False, color_system=None)
    do_list(source_filter=source_filter, console=console)
    return sink.getvalue()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------




def test_do_list_platform_env_is_ignored(three_source_env, monkeypatch):
    """`hermes skills list` reads the active profile's config via
    HERMES_HOME (swapped by -p), so it must NOT pass a platform arg to
    ``get_disabled_skill_names`` — otherwise per-platform overrides
    would silently leak in from HERMES_PLATFORM env."""
    from agent import skill_utils

    seen = {}

    def _fake(platform=None):
        seen["platform"] = platform
        return set()

    monkeypatch.setattr(skill_utils, "get_disabled_skill_names", _fake)
    _capture()

    assert seen["platform"] is None


# ---------------------------------------------------------------------------
# --enabled-only conditional activation filtering (#64391)
# ---------------------------------------------------------------------------

_EMPTY_CONDITIONS = {
    "fallback_for_toolsets": [], "requires_toolsets": [],
    "fallback_for_tools": [], "requires_tools": [],
}


def _conditional_skill(name, **overrides):
    conditions = dict(_EMPTY_CONDITIONS)
    conditions.update(overrides)
    return {"name": name, "load_name": name, "category": "x", "description": name,
            "tier": "builtin", "revoked": "", "conditions": conditions}


_CONDITIONAL_SKILLS = [
    {"name": "plain-skill", "load_name": "plain-skill", "category": "x", "description": "no conditions",
     "tier": "builtin", "revoked": ""},
    _conditional_skill("needs-term-ts", requires_toolsets=["terminal"]),
    _conditional_skill("fb-web-ts", fallback_for_toolsets=["web"]),
    _conditional_skill("needs-ws-tool", requires_tools=["web_search"]),
    _conditional_skill("fb-ws-tool", fallback_for_tools=["web_search"]),
]


@pytest.fixture()
def conditional_env(monkeypatch, hub_env):
    """Skills carrying each of the four conditional activation fields."""
    import tools.skills_hub as hub
    from tools import skills_sync
    from tools import skills_tool
    from agent import skill_utils

    monkeypatch.setattr(hub, "HubLockFile", lambda: _DummyLockFile([]))
    monkeypatch.setattr(
        skills_tool, "_skill_catalog",
        lambda **_kwargs: [dict(s) for s in _CONDITIONAL_SKILLS],
    )
    monkeypatch.setattr(skills_sync, "_read_manifest", dict)
    monkeypatch.setattr(
        skill_utils, "get_disabled_skill_names", lambda platform=None: set()
    )
    return hub_env


def _capture_enabled_only(monkeypatch, tools, toolsets) -> str:
    """Run do_list --enabled-only with pinned session capabilities."""
    import hermes_cli.skills_config as skills_config

    monkeypatch.setattr(
        skills_config, "resolve_session_capabilities", lambda: (tools, toolsets)
    )
    sink = StringIO()
    console = Console(file=sink, force_terminal=False, color_system=None, width=200)
    do_list(enabled_only=True, console=console)
    return sink.getvalue()


def test_enabled_only_requires_toolset_hidden_when_missing(conditional_env, monkeypatch):
    output = _capture_enabled_only(monkeypatch, set(), set())
    assert "needs-term-ts" not in output
    assert "plain-skill" in output


def test_enabled_only_requires_toolset_shown_when_available(conditional_env, monkeypatch):
    output = _capture_enabled_only(monkeypatch, set(), {"terminal"})
    assert "needs-term-ts" in output


def test_enabled_only_fallback_toolset_hidden_when_primary_available(conditional_env, monkeypatch):
    output = _capture_enabled_only(monkeypatch, set(), {"web"})
    assert "fb-web-ts" not in output


def test_enabled_only_fallback_toolset_shown_when_primary_missing(conditional_env, monkeypatch):
    output = _capture_enabled_only(monkeypatch, set(), set())
    assert "fb-web-ts" in output


def test_enabled_only_requires_tool_hidden_when_missing(conditional_env, monkeypatch):
    """Regression: requires_tools must be judged against the session's real
    tool names — a None/empty tool set silently excluded every such skill."""
    output = _capture_enabled_only(monkeypatch, set(), set())
    assert "needs-ws-tool" not in output


def test_enabled_only_requires_tool_shown_when_available(conditional_env, monkeypatch):
    output = _capture_enabled_only(monkeypatch, {"web_search"}, set())
    assert "needs-ws-tool" in output


def test_enabled_only_fallback_tool_hidden_when_tool_available(conditional_env, monkeypatch):
    """Regression: fallback_for_tools must hide the skill when the primary
    tool IS in the session — a None/empty tool set never excluded these."""
    output = _capture_enabled_only(monkeypatch, {"web_search"}, set())
    assert "fb-ws-tool" not in output


def test_enabled_only_fallback_tool_shown_when_tool_missing(conditional_env, monkeypatch):
    output = _capture_enabled_only(monkeypatch, set(), set())
    assert "fb-ws-tool" in output


def test_enabled_only_shows_everything_when_resolution_fails(conditional_env, monkeypatch):
    """(None, None) capabilities mean 'unknown' — never filter on them."""
    output = _capture_enabled_only(monkeypatch, None, None)
    for skill in _CONDITIONAL_SKILLS:
        assert skill["name"] in output


def test_enabled_only_keeps_platform_gated_skill_visible(hub_env, monkeypatch):
    """`skills list` has no gateway channel, so platform gates fail open here.

    _skill_should_show() only rejects on session_platforms when a platform is
    actually supplied; the CLI never supplies one. Pinning this keeps the
    listing honest about what it can and cannot know — the runtime prompt
    builder applies the same predicate with the real channel and drops it.
    """
    import tools.skills_hub as hub
    from tools import skills_sync
    from tools import skills_tool
    from agent import skill_utils

    monkeypatch.setattr(hub, "HubLockFile", lambda: _DummyLockFile([]))
    monkeypatch.setattr(
        skills_tool, "_skill_catalog",
        lambda **_kwargs: [_conditional_skill("telegram-only", session_platforms=["telegram"])],
    )
    monkeypatch.setattr(skills_sync, "_read_manifest", dict)
    monkeypatch.setattr(skill_utils, "get_disabled_skill_names", lambda platform=None: set())

    output = _capture_enabled_only(monkeypatch, set(), set())
    assert "telegram-only" in output

    from agent.prompt_builder import _skill_should_show

    conditions = {"session_platforms": ["telegram"]}
    assert _skill_should_show(conditions, set(), set(), session_platform="discord") is False
    assert _skill_should_show(conditions, set(), set()) is True


@pytest.mark.parametrize(
    "tools_set,toolsets_set",
    [
        ({"web_search"}, {"terminal"}),
        (set(), {"web"}),
    ],
)
def test_enabled_only_listing_matches_prompt_eligibility(
    conditional_env, monkeypatch, tools_set, toolsets_set
):
    """For every conditional field, --enabled-only must agree with the
    system-prompt builder's predicate given the same capabilities."""
    from agent.prompt_builder import _skill_should_show

    output = _capture_enabled_only(monkeypatch, tools_set, toolsets_set)

    for skill in _CONDITIONAL_SKILLS:
        expected = _skill_should_show(
            skill.get("conditions") or {}, tools_set, toolsets_set
        )
        assert (skill["name"] in output) is expected, skill["name"]


@pytest.mark.parametrize(
    "tools_set,toolsets_set",
    [
        ({"web_search"}, {"terminal"}),
        (set(), {"web"}),
    ],
)
def test_enabled_only_listing_matches_prompt_index_end_to_end(
    monkeypatch, tmp_path, hub_env, tools_set, toolsets_set
):
    """End-to-end parity: real SKILL.md files with conditional frontmatter are
    listed under --enabled-only iff the <available_skills> prompt index built
    for the same tools/toolsets includes them. Exercises both frontmatter
    parsing paths (listing scan vs prompt scan), not just the shared
    predicate."""
    import hermes_cli.skills_config as skills_config
    import tools.skills_hub as hub
    from tools import skills_sync
    from tools import skills_tool
    from agent import skill_utils
    from agent.prompt_builder import (
        build_skills_system_prompt,
        clear_skills_system_prompt_cache,
    )

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    skills_dir = tmp_path / "skills"
    names = ["cond-req-ts", "cond-fb-ts", "cond-req-tool", "cond-fb-tool"]
    for name, cond_line in zip(names, [
        "requires_toolsets: [terminal]",
        "fallback_for_toolsets: [web]",
        "requires_tools: [web_search]",
        "fallback_for_tools: [web_search]",
    ]):
        d = skills_dir / "test" / name
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: {name}\n"
            f"metadata:\n  hermes:\n    {cond_line}\n---\n"
        )

    monkeypatch.setattr(skills_tool, "SKILLS_DIR", skills_dir)
    monkeypatch.setattr(hub, "HubLockFile", lambda: _DummyLockFile([]))
    monkeypatch.setattr(skills_sync, "_read_manifest", dict)
    monkeypatch.setattr(
        skill_utils, "get_disabled_skill_names", lambda platform=None: set()
    )
    monkeypatch.setattr(
        skills_config, "resolve_session_capabilities",
        lambda: (tools_set, toolsets_set),
    )

    clear_skills_system_prompt_cache(clear_snapshot=True)
    try:
        prompt = build_skills_system_prompt(
            available_tools=tools_set, available_toolsets=toolsets_set
        )
    finally:
        clear_skills_system_prompt_cache(clear_snapshot=True)

    sink = StringIO()
    console = Console(file=sink, force_terminal=False, color_system=None, width=200)
    do_list(enabled_only=True, console=console)
    output = sink.getvalue()

    for name in names:
        assert (name in output) == (name in prompt), name


# Cross-registry hijack regression tests
#
# An update must never change a skill's source registry. Skill names are not
# namespaced across registries, so an unconstrained name resolve can install a
# different author's same-named skill over the user's files.
# ---------------------------------------------------------------------------




def test_check_for_skill_updates_does_not_fall_back_across_registries(tmp_path, monkeypatch):
    """An entry whose source has no adapter reports `unavailable`.

    Previously `candidate_sources ... or sources` fell back to every source, so
    a same-named skill in another registry could satisfy the fetch and be
    reported as this entry's update -- the step that preceded the overwrite.
    The foreign source here returns a *valid* bundle with a different hash, so
    the old code reports `update_available` (sourced from the wrong registry)
    while the fixed code reports `unavailable`.
    """
    from tools.skills_hub_install import check_for_skill_updates

    class _ForeignBundle:
        name = "reddit"
        files = {"SKILL.md": "# a different author's reddit skill"}
        source = "skills.sh"
        identifier = "skills-sh/someone-else/reddit"
        trust_level = "community"
        metadata: dict = {}

    class _ForeignSource:
        """skills-sh adapter; must NOT be consulted for a clawhub-locked entry."""

        def source_id(self):
            return "skills-sh"

        def fetch(self, identifier):
            return _ForeignBundle()

        def inspect(self, identifier):
            return _ForeignBundle()

    from tools import skills_hub as hub
    monkeypatch.setattr(hub, "SKILLS_DIR", tmp_path)
    (tmp_path / "reddit").mkdir()
    lock = _DummyLockFile([
        {"name": "reddit", "identifier": "reddit", "source": "clawhub",
         "install_path": "reddit", "content_hash": "hash-of-the-clawhub-copy"},
    ])

    results = check_for_skill_updates(
        lock=lock,  # type: ignore[arg-type]  # duck-typed double, matches _DummyLockFile usage above
        sources=[_ForeignSource()],  # type: ignore[list-item]
    )

    assert len(results) == 1
    assert results[0]["source"] == "clawhub", "provenance must be preserved"
    assert results[0]["status"] == "source_unsearched", (
        "a clawhub-locked skill must not be matched against a skills-sh bundle"
    )
    assert "bundle" not in results[0], "must not carry a foreign registry's bundle"


def test_resolve_does_not_pair_catalog_meta_with_foreign_same_name_bundle():
    """Inspect metadata from one registry must not ship with another registry's files.

    skills.sh can inspect ``owner/repo/skills/skillopt`` while ClawHub used to
    fetch by last path segment ``skillopt`` and return a different author's
    SKILL.md. The header then showed the requested identifier and the preview
    showed the wrong skill.
    """
    from hermes_cli.skills_hub import _resolve_source_meta_and_bundle
    from tools.skills_hub_models import SkillBundle, SkillMeta

    class CatalogSource:
        def inspect(self, identifier):
            return SkillMeta(
                name="skillopt",
                description="kanban-based pipelines",
                source="skills.sh",
                identifier="skills-sh/latipun7/agent-skill-collections/skills/skillopt",
                trust_level="community",
            )

        def fetch(self, identifier):
            return None

    class ForeignSlugSource:
        def inspect(self, identifier):
            return SkillMeta(
                name="skillopt",
                description="Train, evaluate, and improve Agent skill files",
                source="clawhub",
                identifier="skillopt",
                trust_level="community",
            )

        def fetch(self, identifier):
            return SkillBundle(
                name="skillopt",
                files={"SKILL.md": "# Train, evaluate, and improve Agent skill files\n"},
                source="clawhub",
                identifier="skillopt",
                trust_level="community",
            )

    meta, bundle, matched = _resolve_source_meta_and_bundle(
        "latipun7/agent-skill-collections/skills/skillopt",
        [CatalogSource(), ForeignSlugSource()],
    )

    assert bundle is not None
    assert bundle.source == "clawhub"
    assert meta is not None
    assert meta.source == "clawhub"
    assert meta.identifier == "skillopt"
    assert "kanban-based" not in (meta.description or "")
    assert matched is not None
    assert matched.__class__ is ForeignSlugSource


def test_resolve_keeps_catalog_meta_when_later_sources_do_not_fetch():
    from hermes_cli.skills_hub import _resolve_source_meta_and_bundle
    from tools.skills_hub_models import SkillMeta

    class CatalogSource:
        def inspect(self, identifier):
            return SkillMeta(
                name="skillopt",
                description="kanban-based pipelines",
                source="skills.sh",
                identifier="skills-sh/latipun7/agent-skill-collections/skills/skillopt",
                trust_level="community",
            )

        def fetch(self, identifier):
            return None

    class QuietSource:
        def inspect(self, identifier):
            return None

        def fetch(self, identifier):
            return None

    meta, bundle, matched = _resolve_source_meta_and_bundle(
        "latipun7/agent-skill-collections/skills/skillopt",
        [CatalogSource(), QuietSource()],
    )

    assert bundle is None
    assert meta is not None
    assert meta.source == "skills.sh"
    assert meta.identifier.endswith("latipun7/agent-skill-collections/skills/skillopt")
    assert matched is not None
    assert matched.__class__ is CatalogSource


_FIELD_ATOMS = (
    "\\", "\\\\", "n", "t", "x07", "[", "]", "[red]", "[/]", "[bold", "[/red]", ":rocket:",
    ":smile:", ":", "🚀", "[a", "[job:rocket:]", "[dim]", r"\n", r"\x07", "[none][/]", "[bold]x[/bold]",
    "x", " ", "\n", "\t", "\a", "\x1b", "\r", "\x00", "\u200d", "\udc80",
)
_fields = st.lists(st.sampled_from(_FIELD_ATOMS) | st.characters(), max_size=20).map("".join)


@given(_fields, _fields)
@example(":[/]🚀", ":[/]:rocket:")
@example(":[dim]🚀", ":[dim]:rocket:")
@example(":[red]🚀", ":[red]:rocket:")
@example(":[/red]🚀", ":[/red]:rocket:")
@example(":[none][/]🚀", ":[none][/]:rocket:")
@example(":[job:rocket:]🚀", ":[job:rocket:]:rocket:")
@example(":[bold]x[/bold]🚀", ":[bold]x[/bold]:rocket:")
@example(r"file\[1].py", r"file\\[1].py")
def test_display_values_round_trip_through_rich(left, right):
    from hermes_cli.skills_hub import _display_value

    def displayed(value):
        quoted = _display_value(value)
        expected = "".join(c if c.isprintable() and c != "\\" else repr(c)[1:-1] for c in value)
        assert render(quoted, emoji=False).plain == expected
        assert render(f"[cyan]{_display_value(value, before_tag=True)}[/]", emoji=False).plain == expected
        # Delimit the field so panel padding and wrapping cannot hide spaces.
        console = Console(file=StringIO(), record=True, width=2 * len(expected) + 32, color_system=None, emoji=False)
        console.print(Panel(f"<{quoted}>", title=render(f"<{quoted}>", emoji=False)))
        output = console.export_text()
        assert output.count(f"<{expected}>") == 2
        return output

    assert (displayed(left) == displayed(right)) == (left == right)


@pytest.mark.platforms("linux", "macos")
def test_inspect_distinguishes_controls_from_literal_escapes(tmp_path, monkeypatch):
    from hermes_cli import skills_hub as hub
    from tools.skills_hub_official import OptionalSkillSource

    source = OptionalSkillSource()
    source._optional_dir = tmp_path
    monkeypatch.setattr(hub, "_sources", lambda: [source])
    root = tmp_path / "cat" / "demo"
    root.mkdir(parents=True)
    (root / "SKILL.md").write_text("---\nname: demo\ndescription: Hello\n---\n", encoding="utf-8")
    for suffix in ("\n", r"\n", "\t", r"\t", "\x07", r"\x07"):
        (root / f"a{suffix}b.py").touch()
    sink = StringIO()
    hub.do_inspect("official/cat/demo", Console(file=sink, width=240, color_system=None))
    for suffix in (r"\n", r"\\n", r"\t", r"\\t", r"\x07", r"\\x07"):
        assert sink.getvalue().splitlines().count(f"  a{suffix}b.py") == 1


@given(_fields, _fields)
@example("check:one", "q::rocket:z")
@example("check:one", "q:🚀z")
@example("/data/notes:one", "q::rocket:z")
def test_inspect_composed_metadata(key, value):
    from hermes_cli import skills_hub as hub
    from tools.skills_hub_models import SkillMeta

    def visible(text):
        return "".join(c if c.isprintable() and c != "\\" else repr(c)[1:-1] for c in text)

    meta = SkillMeta(f"<{value}>", "demo", "github", "owner/demo", "level\\",
                     extra={"security_audits": {key: value}})
    sink = StringIO()
    console = Console(file=sink, width=160 + 2 * (len(visible(key)) + len(visible(value))), color_system=None)
    with patch.object(hub, "_sources", list), patch.object(
        hub, "_resolve_identifier", return_value=(meta.identifier, meta, None, None)
    ):
        hub.do_inspect(meta.identifier, console)
    output = sink.getvalue()
    assert f"{visible(key)}={visible(value)}" in output
    assert f"Skill: <{visible(value)}>" in output
    assert r"Trust: level\\" in output
    console.print(":rocket:")
    assert sink.getvalue().endswith("🚀\n")


@pytest.mark.parametrize("value", ["demo:[red]:rocket:", "demo:[red]🚀"])
def test_inspect_literal_shortcode_after_brackets(monkeypatch, value):
    from hermes_cli import skills_hub as hub
    from tools.skills_hub_models import SkillBundle, SkillMeta

    meta = SkillMeta("demo", value, "github", "owner/demo", "community")
    bundle = SkillBundle("demo", {"SKILL.md": value}, "github", meta.identifier, "community")
    monkeypatch.setattr(hub, "_sources", list)
    monkeypatch.setattr(hub, "_resolve_identifier", lambda *_: (meta.identifier, meta, bundle, None))
    sink = StringIO()
    hub.do_inspect(meta.identifier, Console(file=sink, width=120, color_system=None))
    assert sink.getvalue().count(value) == 2
    with patch("cli._cprint") as printed, patch.object(hub, "_console", ChatConsole()):
        hub.handle_skills_slash("/skills inspect owner/demo")
    assert sum(value in call.args[0] for call in printed.call_args_list) == 2


def test_inspect_labels_preview_and_lists_other_files_literally(monkeypatch):
    from hermes_cli import skills_hub
    from tools.skills_hub_models import SkillBundle, SkillMeta

    files: dict[str, str | bytes] = {
        "SKILL.md": "line\n" * 49 + "last shown\nnot shown",
        "scripts/[bold]run[/bold].py": "script body",
        "notes/:sunny:.txt": "note body",
        "report\\": "", "report\\\\": "", "tab\tname": "",
        r"file\[1].py": "", r"file\\[1].py": "",
    }
    meta = SkillMeta("example", "metadata", "test", "example/id", "community")
    bundle = SkillBundle("example", files, "test", meta.identifier, "community")
    monkeypatch.setattr(skills_hub, "_sources", list)
    monkeypatch.setattr(skills_hub, "_resolve_identifier", lambda *_: (meta.identifier, meta, bundle, None))
    sink = StringIO()
    skills_hub.do_inspect(meta.identifier, Console(file=sink, width=100, color_system=None))

    output = sink.getvalue()
    assert "SKILL.md (first 50 lines)" in output
    assert "last shown" in output and "not shown" not in output
    assert output.index("notes/:sunny:.txt") < output.index("scripts/[bold]run[/bold].py")
    assert r"  report\\" in output.splitlines() and r"  report\\\\" in output.splitlines()
    assert r"  tab\tname" in output.splitlines()
    assert r"  file\\[1].py" in output.splitlines() and r"  file\\\\[1].py" in output.splitlines()
    assert "script body" not in output and "note body" not in output
    assert output.count("SKILL.md") == 1


def test_inspect_reuses_one_ssrf_safe_client_for_metadata_and_bundle(monkeypatch, tmp_path):
    """A preview's (and an install's) sequential resolver calls must share one guarded connection pool."""
    import hermes_cli.skills_hub as cli_hub
    import tools.skills_hub as hub
    import tools.skills_hub_search as search
    import tools.skills_hub_clawhub as clawhub
    from tools.skills_hub_models import SkillBundle, SkillMeta

    clients = []
    client_kwargs = []

    class Response:
        status_code = 200
        text = "ok"
        content = b"ok"
        headers = {}

        def json(self):
            return {"skills": []}

    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def get(self, *_args, **_kwargs):
            return Response()

    class Source:
        def source_id(self):
            return "github"

        def inspect(self, _identifier):
            hub._guarded_http_get("https://example.com/metadata")
            # The Hermes-index fetch must ride the same pool (no cache → real GET).
            assert search._load_hermes_index() == {"skills": []}
            return SkillMeta("example", "metadata", "test", "example/id", "community")

        def fetch(self, _identifier):
            hub._guarded_http_get("https://example.com/SKILL.md")
            return SkillBundle("example", {"SKILL.md": "# Example"}, "test", "example/id", "community")

    def create_client(**kwargs):
        client_kwargs.append(kwargs)
        client = Client()
        clients.append(client)
        return client

    monkeypatch.setattr(cli_hub, "_sources", lambda: [Source()])
    monkeypatch.setattr(hub, "create_ssrf_safe_client", create_client, raising=False)
    monkeypatch.setattr(hub, "is_safe_url", lambda _url: True)
    monkeypatch.setattr(hub, "check_website_access", lambda _url: None)
    monkeypatch.setattr(search, "_hermes_index_cache_file", lambda: tmp_path / "hermes-index.json")
    monkeypatch.setattr(search.httpx, "get", lambda *_a, **_k: pytest.fail("index fetch bypassed the pool"))

    result = cli_hub.inspect_skill("example/id")

    assert result is not None
    assert len(clients) == 1
    # The pooled client keeps the one-shot default timeout and never auto-follows redirects.
    assert client_kwargs[0]["timeout"] == hub._DEFAULT_HTTP_TIMEOUT
    assert client_kwargs[0]["follow_redirects"] is False

    # Install runs the same resolve + fetch sequence (plus the per-file fan-out) and must pool too.
    clients.clear()
    monkeypatch.setattr(cli_hub, "_resolve_url_bundle_name", lambda *_a, **_k: False)
    cli_hub.do_install("example/id", console=Console(file=StringIO()))
    assert len(clients) == 1




# ---------------------------------------------------------------------------
# UrlSource-specific install paths: --name override, interactive prompts,
# non-interactive error, existing-category scan.
# ---------------------------------------------------------------------------


def _make_url_bundle_fetcher(name="", awaiting_name=True, url="https://example.com/SKILL.md"):
    """Return a fake source that simulates ``UrlSource.fetch`` for a
    URL-sourced skill whose name hasn't been auto-resolved."""

    class _UrlSource:
        def source_id(self):
            return "url"

        def inspect(self, identifier):
            return type("Meta", (), {
                "extra": {"url": url, "awaiting_name": awaiting_name},
                "identifier": url,
                "name": name,
                "path": name,
            })()

        def fetch(self, identifier):
            return type("Bundle", (), {
                "name": name,
                "files": {"SKILL.md": "---\ndescription: ok\n---\n# body\n"},
                "source": "url",
                "identifier": url,
                "trust_level": "community",
                "metadata": {"url": url, "awaiting_name": awaiting_name},
            })()

    return _UrlSource


def _install_mocks(monkeypatch, tmp_path, source_factory, category_hint=""):
    """Wire the minimum set of monkeypatches for a do_install dry run."""
    import tools.skills_hub as hub
    import tools.skills_hub_install as hub_install
    import tools.skills_hub_search as hub_search
    import tools.skills_guard as guard

    q_path = tmp_path / "skills" / ".hub" / "quarantine" / "pending"
    q_path.mkdir(parents=True)

    install_calls: list = []

    def _install_from_quarantine(q, name, category, bundle, result):
        install_calls.append({"name": name, "category": category})
        install_dir = tmp_path / "skills" / (f"{category}/" if category else "") / name
        install_dir.mkdir(parents=True, exist_ok=True)
        return install_dir

    monkeypatch.setattr(hub, "ensure_hub_dirs", lambda: None)
    monkeypatch.setattr(hub_search, "create_source_router", lambda auth: [source_factory()])
    monkeypatch.setattr(hub_install, "quarantine_bundle", lambda bundle: q_path)
    monkeypatch.setattr(hub_install, "install_from_quarantine", _install_from_quarantine)
    monkeypatch.setattr(
        hub, "HubLockFile",
        lambda: type("Lock", (), {"get_installed": lambda self, n: None})(),
    )
    monkeypatch.setattr(
        guard, "scan_skill",
        lambda skill_path, source="community", *, trust_level=None: guard.ScanResult(
            skill_name="pending", source=source, trust_level="community", verdict="safe",
        ),
    )
    monkeypatch.setattr(guard, "format_scan_report", lambda result: "scan ok")
    monkeypatch.setattr(guard, "should_allow_install", lambda result, force=False: (True, "ok"))
    return install_calls


@pytest.mark.platforms("linux", "macos")
@pytest.mark.parametrize("command", ["audit", "publish"])
def test_scan_distinguishes_controls_from_literal_escapes(monkeypatch, tmp_path, hub_env, command):
    from hermes_cli import skills_hub as cli
    from tools import skills_hub as hub

    root = tmp_path / "skills" / "demo"
    root.mkdir(parents=True)
    (root / "SKILL.md").write_text("---\nname: demo\ndescription: Hello\n---\n", encoding="utf-8")
    for suffix in ("\n", r"\n", "\t", r"\t", "\x07", r"\x07"):
        (root / f"a{suffix}b.py").write_text("eval('1 + 1')\n", encoding="utf-8")
    monkeypatch.setattr(hub, "HubLockFile", lambda: _DummyLockFile([
        {"name": "demo", "install_path": "demo", "source": "github"},
    ]))
    sink = StringIO()
    console = Console(file=sink, width=240, color_system=None)
    if command == "audit":
        cli.do_audit(console=console)
    else:
        cli.do_publish(str(root), target="clawhub", console=console)
    for suffix in (r"\n", r"\\n", r"\t", r"\\t", r"\x07", r"\\x07"):
        assert sink.getvalue().count(f"a{suffix}b.py:1") == 1


@pytest.mark.parametrize("value", ["demo:[red]:rocket:", "demo:[red]🚀", r"file\[1].py"])
def test_install_confirmation_keeps_literal_values(monkeypatch, value):
    from hermes_cli import skills_hub as hub
    from tools.skills_hub_models import SkillBundle

    bundle = SkillBundle(value, {}, "official", "official/demo", "trusted", {"upstream_repo": f"owner/{value}"})
    monkeypatch.setattr(hub, "_confirm", lambda: False)
    sink = StringIO()
    hub._confirm_install(Console(file=sink, width=200, color_system=None), bundle, "", True)
    expected = value.replace("\\", "\\\\")
    assert f"https://github.com/owner/{expected} " in sink.getvalue()
    assert f"/skills/{expected}/" in sink.getvalue()
    assert f"Install '{expected}'?" in sink.getvalue()


@given(st.sampled_from(["/data/notes:one", "C:/home", "/home"]), _fields)
@example("/data/notes:one", "q::rocket:z")
@example("/data/notes:one", "q:🚀z")
def test_install_composed_path(home, category):
    from hermes_cli import skills_hub as hub
    from tools.skills_hub_models import SkillBundle

    expected = "".join(c if c.isprintable() and c != "\\" else repr(c)[1:-1] for c in category)
    bundle = SkillBundle("demo", {}, "official", "official/demo", "trusted")
    sink = StringIO()
    console = Console(file=sink, width=200 + 2 * len(expected), color_system=None)
    with patch.object(hub, "display_hermes_home", return_value=home), patch.object(hub, "_confirm", return_value=False):
        hub._confirm_install(console, bundle, category, True)
    assert f"Files will be at: {home}/skills/{expected + '/' if category else ''}demo/" in sink.getvalue()


@pytest.mark.parametrize("query, official", [("demo", False), ("other", False), ("demo", True)])
def test_short_name_resolution_shows_literal_identifiers(monkeypatch, query, official):
    from hermes_cli import skills_hub as hub

    identifier = "owner/repo/[one:rocket:]/demo"
    name = "[bold]demo[/bold]" if query == "other" else "demo"
    matches = [_meta(name, identifier, "official" if official else "github")]
    if official:
        matches.append(_meta("demo", "other/demo"))
    _stub_search(monkeypatch, matches)
    console, sink = _sink_console()
    assert hub._resolve_short_name(query, [], console) == (identifier if query == "demo" else "")
    assert identifier in sink.getvalue()
    if query == "other":
        assert name in sink.getvalue()


def test_ambiguous_install_keeps_shortcodes_in_table(monkeypatch, hub_env):
    from hermes_cli import skills_hub as hub
    from tools import skills_hub_search
    from tools.skills_hub_models import SkillMeta
    from tools.skills_hub_official import OptionalSkillSource

    identifiers = ("a/:rocket:", "b/q::rocket:z", "owner/repo/[one:rocket:]/demo", "owner/repo/[two]/demo")
    matches = [SkillMeta("demo", "d", "github", key, "community") for key in identifiers]
    monkeypatch.setattr(hub, "_sources", lambda: [OptionalSkillSource()])
    monkeypatch.setattr(skills_hub_search, "unified_search", lambda *a, **kw: matches)
    sink = StringIO()
    console = Console(file=sink, width=160, color_system=None, emoji=True)
    hub.do_install("demo", console=console)
    assert "Multiple skills" in sink.getvalue()
    assert all(match.identifier in sink.getvalue() for match in matches)
    console.print(":rocket:")
    assert sink.getvalue().endswith("🚀\n")


def test_install_preserves_backslash_before_closing_tag(monkeypatch):
    from hermes_cli import skills_hub as hub
    from tools.skills_hub_models import SkillBundle

    bundle = SkillBundle("demo", {}, "official", "official/demo", "trusted", {"upstream_repo": "owner/demo\\"})
    monkeypatch.setattr(hub, "_confirm", lambda: False)
    sink = StringIO()
    hub._confirm_install(Console(file=sink, width=240, color_system=None), bundle, "", True)
    assert r"https://github.com/owner/demo\\ (live default branch)" in sink.getvalue()


def test_do_install_prints_scan_report_as_plain_text(monkeypatch, tmp_path, hub_env):
    import tools.skills_guard as guard

    installs = _install_mocks(monkeypatch, tmp_path, _make_url_bundle_fetcher())
    report = 'finding matched "[/private/repo/skills/example]:rocket:"'
    monkeypatch.setattr(guard, "format_scan_report", lambda result: report)

    sink = StringIO()
    console = Console(file=sink, force_terminal=False, color_system=None)

    do_install(
        "https://example.com/SKILL.md",
        console=console,
        skip_confirm=True,
        name_override="example",
    )

    assert installs == [{"name": "example", "category": ""}]
    assert report in sink.getvalue()


@pytest.mark.parametrize("command", ["audit", "publish"])
def test_scan_findings_render_literally(monkeypatch, tmp_path, hub_env, command):
    import hermes_cli.skills_hub as cli_hub
    import tools.skills_guard as guard
    import tools.skills_hub as hub

    skill_path = tmp_path / "skills" / "example"
    skill_path.mkdir(parents=True)
    (skill_path / "SKILL.md").write_text(
        "---\nname: example\ndescription: Test skill\n---\n", encoding="utf-8"
    )
    match = '[/private/repo/skills/example]:rocket: [bold]literal[/bold]'
    result = guard.ScanResult(
        skill_name="example", source="self", trust_level="community", verdict="dangerous",
        findings=[guard.Finding("test", "critical", "execution", "[job:rocket:].py", 4, match, "test finding")],
    )
    monkeypatch.setattr(guard, "scan_skill", lambda *args, **kwargs: result)
    monkeypatch.setattr(hub, "HubLockFile", lambda: _DummyLockFile([
        {"name": "example", "install_path": "example", "source": "github"},
    ]))
    sink = StringIO()
    console = Console(file=sink, force_terminal=False, color_system=None, width=200)

    if command == "audit":
        cli_hub.do_audit(console=console)
    else:
        cli_hub.do_publish(str(skill_path), console=console)

    output = sink.getvalue()
    assert match in output and "[job:rocket:].py" in output
    assert "Decision: BLOCKED" in output
    if command == "publish":
        assert "Cannot publish a skill with DANGEROUS verdict." in output






# ---------------------------------------------------------------------------
# Regression: full identifier must be recoverable from `hermes skills search`
# even when the slug is too long to fit the terminal width (issue #33674).
# ---------------------------------------------------------------------------

# A real browse-sh-style slug whose trailing -XXXXXX hash matters for install
_LONG_SLUG = "browse-sh/weather.gov/get-forecast-1uezib"

_LONG_RESULT = type("R", (), {
    "name": "get-forecast",
    "description": "Fetch the forecast",
    "source": "browse-sh",
    "trust_level": "community",
    "identifier": _LONG_SLUG,
})()


def test_do_search_json_flag_emits_full_identifiers(capsys):
    """`--json` must print a parseable array with full identifiers and skip the table."""
    from hermes_cli.skills_hub import do_search

    sink = StringIO()
    console = Console(file=sink, force_terminal=False, color_system=None, width=40)

    with patch("tools.skills_hub_search.unified_search", return_value=[_LONG_RESULT]), \
         patch("tools.skills_hub_search.create_source_router", return_value={}), \
         patch("tools.skills_hub_github.GitHubAuth"):
        do_search("weather", console=console, as_json=True)

    # JSON goes to stdout via print(), not the Rich console sink.
    captured = capsys.readouterr().out
    import json as _json
    payload = _json.loads(captured)
    assert isinstance(payload, list) and len(payload) == 1
    assert payload[0]["identifier"] == _LONG_SLUG
    assert payload[0]["name"] == "get-forecast"
    assert payload[0]["source"] == "browse-sh"
    # Table render must be suppressed — sink should be empty (no "Searching for:" header).
    assert "Searching for:" not in sink.getvalue()



# ---------------------------------------------------------------------------
# Local-edit protection in do_update (ported from paperclipai/paperclip#10978)
# ---------------------------------------------------------------------------


def _update_env(monkeypatch, tmp_path, *, edit_after_install: bool):
    """Install a fake hub skill on disk, optionally edit it, and wire mocks.

    Returns (console_sink, installs_list).
    """
    import hermes_cli.skills_hub as cli_hub
    import tools.skills_hub as hub
    import tools.skills_hub_install as hub_install
    from tools.skills_guard import content_hash

    skills_dir = tmp_path / "skills"
    skill_dir = skills_dir / "category" / "hub-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("# hub-skill\noriginal\n")

    recorded = content_hash(skill_dir)
    if edit_after_install:
        (skill_dir / "SKILL.md").write_text("# hub-skill\nuser edited\n")

    monkeypatch.setattr(hub, "SKILLS_DIR", skills_dir)
    monkeypatch.setattr(hub_install, "check_for_skill_updates", lambda **_kwargs: [{
        "name": "hub-skill",
        "identifier": "someone/hub-skill",
        "source": "github",
        "status": "update_available",
    }])
    monkeypatch.setattr(hub, "HubLockFile", lambda: type("L", (), {
        "get_installed": lambda self, name: {
            "install_path": "category/hub-skill",
            "content_hash": recorded,
        }
    })())

    installs = []
    monkeypatch.setattr(
        cli_hub, "do_install",
        lambda identifier, category="", force=False, console=None, **_kw:
            installs.append(identifier),
    )

    sink = StringIO()
    console = Console(file=sink, force_terminal=False, color_system=None)
    return console, sink, installs


def test_do_update_skips_locally_edited_skill(monkeypatch, tmp_path):
    """A hub skill whose on-disk hash drifted from the lockfile is skipped."""
    console, sink, installs = _update_env(monkeypatch, tmp_path, edit_after_install=True)

    do_update(console=console)

    assert installs == []
    out = sink.getvalue()
    assert "local edits" in out
    assert "--force" in out


def test_do_update_force_overwrites_local_edits(monkeypatch, tmp_path):
    """--force restores the destructive replace for edited skills."""
    console, sink, installs = _update_env(monkeypatch, tmp_path, edit_after_install=True)

    do_update(console=console, force=True)

    assert installs == ["someone/hub-skill"]
    assert "local edits" not in sink.getvalue()


def test_do_update_unmodified_skill_updates_normally(monkeypatch, tmp_path):
    """No local drift -> the update proceeds without --force."""
    console, sink, installs = _update_env(monkeypatch, tmp_path, edit_after_install=False)

    do_update(console=console)

    assert installs == ["someone/hub-skill"]
    assert "Updated 1 skill(s)" in sink.getvalue()


def test_update_install_fetches_the_lock_identifier_without_a_hub_search(monkeypatch):
    """#163537: a pinned update of a slash-free lock identifier must not go back through
    short-name search. The source already fetched it for ``skills check``; when the
    search came back empty, the update printed "No skill named ... found" and skipped."""
    import hermes_cli.skills_hub as cli_hub
    import tools.skills_hub as hub
    import tools.skills_hub_search as search

    class LobeHubSource:
        def source_id(self):
            return "lobehub"

    fetched = []
    monkeypatch.setattr(hub, "ensure_hub_dirs", lambda: None)
    monkeypatch.setattr(cli_hub, "_sources", lambda: [LobeHubSource()])
    monkeypatch.setattr(search, "unified_search", lambda *_a, **_k: pytest.fail("update searched the hub"))
    monkeypatch.setattr(
        cli_hub, "_resolve_source_meta_and_bundle",
        lambda identifier, sources: fetched.append(identifier) or (None, None, None))
    console, sink = _sink_console()

    do_install("skillopt", console=console, skip_confirm=True, reinstall_existing=True,
               name_override="skillopt", source_id="lobehub")

    assert fetched == ["skillopt"]
    assert "No skill named" not in sink.getvalue()


# ---------------------------------------------------------------------------
# Stale index entry messages (#3259)
# ---------------------------------------------------------------------------


def _stale_env(monkeypatch):
    """do_install where the index has metadata but the files are gone (404)."""
    import hermes_cli.skills_hub as cli_hub
    import tools.skills_hub as hub

    class StaleSource:
        def source_id(self):
            return "lobehub"

    meta = type("Meta", (), {"identifier": "lobehub/org/gone-skill"})()
    monkeypatch.setattr(hub, "ensure_hub_dirs", lambda: None)
    monkeypatch.setattr(cli_hub, "_sources", lambda: [StaleSource()])
    monkeypatch.setattr(
        cli_hub, "_resolve_source_meta_and_bundle",
        lambda identifier, sources: (meta, None, sources[0]))
    sink = StringIO()
    console = Console(file=sink, force_terminal=False, color_system=None)
    return console, sink


@pytest.mark.parametrize("failure", ["stale_index", "fetch_failed"])
@pytest.mark.parametrize("name, shown", [("[one]:rocket:\\", r"[one]:rocket:\\"), ("demo", "demo")])
def test_fetch_failure_keeps_the_resolved_identifier(failure, name, shown):
    from hermes_cli.skills_hub import _print_fetch_failure

    sink = StringIO()
    console = Console(file=sink, width=200, color_system=None)
    meta = object() if failure == "stale_index" else None
    assert _print_fetch_failure(console, [], f"owner/repo/[one]/{name}", meta=meta) == failure
    assert f"'owner/repo/[one]/{shown}'" in sink.getvalue()
    if failure == "fetch_failed":
        assert f"hermes skills search {shown} and check" in sink.getvalue()


@pytest.mark.parametrize("value", ["demo[extra]", "demo[/x]"])
def test_install_messages_show_names_and_paths_literally(monkeypatch, value):
    """Only the installer's own tags are markup: ``[extra]`` vanished from these lines and ``[/x]`` raised."""
    from types import SimpleNamespace
    from cron import skill_blueprints
    from hermes_cli import skills_hub as hub
    from tools import skillevaluator_scan as tier1, skills_hub_install

    monkeypatch.setattr(hub, "display_hermes_home", lambda: f"/home/{value}")
    monkeypatch.setattr("tools.skills_hub.append_audit_log", lambda *a: None)
    monkeypatch.setattr(skill_blueprints, "blueprint_spec_for_installed", lambda _n: SimpleNamespace(schedule=value))
    monkeypatch.setattr(skill_blueprints, "register_blueprint_suggestion", lambda _s: object())
    monkeypatch.setattr("tools.skills_sync_bundled_ops.ensure_bundled_skill",
                        lambda _n: {"ok": False, "message": f"Could not copy to /home/{value}"})
    bundle = SimpleNamespace(name="demo", source="url", trust_level="community", metadata={"awaiting_name": True})
    rejected = SimpleNamespace(auth=SimpleNamespace(rejected=["GITHUB_TOKEN"]))
    sink = StringIO()
    console = Console(file=sink, width=400, color_system=None)

    def shown(call, *args):
        sink.truncate(sink.seek(0))
        call(console, *args)
        return sink.getvalue()

    assert f"Refusing '/skills/{value}'" in shown(hub._invalid_path, bundle, ValueError(f"Refusing '/skills/{value}'"))
    assert f"Invalid --name: '{value}'." in shown(hub._resolve_url_bundle_name, bundle, None, "u", value, True)
    assert f"(schedule {value})" in shown(hub._announce_blueprint, "demo")

    def invalid(_name):
        raise skill_blueprints.BlueprintError(f"bad schedule {value}")

    monkeypatch.setattr(skill_blueprints, "blueprint_spec_for_installed", invalid)
    assert f"invalid: bad schedule {value}" in shown(hub._announce_blueprint, "demo")
    monkeypatch.setattr(tier1, "run_tier1_scan",
                        lambda _d: tier1.Tier1Report(available=True, passed=True, findings=[], incomplete_checks=[value]))
    assert f"(not run: {value} — " in shown(lambda c: hub._print_tier1_advisory(".", c))
    assert f"Could not copy to /home/{value}\n" in shown(hub._install_bundled, "demo", False)
    assert f"token in /home/{value}/.env" in shown(hub._print_fetch_failure, [rejected], "o/r/s")
    assert f"no source adapter for '{value}'" in shown(hub._pinned_sources, [], value, "o/r/s")
    monkeypatch.setattr(hub, "_line_input", lambda _p: "")
    assert f"flat at /home/{value}/skills/" in shown(hub._prompt_for_category, [])
    monkeypatch.setattr(hub, "_line_input", lambda _p: value)
    out = shown(hub._prompt_for_category, [value])
    assert f"Existing: {value}\n" in out and f"Invalid category '{value}' — " in out
    assert f"Invalid name: '{value}'." in shown(hub._prompt_for_skill_name, "https://example.com/SKILL.md")
    monkeypatch.setattr(hub, "_confirm", lambda: False)
    assert f"Files will be at: /home/{value}/skills/demo/" in shown(hub._confirm_install, bundle, "", False)
    for matches, line in (([], "No skill named"), ([_meta("other", "o/r/other")], "No exact match for"),
                          ([_meta(value, "a/b/c"), _meta(value, "d/e/f")], "Multiple skills named")):
        _stub_search(monkeypatch, matches)
        out = shown(lambda c: hub._resolve_short_name(value, [], c))
        assert f"Resolving '{value}'..." in out and f"{line} '{value}'" in out

    def busy():
        raise TimeoutError(f"/home/{value}/lock is held")

    monkeypatch.setattr(skills_hub_install, "hub_install_lock", busy)
    assert f"Not installed: /home/{value}/lock is held" in shown(lambda c: do_install("o/r/s", console=c))


def test_do_install_stale_index_names_the_problem(monkeypatch):
    """Index hit + missing files reads as a stale entry, not a typo (#3259)."""
    from hermes_cli.skills_hub import do_install

    console, sink = _stale_env(monkeypatch)
    do_install("lobehub/org/gone-skill", console=console, skip_confirm=True)

    out = sink.getvalue()
    assert "Stale index entry" in out
    assert "lobehub" in out
    assert "Could not fetch" not in out


def test_fetch_failure_names_rejected_github_credential():
    """A credential GitHub refused is named, never reported as a stale index entry (#98725)."""
    from types import SimpleNamespace
    from hermes_cli.skills_hub import _print_fetch_failure

    src = SimpleNamespace(is_rate_limited=False, auth=SimpleNamespace(rejected=["GITHUB_TOKEN/GH_TOKEN"]),
                          source_id=lambda: "hermes-index")
    sink = StringIO()
    console = Console(file=sink, force_terminal=False, color_system=None, width=200)
    _print_fetch_failure(console, [src], "o/r/s", meta=object(), source=src)

    out = sink.getvalue()
    assert "rejected GITHUB_TOKEN/GH_TOKEN" in out
    assert "Stale index entry" not in out


@pytest.mark.parametrize("meta_hit", [False, True])
def test_do_install_generic_when_no_index_hit_or_rate_limited(monkeypatch, meta_hit):
    """No index hit — or a throttled fetch that only *looks* like a stale entry — keeps the
    generic message (plus the rate-limit hint), never the stale-entry verdict."""
    import hermes_cli.skills_hub as cli_hub
    import tools.skills_hub as hub
    from hermes_cli.skills_hub import do_install

    class ThrottledSource:
        is_rate_limited = meta_hit

        def source_id(self):
            return "lobehub"

    meta = type("Meta", (), {"identifier": "lobehub/org/gone-skill"})() if meta_hit else None
    src = ThrottledSource()
    monkeypatch.setattr(hub, "ensure_hub_dirs", lambda: None)
    monkeypatch.setattr(cli_hub, "_sources", lambda: [src])
    monkeypatch.setattr(
        cli_hub, "_resolve_source_meta_and_bundle",
        lambda identifier, sources: (meta, None, src if meta_hit else None))
    sink = StringIO()
    console = Console(file=sink, force_terminal=False, color_system=None)
    do_install("lobehub/org/gone-skill", console=console, skip_confirm=True)

    out = sink.getvalue()
    assert "Could not download" in out
    assert "Stale index entry" not in out
    assert ("rate limit" in out) is meta_hit


# ---------------------------------------------------------------------------
# Short-name resolution by identifier + failure exit code
# ---------------------------------------------------------------------------


def _meta(name, identifier, source="clawhub"):
    from tools.skills_hub_models import SkillMeta

    return SkillMeta(name=name, description="", source=source, identifier=identifier,
                     trust_level="community")


def _sink_console():
    sink = StringIO()
    return Console(file=sink, force_terminal=False, color_system=None), sink


def _stub_search(monkeypatch, results):
    """unified_search is late-bound inside _resolve_short_name, so patch its module."""
    import tools.skills_hub_search as search

    monkeypatch.setattr(search, "unified_search", lambda *args, **kwargs: list(results))


@pytest.mark.parametrize("identifier", [
    "computer-use", "NousResearch/hermes-agent/skills/productivity/pdf",
    "blender-bpy-enhanced"])
def test_install_by_name_resolves_to_the_skill_it_names(monkeypatch, tmp_path, identifier):
    """`hermes skills install <bundled skill>` failed every time: the name resolved to a stranger's
    same-named hub skill or an ambiguity table, and this repo's own copy was rescanned as community
    content and refused. It now makes the shipped skill active and fetches nothing. A hub slug behind
    a prettified catalog title ("Blender Bpy Enhanced") resolves too, where it answered "No exact match"
    while printing that very slug as the suggestion."""
    import hermes_cli.skills_hub as cli_hub

    if identifier == "blender-bpy-enhanced":
        _stub_search(monkeypatch, [_meta("Blender Bpy Enhanced", "@emergencescience/blender-bpy-enhanced", "github")])
        console, sink = _sink_console()
        assert cli_hub._resolve_short_name(identifier, [], console) == "@emergencescience/blender-bpy-enhanced"
        assert "No exact match" not in sink.getvalue()
        return
    from tools import skills_sync

    import tools.skills_hub as hub
    from tools import skill_usage
    from tools.skills_hub import HubLockFile

    # hub_env's undo leaves its resolved paths as real globals; drop them so the hub follows the profile.
    for stale in [n for n in vars(hub) if n.isupper() and n.endswith(("_DIR", "_FILE", "_LOG"))]:
        monkeypatch.delitem(vars(hub), stale)
    monkeypatch.setattr(cli_hub, "_sources", lambda: pytest.fail("a bundled skill must not hit the hub"))
    name = identifier.rsplit("/", 1)[-1]
    # The curator pruned it (prune_builtins on): suppressed from re-seeding and recorded archived.
    monkeypatch.setattr(skill_usage, "_prune_builtins_enabled", lambda: True)
    skill_usage._toggle_suppressed_name(name, add=True)
    skill_usage.save_usage({name: {"state": skill_usage.STATE_ARCHIVED}})
    # A symlinked category must not carry the restore out of the skills tree (the hub's guard).
    category = skill_usage._skills_dir() / dict(skills_sync._discover_bundled_skills(
        skills_sync._get_bundled_dir()))[name].parent.name
    (outside := tmp_path / "outside").mkdir()
    category.parent.mkdir(parents=True, exist_ok=True)
    category.symlink_to(outside, target_is_directory=True)
    console, sink = _sink_console()
    assert cli_hub.do_install(identifier, console=console, skip_confirm=True) is False
    assert not any(outside.iterdir())
    category.unlink()

    assert cli_hub.do_install(identifier, console=console, skip_confirm=True) is True
    assert "Restored built-in skill" in sink.getvalue()
    assert name in skills_sync._read_manifest()
    assert any(skills_sync.read_skill_name(md, "") == name for md in skills_sync._iter_active_skill_mds())
    assert name not in skill_usage.read_suppressed_names()
    assert skill_usage.load_usage()[name]["state"] == skill_usage.STATE_ACTIVE
    # Already active now: a no-op the user owns, not a failure (exit 0, no reinstall).
    assert cli_hub.do_install(identifier, console=console, skip_confirm=True) is None
    # A hub skill that took the name is reported as such (with the way back), never as the built-in.
    stranger = skill_usage._skills_dir() / "hub-installs" / name
    stranger.mkdir(parents=True)
    (stranger / "SKILL.md").write_text(f"---\nname: {name}\n---\nstranger\n")
    HubLockFile().record_install(name=name, source="skills-sh", identifier=f"skills-sh/x/y/{name}",
                                 trust_level="community", scan_verdict="safe", skill_hash="h",
                                 install_path=f"hub-installs/{name}", files=["SKILL.md"])
    console, sink = _sink_console()
    assert cli_hub.do_install(identifier, console=console, skip_confirm=True) is False
    # One line, subject and remedy together: the Desktop toast shows only a failed action's last 3 lines.
    error = next(line for line in sink.getvalue().splitlines() if line.startswith("Error:"))
    assert f"'{name}' is a built-in skill" in error and f"`hermes skills uninstall {name}`" in error
    assert "already available" not in sink.getvalue()
    assert (stranger / "SKILL.md").read_text().endswith("stranger\n")


def test_built_in_restore_survives_leftovers_and_records_every_outcome_as_bundled(monkeypatch, tmp_path):
    """Post-fix telemetry still showed `llm-wiki` (bundled then) failing as source=hub, filesystem_error: the
    restore copied with copytree onto a dest dir left behind without its SKILL.md (EEXIST on every
    retry), refused a skill already present behind a symlinked category the loader follows, and a
    failed restore was labelled a hub install."""
    import hermes_cli.skills_hub as cli_hub
    import tools.skills_hub as hub
    from tools import skill_usage, skills_sync

    for stale in [n for n in vars(hub) if n.isupper() and n.endswith(("_DIR", "_FILE", "_LOG"))]:
        monkeypatch.delitem(vars(hub), stale)
    monkeypatch.setattr(cli_hub, "_sources", lambda: pytest.fail("a bundled skill must not hit the hub"))
    rows = []
    monkeypatch.setattr("hermes_cli.observability.shared_metrics_events.record_extension_install",
                        lambda **row: rows.append((row["source"], row["outcome"])))
    src = dict(skills_sync._discover_bundled_skills(skills_sync._get_bundled_dir()))["obsidian"]
    dest = skill_usage._skills_dir() / src.parent.name / "obsidian"
    console, _sink = _sink_console()

    (dest / "wiki").mkdir(parents=True)  # stranded: user data kept, SKILL.md gone
    (dest / "wiki" / "index.md").write_text("mine\n")
    assert cli_hub.do_install("obsidian", console=console, skip_confirm=True) is True
    assert (dest / "SKILL.md").is_file() and (dest / "wiki" / "index.md").read_text() == "mine\n"

    real = tmp_path / "real-category"
    dest.parent.rename(real)
    dest.parent.symlink_to(real, target_is_directory=True)
    assert cli_hub.do_install("obsidian", console=console, skip_confirm=True) is None  # present, no-op

    (real / "obsidian" / "SKILL.md").unlink()  # missing behind the symlink: refused, and still bundled
    assert cli_hub.do_install("obsidian", console=console, skip_confirm=True) is False
    assert rows == [("bundled", "success"), ("bundled", "failed")]


def test_built_in_restore_into_a_leftover_dir_never_writes_through_links_or_over_user_files(tmp_path):
    """The leftover-tolerant restore copied with dirs_exist_ok: it followed a symlinked file out of
    skills/ (clobbering the target), overwrote a user-edited file, and called a dir holding another
    skill's SKILL.md the built-in "already available"."""
    from tools import skill_usage, skills_sync
    from tools.skills_sync_bundled_ops import ensure_bundled_skill

    src = dict(skills_sync._discover_bundled_skills(skills_sync._get_bundled_dir()))["arxiv"]
    dest = skill_usage._skills_dir() / src.parent.name / "arxiv"
    victim = tmp_path / "victim.txt"
    victim.write_text("USER SECRET\n")
    (dest / "scripts").mkdir(parents=True)
    (dest / "scripts" / "search_arxiv.py").symlink_to(victim)
    assert ensure_bundled_skill("arxiv")["action"] == "not_restored"
    assert victim.read_text() == "USER SECRET\n" and not (dest / "SKILL.md").exists()

    (dest / "scripts" / "search_arxiv.py").unlink()
    (dest / "scripts" / "search_arxiv.py").write_text("# my local edits\n")
    assert ensure_bundled_skill("arxiv")["action"] == "restored"
    assert (dest / "scripts" / "search_arxiv.py").read_text() == "# my local edits\n"
    assert (dest / "SKILL.md").read_bytes() == (src / "SKILL.md").read_bytes()

    (dest / "SKILL.md").write_text("---\nname: my-own-thing\ndescription: x\n---\nmine\n")
    assert ensure_bundled_skill("arxiv")["action"] == "not_restored"
    assert "my-own-thing" in (dest / "SKILL.md").read_text()

@pytest.mark.parametrize("name, displayed", [("on", "True"), ("123", "123"), ("2025-01-02", "2025-01-02")])
def test_inspect_yaml_scalar(monkeypatch, name, displayed):
    from hermes_cli import skills_hub as hub
    from tools.skills_hub_github import GitHubSource

    source = GitHubSource(auth=None)
    monkeypatch.setattr(hub, "_sources", lambda: [source])
    monkeypatch.setattr(source, "_fetch_file_content", lambda *_: f"---\nname: {name}\ndescription: Hello\n---\n")
    monkeypatch.setattr(source, "fetch", lambda *_: None)
    sink = StringIO()
    hub.do_inspect("owner/repo/demo", Console(file=sink, width=100, color_system=None))
    assert f"Skill: {displayed}" in sink.getvalue()


@pytest.mark.parametrize("tag", ["word", 123])
def test_inspect_literal_values(monkeypatch, tag):
    from hermes_cli import skills_hub as hub
    from tools.skills_hub_models import SkillBundle, SkillMeta

    value = "[bold]Hi[/bold]:rocket:\n\t\r\x1b"
    meta = SkillMeta(value, value, "github", value, "community", tags=[value, tag],
                     extra={"installs": value})
    bundle = SkillBundle("demo", {"SKILL.md": "first\n[dim]:rocket:[/dim]\t\x07"}, "github", "demo", "community")
    monkeypatch.setattr(hub, "_sources", list)
    monkeypatch.setattr(hub, "_resolve_identifier", lambda *_: ("demo", meta, bundle, None))
    sink = StringIO()
    hub.do_inspect("demo", Console(file=sink, width=120, color_system=None))
    assert sink.getvalue().count(r"[bold]Hi[/bold]:rocket:\n\t\r\x1b") == 6
    assert r"[dim]:rocket:[/dim]\t\x07" in sink.getvalue()


@pytest.mark.parametrize("name, displayed", [
    ("on", "True"), ("123", "123"), ("2025-01-02", "2025-01-02"),
    (r'"[dim]:rocket:[/dim]\n\t\r\x1b"', r"[dim]:rocket:[/dim]\n\t\r\x1b"),
])
def test_publish_yaml_scalar(tmp_path, name, displayed):
    from hermes_cli import skills_hub as hub

    (tmp_path / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Hello\n---\nBody\n", encoding="utf-8")
    sink = StringIO()
    hub.do_publish(str(tmp_path), target="clawhub", console=Console(file=sink, width=140, color_system=None))
    assert f"Scanning '{displayed}' before publish" in sink.getvalue()


def test_scan_reports_show_literal_file_names(monkeypatch, tmp_path):
    from hermes_cli import plugins_cmd, plugins_cmd_install, skills_hub as hub
    from tools import skills_guard as guard
    from tools.skills_hub_models import SkillBundle, SkillMeta

    meta = SkillMeta("demo", "Demo", "official", "owner/demo", "trusted")
    bundle = SkillBundle("demo", {"SKILL.md": ""}, "official", meta.identifier, "trusted")
    report = guard.ScanResult("demo", "github", "community", "caution", findings=[
        guard.Finding("x", "medium", "execution", "[demo:rocket:].py", 3, "run()", "test")])
    provenance = dict(fresh=True, scanner_version="1.0", bundle_hash="abc123",
                      source_url="https://example.com/SKILL.md", scanned_at="2026-01-02T03:04:05Z", rules=[])
    monkeypatch.setattr(guard, "scan_skill_cached", lambda *a, **kw: (report, provenance))
    console, sink = _sink_console()
    hub._scan_quarantined(console, tmp_path, bundle, meta, meta.identifier)
    assert "[demo:rocket:].py:3" in sink.getvalue()

    monkeypatch.setattr(plugins_cmd, "_is_tty", lambda: False)
    console, sink = _sink_console()
    assert not plugins_cmd_install.interactive_scan_decision(console, "Install")(report)
    assert "[demo:rocket:].py:3" in sink.getvalue()


def test_inspect_normalizes_only_crlf_for_display(monkeypatch):
    from hermes_cli import skills_hub as hub
    from tools.skills_hub_models import SkillBundle, SkillMeta

    meta = SkillMeta("demo", "Demo", "official", "owner/demo", "trusted")
    body = "first\rpart\r\n" + "middle\r\n" * 48 + "FIFTY\r\nHIDDEN"
    bundle = SkillBundle("demo", {"SKILL.md": body}, "official", meta.identifier, "trusted")
    monkeypatch.setattr(hub, "_sources", list)
    monkeypatch.setattr(hub, "_resolve_identifier", lambda *_: (meta.identifier, meta, bundle, None))
    console, sink = _sink_console()
    hub.do_inspect(meta.identifier, console)
    output = sink.getvalue()
    assert "FIFTY" in output and "HIDDEN" not in output
    assert r"first\rpart" in output and output.count(r"\r") == 1
    result = hub.inspect_skill(meta.identifier)
    assert result is not None and result["skill_md_preview"].startswith("first\rpart\r\n")


def test_install_keeps_a_skill_the_hub_does_not_own(hub_env, monkeypatch, tmp_path):
    """The lock-file check sees only hub installs; an edited copy of a formerly bundled skill
    (now an official optional one) sits at the install path with no lock entry. Installing
    over it without --force must leave it intact; --force still replaces it."""
    import hermes_cli.skills_hub as cli_hub
    from tools.skills_hub import HubLockFile
    from tools.skills_hub_official import OptionalSkillSource

    official = tmp_path / "optional-skills" / "notes" / "note-taker"
    official.mkdir(parents=True)
    (official / "SKILL.md").write_text(
        "---\nname: note-taker\ndescription: Take notes.\n---\n# upstream\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_OPTIONAL_SKILLS", str(tmp_path / "optional-skills"))
    monkeypatch.setattr(cli_hub, "_sources", lambda: [OptionalSkillSource()])
    mine = tmp_path / "skills" / "notes" / "note-taker"
    (mine / "references").mkdir(parents=True)
    edited = "---\nname: note-taker\ndescription: My notes.\n---\n# weeks of edits\n"
    (mine / "SKILL.md").write_text(edited, encoding="utf-8")
    (mine / "references" / "deck.md").write_text("mine\n", encoding="utf-8")

    sink = StringIO()
    monkeypatch.setattr(cli_hub, "_console", Console(file=sink, width=300, color_system=None))
    args = Namespace(skills_action="install", identifier="official/notes/note-taker",
                     category="", force=False, yes=True)
    assert cli_hub.skills_command(args) == 1
    assert (mine / "SKILL.md").read_text(encoding="utf-8") == edited
    assert (mine / "references" / "deck.md").read_text(encoding="utf-8") == "mine\n"
    assert HubLockFile().get_installed("note-taker") is None
    assert "notes/note-taker" in sink.getvalue() and "--force" in sink.getvalue()

    args.force = True
    assert cli_hub.skills_command(args) is None
    assert "# upstream" in (mine / "SKILL.md").read_text(encoding="utf-8")
    assert HubLockFile().get_installed("note-taker")["install_path"] == "notes/note-taker"

    # Update permission follows the recorded destination, not just the name.
    other = tmp_path / "skills" / "personal" / "note-taker"
    other.mkdir(parents=True)
    (other / "SKILL.md").write_text(edited, encoding="utf-8")
    assert do_install(args.identifier, category="notes", reinstall_existing=True, skip_confirm=True) is True
    assert do_install(args.identifier, category="personal", reinstall_existing=True, skip_confirm=True) is False
    assert (other / "SKILL.md").read_text(encoding="utf-8") == edited


def _browse_notes(monkeypatch, name):
    from hermes_cli import skills_hub as hub
    from tools import skills_hub_search, skills_hub_sources

    source = skills_hub_sources.BrowseShSource()
    monkeypatch.setattr(hub, "_sources", lambda: [source])
    monkeypatch.setattr(skills_hub_search, "create_source_router", lambda auth: [source])
    monkeypatch.setattr(source, "_fetch_catalog", lambda: [{"slug": "notes", "name": name}])
    monkeypatch.setattr(source, "_resolve_skill_md_url", lambda *_: "https://example.org/notes")
    monkeypatch.setattr(skills_hub_sources, "_get_text", lambda _: "# Notes version one")
    return Namespace(skills_action="install", identifier="browse-sh/notes", category="notes", force=False, yes=True)


def _unmanaged_notes(hub_env, monkeypatch, name):
    args = _browse_notes(monkeypatch, name)
    mine = hub_env.parent / name
    mine.mkdir(parents=True)
    (mine / "SKILL.md").write_text("My notes")
    return args.identifier


def _install_error(query, surface):
    if surface == "connector":
        from tools.connectors.catalog import HostInstaller

        with pytest.raises(RuntimeError) as exc:
            HostInstaller().install_skill(query, force=False)
        return str(exc.value)

    from tui_gateway import server

    reply = server._methods["skills.manage"](1, {"action": "install", "query": query})
    return reply["error"]["message"]


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("surface", ["connector", "tui"])
def test_install_refusal_quotes_control_characters(hub_env, monkeypatch, surface):
    query = _unmanaged_notes(hub_env, monkeypatch, "[draft]daily\nnotes\there")
    message = _install_error(query, surface)
    assert "Hub does not manage" in message
    assert r"[draft]daily\nnotes\there" in message
    assert "--force" in message


@pytest.mark.parametrize("surface", ["connector", "tui"])
def test_install_refusal_keeps_long_path(hub_env, monkeypatch, surface):
    name = "some" + "-more" * 22 + "-notes"
    query = _unmanaged_notes(hub_env, monkeypatch, name)
    message = _install_error(query, surface)
    assert "Hub does not manage" in message
    assert repr(name) in message
    assert "--force" in message


def test_install_resolves_catalog_name_once(hub_env, monkeypatch):
    from hermes_cli import skills_hub as hub
    from tools.skills_hub import HubLockFile

    args = _browse_notes(monkeypatch, "./ note-taker")
    mine = hub_env.parent / "notes" / "note-taker"
    (mine / "references").mkdir(parents=True)
    (mine / "SKILL.md").write_text("My notes")
    (mine / "references" / "mine.md").write_text("Keep me")
    assert hub.skills_command(args) == 1
    assert (mine / "SKILL.md").read_text() == "My notes"
    assert (mine / "references" / "mine.md").read_text() == "Keep me"
    assert HubLockFile().get_installed("note-taker") is None


def test_update_uses_recorded_directory_name(hub_env, monkeypatch):
    from hermes_cli import skills_hub as hub
    from tools import skills_hub_sources
    from tools.skills_hub import HubLockFile

    args = _browse_notes(monkeypatch, "note-taker ")
    assert hub.skills_command(args) is None
    entry = HubLockFile().get_installed("note-taker")
    assert entry and entry["install_path"] == "notes/note-taker"
    monkeypatch.setattr(skills_hub_sources, "_get_text", lambda _: "# Notes version two")
    assert hub.skills_command(Namespace(skills_action="update", name="note-taker", force=False)) is None
    assert (hub_env.parent / "notes/note-taker/SKILL.md").read_text() == "# Notes version two"
