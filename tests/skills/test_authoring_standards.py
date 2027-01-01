"""CI enforcement of the skill authoring standards (AGENTS.md hardline).

Every bundled (skills/) and optional (optional-skills/) SKILL.md must satisfy
the programmatically-checkable subset of the authoring standards. Judgment
calls (tier placement, router-skill smell, prose quality) stay with review;
everything here is mechanical.

Pre-existing violations that need non-trivial content work are grandfathered
in the GRANDFATHER dict below. Do NOT add new entries for new skills — fix
the skill instead. Remove entries as the debt is paid down.
"""
import re
from pathlib import Path

import pytest
import hermes_yaml as yaml

from agent.skill_utils import SKILL_PROMPT_DESC_LIMIT

REPO = Path(__file__).resolve().parents[2]
MARKETING = re.compile(
    r"\b(powerful|comprehensive|seamless|revolutionary|cutting-edge|state-of-the-art)\b",
    re.IGNORECASE,
)
MACHINE_LOCAL = re.compile(r"/home/(?!runner\b)[a-z0-9_-]+/|[A-Z]:\\+Users\\+(?!<)|[A-Z]:/+Users/+(?!<)")
SHELL_FENCE_OPEN = re.compile(r"^\s*(`{3,}|~{3,})\s*(bash|sh|shell|zsh|console)\b", re.IGNORECASE)
# A line-continuation backslash must be the last character on its line: a
# comment after it voids the continuation and the flags below run as a
# separate command when the snippet is pasted (#113448).
CONTINUATION_THEN_COMMENT = re.compile(r"\\\s+#")

# ---------------------------------------------------------------------------
# Grandfathered pre-existing debt. Shrink this list; never grow it.
# ---------------------------------------------------------------------------
GRANDFATHER: dict[str, set[str]] = {
    # (empty — the Aug 2026 sweep cleared all mechanical violations)
}

def _skill_paths():
    return sorted(
        list(REPO.glob("skills/**/SKILL.md"))
        + list(REPO.glob("optional-skills/**/SKILL.md"))
    )

def _rel(p: Path) -> str:
    return str(p.parent.relative_to(REPO))

def _params():
    return [pytest.param(p, id=_rel(p)) for p in _skill_paths()]

def _grandfathered(p: Path, rule: str) -> bool:
    return rule in GRANDFATHER.get(_rel(p), set())

def _frontmatter(p: Path):
    content = p.read_text(encoding="utf-8")
    assert content.startswith("---"), f"{_rel(p)}: SKILL.md must start with ---"
    m = re.search(r"\n---\s*\n", content[3:])
    assert m, f"{_rel(p)}: unclosed frontmatter"
    fm = yaml.safe_load(content[3 : m.start() + 3])
    assert isinstance(fm, dict), f"{_rel(p)}: frontmatter must be a YAML mapping"
    return fm, content

ALL_SKILL_NAMES = None

def _all_names():
    global ALL_SKILL_NAMES
    if ALL_SKILL_NAMES is None:
        names = set()
        for p in _skill_paths():
            names.add(p.parent.name)
        ALL_SKILL_NAMES = names
    return ALL_SKILL_NAMES

def test_at_least_the_expected_population():
    # sanity: the globs actually find the trees (not a count snapshot)
    paths = _skill_paths()
    assert any("optional-skills" in str(p) for p in paths)
    assert any(str(p.parent).startswith(str(REPO / "skills")) for p in paths)

@pytest.mark.parametrize("p", _params())
def test_required_frontmatter_fields(p):
    fm, _ = _frontmatter(p)
    missing = [
        f
        for f in ("name", "description", "version", "author", "license", "platforms")
        if f not in fm
    ]
    if missing and not _grandfathered(p, "fields"):
        pytest.fail(f"{_rel(p)}: missing frontmatter fields: {missing}")
    hermes = (fm.get("metadata") or {}).get("hermes") or {}
    if not (hermes.get("tags") or fm.get("tags")) and not _grandfathered(p, "tags"):
        pytest.fail(f"{_rel(p)}: no tags (metadata.hermes.tags or top-level tags)")

@pytest.mark.parametrize("p", _params())
def test_name_matches_directory(p):
    fm, _ = _frontmatter(p)
    if fm.get("name") != p.parent.name and not _grandfathered(p, "name"):
        pytest.fail(
            f"{_rel(p)}: frontmatter name {fm.get('name')!r} != dir {p.parent.name!r}"
        )

@pytest.mark.parametrize("p", _params())
def test_description_hardline(p):
    fm, _ = _frontmatter(p)
    desc = str(fm.get("description") or "")
    if _grandfathered(p, "description"):
        return
    # The index's clip width: a shipped description over it would reach the prompt clipped.
    assert len(desc) <= SKILL_PROMPT_DESC_LIMIT, (
        f"{_rel(p)}: description {len(desc)} chars (hardline {SKILL_PROMPT_DESC_LIMIT})")
    assert desc.rstrip().endswith("."), f"{_rel(p)}: description must end with a period"
    m = MARKETING.search(desc)
    assert not m, f"{_rel(p)}: marketing word in description: {m.group(0)!r}"

@pytest.mark.parametrize("p", _params())
def test_platforms_values_valid(p):
    fm, _ = _frontmatter(p)
    plats = fm.get("platforms")
    assert isinstance(plats, list) and plats, f"{_rel(p)}: platforms must be a non-empty list"
    bad = [x for x in plats if x not in ("linux", "macos", "windows")]
    assert not bad, f"{_rel(p)}: invalid platforms values {bad} (valid: linux, macos, windows)"

@pytest.mark.parametrize("p", _params())
def test_related_skills_resolve(p):
    fm, _ = _frontmatter(p)
    hermes = (fm.get("metadata") or {}).get("hermes") or {}
    for raw in (hermes.get("related_skills"), fm.get("related_skills")):
        if not raw:
            continue
        assert isinstance(raw, list), f"{_rel(p)}: related_skills must be a list"
        dangling = [rs for rs in raw if rs not in _all_names()]
        if dangling and not _grandfathered(p, "related"):
            pytest.fail(f"{_rel(p)}: dangling related_skills: {dangling}")

# An instruction the agent follows verbatim ("load the `x` skill", ``skill_view("x")``) must name a
# skill that ships; historical credit ("supersedes the old `x` skill") is prose and stays allowed.
_SKILL_VIEW_CALL = re.compile(
    r"skill_view\(\s*(?:name\s*=\s*)?[\"']([\w:/-]+)[\"']"
    r"(?:\s*,\s*(?:file_path\s*=\s*)?[\"']([^\"']+)[\"'])?")
_SKILL_INSTRUCTION = re.compile(
    r"\b(?:[Ll]oad|[Ss]ee|[Uu]se|[Pp]air with|[Rr]oute to|[Pp]refer|[Ff]rom|[Pp]aired with|[Cc]reated by)"
    r"(?:\s+the)?\s+`([a-z0-9][\w-]*)`\s+(?:skill|workflow)\b")


def _shipped_skill_dirs():
    return sorted({p.parent for p in [*_skill_paths(), *REPO.glob("plugins/**/SKILL.md")]})


def _resolve_skill(name, dirs):
    # skill_view accepts a bare name, ``plugin:name`` and a ``category/name`` path; every dir sharing the
    # final name is a candidate, so a plugin skill reusing a bundled name never hides either.
    leaf = name.rsplit(":", 1)[-1]
    return [d for d in dirs if d.name == leaf.rsplit("/", 1)[-1] and d.as_posix().endswith(leaf)]


def _dangling_skill_refs(text, where, dirs):
    found = []
    for name, file_path in _SKILL_VIEW_CALL.findall(text):
        targets = _resolve_skill(name, dirs)
        if not targets:
            found.append(f"{where}: skill_view({name!r}) names no shipped skill")
        elif (file_path and not any(c in file_path for c in "<*…") and "..." not in file_path
              and not any((d / file_path).is_file() for d in targets)):
            found.append(f"{where}: skill_view({name!r}, {file_path!r}) has no such file")
    names = {d.name for d in dirs}
    return found + [f"{where}: `{n}` skill does not ship" for n in _SKILL_INSTRUCTION.findall(text) if n not in names]


def test_skill_instructions_resolve():
    dirs = _shipped_skill_dirs()
    dangling = [line for d in dirs for md in sorted(d.rglob("*.md"))
                for line in _dangling_skill_refs(md.read_text(encoding="utf-8", errors="replace"), md.relative_to(REPO), dirs)]
    assert not dangling, "dangling skill references:\n" + "\n".join(sorted(set(dangling)))


def test_skill_instruction_check_catches_positional_and_category_refs(tmp_path):
    skill = tmp_path / "creative" / "demo"
    (skill / "templates").mkdir(parents=True)
    (skill / "templates" / "ok.html").write_text("x")
    body = ('skill_view("demo", "templates/ok.html") skill_view("creative/demo", "templates/typo.html") '
            'skill_view("other/demo") skill_view("demo", "templates") see the `gone`\n  skill')
    assert _dangling_skill_refs(body, "probe.md", [skill]) == [
        "probe.md: skill_view('creative/demo', 'templates/typo.html') has no such file",
        "probe.md: skill_view('other/demo') names no shipped skill",
        "probe.md: skill_view('demo', 'templates') has no such file",
        "probe.md: `gone` skill does not ship"]


@pytest.mark.parametrize("p", _params())
def test_no_machine_local_paths(p):
    _, content = _frontmatter(p)
    m = MACHINE_LOCAL.search(content)
    if m and not _grandfathered(p, "paths"):
        pytest.fail(f"{_rel(p)}: machine-local path {m.group(0)!r}")

@pytest.mark.parametrize("p", _params())
def test_size_limit(p):
    _, content = _frontmatter(p)
    if len(content) > 100_000 and not _grandfathered(p, "size"):
        pytest.fail(
            f"{_rel(p)}: {len(content)} chars > 100k — split into references/"
        )

def _shell_fence_lines(content: str):
    """Yield (lineno, line) for every line inside a fenced bash/sh block."""
    fence = None
    for i, line in enumerate(content.splitlines(), 1):
        if fence is None:
            m = SHELL_FENCE_OPEN.match(line)
            if m:
                fence = m.group(1)
            continue
        if line.strip().startswith(fence):
            fence = None
            continue
        yield i, line

@pytest.mark.parametrize("p", _params())
def test_shell_snippets_paste_safe(p):
    _, content = _frontmatter(p)
    bad = [
        f"{_rel(p)}/SKILL.md:{i}: {line.strip()}"
        for i, line in _shell_fence_lines(content)
        if CONTINUATION_THEN_COMMENT.search(line)
    ]
    assert not bad, (
        "comment after a line-continuation backslash breaks the pasted command; "
        "move the note above the whole command:\n" + "\n".join(bad)
    )
