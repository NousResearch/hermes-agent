"""Offline validation for the jMunch optional skill.

Covers the things a Hermes user relies on the skill getting right:
  1. Frontmatter meets the skill-authoring rules (AGENTS.md): a <=60-char,
     single-sentence description; required fields present.
  2. Every MCP tool referenced in the prose/examples uses Hermes's real
     ``mcp__<server>__<tool>`` registration convention -- not a bare name or
     the single-underscore ``mcp_<server>_`` form.
  3. Every example call uses argument names the tool really accepts.
  4. The context template never tells people to create a file that hides their
     existing project instructions, and keeps the direct-read exception.

Pure stdlib + pytest, no network, no imports from the skill.
"""

import ast
import re
from pathlib import Path

import pytest

SKILL_DIR = Path(__file__).resolve().parents[2] / "optional-skills" / "mcp" / "jmunch"
SKILL_MD = SKILL_DIR / "SKILL.md"
TEMPLATE_MD = SKILL_DIR / "references" / "hermes-context-template.md"

README_MD = SKILL_DIR / "README.md"

SERVERS = ("jcodemunch", "jdocmunch", "jdatamunch")

# Every tool the skill mentions, with the arguments its examples may pass. A
# tool missing here fails test_example_calls_use_real_arguments, so a new
# example has to be checked against the server's schema first.
TOOL_ARGUMENTS = {
    "jcodemunch": {
        "resolve_repo": {"path"},
        "index_folder": {"path", "use_ai_summaries"},
        "index_repo": {"url", "use_ai_summaries"},
        "search_symbols": {"repo", "query"},
        "search_text": {"repo", "query"},
        "get_file_outline": {"repo", "file_path"},
        "get_symbol_source": {"repo", "symbol_id", "verify"},
        "get_ranked_context": {"repo", "query", "token_budget"},
        "check_references": {"repo", "identifier"},
        "get_call_hierarchy": {"repo", "symbol_id", "direction"},
        "get_blast_radius": {"repo", "symbol"},
        "check_rename_safe": {"repo", "symbol_id", "new_name"},
    },
    "jdocmunch": {
        "index_local": {"path", "use_ai_summaries"},
        "doc_index_repo": {"url", "use_ai_summaries"},
        "search_sections": {"repo", "query"},
        "get_document_outline": {"repo", "doc_path"},
        "get_section": {"repo", "section_id"},
    },
    "jdatamunch": {
        "index_local": {"path"},
        "search_data": {"dataset", "query"},
        "describe_dataset": {"dataset"},
        "describe_column": {"dataset", "column"},
        "get_rows": {"dataset", "filters", "limit"},
        "aggregate": {"dataset", "group_by", "aggregations"},
        "run_sql": {"datasets", "sql"},
    },
}
JMUNCH_TOOLS = sorted({tool for tools in TOOL_ARGUMENTS.values() for tool in tools})


def _frontmatter(text: str) -> dict:
    """Parse the leading ``---`` YAML block into flat top-level key/value pairs.

    Deliberately regex-based (stdlib only, no PyYAML dependency); we only need
    the scalar top-level fields.
    """
    m = re.match(r"^---\n(.*?)\n---\n", text, re.DOTALL)
    assert m, "SKILL.md must start with a --- frontmatter block"
    fields = {}
    for line in m.group(1).splitlines():
        fm = re.match(r"^([A-Za-z_]+):\s?(.*)$", line)
        if fm:
            fields[fm.group(1)] = fm.group(2).strip()
    return fields


@pytest.fixture(scope="module")
def skill_text() -> str:
    return SKILL_MD.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def frontmatter(skill_text) -> dict:
    return _frontmatter(skill_text)


# ── Frontmatter ──────────────────────────────────────────────────────────────

def test_skill_files_exist():
    assert SKILL_MD.is_file()
    assert TEMPLATE_MD.is_file()


def test_required_frontmatter_fields(frontmatter):
    for key in ("name", "description", "version", "author", "license", "platforms"):
        assert frontmatter.get(key), f"frontmatter missing '{key}'"
    assert frontmatter["name"] == "jmunch"


def test_description_within_60_chars(frontmatter):
    desc = frontmatter["description"]
    assert len(desc) <= 60, f"description is {len(desc)} chars (limit 60): {desc!r}"


def test_description_is_one_sentence_ending_in_period(frontmatter):
    desc = frontmatter["description"]
    assert desc.endswith("."), "description must end with a period"
    # exactly one sentence: no interior sentence break
    assert ". " not in desc, "description must be a single sentence"


def test_description_has_no_marketing_words(frontmatter):
    banned = ("powerful", "comprehensive", "seamless", "advanced")
    low = frontmatter["description"].lower()
    hits = [w for w in banned if w in low]
    assert not hits, f"description contains banned marketing words: {hits}"


# ── Tool naming convention ───────────────────────────────────────────────────

@pytest.mark.parametrize("path", [SKILL_MD, TEMPLATE_MD])
def test_no_single_underscore_mcp_prefix(path):
    """The wrong ``mcp_jcodemunch_*`` (single underscore) form must not appear;
    Hermes registers ``mcp__<server>__<tool>``."""
    text = path.read_text(encoding="utf-8")
    bad = re.findall(r"mcp_j(?:codemunch|docmunch|datamunch)", text)
    assert not bad, f"{path.name} uses single-underscore mcp prefix {set(bad)}"


@pytest.mark.parametrize("path", [SKILL_MD, TEMPLATE_MD])
def test_every_mcp_prefix_names_a_real_server(path):
    text = path.read_text(encoding="utf-8")
    prefixes = set(re.findall(r"mcp__([a-z0-9]+)__", text))
    unknown = prefixes - set(SERVERS)
    assert not unknown, f"{path.name} references unknown MCP servers: {unknown}"


@pytest.mark.parametrize("path", [SKILL_MD, TEMPLATE_MD])
def test_no_bare_jmunch_tool_calls(path):
    """A jMunch tool invoked as a bare ``tool(`` (no ``mcp__server__`` prefix)
    would fail against Hermes's registered names. Prefixed forms are preceded
    by ``__`` so the word-boundary lookbehind excludes them."""
    text = path.read_text(encoding="utf-8")
    alternation = "|".join(re.escape(t) for t in JMUNCH_TOOLS)
    bare = re.findall(rf"(?<!\w)(?:{alternation})\(", text)
    assert not bare, f"{path.name} has un-prefixed jMunch tool calls: {sorted(set(bare))}"


@pytest.mark.parametrize("path", [SKILL_MD, TEMPLATE_MD])
def test_prefixed_examples_are_present(path):
    """Sanity check the fix landed: each server's prefix actually appears."""
    text = path.read_text(encoding="utf-8")
    for server in SERVERS:
        assert f"mcp__{server}__" in text, f"{path.name} missing mcp__{server}__ examples"


@pytest.mark.parametrize("path", [SKILL_MD, TEMPLATE_MD])
def test_every_named_tool_is_known(path):
    text = path.read_text(encoding="utf-8")
    named = set(re.findall(r"mcp__([a-z0-9]+)__([a-z_]+)", text))
    unknown = {f"{s}.{t}" for s, t in named if t not in TOOL_ARGUMENTS.get(s, {})}
    assert not unknown, f"{path.name} names unchecked tools: {sorted(unknown)}"


@pytest.mark.parametrize("path", [SKILL_MD, TEMPLATE_MD])
def test_example_calls_use_real_arguments(path):
    """Parse each example call; a wrong argument name fails on the server."""
    calls = re.findall(r"mcp__[a-z0-9]+__[a-z_]+\(.*\)", path.read_text(encoding="utf-8"))
    assert calls, f"{path.name} has no example calls"
    for source in calls:
        call = ast.parse(source, mode="eval").body
        _, server, tool = call.func.id.split("__")
        assert not call.args, f"positional argument in {source}"
        wrong = {k.arg for k in call.keywords} - TOOL_ARGUMENTS[server][tool]
        assert not wrong, f"{source}: unknown arguments {sorted(wrong)}"


def test_config_registers_every_tool_the_skill_uses(skill_text):
    """A new jCodeMunch install lists only gateway tools unless the surface is
    set to full, and ``include`` hides whatever it does not name."""
    config = re.search(r"```yaml\n(mcp_servers:.*?)```", skill_text, re.DOTALL).group(1)
    assert 'JCODEMUNCH_TOOL_SURFACE: "full"' in config
    blocks = re.split(r"^  (j\w+):\n", config, flags=re.MULTILINE)[1:]
    for server, block in zip(blocks[::2], blocks[1::2]):
        included = set(re.findall(r"[a-z_]+", block.split("include:")[1]))
        assert included == set(TOOL_ARGUMENTS[server]), server
    assert set(blocks[::2]) == set(SERVERS)


# ── Project context and setup ────────────────────────────────────────────────

def test_template_merges_into_the_existing_context_file():
    text = " ".join(TEMPLATE_MD.read_text(encoding="utf-8").split())
    assert "Merge the sections below into the context file your project already uses" in text
    assert "Do not create a new `.hermes.md`" in text


@pytest.mark.parametrize("path", [SKILL_MD, TEMPLATE_MD])
def test_direct_reads_stay_allowed_for_edits(path):
    text = path.read_text(encoding="utf-8")
    assert "`read_file`" in text
    assert not re.search(r"(?i)never read entire files|do not read raw", " ".join(text.split()))


def test_readme_installs_the_skill():
    assert "hermes skills install official/mcp/jmunch" in README_MD.read_text(encoding="utf-8")
