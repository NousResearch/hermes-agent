"""Gates for the fixed, git-managed pipeline prompts (kanban cards t_80a878f7,
t_c8119c41).

One file per pipeline step under ``docs/pipeline-prompts/``. These gates are
the cards' done-when checks:

1. Every step in ``docs/reviewer-roles.yaml`` points at a prompt file BY PATH
   (``prompt_file``), and a referenced file that does not exist fails here.
2. No prompt text lives inline in the YAML: a key named ``prompt`` anywhere in
   the mapping fails.
3. Every prompt file carries a machine-checkable version (frontmatter
   ``version:``) so the launcher log line ``prompt=<file>@<git sha>`` traces to
   a reviewable version.
4. Reviewer prompts teach exactly the shared ladder that
   ``hermes_cli/review_format_check.py`` enforces — ``SEVERITIES`` imported
   from the checker, never a second list here — and no prompt carries a word
   from any other severity ladder (Evan ruling, rework card t_c8119c41: the
   reviewer side says ``must-fix`` / ``should-fix`` / ``nit``, period).
5. Hard rules every prompt carries: reviewers and the decider are read-only;
   no seat runs interactively, so no prompt may tell its reader to ask a human.
6. Every example comment inside a reviewer prompt parses VALID under the
   canonical checker (the same bar the role skills hold themselves to).

Ruling provenance: the reviewer-side ladder is must-fix / should-fix / nit
(shared format spec v1.0, checker since PR #85). The one-scale rename to
``minor``/``moderate``/``major``/``critical`` shipped on t_80a878f7 and was
REVERTED by rework card t_c8119c41 (Evan): the shared scale belongs to the
product manager's spec check only; the PM's blocking verdict word is never a
reviewer finding word. Foreign severity words live only in the fixtures that
prove rejection (the checker's invalid examples and the tables in
``tests/skills/test_reviewer_role_skills.py``).
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROMPT_DIR = ROOT / "docs" / "pipeline-prompts"
MAPPING = ROOT / "docs" / "reviewer-roles.yaml"

# role -> expected signing profile, or None for the non-reviewing seats whose
# prompts must not carry reviewer comment examples at all.
PROMPT_FILES = {
    "reviewer-architect-a.md": "architect-a",
    "reviewer-architect-b.md": "architect-b",
    "reviewer-correctness.md": "correctness",
    "reviewer-test.md": "test-viewer",
    "decider.md": None,
    "deployer.md": None,
}
# Product-manager seats (card t_1d138688). They live beside the reviewer seats
# but are NOT review seats: they never post reviewer-format reports, so they
# are outside the reviewer-roles.yaml fan-out mapping and carry no
# ```review-comment examples.
PM_PROMPT_FILES = {"pm-spec.md": "pm", "pm-check.md": "pm",
                   "pm-weekly-retro-cron.md": "pm"}
# Cron-launched PM seats have no per-card launcher: cron injects the Script
# Output data block instead of composing a task id, so the {task_id} guard
# does not apply to them (every other prompt rule does). Card t_0f322c6f.
CRON_LAUNCHED_PROMPT_FILES = {"pm-weekly-retro-cron.md"}
ALL_PROMPT_FILES = {**PROMPT_FILES, **PM_PROMPT_FILES}
REVIEWER_FILES = {f: p for f, p in PROMPT_FILES.items() if p}
READ_ONLY_FILES = [*REVIEWER_FILES, "decider.md", *sorted(PM_PROMPT_FILES)]

# The PM spec-check verdict line (card t_1d138688). One exact token, one of
# the five approved levels; Evan-approved definitions are pinned below.
SPEC_CHECK_LINE_RE = re.compile(
    r"^spec_check severity=(pass|minor|moderate|major|critical)$", re.MULTILINE
)
DEFS_BEGIN = "<!-- APPROVED-SEVERITY-DEFS-BEGIN -->"
DEFS_END = "<!-- APPROVED-SEVERITY-DEFS-END -->"
EVAN_WORDS_BEGIN = "<!-- EVAN-VERBATIM-BEGIN -->"
EVAN_WORDS_END = "<!-- EVAN-VERBATIM-END -->"

# Foreign ladders: the words killed by the t_c8119c41 revert (the short-lived
# shared scale), the pre-#85 words kept dead on purpose, and generic ladders
# that must never leak into a fixed prompt. Matched word-boundary,
# case-insensitive. The reviewer's own words (must-fix/should-fix/nit) are
# deliberately absent; the product manager's reserved word `pass` is guarded
# separately by test_reserved_pass_note_present.
FOREIGN_WORDS = [
    r"critical",
    r"important",
    r"minor",
    r"moderate",
    r"major",
    r"blockers?",
    r"sev-?[12](?![0-9])",
    r"(?<![a-z0-9])p[012](?![0-9])",
    r"high",
    r"medium",
    r"low",
]
FOREIGN_RE = re.compile(
    "|".join(rf"(?:\b{w}\b)" for w in FOREIGN_WORDS), re.IGNORECASE
)


def _load_checker():
    spec = importlib.util.spec_from_file_location(
        "review_format_check", ROOT / "hermes_cli" / "review_format_check.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CHECKER = _load_checker()


def _load_mapping_raw() -> str:
    return MAPPING.read_text(encoding="utf-8")


def _load_mapping() -> dict:
    from ruamel.yaml import YAML

    return YAML(typ="safe", pure=True).load(_load_mapping_raw())


def _frontmatter(text: str) -> dict:
    """Parse the leading `--- ... ---` YAML block of a prompt file."""
    m = re.match(r"\A---\n(.*?)\n---\n", text, re.DOTALL)
    assert m, "prompt file must open with a `---` frontmatter block"
    from ruamel.yaml import YAML

    data = YAML(typ="safe", pure=True).load(m.group(1))
    assert isinstance(data, dict)
    return data


def _review_comment_blocks(text: str) -> list[str]:
    return re.findall(r"^```review-comment\n(.*?)^```", text, re.MULTILINE | re.DOTALL)


@pytest.mark.parametrize("name", sorted(ALL_PROMPT_FILES))
def test_prompt_file_exists(name: str) -> None:
    assert (PROMPT_DIR / name).is_file(), f"missing prompt file docs/pipeline-prompts/{name}"


@pytest.mark.parametrize("name", sorted(ALL_PROMPT_FILES))
def test_frontmatter_names_and_versions_the_file(name: str) -> None:
    fm = _frontmatter((PROMPT_DIR / name).read_text(encoding="utf-8"))
    assert fm.get("name") == name.removesuffix(".md")
    version = fm.get("version")
    assert isinstance(version, int) and version >= 1, "version: must be a positive integer"


def test_yaml_references_every_prompt_file_by_path_and_files_exist() -> None:
    """The card's guard: a referenced prompt file that does not exist fails."""
    mapping = _load_mapping()
    assert mapping.get("version") == 2, "docs/reviewer-roles.yaml must be schema v2"
    roles = mapping["roles"]
    assert set(roles) == {"architect1", "architect2", "correctness", "test",
                          "decider", "deployer"}
    referenced = set()
    for role, row in roles.items():
        prompt_file = row.get("prompt_file")
        assert prompt_file, f"role {role} has no prompt_file"
        assert str(prompt_file).startswith("docs/pipeline-prompts/"), (
            f"role {role} prompt_file must live in docs/pipeline-prompts/"
        )
        path = ROOT / str(prompt_file)
        assert path.is_file(), f"role {role} references missing prompt file {prompt_file}"
        referenced.add(path.name)
    # No orphan prompt files either. PM seats live in the same directory but
    # are deliberately NOT reviewer-roles.yaml roles: the review fan-out must
    # never launch a product-manager seat (t_1d138688).
    on_disk = {p.name for p in PROMPT_DIR.glob("*.md")}
    assert on_disk == referenced | set(ALL_PROMPT_FILES), (
        "prompt files on disk and referenced by the YAML must match"
    )


def test_no_prompt_text_inline_in_yaml() -> None:
    """Schema v2: no key named `prompt` may appear anywhere in the mapping."""
    mapping = _load_mapping()

    def walk(node, where):
        if isinstance(node, dict):
            assert "prompt" not in node, f"inline `prompt:` key at {where}"
            for key, value in node.items():
                walk(value, f"{where}.{key}")
        elif isinstance(node, list):
            for i, value in enumerate(node):
                walk(value, f"{where}[{i}]")

    walk(mapping, "mapping")


def test_prompt_files_carry_no_foreign_severity_ladder() -> None:
    """Reviewer side has ONE ladder (spec v1.0); every other word is foreign.

    This includes the shared-scale words the t_80a878f7 rename briefly made
    live (critical / major / moderate / minor): the auditor rejects those
    tokens, so a prompt teaching them would train reviewers into invalid
    comments. Foreign words may live only in fixtures that prove rejection —
    never in a reviewer prompt.

    Scope is the reviewer side (``PROMPT_FILES``), not the PM seats: the
    t_c8119c41 revert that produced this ban list rules that the shared
    scale "belongs to the product manager's spec check only" (provenance
    docstring above). pm-check.md therefore CARRIES those five words as
    Evan's approved spec-check levels (t_1d138688), pinned by sha256 below;
    scanning PM files with this ban list would reject the approved text.
    The mirror gate ``test_pm_prompts_carry_no_reviewer_finding_words``
    keeps the separation closed in the other direction.
    """
    for name in sorted(PROMPT_FILES):
        text = (PROMPT_DIR / name).read_text(encoding="utf-8")
        hits = sorted({m.group(0).lower() for m in FOREIGN_RE.finditer(text)})
        assert not hits, f"{name} carries foreign severity words: {hits}"


def test_pm_prompts_carry_no_reviewer_finding_words() -> None:
    """The two scales never mix: reviewer finding words stay out of PM seats.

    Evan ruling (2026-12-04/06, cards t_1d138688 / t_c8119c41): the PM's
    spec-check levels and the reviewer's finding ladder are separate scales.
    A PM seat that taught reviewer vocabulary would train the PM to post
    findings the decider routes, which is the decider's job alone.
    """
    reviewer_words = re.compile(r"\b(?:must-fix|should-fix|nits?)\b", re.IGNORECASE)
    for name in sorted(PM_PROMPT_FILES):
        text = (PROMPT_DIR / name).read_text(encoding="utf-8")
        hits = sorted({m.group(0).lower() for m in reviewer_words.finditer(text)})
        assert not hits, f"{name} carries reviewer finding words: {hits}"


def test_reviewer_prompts_teach_exactly_the_checkers_ladder() -> None:
    """SEVERITIES from the checker is the single source; `pass` stays out.

    That `pass` can never act as a severity is enforced where it matters: the
    example gate below runs the canonical checker over every example, and the
    checker rejects a `pass` token. The prose guard is
    ``test_reserved_pass_note_present``.
    """
    assert CHECKER.SEVERITIES == ("must-fix", "should-fix", "nit")
    for name in sorted(REVIEWER_FILES):
        text = (PROMPT_DIR / name).read_text(encoding="utf-8")
        for sev in CHECKER.SEVERITIES:
            assert re.search(rf"\b{re.escape(sev)}\b", text), (
                f"{name} never defines severity {sev}"
            )


def test_reserved_pass_note_present() -> None:
    """Every reviewer prompt says pass belongs to the product manager."""
    for name in sorted(REVIEWER_FILES):
        text = (PROMPT_DIR / name).read_text(encoding="utf-8")
        assert re.search(r"`pass`", text) and "product manager" in text, (
            f"{name} must carry the pass-is-PM-only reservation"
        )


@pytest.mark.parametrize("name", sorted(REVIEWER_FILES))
def test_reviewer_prompt_examples_parse_valid(name: str) -> None:
    profile = REVIEWER_FILES[name]
    blocks = _review_comment_blocks((PROMPT_DIR / name).read_text(encoding="utf-8"))
    assert blocks, f"{name} must carry at least one fenced review-comment example"
    for block in blocks:
        body = block.strip("\n")
        assert body.startswith(f"[{profile}]"), f"{name} example not signed [{profile}]"
        assert CHECKER.check_comment(body, profile) == [], (
            f"{name} example fails the canonical checker: {body!r}"
        )


@pytest.mark.parametrize("name", ["decider.md", "deployer.md", *sorted(PM_PROMPT_FILES)])
def test_non_reviewer_prompts_carry_no_reviewer_comment_examples(name: str) -> None:
    """Decider/deployer/PM do not post reviewer-format comments; no examples."""
    assert _review_comment_blocks((PROMPT_DIR / name).read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("name", READ_ONLY_FILES)
def test_read_only_rule_present(name: str) -> None:
    text = (PROMPT_DIR / name).read_text(encoding="utf-8")
    assert "You are read-only: never modify the checkout." in text, (
        f"{name} must carry the read-only hard rule verbatim"
    )


@pytest.mark.parametrize("name", sorted(ALL_PROMPT_FILES))
def test_headless_rule(name: str) -> None:
    text = (PROMPT_DIR / name).read_text(encoding="utf-8")
    assert "headless" in text.lower(), f"{name} must state the seat runs headless"
    for banned in ("ask your human", "human partner", "ask the user"):
        assert banned not in text.lower(), f"{name} tells the reader to {banned!r}"


@pytest.mark.parametrize("name", sorted(set(ALL_PROMPT_FILES) - CRON_LAUNCHED_PROMPT_FILES))
def test_task_id_placeholder(name: str) -> None:
    """Prompts are static text; the launcher composes them with the task id."""
    text = (PROMPT_DIR / name).read_text(encoding="utf-8")
    assert "{task_id}" in text, f"{name} must reference the task via {{task_id}}"


# ---------------------------------------------------------------------------
# Product-manager seats (t_1d138688).
#
# The PM writes the product spec (pm-spec.md) and, after ops deploys, checks
# the shipped product against that spec (pm-check.md). The five severity
# definitions below were approved verbatim by Evan on 2026-12-04 (card
# t_1d138688, comment thread). The sha256 pins are the guard: changing the
# approved words requires Evan's approval again, same discipline as
# APPROVED_SHA256 in test_reviewer_role_skills.py.
# ---------------------------------------------------------------------------


def _pm_text(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8")


def _pinned_block(text: str, begin: str, end: str) -> str:
    m = re.search(rf"{re.escape(begin)}\n(.*?){re.escape(end)}", text, re.DOTALL)
    assert m, f"pinned block markers {begin!r} ... {end!r} missing"
    return m.group(1)


def test_pm_check_teaches_the_greppable_verdict_line() -> None:
    """One exact token, five approved levels, and it matches the line regex."""
    text = _pm_text("pm-check.md")
    assert "spec_check severity=<pass|minor|moderate|major|critical>" in text, (
        "the fixed greppable form must appear exactly"
    )
    concrete = SPEC_CHECK_LINE_RE.findall(text)
    assert concrete, "pm-check.md must teach at least one concrete verdict line"


def test_pm_check_verdict_line_is_inert_to_the_review_checker() -> None:
    """A spec-check comment is not reviewer format and cannot be miscounted.

    The auditor counts comments whose FIRST line is a `[profile]` tag. The
    taught verdict line carries no tag, so check_comment rejects the whole
    body — proof the two comment kinds never collide on one card.
    """
    body = "Spec check for card t_deadbeef\nspec_check severity=minor\n"
    assert CHECKER.check_comment(body, "pm") == ["E_TAG"]


def test_pm_check_severity_routing_is_fixed() -> None:
    """Routing per severity is Evan's ruling; the prompt must teach all legs."""
    text = _pm_text("pm-check.md")
    assert "closes as shipped" in text, "pass must close the card"
    assert "Never assign work to code-monkey directly" in text, (
        "minor/moderate route through principal-engineer, never to the coder"
    )
    assert "principal-engineer" in text
    assert "@evan:llmbox.tail291e4.ts.net" in text, (
        "major/critical page Evan with the bare Matrix mention"
    )
    assert "weekly retro" in text, "major/critical failures are logged for the retro"
    assert "rollback" in text.lower(), "critical calls the rollback at once"


def test_pm_spec_quotes_evan_verbatim_and_hands_off_to_the_decider() -> None:
    text = _pm_text("pm-spec.md")
    block = _pinned_block(text, EVAN_WORDS_BEGIN, EVAN_WORDS_END)
    assert "product decision maker" in block
    assert "feature-based less-technical perspective" in block
    assert "principal-engineer" in text, "spec hands off to the decider to decompose"
    assert "Never create build cards yourself" in text
    assert "observable" in text.lower(), "acceptance criteria must be in product terms"


def test_pm_spec_teaches_the_numbered_test_plan() -> None:
    """Test-plan template (card t_d368bbd5): R- requirements, TP- items, script.

    Evan's rule (card t_61683c4b, comment 2): the PM writes the test plan from
    the spec BEFORE the build starts; it drives the PM hand-test and the smoke
    tests. The template is mechanically checkable by
    ``scripts/check_spec_test_plan.py``, which the prompt itself names.
    """
    text = _pm_text("pm-spec.md")
    assert "## Requirements" in text and "## Test plan" in text
    assert "TP-1" in text
    assert "(covers R-" in text, "each TP names its requirement in the fixed shape"
    assert "visible label" in text, "items name things by what the user sees"
    assert "before the build starts" in text, "the plan precedes the build"
    assert "check_spec_test_plan.py" in text, "the PM self-checks with the script"


def test_pm_check_records_results_by_tp_number() -> None:
    """pm-check runs the plan item by item and greps by TP- number.

    The per-item line is a sibling of the verdict line, not a replacement:
    it must never match the verdict-line regex, so the two greps stay
    independent (same separation the verdict line keeps from reviewer tags).
    """
    text = _pm_text("pm-check.md")
    assert "spec_check tp=TP-<n> result=met" in text
    assert "not_met" in text, "an unrunnable item records not_met, honestly"
    assert "TP-" in text
    probe = "spec_check tp=TP-1 result=met evidence=toast 'Saved' appeared\n"
    assert not SPEC_CHECK_LINE_RE.search(probe), (
        "per-item lines must not match the severity verdict grep"
    )


@pytest.mark.parametrize("name", sorted(PM_PROMPT_FILES))
def test_pm_prompts_carry_the_fallback_two_subagent_rule(name: str) -> None:
    """On the Flashnext fallback the verdict must come from two children."""
    assert "two independent subagents" in _pm_text(name), (
        f"{name} must carry the fallback two-subagent rule"
    )


# Evan-approved words, pinned at authoring time (t_1d138688, 2026-12-05).
# Any content change to these blocks is a spec change and needs Evan first.
APPROVED_PM_SHA256 = {
    # pm-check.md: the five approved severity definitions + tie-breaks.
    "docs/pipeline-prompts/pm-check.md#severity-defs": "cb5d4bb474423c0c238c890efc1e4fc453deb417ca8dd17d03e5f92a6c36eb9a",
    # pm-spec.md: Evan's verbatim role words from the card body.
    "docs/pipeline-prompts/pm-spec.md#evan-words": "bc8bff7afba72d15e79f34985408755e229f1cf64bf8ba30a219a033bddc9f85",
}


def test_approved_pm_blocks_sha256_pinned() -> None:
    import hashlib

    for key, digest in APPROVED_PM_SHA256.items():
        fname, block_id = key.split("#")
        text = _pm_text(fname.removeprefix("docs/pipeline-prompts/"))
        if block_id == "severity-defs":
            block = _pinned_block(text, DEFS_BEGIN, DEFS_END)
        else:
            block = _pinned_block(text, EVAN_WORDS_BEGIN, EVAN_WORDS_END)
        actual = hashlib.sha256(block.encode("utf-8")).hexdigest()
        assert actual == digest, f"{key}: drifted from the Evan-approved words"


# Verification worktree placement (card t_6eac3308, 2026-12-11): the 2026-12-09 ship
# runs carved two `vt-<sha>` verification worktrees INSIDE the runtime checkout
# ~/.hermes/hermes-agent — the tree the gateway runs from — ~330 MB each, untracked
# by git so the prod tree read clean. Every executing seat carries the placement +
# refusal rule below; this gate keeps a future prompt rewrite from silently dropping
# it. PM seats stay out: they never run a tree at a SHA.
WORKTREE_RULE_MARKERS = (
    "Verification worktree placement",
    "/home/claude/repos/elight/hermes-agent",
    "worktree add --detach",
    "/home/claude/.hermes/hermes-agent",
    "Refuse the placement",
)


@pytest.mark.parametrize("name", sorted(PROMPT_FILES))
def test_seat_prompts_carry_worktree_placement_rule(name: str) -> None:
    text = (PROMPT_DIR / name).read_text(encoding="utf-8")
    for marker in WORKTREE_RULE_MARKERS:
        assert marker in text, (
            f"{name} lost the verification-worktree placement rule ({marker!r})"
        )


# The no-mid-step CI-agent restart rule (card t_33578d23, 2026-12-11): a
# deployer run restarted `woodpecker-agent` while gate pipeline 1032 was
# mid-step; the orphaned workflow held a build slot for 9.5 hours and parked
# the fleet's CI gates (card t_6f65b046). The prose rule lives in the
# deployer prompt; this gate keeps a prompt rewrite from silently dropping it.
CI_RESTART_RULE_MARKERS = (
    "CI agent containers",
    "docker restart",
    "woodpecker*",
    "block card",
)


def test_deployer_prompt_carries_the_ci_agent_restart_rule() -> None:
    text = (PROMPT_DIR / "deployer.md").read_text(encoding="utf-8")
    for marker in CI_RESTART_RULE_MARKERS:
        assert marker in text, (
            f"deployer.md lost the no-mid-step CI-agent restart rule ({marker!r})"
        )
