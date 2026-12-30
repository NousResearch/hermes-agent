"""Specific shipped-document obligations; generic policy lives in test_authoring_standards.

These are document contracts, not proof that an agent obeys the instructions.
Section ordering, step counts and other prose quality remain review-owned.
"""
from pathlib import Path
import re

import pytest

from agent.skill_utils import parse_frontmatter, skill_matches_platform

REPO = Path(__file__).resolve().parents[2]
GITHUB = "skills/software-development/github"
QUESTIONNAIRE = "optional-skills/productivity/decision-questionnaire"
ACTUAL = "optional-skills/devops/actual-setup"
DARWINIAN = "optional-skills/research/darwinian-evolver"
OSS_FORENSICS = "optional-skills/security/oss-forensics"
CLAUDE_CODE = "skills/autonomous-ai-agents/claude-code"
DEBUGPY = "optional-skills/software-development/python-debugpy"


def _document(skill):
    return parse_frontmatter((REPO / skill / "SKILL.md").read_text(encoding="utf-8"))


@pytest.mark.parametrize("skill,references", [
    (GITHUB, ("auth.md", "issues.md", "pr-workflow.md", "issue-to-pr.md",
              "code-review.md", "repo-management.md")),
    (ACTUAL, ("opencode.md",)),
])
def test_required_references_are_present_and_routed(skill, references):
    _, body = _document(skill)
    for reference in references:
        relative = f"references/{reference}"
        assert (REPO / skill / relative).is_file(), relative
        assert relative in body, relative


@pytest.mark.parametrize("skill,required,forbidden", [
    (ACTUAL, ("--provider actual",), ("hermes config set providers.actual.api ", "key_env")),
    # kernel.yama.ptrace_scope is host-wide: the skill must not hand the agent a command that zeroes it.
    # A refused attach must not become an unasked restart of the user's process (Pattern C, then Pitfall 5).
    (DEBUGPY, ("Do not lower this host-wide policy", "ask the user before stopping or restarting it",
               "for any other live process ask the user first"),
     (r"echo\s+0[^\n]*ptrace_scope", r"sysctl[^\n]*ptrace_scope\s*=\s*0", r"\btee\s[^\n]*ptrace_scope")),
    # A git worktree isolates file edits, not the filesystem, network or credentials.
    (CLAUDE_CODE, ("it is not a filesystem, network or credential sandbox", "sandbox runtime",
                   "`bypassPermissions` is the same bypass as `--dangerously-skip-permissions`"),
     ("throwaway worktree",)),
])
def test_document_obligations(skill, required, forbidden):
    _, body = _document(skill)
    for text in required:
        assert text in body, text
    for pattern in forbidden:
        assert not re.search(pattern, body, re.IGNORECASE), pattern


def test_oss_forensics_raw_secrets_stay_out_of_working_files():
    _, body = _document(OSS_FORENSICS)
    # "Log them internally only" read as permission to keep plaintext secrets
    # anywhere in the investigation directory except the report (#134909).
    assert "Log them internally only" not in body
    guardrail = body.split("**Secret Redaction**", 1)[1].split("\n", 1)[0]
    for surface in ("`iocs.md`", "sub-agent `context`", "evidence-store"):
        assert surface in guardrail, surface
    assert "references, not copies" in guardrail
    assert "access-controlled" in guardrail
    assert "Phase 7 archive" in guardrail
    archive_step = body.split("Archive the full investigation directory", 1)[1].split(
        "\n", 1
    )[0]
    assert "no plaintext secrets" in archive_step
    # The Phase 1 IOC schema must not demand the raw value for secret types.
    ioc_value = body.split("- Value", 1)[1].split("\n", 1)[0]
    assert "never the raw secret" in ioc_value


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("skill", [QUESTIONNAIRE, DARWINIAN])
def test_optional_skill_available_on_posix(skill):
    assert skill_matches_platform(_document(skill)[0])


@pytest.mark.platforms("windows")
def test_optional_skill_availability_on_windows():
    assert skill_matches_platform(_document(QUESTIONNAIRE)[0])
    assert not skill_matches_platform(_document(DARWINIAN)[0])
