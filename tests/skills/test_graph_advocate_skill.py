import json
import re
import stat
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL_DIR = REPO_ROOT / "optional-skills" / "blockchain" / "graph-advocate"
SKILL_MD = SKILL_DIR / "SKILL.md"

_JSON_FENCE_RE = re.compile(r"```json\s*\n(.*?)```", re.DOTALL)
_CURL_DATA_RE = re.compile(r"-d\s+'(\{.*?\})'", re.DOTALL)
_EXECUTABLE_BITS = stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH


def _frontmatter(text: str) -> dict:
    """Parse the top-level YAML frontmatter (the block between the first two
    '---' fences). Nested/indented keys are ignored on purpose."""
    assert text.startswith("---"), "SKILL.md must start with YAML frontmatter"
    _, block, _ = text.split("---", 2)
    fields: dict[str, str] = {}
    for line in block.splitlines():
        if not line or line.startswith((" ", "\t")):
            continue
        if ":" in line:
            key, _, value = line.partition(":")
            fields[key.strip()] = value.strip()
    return fields


def _skill_text() -> str:
    return SKILL_MD.read_text(encoding="utf-8")


def _documented_json_objects(text: str) -> list[dict]:
    """Parse JSON examples embedded in SKILL.md. Offline only."""
    blobs = [m.group(1) for m in _JSON_FENCE_RE.finditer(text)]
    blobs.extend(m.group(1) for m in _CURL_DATA_RE.finditer(text))
    parsed: list[dict] = []
    for blob in blobs:
        value = json.loads(blob)
        assert isinstance(value, dict), f"expected a JSON object, got {type(value)}"
        parsed.append(value)
    return parsed


def test_frontmatter_name_and_description_meet_standards():
    fm = _frontmatter(_skill_text())
    assert fm["name"] == "graph-advocate"
    desc = fm["description"]
    assert len(desc) <= 60, f"description is {len(desc)} chars (max 60)"
    assert desc.endswith("."), "description must end with a period"


def test_required_sections_present():
    text = _skill_text()
    for heading in (
        "## When to Use",
        "## Prerequisites",
        "## How to Run",
        "## Quick Reference",
        "## Procedure",
        "## Pitfalls",
        "## Verification",
    ):
        assert heading in text, f"missing required section: {heading}"


def test_documented_workflow_surface():
    text = _skill_text()
    # Free routing surface documented
    assert "https://graphadvocate.com" in text
    for endpoint in ("/route", "/chat", "/quota"):
        assert endpoint in text, f"missing documented endpoint: {endpoint}"
    # Paid endpoints settle over x402 on Base
    for token in ("x402", "402", "USDC"):
        assert token in text, f"missing payment detail: {token}"


def test_skill_bundle_contains_only_non_executable_markdown():
    """OptionalSkillSource fetches the full skill directory, so the bundle
    itself — not a keyword in SKILL.md — must stay instruction-only."""
    assert SKILL_DIR.is_dir(), f"missing skill directory: {SKILL_DIR}"
    files = sorted(path for path in SKILL_DIR.rglob("*") if path.is_file())
    assert files, "skill bundle is empty"
    relative = [path.relative_to(SKILL_DIR).as_posix() for path in files]
    markdown_only = all(path.suffix.lower() == ".md" for path in files)
    assert relative == ["SKILL.md"] or markdown_only, (
        f"bundle must contain only SKILL.md or non-executable markdown, got {relative}"
    )
    assert SKILL_MD in files, "bundle must include SKILL.md"
    for path in files:
        mode = path.stat().st_mode
        assert path.suffix.lower() == ".md", f"non-markdown file in bundle: {path}"
        assert not (mode & _EXECUTABLE_BITS), f"executable bit set on {path}"


def test_documented_request_json_examples_parse_offline():
    objects = _documented_json_objects(_skill_text())
    assert objects, "SKILL.md must document JSON request/response examples"

    route_requests = [obj for obj in objects if "request" in obj]
    assert route_requests, "expected a /route request JSON example with a 'request' key"
    for payload in route_requests:
        assert isinstance(payload["request"], str) and payload["request"].strip()
        assert "sender" in payload, "/route request example must include sender"

    chat_requests = [obj for obj in objects if "message" in obj]
    assert chat_requests, "expected a /chat request JSON example with a 'message' key"
    for payload in chat_requests:
        assert isinstance(payload["message"], str) and payload["message"].strip()

    route_responses = [obj for obj in objects if "query_ready" in obj]
    assert route_responses, "expected a /route response JSON example with query_ready"
    for payload in route_responses:
        assert "recommendation" in payload
        assert isinstance(payload["query_ready"], dict)
