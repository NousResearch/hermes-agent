"""Local curator measurements backed by usage counters and retained evidence."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from agent.curator_evaluation import json_object
from agent.curator_receipt import revision_directory
from agent.curator_revision import (
    _MAX_SKILL_CHARS,
    _NAME,
    _hash,
    _local_skill,
    _read_rule_index,
    _references,
    _sidecar,
    _text_snapshot,
)
from agent.curator_rules import BODY_FILE, Rule, blocks, package_hash
from agent.skill_utils import parse_frontmatter
from hermes_constants import mkdir_under_hermes_home
from tools import skill_ledger, skill_usage
from tools.skill_linter import _STATE_PATTERNS, _strip_code_blocks
from utils import atomic_json_write

_APPLICATION_DAYS = 30
_MAX_APPLICATIONS = 512
_APPLICATION_BYTES = 200_000
_DIGEST = re.compile(r"[0-9a-f]{64}")
_RULE_ID = re.compile(r"R[1-9][0-9]{0,9}")
_STATE_PATTERN = re.compile("|".join(pattern for _, pattern, _ in _STATE_PATTERNS), re.IGNORECASE)
_CONTENT_EDITS = {"edit", "patch", "write_file", "remove_file"}
_EVIDENCE_EXCLUSIONS = {"skill_view", "skills_list", "skill_manage", "memory"}


@dataclass(frozen=True)
class Application:
    skill: str
    rule: str
    digest: str
    session: str
    date: str

    def key(self) -> tuple[str, str, str, str]:
        return self.skill, self.rule, self.digest, self.session


def _saved_applications(root: Path, now: datetime) -> dict[tuple[str, str, str, str], Application]:
    path = root / "applications.json"
    if path.is_symlink() or not path.exists():
        return {}
    content, _ = _text_snapshot(path, _APPLICATION_BYTES)
    rows = json_object(content, _APPLICATION_BYTES).get("applications")
    if not isinstance(rows, list):
        raise ValueError("invalid curator application records")
    cutoff = now - timedelta(days=_APPLICATION_DAYS)
    saved = {}
    for row in rows[:_MAX_APPLICATIONS]:
        try:
            application = Application(**row)
            date = datetime.fromisoformat(application.date)
            if (cutoff <= date <= now and _NAME.fullmatch(application.skill) and _RULE_ID.fullmatch(application.rule)
                    and _DIGEST.fullmatch(application.digest) and _DIGEST.fullmatch(application.session)):
                saved[application.key()] = application
        except (TypeError, ValueError):
            continue
    return saved


def _indexed_rules(name: str, path: Path, content: str, body: str) -> list[Rule] | None:
    index, _ = _read_rule_index(name)
    if not index or (snapshot := _references(path)) is None:
        return None
    references, _ = snapshot
    fingerprint = package_hash(content, references)
    slot = next((row for label in ("pending", "previous") if isinstance(row := index.get(label), dict)
                 and row.get("package") == fingerprint), None)
    if slot is None or not isinstance(active := slot.get("active"), list):
        return None
    documents = {file: blocks(document) for file, document in {BODY_FILE: body, **references}.items()}
    rules = {}
    for row in active:
        if not isinstance(row, dict):
            continue
        rule_id, file, number = (row.get(key) for key in ("id", "file", "block"))
        if not isinstance(rule_id, str) or not _RULE_ID.fullmatch(rule_id) or not isinstance(file, str):
            continue
        paragraphs = documents.get(file, [])
        if row.get("status") == "active" and type(number) is int and 1 <= number <= len(paragraphs):
            rule = Rule(rule_id, file, number, paragraphs[number - 1])
            if rule.fingerprint == row.get("digest"):
                rules[rule_id] = rule
    return list(rules.values())


def _tool_results(messages: list[dict]):
    """Pair returns with their actual calls so parallel calls cannot imply prior skill use."""
    calls = {}
    for position, message in enumerate(messages[-32:]):
        if not isinstance(message, dict):
            continue
        if message.get("role") == "assistant":
            batch = message.get("tool_calls")
            if not isinstance(batch, list):
                continue
            for call in batch[:64]:
                if isinstance(call, dict) and isinstance(call.get("id"), str) and isinstance(fn := call.get("function"), dict):
                    calls[call["id"]] = (position, fn.get("name"))
        elif message.get("role") == "tool" and isinstance(call_id := message.get("tool_call_id"), str):
            if (call_info := calls.pop(call_id, None)) is not None:
                yield position, *call_info, json_object(message.get("content"), 600_000)


def _observed_action(messages: list[dict], name: str, rule: Rule, quote: str) -> bool:
    read_at = None
    for result_at, call_at, tool, result in _tool_results(messages):
        if tool == "skill_view":
            file = result.get("file", BODY_FILE)
            if result.get("success") is True and result.get("name") == name and file == rule.file:
                viewed = result.get("content")
                if isinstance(viewed, str):
                    body = parse_frontmatter(viewed)[1] if file == BODY_FILE else viewed
                    if rule.text in blocks(body):
                        read_at = result_at
        elif read_at is not None and call_at > read_at and isinstance(tool, str) and tool not in _EVIDENCE_EXCLUSIONS:
            status = result.get("exit_code")
            success = result.get("success") is True if tool != "terminal" else type(status) is int and status == 0
            if success and not result.get("error") and any(
                isinstance(value := result.get(field), str) and quote in value for field in ("output", "content", "message")
            ):
                return True
    return False


def record_rule_application(final: str, session: str, messages: list[dict]) -> bool:
    """Keep only a rule fingerprint and hashed session after corroborating the review's claim."""
    output = json_object(final, 7000)
    row = output.get("application")
    if set(output) != {"observation", "application"} or not isinstance(row, dict) or set(row) != {"skill", "rule", "quote"}:
        return False
    name, rule_text, quote = (row[key] for key in ("skill", "rule", "quote"))
    if not all(isinstance(value, str) for value in (name, rule_text, quote, session)):
        return False
    if not (_NAME.fullmatch(name) and 1 <= len(rule_text) <= 1200 and 12 <= len(quote) <= 240 and 1 <= len(session) <= 256):
        return False
    path = _local_skill(name)
    if path is None or not skill_usage.is_curator_managed(name):
        return False
    content, _ = _text_snapshot(path, _MAX_SKILL_CHARS)
    _, body = parse_frontmatter(content)
    matching = [rule for rule in _indexed_rules(name, path, content, body) or [] if rule.text == rule_text]
    if len(matching) != 1 or not _observed_action(messages, name, matching[0], quote):
        return False
    rule = matching[0]
    now = datetime.now(UTC)
    application = Application(name, rule.id, rule.fingerprint, _hash(session), now.isoformat())
    root = mkdir_under_hermes_home(revision_directory())
    with skill_usage.skill_file_lock(root / "applications.lock"):
        saved = _saved_applications(root, now)
        if application.key() in saved:
            return False
        rows = [application, *list(saved.values())[:_MAX_APPLICATIONS - 1]]
        atomic_json_write(root / "applications.json", {"applications": [asdict(item) for item in rows]},
                          mode=0o600, indent=None)
    return True


def _rollback_counts() -> tuple[Counter[str], Counter[str]]:
    edits: dict[str, str] = {}
    reversals: set[tuple[str, str]] = set()
    for row in skill_ledger.list_entries():
        name, action, entry_id = (row.get(key) for key in ("skill", "action", "id"))
        if not (isinstance(name, str) and isinstance(action, str) and isinstance(entry_id, str)):
            continue
        if action in _CONTENT_EDITS and (row.get("before") or row.get("after")):
            edits[entry_id] = name
        evidence = row.get("evidence")
        if action == "rollback" and isinstance(evidence, dict) and isinstance(target := evidence.get("rollback_target"), str):
            reversals.add((name, target))
    return Counter(edits.values()), Counter(name for name, entry_id in reversals if edits.get(entry_id) == name)


def _open_questions(name: str) -> int | None:
    path = _sidecar("questions", name)
    if path.is_symlink():
        return None
    if not path.exists():
        return 0
    try:
        content, _ = _text_snapshot(path, 24_000)
    except (OSError, ValueError):
        return None
    item = json_object(content, 24_000)
    return len(item["questions"]) if item.get("skill") == name and isinstance(item.get("questions"), list) else None


def _measure_body(name: str, counts: Counter[tuple[str, str]] | None) -> dict:
    row = {"body_chars": None, "state_flagged_share": None, "rule_application_sessions": None}
    path = _local_skill(name)
    if path is None:
        return row
    try:
        content, _ = _text_snapshot(path, _MAX_SKILL_CHARS)
    except (OSError, ValueError):
        return row
    _, body = parse_frontmatter(content)
    flagged = sum(len(line) for line in _strip_code_blocks(body).splitlines() if _STATE_PATTERN.search(line))
    row.update(body_chars=len(body), state_flagged_share=round(flagged / len(body), 4) if body else None)
    try:
        rules = _indexed_rules(name, path, content, body)
    except (OSError, ValueError):
        return row
    if rules is not None and counts is not None:
        row["rule_application_sessions"] = {rule.id: counts[rule.id, rule.fingerprint] for rule in rules}
    return row


def measure_skills(usage: list[dict]) -> dict:
    """Report lifetime counters alongside scoped measurements with explicit denominators."""
    edits, reversed_edits = _rollback_counts()
    applications = None
    try:
        saved = _saved_applications(revision_directory(), datetime.now(UTC))
        applications = defaultdict(Counter)
        for name, rule, digest, _ in saved:
            applications[name][rule, digest] += 1
    except (OSError, ValueError):
        pass
    rows = []
    for item in usage:
        name = item["name"]
        if not _NAME.fullmatch(name):
            continue
        uses, patches = (max(0, v) if type(v) is int else 0 for v in (item.get("use_count"), item.get("patch_count")))
        rows.append({
            "skill": name, "uses": uses, "patches": patches,
            "patches_per_use": round(patches / uses, 4) if uses else None,
            "open_conflicts": _open_questions(name), "retained_edits": edits[name],
            "rolled_back_edits": reversed_edits[name],
            "rollback_rate": round(reversed_edits[name] / edits[name], 4) if edits[name] else None,
            **_measure_body(name, applications[name] if applications is not None else None),
        })
    return {"application_window_days": _APPLICATION_DAYS, "max_application_records": _MAX_APPLICATIONS, "skills": rows}


def render_metrics(metrics: dict) -> list[str]:
    rows = metrics.get("skills", [])
    if not rows:
        return []
    lines = [
        "## Curation metrics", "",
        "Patches and uses come from the lifetime usage counters. State flags approximate the share of body "
        "characters on prose lines matched by the state lints. Rollbacks count distinct retained content edits "
        "with a recorded single-edit rollback.",
        "",
        f"Rule evidence covers up to {metrics['max_application_records']} observations across skills in the last "
        f"{metrics['application_window_days']} days. A zero count indicates no retained evidence. "
        "See run.json for the observed session count by rule ID.",
        "",
        "| Skill | Body chars | Patches / use | State flags | Open conflicts | Rolled back / retained edits | Rules with evidence |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows[:50]:
        rules = row["rule_application_sessions"]
        fields = (row["body_chars"], row["patches_per_use"], row["state_flagged_share"], row["open_conflicts"],
                  f'{row["rolled_back_edits"]}/{row["retained_edits"]}' if row["retained_edits"] else None,
                  f"{sum(count > 0 for count in rules.values())}/{len(rules)}" if rules else None)
        cells = ["Unavailable" if value is None else str(value) for value in fields]
        lines.append(f"| `{row['skill']}` | " + " | ".join(cells) + " |")
    if len(rows) > 50:
        lines.extend(["", f"See run.json for all {len(rows)} skills."])
    return [*lines, ""]
