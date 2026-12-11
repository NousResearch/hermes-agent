"""Addressable blocks and lifecycle records for curator-managed skills."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime

BODY_FILE = "SKILL.md"
MAX_RULES = 1024
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


@dataclass(frozen=True)
class Rule:
    id: str
    file: str
    block: int
    text: str
    source_session: str | None = None
    date_added: str | None = None
    last_confirmed: str | None = None
    provenance: str = "legacy"
    confidence: str = "unverified"
    supporting_sessions: tuple[str, ...] = ()

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()


@dataclass(frozen=True)
class RuleBook:
    rules: tuple[Rule, ...]
    next_id: int

    def metadata(self, fingerprint: str) -> dict:
        return {
            "package": fingerprint,
            "next_id": self.next_id,
            "active": [
                {key: value for key, value in asdict(rule).items() if key != "text"}
                | {"digest": rule.fingerprint, "status": "active"}
                for rule in self.rules
            ],
        }


@dataclass(frozen=True)
class Disposition:
    id: str
    action: str
    target: int | str | list[int] | None
    reason: str


def package_hash(content: str, references: dict[str, str]) -> str:
    raw = json.dumps([content, references], sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def blocks(text: str) -> list[str]:
    """Split on blank lines while keeping fenced examples intact."""
    result = []
    pending: list[str] = []
    fence = ""
    for line in text.splitlines():
        marker = _FENCE.match(line)
        if marker:
            token, rest = marker.groups()
            if not fence:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence) and not rest.strip():
                fence = ""
        if line.strip() or fence:
            pending.append(line)
        elif pending:
            result.append("\n".join(pending).strip())
            pending.clear()
    if pending:
        result.append("\n".join(pending).strip())
    return result


def _locations(body: str, references: dict[str, str]):
    for path, content in [(BODY_FILE, body), *sorted(references.items())]:
        for number, text in enumerate(blocks(content), start=1):
            yield path, number, text


def _saved_index(snapshot: dict, fingerprint: str) -> dict:
    pending = snapshot.get("pending")
    if isinstance(pending, dict) and pending.get("package") == fingerprint:
        return pending
    previous = snapshot.get("previous")
    return previous if isinstance(previous, dict) else {}


def _restore_rule(rule: Rule, row: dict) -> Rule:
    dates = {key: value for key in ("source_session", "date_added", "last_confirmed")
             if isinstance(value := row.get(key), str)}
    source = row.get("provenance")
    confidence = row.get("confidence")
    if source not in ("legacy", "derived", "user-stated", "inferred"):
        # Older indexes only attributed a session on a verified verbatim user statement.
        source = "user-stated" if dates.get("source_session") and dates.get("last_confirmed") else "legacy"
    sessions = row.get("supporting_sessions")
    sessions = tuple(s for s in sessions if isinstance(s, str)) if isinstance(sessions, (tuple, list)) else ()
    if confidence not in ("confirmed", "inherited", "provisional", "unverified"):
        confidence = "provisional" if source == "user-stated" else "unverified"
    return replace(rule, id=row["id"], provenance=source, confidence=confidence, supporting_sessions=sessions, **dates)


def index_rules(body: str, references: dict[str, str], snapshot: dict, fingerprint: str) -> RuleBook:
    """Reuse IDs for unchanged blocks, even when their surrounding text moves."""
    prior = _saved_index(snapshot, fingerprint)
    reusable = defaultdict(deque)
    used_ids = set()
    active = prior.get("active", [])
    if isinstance(active, list):
        for row in active:
            if isinstance(row, dict):
                rule_id, path, digest = (row.get(key) for key in ("id", "file", "digest"))
                if isinstance(rule_id, str) and rule_id not in used_ids and re.fullmatch(r"R[1-9][0-9]{0,9}", rule_id):
                    if isinstance(path, str) and isinstance(digest, str):
                        reusable[(path, digest)].append(row)
                        used_ids.add(rule_id)
    # Reserve IDs from both slots even when an interrupted rewrite left only the old body in place.
    seeds = [1, *(int(row["id"][1:]) + 1 for rows in reusable.values() for row in rows)]
    for slot in ("previous", "pending"):
        data = snapshot.get(slot)
        if isinstance(data, dict) and type(number := data.get("next_id")) is int and 1 <= number <= 10_000_000_000:
            seeds.append(number)
    next_id = max(seeds)
    rules = []
    for path, number, text in _locations(body, references):
        rule = Rule(f"R{next_id}", path, number, text)
        prior_rules = reusable[(path, rule.fingerprint)]
        if prior_rules:
            rule = _restore_rule(rule, prior_rules.popleft())
        else:
            next_id += 1
        rules.append(rule)
    return RuleBook(tuple(rules), next_id)


def parse_dispositions(
    rows: list, old: RuleBook, edited_references: frozenset[str] = frozenset(),
) -> tuple[Disposition, ...] | None:
    """Require a disposition for every rule in a document the proposal rewrites."""
    required = {rule.id for rule in old.rules if rule.file == BODY_FILE or rule.file in edited_references}
    dispositions = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"id", "action", "target", "reason"}:
            return None
        rule_id, action, target, reason = (row[key] for key in ("id", "action", "target", "reason"))
        if not isinstance(rule_id, str) or rule_id not in required:
            return None
        if action not in ("kept", "merged", "moved", "dropped", "retired", "superseded", "split"):
            return None
        if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 600:
            return None
        dispositions.append(Disposition(rule_id, action, target, reason))
        required.remove(rule_id)
    return None if required else tuple(dispositions)


def _document_targets(disposition: Disposition, original: Rule, body: list[str]) -> tuple[int, ...] | None:
    number = disposition.target
    if disposition.action == "split":
        if not isinstance(number, list) or len(number) < 2:
            return None
        if any(type(i) is not int or not 1 <= i <= len(body) for i in number):
            return None
        if len(set(number)) != len(number) or any(body[i - 1] == original.text for i in number):
            return None
        return tuple(number)
    if type(number) is not int or not 1 <= number <= len(body):
        return None
    same_text = body[number - 1] == original.text
    if (disposition.action == "kept" and not same_text) or (disposition.action == "superseded" and same_text):
        return None
    return (number,)


def _destinations(
    plan: tuple[Disposition, ...], old_by_id: dict[str, Rule], body: list[str], references: dict[str, str],
) -> dict[str, list[tuple[str, int]]] | None:
    documents = {BODY_FILE: body, **{path: blocks(text) for path, text in references.items()}}
    assigned = {(rule.file, rule.block) for rule in old_by_id.values() if rule.file not in documents}
    destinations = {}
    for disposition in plan:
        original = old_by_id[disposition.id]
        if disposition.action in ("dropped", "retired"):
            if disposition.target is not None:
                return None
            targets = []
        elif disposition.action == "moved":
            path = disposition.target
            if not isinstance(path, str) or path not in references or path == original.file:
                return None
            position = next((number for number, text in enumerate(documents[path], start=1)
                             if text == original.text and (path, number) not in assigned), None)
            if position is None:
                return None
            targets = [(path, position)]
        else:
            numbers = _document_targets(disposition, original, documents[original.file])
            if numbers is None:
                return None
            targets = [(original.file, number) for number in numbers]
        if disposition.action in ("kept", "moved"):
            if any(target in assigned for target in targets):
                return None
            assigned.update(targets)
        destinations[disposition.id] = targets
    return destinations


def revise_rules(
    old: RuleBook, body: str, references: dict[str, str], reference_edits: dict[str, str],
    plan: tuple[Disposition, ...],
) -> tuple[RuleBook, list[dict]] | None:
    """Preserve kept or moved IDs and record a tombstone for each replaced unit."""
    prior = {rule.id: rule for rule in old.rules}
    targets = _destinations(plan, prior, blocks(body), reference_edits)
    if targets is None:
        return None
    unchanged = [rule for rule in old.rules if rule.file != BODY_FILE and rule.file not in reference_edits]
    carry = {(rule.file, rule.block): rule for rule in unchanged}
    for item in plan:
        if item.action in ("kept", "moved"):
            carry[targets[item.id][0]] = prior[item.id]
    retired_text = {prior[item.id].text for item in plan if item.action in ("superseded", "retired", "split")}
    now = datetime.now(UTC).isoformat()
    next_id = old.next_id
    current = {}
    for path, number, text in _locations(body, references | reference_edits):
        if len(current) >= MAX_RULES:
            return None
        key = (path, number)
        if inherited := carry.get(key):
            rule = replace(inherited, file=path, block=number)
        else:
            if text in retired_text:
                return None
            rule = Rule(f"R{next_id}", path, number, text, date_added=now)
            next_id += 1
        current[key] = rule
    decisions = [
        asdict(item) | {
            "status": "active" if item.action in ("kept", "moved") else "retired",
            "replacement_ids": [current[key].id for key in targets[item.id]],
        }
        for item in plan
    ]
    decisions.extend({
        "id": rule.id, "action": "kept", "target": rule.file, "reason": "Existing reference preserved.",
        "status": "active", "replacement_ids": [rule.id],
    } for rule in unchanged)
    return RuleBook(tuple(current.values()), next_id), decisions
