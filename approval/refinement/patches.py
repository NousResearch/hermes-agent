"""Prepare a reviewable patch from one read, and check it at the writer's commit point."""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from approval import write_approval as wa
from approval.refinement import backup
from tools import skill_manager_tool as manager
from tools.skill_provenance import BACKGROUND_REVIEW
from utils.files import read_regular_bytes


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _written_bytes(text: str) -> bytes:
    # Match the UTF-8 text stream used by atomic_write_text, including Windows newlines.
    return text.replace("\n", os.linesep).encode("utf-8")


@dataclass(frozen=True)
class Step:
    root: str
    file: str
    base: str
    proposed: str

    def verify(self, root: Path, target: Path, content: str) -> None:
        """Called inside the writer lock just before the atomic replacement."""
        backup.check_target(root, target)
        if root.resolve() != Path(self.root) or target.resolve() != Path(self.root) / self.file:
            raise ValueError("Refinement target changed during apply.")
        if hashlib.sha256(_written_bytes(content)).hexdigest() != self.proposed:
            raise ValueError("Prepared patch differs from the approved result.")
        if hashlib.sha256(read_regular_bytes(target)).hexdigest() != self.base:
            raise ValueError("Refinement base changed during apply. Review a new proposal.")


def _target(op: dict, labels: dict) -> tuple[Path, Path]:
    name = op["name"]
    if error := manager._op_shape_error("patch", op):
        raise ValueError(error)
    if not isinstance(op["old_string"], str) or not isinstance(op["new_string"], str):
        raise ValueError("Targeted patches require text for old_string and new_string.")
    found = manager._find_skill(name, labels)
    if not found:
        raise ValueError(f"Refinement target '{name}' was not found.")
    root = found["path"]
    target, error = manager._resolve_supporting_file(root, op.get("file_path") or "SKILL.md")
    if error:
        raise ValueError(error["error"])
    backup.check_target(root, target)
    return root, target.resolve()


def _plan(ops: list[dict]) -> tuple[list[Step], str]:
    """Fold a batch by physical file. A second patch sees the first patch's output,
    including when the two operations name the same skill by different aliases."""
    files, history, labels = {}, {}, {}
    steps, diffs = [], []
    for op in ops:
        root, target = _target(op, labels)
        if target not in files:
            files[target] = read_regular_bytes(target)
        raw = files[target]
        current = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
        previous = history.setdefault(target, [])
        proposed, error = wa._fold_patch(current, op["old_string"], op["new_string"],
                                         op.get("replace_all", False), previous)
        if error:
            raise ValueError(error)
        previous.append(current)
        files[target] = _written_bytes(proposed)
        resolved = root.resolve()
        relative = target.relative_to(resolved).as_posix()
        if relative == "SKILL.md":
            labels[root] = manager._frontmatter_name(proposed)
        steps.append(Step(str(resolved), relative, hashlib.sha256(raw).hexdigest(),
                          hashlib.sha256(files[target]).hexdigest()))
        label = f"{op['name']}/{relative}"
        diff = difflib.unified_diff(current.splitlines(keepends=True), proposed.splitlines(keepends=True),
                                    fromfile=f"a/{label}", tofile=f"b/{label}")
        diffs.append("".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
                             for line in diff))
    return steps, "\n".join(diffs)


def _operations(payload: dict) -> list[dict]:
    return payload["operations"] if payload["action"] == "batch" else [payload]


def prepare(payload: dict, *, origin: str, task_id: str | None, session_id: str | None) -> dict | None:
    if origin != BACKGROUND_REVIEW:
        return None
    ops = _operations(payload)
    targeted = [wa._preview_action(op) == "patch" for op in ops]
    if not any(targeted):
        return None
    if not all(targeted):
        raise ValueError("Submit targeted background patches separately from other operations. "
                         "The mixed batch was not staged.")
    steps, diff = _plan(ops)
    rows = [asdict(step) for step in steps]
    candidate = {
        "schema_version": 2, "id": uuid.uuid4().hex, "steps": rows, "diff": diff,
        "roots": sorted({os.path.normcase(s.root) for s in steps}),
        "evidence": {"origin": origin, "task_id": task_id, "session_id": session_id},
        "fingerprint": _digest(rows), "payload_sha256": _digest(payload),
    }
    candidate["integrity_sha256"] = _digest(candidate)
    return candidate


def validated(record: dict) -> dict:
    candidate = record.get("refinement_candidate")
    if not isinstance(candidate, dict) or candidate.get("schema_version") != 2:
        raise ValueError("Invalid refinement candidate. Reject it and request a new proposal.")
    unsigned = candidate.copy()
    checksum = unsigned.pop("integrity_sha256", None)
    if (checksum != _digest(unsigned) or candidate.get("payload_sha256") != _digest(record.get("payload"))
            or candidate.get("fingerprint") != _digest(candidate.get("steps"))
            or str(candidate.get("id"))[:8] != record["id"] or record.get("origin") != BACKGROUND_REVIEW):
        raise ValueError("Refinement candidate integrity check failed.")
    return candidate


def revalidate(payload: dict, candidate: dict) -> tuple[list[Step], dict[Path, str]]:
    ops = _operations(payload)
    if not ops or any(wa._preview_action(op) != "patch" for op in ops):
        raise ValueError("Only targeted patches can be approved as refinements.")
    steps, diff = _plan(ops)
    if [asdict(step) for step in steps] != candidate["steps"] or diff != candidate["diff"]:
        raise ValueError("Refinement base, target or result changed. Review a new proposal.")
    targets = {}
    for step in steps:
        # Curator must contain the file as it was before the FIRST op.
        targets.setdefault(Path(step.root) / step.file, step.base)
    return steps, targets
