"""Immutable approval data for a curator revision and its frozen diff."""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from agent.curator_evaluation import json_object
from hermes_constants import get_hermes_home

RECEIPT_KEY = "curator_receipt"
_INVALID_RECEIPT = "Curator revision receipt is missing or changed. Reject this pending write and run the curator again."
_MAX_RECEIPT_BYTES = 8_000_000


def revision_directory() -> Path:
    return get_hermes_home() / ".curator_revisions"


@dataclass(frozen=True)
class Receipt:
    path: Path
    record: dict

    def operations(self) -> list[dict]:
        name = self.record["skill"]
        return [
            {"action": "write_file", "name": name, "file_path": path, "file_content": text}
            for path, text in self.record["references"].items()
        ] + [{"action": "patch", "name": name, "content": self.record["after"]}]

    def payload(self) -> dict:
        sealed = {key: value for key, value in self.record.items() if key != "status"}
        encoded = json.dumps(sealed, sort_keys=True, separators=(",", ":")).encode()
        return {
            "action": "batch",
            "operations": self.operations(),
            RECEIPT_KEY: {"id": self.path.stem, "sha256": hashlib.sha256(encoded).hexdigest()},
        }


def read_receipt(payload: dict) -> Receipt | None:
    marker = payload.get(RECEIPT_KEY)
    if not isinstance(marker, dict) or set(marker) != {"id", "sha256"}:
        return None
    revision_id = marker["id"]
    if not isinstance(revision_id, str) or not re.fullmatch(r"[0-9a-f]{32}", revision_id):
        return None
    path = revision_directory() / "history" / f"{revision_id}.json"
    if path.is_symlink():
        return None
    try:
        with path.open("rb") as file:
            raw = file.read(_MAX_RECEIPT_BYTES + 1)
        if len(raw) > _MAX_RECEIPT_BYTES:
            return None
        data = json_object(raw.decode("utf-8"), _MAX_RECEIPT_BYTES)
        receipt = Receipt(path, data)
        if receipt.payload() == payload:
            return receipt
    except (OSError, UnicodeError, KeyError, TypeError, AttributeError, ValueError, RecursionError):
        return None
    return None


def pending_diff(payload: dict) -> str:
    receipt = read_receipt(payload)
    if receipt is None:
        return _INVALID_RECEIPT
    record = receipt.record
    changes = [("SKILL.md", record["before"], record["after"])]
    previous_references = record.get("previous_references", {})
    changes.extend((name, previous_references.get(name, ""), text) for name, text in record["references"].items())
    return "".join(
        line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
        for name, before, after in changes
        for line in difflib.unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                                         fromfile=f"a/{name}", tofile=f"b/{name}", lineterm="\n")
    )
