"""The on-disk record of a swarm run: which steps finished, and what they returned.

One JSON line per event, flushed to disk before the script sees the result, so a killed process loses only the
steps that were still running. A resumed run executes the script again from the top; each step asks here first and
a finished one answers from the record.

Steps are found by position. ``3`` is the script's third step; ``3.b0.1`` is the first step inside branch 0 of a
``parallel`` that was the third step; ``3.k9f2c-0.1`` is one item of a ``map_items``, named by its own content so
that adding or removing an item leaves the others finished. Starting a step drops the record of everything the
script does after it: later steps may have been built on the answer that is about to be replaced.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any, Callable, Optional


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def _after(pos: list[str], other: list[str]) -> bool:
    """Whether the script reaches *other* only after *pos* is done. Even places count steps, odd ones name a branch."""
    for i, (mine, theirs) in enumerate(zip(pos, other)):
        if mine != theirs:
            return i % 2 == 0 and int(theirs) > int(mine)
    return False


class Journal:
    """The record of one run. Thread-safe; exactly one process may write (the run's lock)."""

    def __init__(self, path: Path, *, write: bool = False) -> None:
        self.records: dict[str, dict[str, Any]] = {}
        self.difference: Optional[dict[str, str]] = None  # where this attempt first left the recorded path
        self._reached: set[str] = set()
        self._lock = threading.RLock()
        self._out = None
        torn = self._load(path)
        self.cut_off = [r["label"] for r in self.records.values() if r["e"] == "start"]  # running when it died
        if write:
            self._out = open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a", encoding="utf-8")  # windows-footgun: ok — append
            if torn:
                self._out.write("\n")

    def _load(self, path: Path) -> bool:
        """Replay the file; True when its last line was cut off by a crash."""
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return False
        for line in raw.split(b"\n"):
            try:
                event = json.loads(line)
            except ValueError:
                continue  # blank, or the torn last line: that step never finished
            self._apply(event)
        return bool(raw) and not raw.endswith(b"\n")

    def _apply(self, event: dict[str, Any]) -> list[str]:
        """Take *event* into the records; the positions it dropped."""
        if event["e"] == "drop":
            dropped = [pos for pos in event["steps"] if pos in self.records]
        elif event["e"] == "end":
            dropped = []
        else:  # a step or list that begins replaces what ran after it, and inside it unless still in the list
            pos, kept = event["pos"], set(event.get("branches", ()))
            mine = pos.split(".")
            dropped = [p for p in self.records if _after(mine, p.split(".")) or (
                p.startswith(pos + ".") and p.split(".")[len(mine)] not in kept)]
        for stale in dropped:
            del self.records[stale]
        if event["e"] != "drop":
            self.records[event["pos"]] = event
        return dropped

    def _write(self, event: dict[str, Any]) -> list[str]:
        assert self._out is not None, "journal opened for reading"
        self._out.write(json.dumps(event, ensure_ascii=False) + "\n")
        self._out.flush()
        os.fsync(self._out.fileno())
        return self._apply(event)

    def _begin(self, event: dict[str, Any]) -> None:
        pos = event["pos"]
        recorded = self.records.get(pos)
        self._reached.add(pos)
        dropped = self._write(event)
        if self.difference is None:
            changed = recorded is not None and recorded["key"] != event["key"]
            same_list = changed and recorded["e"] == event["e"] == "group"
            why = ("list" if same_list else "changed" if changed else
                   "new" if recorded is None and dropped else "unfinished" if dropped else "")
            self.difference = {"label": event["label"], "why": why} if why else None

    def finished(self, pos: str, key: str) -> Optional[dict[str, Any]]:
        """The recorded result of the step at *pos*, when it finished and is still the same step."""
        with self._lock:
            record = self.records.get(pos)
            if record is None or record["e"] != "end" or record["key"] != key or record["status"] != "completed":
                return None
            self._reached.add(pos)
            return record

    def start(self, pos: str, key: str, label: str) -> None:
        with self._lock:
            self._begin({"e": "start", "pos": pos, "key": key, "label": label})

    def end(self, pos: str, result: dict[str, Any]) -> None:
        with self._lock:
            started = self.records[pos]
            self._write({"e": "end", "pos": pos, "key": started["key"], "label": started["label"], **result})

    def group(self, pos: str, branches: list[str], label: str) -> None:
        """A ``parallel`` or ``map_items`` begins at *pos*. Items still in a changed list stay finished."""
        with self._lock:
            key, recorded = digest(branches), self.records.get(pos)
            if recorded is not None and recorded["key"] == key:
                self._reached.add(pos)
            else:
                self._begin({"e": "group", "pos": pos, "key": key, "branches": branches, "label": label})

    def branch_ended(self, prefix: str, taken: int) -> None:
        """The branch at *prefix* (``3.b0.``) is over after *taken* steps. If an earlier version of the script took
        more there, those leave the record, and so does everything after the group: it was built on them."""
        with self._lock:
            gone = [pos for pos in self.records
                    if pos.startswith(prefix) and int(pos[len(prefix):].split(".")[0]) > taken]
            if not gone:
                return
            group = prefix.split(".")[:-2]
            label = self.records[min(gone, key=lambda pos: int(pos[len(prefix):].split(".")[0]))]["label"]
            self._write({"e": "drop", "steps": gone + [p for p in self.records if _after(group, p.split("."))]})
            if self.difference is None:
                self.difference = {"label": label, "why": "removed"}

    def branch_failed(self, prefix: str) -> None:
        """The branch at *prefix* ended in an exception: what it did not get to is not gone from the script."""
        with self._lock:
            self._reached.update(pos for pos in self.records if pos.startswith(prefix))

    def forget_unreached(self) -> None:
        """The script ended: steps of an earlier version that it no longer takes leave the record."""
        with self._lock:
            if stale := [pos for pos in self.records if pos not in self._reached]:
                self._write({"e": "drop", "steps": stale})

    def steps(self, keep: Callable[[dict[str, Any]], bool]) -> list[dict[str, Any]]:
        with self._lock:
            return [r for r in self.records.values() if r["e"] != "group" and keep(r)]

    def counts(self) -> dict[str, int]:
        """``finished``, ``failed`` and ``running`` steps, and ``waiting``: list items nobody started yet."""
        with self._lock:
            steps = self.steps(lambda r: True)
            seen: dict[str, set[str]] = {}
            for record in steps:
                parts = record["pos"].split(".")
                for i in range(1, len(parts) - 1, 2):
                    seen.setdefault(".".join(parts[:i]), set()).add(parts[i])
            groups = [r for r in self.records.values() if r["e"] == "group"]
            return {
                "finished": sum(r.get("status") == "completed" for r in steps),
                "failed": sum(r["e"] == "end" and r["status"] != "completed" for r in steps),
                "running": sum(r["e"] == "start" for r in steps),
                "waiting": sum(max(0, len(g["branches"]) - len(seen.get(g["pos"], ()))) for g in groups),
            }

    def close(self) -> None:
        with self._lock:
            if self._out is not None:
                self._out.close()
                self._out = None
