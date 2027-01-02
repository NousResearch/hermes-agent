"""Versioned research brief for a report: narrow the scope mid-run, keep the rest.

The brief lives in the report manifest (``DIR/.citations/manifest.json``).  A
report starts under an unrestricted revision 1.  Each amendment (``brief
--exclude SITE`` / ``--only SITE``) bumps the revision, pauses new retrieval,
retires every source the new scope excludes (in the report ledger and in every
worker fragment), and queues only the draft sections that cite a retired
source.  Results that arrive later from excluded sources are quarantined the
same way, so nothing outside the current brief can be cited.  ``resume``
lifts the pause once no queued section still cites a retired source.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from citation_ledger import (
    CITE_RE,
    draft_lines,
    load_ledger,
    save_ledger,
    strip_sources_block,
    update_entries,
)

_HEADING_RE = re.compile(r"^[ \t]{0,3}(#{1,6})[ \t]+(.+?)[ \t#]*$")
RETRIEVAL_COMMANDS = frozenset({"add", "ingest", "input"})


def current_brief(manifest: dict[str, Any]) -> dict[str, Any]:
    return manifest.get("brief") or {"revision": 1, "exclude": [], "only": [], "paused": False, "queue": []}


def _match_site(rule: str, host: str, path: str) -> bool:
    rule = re.sub(r"^[a-z][a-z0-9+.-]*://", "", rule.strip().lower()).rstrip("/")
    site, _, prefix = rule.partition("/")
    if not (host == site or host.endswith("." + site)):
        return False
    return not prefix or path.lstrip("/").startswith(prefix)


def excluded_by(url: str, brief: dict[str, Any]) -> str | None:
    """The brief rule that puts ``url`` out of scope, or None.  Private inputs are never excluded."""
    if not url.startswith(("http://", "https://")):
        return None
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    for rule in brief.get("exclude", []):
        if _match_site(rule, host, parts.path):
            return f"excluded: {rule}"
    only = brief.get("only", [])
    if only and not any(_match_site(rule, host, parts.path) for rule in only):
        return "outside: " + ", ".join(only)
    return None


def _retire(data: dict[str, Any], brief: dict[str, Any]) -> list[dict[str, Any]]:
    """Recompute retirement from the current brief; return newly retired entries."""
    newly = []
    for entry in data["sources"]:
        rule = excluded_by(entry["url"], brief)
        if rule is None:
            entry.pop("retired", None)
        elif "retired" not in entry:
            entry["retired"] = {"revision": brief["revision"], "rule": rule}
            newly.append(entry)
    retired = {e["id"] for e in data["sources"] if e.get("retired")}
    for claim in data.get("claims", []):
        # A claim that leans on an excluded account is no longer an open question of the report.
        if retired & set(claim.get("accounts", [])):
            claim["retired"] = brief["revision"]
        else:
            claim.pop("retired", None)
    return newly


def enforce(store: Path, manifest: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Apply the current brief to the report ledger and every fragment.

    Returns ``(ledger name, entry)`` for each source retired by this call:
    sources the amendment excluded, and late results quarantined on arrival.
    """
    brief = manifest.get("brief")
    if not brief:
        return []
    out: list[tuple[str, dict[str, Any]]] = []
    paths = [store / "ledger.json", *sorted((store / "fragments").glob("*.json"))]
    for path in paths:
        if not path.exists() or not load_ledger(path)["sources"]:
            continue
        name = "report" if path.name == "ledger.json" else path.stem
        out.extend((name, e) for e in update_entries(path, lambda data: _retire(data, brief)))
    return out


def sections(text: str) -> list[tuple[str, set[int]]]:
    """(heading, cited ids) for each section of a draft, Sources block excluded."""
    result: list[tuple[str, set[int]]] = [("(opening)", set())]
    for line, visible in draft_lines(strip_sources_block(text).splitlines(keepends=True)):
        if not visible:
            continue
        heading = _HEADING_RE.match(line.rstrip("\r\n"))
        if heading:
            result.append((heading[2], set()))
        else:
            result[-1][1].update(int(n) for n in CITE_RE.findall(line))
    return result


def affected_sections(drafts: list[str], retired: set[int]) -> list[dict[str, Any]]:
    queue = []
    for draft in drafts:
        for heading, ids in sections(Path(draft).read_text(encoding="utf-8")):
            if ids & retired:
                queue.append({"draft": draft, "section": heading, "ids": sorted(ids & retired)})
    return queue


def _retired_ids(store: Path) -> set[int]:
    path = store / "ledger.json"
    if not path.exists():
        return set()
    return {e["id"] for e in load_ledger(path)["sources"] if e.get("retired")}


def amend(
    store: Path, manifest: dict[str, Any], exclude: list[str], only: list[str] | None, reason: str, drafts: list[str]
) -> tuple[dict[str, Any], list[tuple[str, dict[str, Any]]]]:
    """Record the next brief revision, pause retrieval, retire and requeue."""
    if len((reason or "").split()) < 2:
        raise SystemExit("error: an amendment needs --reason of at least two words")
    prior = current_brief(manifest)
    brief = {
        "revision": prior["revision"] + 1,
        "exclude": sorted(set(prior["exclude"]) | {r.strip() for r in exclude if r.strip()}),
        "only": sorted({r.strip() for r in only if r.strip()}) if only is not None else prior["only"],
        "reason": " ".join(reason.split()),
        "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "paused": True,
        "drafts": sorted({str(Path(d).resolve()) for d in [*prior.get("drafts", []), *drafts]}),
    }
    brief["history"] = [*prior.get("history", []), {k: prior.get(k) for k in ("revision", "exclude", "only", "reason", "at")}]
    manifest["brief"] = brief
    retired = enforce(store, manifest)
    brief["queue"] = affected_sections(brief["drafts"], _retired_ids(store))
    save_ledger(store / "manifest.json", manifest)
    return brief, retired


def resume(store: Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Lift the pause unless a tracked section still cites a retired source; return those sections."""
    brief = current_brief(manifest)
    queue = affected_sections(brief.get("drafts", []), _retired_ids(store))
    if "brief" in manifest:
        brief["queue"] = queue
        brief["paused"] = bool(queue)
        save_ledger(store / "manifest.json", manifest)
    return queue


def check_retrieval(manifest: dict[str, Any], cmd: str) -> None:
    brief = current_brief(manifest)
    if cmd in RETRIEVAL_COMMANDS and brief.get("paused"):
        raise SystemExit(
            f"error: retrieval is paused while brief revision {brief['revision']} is applied; "
            "update the queued sections, then run `resume`"
        )
