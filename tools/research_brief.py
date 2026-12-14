"""Research briefs: an editable, user-approved brief that bounds a session's web research.

``/research`` (``hermes_cli/research_command.py``) drafts, edits, approves, cancels and reopens the
brief; ``web_search`` / ``web_extract`` read it here at call time. Nothing reaches the system prompt:
the approved brief is sent as an ordinary user turn, and the domain policy binds the tools from this
per-session store, so editing it never invalidates the prompt cache.

What the tools enforce:

* a brief under review (a draft, or an approved brief being amended) pauses retrieval, so nothing is
  searched or fetched (or charged) before the user approves it;
* ``only`` domains are a hard limit: search needs a provider with a native domain filter (an
  unsupported provider is refused, never silently broadened) and every returned, fetched or
  redirected host must be one of them or a subdomain;
* ``avoid`` domains and the global website blocklist always win;
* ``prefer`` domains are a ranked preference, never a limit (see ``tools/web_tools.py``);
* every approval is a numbered revision; a fetch that finishes after an amendment no longer allowing
  its host is quarantined instead of returned.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import urlparse

from hermes_constants import get_hermes_home
from utils.files import atomic_json_write, read_json_or_empty

Status = Literal["draft", "approved", "cancelled"]
_STATUSES: dict[str, Status] = {"draft": "draft", "approved": "approved", "cancelled": "cancelled"}
TEXT_FIELDS = ("question", "geography", "scope", "exclusions", "output", "stop")
DOMAIN_FIELDS = ("only", "prefer", "avoid")
FIELDS = TEXT_FIELDS + DOMAIN_FIELDS
MAX_DOMAINS = 20
MAX_TEXT = 2000
_LABEL_RE = re.compile(r"^(?!-)[a-z0-9-]{1,63}(?<!-)$")
_SESSION_FILE_RE = re.compile(r"[^A-Za-z0-9_.-]")
DEFAULT_OUTPUT = "A short cited report: findings first, then sources."
DEFAULT_STOP = "Stop when every part of the question has two independent sources, or after 10 searches."


@dataclass(frozen=True)
class ResearchBrief:
    question: str
    geography: str = ""
    scope: str = ""
    exclusions: str = ""
    output: str = DEFAULT_OUTPUT
    stop: str = DEFAULT_STOP
    only: tuple[str, ...] = ()
    prefer: tuple[str, ...] = ()
    avoid: tuple[str, ...] = ()
    status: Status = "draft"
    revision: int = 0  # last approved revision; 0 = never approved
    history: tuple[dict, ...] = field(default=(), compare=False)

    @property
    def under_review(self) -> bool:
        return self.status == "draft"

    def host_refusal(self, host: str) -> Optional[str]:
        """Why this brief forbids *host*, or None. Callers apply it whatever the status (an amended
        draft already forbids what the user removed)."""
        if not host:
            return None
        if any(host_in_domain(host, d) for d in self.avoid):
            return f"'{host}' is on the research brief's avoid list"
        if self.only and not any(host_in_domain(host, d) for d in self.only):
            return f"'{host}' is outside the research brief's domains ({', '.join(self.only)})"
        return None


def normalize_domain(raw: str) -> str:
    """A bare registrable host (``docs.example.org``) from user input; a scheme and path are dropped.
    Raises ValueError for anything that is not a plain DNS name or IP (wildcards, ports, userinfo)."""
    text = str(raw or "").strip().lower().rstrip(".")
    if not text:
        raise ValueError("empty domain")
    parsed = urlparse(text if "://" in text else f"//{text}")
    if parsed.username or parsed.password or parsed.port:
        raise ValueError(f"'{raw}' must be a bare domain (no login or port)")
    host = (parsed.hostname or "").rstrip(".")
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        pass
    labels = host.split(".")
    if len(labels) < 2 or not all(_LABEL_RE.match(label) for label in labels):
        raise ValueError(f"'{raw}' is not a domain name")
    return host


def parse_domains(text: str) -> tuple[str, ...]:
    """Comma/space separated domains → normalized, deduplicated tuple (order kept)."""
    seen: dict[str, None] = {}
    for part in re.split(r"[\s,]+", str(text or "").strip()):
        if part and part not in ("-", "none"):
            seen.setdefault(normalize_domain(part), None)
    if len(seen) > MAX_DOMAINS:
        raise ValueError(f"at most {MAX_DOMAINS} domains")
    return tuple(seen)


def host_in_domain(host: str, domain: str) -> bool:
    """Exact host or a subdomain of it: ``docs.example.org.evil.test`` is NOT in ``docs.example.org``."""
    host = (host or "").lower().rstrip(".")
    return bool(host) and (host == domain or host.endswith(f".{domain}"))


def url_host(url: str) -> str:
    try:
        return (urlparse(str(url or "")).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def with_field(brief: ResearchBrief, name: str, value: str) -> ResearchBrief:
    """Return *brief* with one field edited (domains validated); editing makes it a draft again."""
    if name not in FIELDS:
        raise ValueError(f"unknown field '{name}' (fields: {', '.join(FIELDS)})")
    if name in DOMAIN_FIELDS:
        new_value: object = parse_domains(value)
    else:
        new_value = str(value or "").strip()[:MAX_TEXT]
        if name == "question" and not new_value:
            raise ValueError("the question cannot be empty")
    return replace(brief, **{name: new_value}, status="draft")


def approve(brief: ResearchBrief) -> ResearchBrief:
    """Approve the current text as the next revision; history keeps every approved revision."""
    revision = brief.revision + 1
    approved = replace(brief, status="approved", revision=revision)
    snapshot = _fields_dict(approved) | {"revision": revision}
    return replace(approved, history=(*brief.history, snapshot))


def _fields_dict(brief: ResearchBrief) -> dict:
    data = asdict(brief)
    return {k: list(v) if isinstance(v, tuple) else v for k, v in data.items() if k in FIELDS}


# ---- per-session store ------------------------------------------------------------------------

def _store_path(session_id: str) -> Path:
    safe = _SESSION_FILE_RE.sub("_", str(session_id))[:200]
    return get_hermes_home() / "research" / "briefs" / f"{safe}.json"


def load_brief(session_id: Optional[str]) -> Optional[ResearchBrief]:
    """The session's brief (any status), or None. A malformed file reads as no brief."""
    if not session_id:
        return None
    data = read_json_or_empty(_store_path(session_id))
    if not data.get("question"):
        return None
    try:
        kwargs = {k: data[k] for k in TEXT_FIELDS if isinstance(data.get(k), str)}
        kwargs |= {k: tuple(data.get(k) or ()) for k in DOMAIN_FIELDS}
        status: Status = _STATUSES.get(str(data.get("status")), "draft")
        return ResearchBrief(**kwargs, status=status, revision=int(data.get("revision") or 0),
                             history=tuple(h for h in data.get("history") or () if isinstance(h, dict)))
    except (TypeError, ValueError):
        return None


def save_brief(session_id: str, brief: ResearchBrief) -> None:
    payload = _fields_dict(brief) | {"status": brief.status, "revision": brief.revision,
                                      "history": list(brief.history)}
    atomic_json_write(_store_path(session_id), payload, mode=0o600)


def current_session_brief() -> Optional[ResearchBrief]:
    """The brief bound to the session running this tool call (``HERMES_SESSION_ID``), or None."""
    from gateway.session_context import get_session_env
    return load_brief(get_session_env("HERMES_SESSION_ID", ""))


def active_brief() -> Optional[ResearchBrief]:
    """The brief web tools must honour: a draft or approved brief (a cancelled one binds nothing)."""
    brief = current_session_brief()
    return brief if brief is not None and brief.status != "cancelled" else None


def review_refusal(brief: Optional[ResearchBrief]) -> Optional[str]:
    if brief is None or not brief.under_review:
        return None
    return ("Paused: the research brief for this session is waiting for the user's review "
            "(/research approve, or /research cancel to drop it). Nothing was searched or fetched.")


# ---- applying a brief to search results and fetched pages ---------------------------------------

def _canonical(url: str) -> str:
    parsed = urlparse(str(url or ""))
    host = (parsed.hostname or "").lower().removeprefix("www.")
    return f"{host}{parsed.path.rstrip('/')}{'?' + parsed.query if parsed.query else ''}"


def hit_refusal(brief: ResearchBrief, url: str) -> Optional[str]:
    """Why a result or page at *url* is unusable under *brief*: its avoid/only lists, then the global
    website blocklist (which no brief can loosen)."""
    from tools.website_policy import check_website_access
    if reason := brief.host_refusal(url_host(url)):
        return reason
    blocked = check_website_access(url)
    return blocked["message"] if blocked else None


def _usable_hits(response: Optional[dict], brief: ResearchBrief, group: str, seen: set,
                 within: tuple[str, ...] = ()) -> list[dict]:
    """Non-denied hits not seen yet; with *within*, only hosts on those domains (a provider's domain
    filter is trusted for cost, never for the label)."""
    data = (response or {}).get("data") if (response or {}).get("success") else None
    hits = data.get("web") if isinstance(data, dict) else None
    usable = []
    for hit in hits if isinstance(hits, list) else ():
        url = hit.get("url") if isinstance(hit, dict) else None
        key = _canonical(url or "")
        if not url or key in seen or hit_refusal(brief, url):
            continue
        if within and not any(host_in_domain(url_host(url), d) for d in within):
            continue
        seen.add(key)
        usable.append({**hit, "source_group": group})
    return usable


def _numbered(hits: list[dict]) -> list[dict]:
    return [{**hit, "position": i + 1} for i, hit in enumerate(hits)]


def restrict_results(response: dict, brief: ResearchBrief, limit: int) -> dict:
    """An ``only``-bound search: keep in-domain, non-denied hits; say how many were dropped."""
    if not response.get("success"):
        return response
    kept = _usable_hits(response, brief, "only", set())[:limit]
    raw = response.get("data", {}).get("web") or []
    return {"success": True, "data": {"web": _numbered(kept)}, "research_brief": {
        "revision": brief.revision, "only": list(brief.only), "dropped_off_scope": max(len(raw) - len(kept), 0)}}


def merge_preferred(preferred: Optional[dict], general: dict, brief: ResearchBrief, limit: int) -> dict:
    """One result budget: up to half from the preferred pass, the rest from the general pass, deduplicated
    by canonical URL and labelled ``source_group``. Preferred domains rank first but never limit; an
    empty preferred group is reported explicitly so the model cannot imply a restriction."""
    seen: set = set()
    preferred_hits = _usable_hits(preferred, brief, "preferred", seen, brief.prefer) if preferred is not None else []
    if preferred is None:  # backend has no domain filter: label general hits from preferred domains instead
        general_hits = _usable_hits(general, brief, "general", seen)
        for hit in general_hits:
            if any(host_in_domain(url_host(hit["url"]), d) for d in brief.prefer):
                hit["source_group"] = "preferred"
        hits = sorted(general_hits, key=lambda h: h["source_group"] != "preferred")[:limit]
    else:
        preferred_hits = preferred_hits[: max(1, (limit + 1) // 2)]
        general_hits = _usable_hits(general, brief, "general", seen)
        hits = preferred_hits + general_hits[: limit - len(preferred_hits)]
    n_preferred = sum(h["source_group"] == "preferred" for h in hits)
    if not hits and not general.get("success"):
        return general
    note = ("No result came from the preferred domains; every result below is from other sources."
            if not n_preferred else "Preferred domains rank first; other sources stay allowed.")
    return {"success": True, "data": {"web": _numbered(hits)}, "research_brief": {
        "revision": brief.revision, "preferred": {"domains": list(brief.prefer), "results": n_preferred,
                                                  "searched_separately": preferred is not None},
        "note": note}}


def policy_entry(brief: ResearchBrief, url: str, rule: str) -> dict:
    """``blocked_by_policy`` metadata (the website blocklist's shape) for a brief refusal."""
    return {"host": url_host(url), "rule": rule, "source": f"research brief revision {brief.revision}"}


def quarantine_pages(results: list[dict]) -> list[dict]:
    """Re-judge fetched pages against the brief as it is NOW: a fetch that finished after the user
    amended the brief to exclude its host (or redirected off the allowed domains) is withheld."""
    brief = active_brief()
    if brief is None:
        return results
    out = []
    for page in results:
        url = page.get("url") if isinstance(page, dict) else None
        reason = hit_refusal(brief, url) if url and not page.get("error") else None
        if reason:
            page = {"url": url, "title": "", "content": "",
                    "error": f"Quarantined under research brief revision {brief.revision}: {reason}",
                    "blocked_by_policy": policy_entry(brief, url, "quarantined")}
        out.append(page)
    return out


# ---- rendering --------------------------------------------------------------------------------

_LABELS = {
    "question": "Question", "geography": "Geography", "scope": "Scope", "exclusions": "Exclusions",
    "output": "Output", "stop": "Stop when", "only": "Only these domains", "prefer": "Prefer",
    "avoid": "Avoid",
}


def _value(brief: ResearchBrief, name: str) -> str:
    value = getattr(brief, name)
    if isinstance(value, tuple):
        return ", ".join(value) or "—"
    return value or "—"


def field_value(brief: ResearchBrief, name: str) -> str:
    return _value(brief, name)


def turn_text(brief: ResearchBrief) -> str:
    """The user turn sent on approval: the brief as plain instructions for the agent."""
    lines = [f"Research brief, revision {brief.revision} (approved by me). Do the research inside it."]
    lines += [f"{_LABELS[name]}: {_value(brief, name)}" for name in TEXT_FIELDS]
    if brief.only:
        lines.append(f"Only use sources on: {', '.join(brief.only)} (web tools enforce this).")
    if brief.prefer:
        lines.append(f"Prefer sources on: {', '.join(brief.prefer)}; other sources stay allowed.")
    if brief.avoid:
        lines.append(f"Never use: {', '.join(brief.avoid)}.")
    return "\n".join(lines)
