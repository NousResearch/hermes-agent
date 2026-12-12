# house: t_6e91f690 — evidence-gated owner-fault verdict, persisted at incident open
"""Owner-fault recognition for the kanban healer (card t_6e91f690).

Failure family: an ASSIGNEE PROFILE that cannot serve workers. Three
live shapes carry it. The profile is PARKED by a terminal config
decision — a ``gateway.parked`` marker under its profile home took it
off the gateway fleet. Or the MULTIPLEXER RUNTIME-PARKED it (t_8cc4d425,
Dec 9): a serve of the profile could not start ("an earlier serve ...
is still stopping"), so the multiplexer publishes it under
``parked_profiles`` in its root ``gateway_state.json`` and every
admission gets the fast ``profile_parked`` refusal. Or the fleet is
drained by an ``hermes update`` pause (``Gateway draining:
update_paused``). Workers die as:

    Kanban owner refused: Kanban owner silent for 300s: Gateway starting: deadline
    Kanban owner refused: Kanban owner silent for 187s: Gateway draining: update_paused
    Kanban owner refused: Gateway inaccessible: profile_parked (...)

Live measurement (Dec 5-6 2026, board hermes-agent): 45 cards, 155 deaths
in 48h. The healer grouped them correctly but retried the ladder into the
same wall, minted incident cards that the board's ``kanban.default_assignee``
filled with the parked profile itself, and left members paused hours after
the marker was already gone.

Doctrine — text alone never holds a card (the t_69607cbc prose-poison
lesson). The fingerprint phrase CAN appear inside a dead worker's quoted
tail as prose about something else (a real Dec 3 card quoted it and was
wrongly held for a quota wall by the same class of substring guard). So
the classifier only parks a card when the text matches AND live evidence
exists on disk right now: the assignee's parked marker or a runtime
``parked_profiles`` entry naming it, or a paused-gateway record/claim
whose owner pid is alive. A pause whose owner is
dead never holds anything (Evan/Levi ruling, Dec 6): the recovery
consumer that would discharge it is gone.

Every evidence probe FAILS OPEN. A filesystem hiccup while answering
"can this owner work?" answers "yes, carry on" and the card keeps the
ordinary crash ladder — the healer must never freeze the fleet on a
probe error. All probes are path-injectable so tests drive them with a
scratch HERMES_HOME.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Iterable, Optional

__all__ = [
    "CAUSE_PARKED",
    "CAUSE_UPDATE_PAUSED",
    "OWNER_FAULT_ROUTE",
    "fault_still_holding",
    "owner_blocked_evidence",
    "owner_fault_cause",
    "update_pause_live",
]

#: Assignee profile carries a ``gateway.parked`` marker; its gateway will
#: never come up on its own, so no worker retry can succeed.
CAUSE_PARKED = "parked"

#: The whole fleet is drained by an ``hermes update`` pause record whose
#: owner (the updater process) is still alive.
CAUSE_UPDATE_PAUSED = "update_paused"

#: Owner-fault incident cards go to the fleet operations profile. They
#: must never land on a profile the incident itself names — that is what
#: stranded all four Dec 5 incidents on the parked code-monkey.
OWNER_FAULT_ROUTE = "ops"

#: (pattern, cause). Matched case-insensitively against the WHOLE stitched
#: error text: unlike the quota guards, this family's canonical producer
#: writes the phrase into the worker's own dying line, so it legitimately
#: lives in the quoted tail. The live-evidence gate — not the match region
#: — is what keeps quoted prose from holding a card.
_PATTERNS = (
    (re.compile(r"kanban owner silent for \d+\s*s: gateway starting"), CAUSE_PARKED),
    (re.compile(r"kanban owner silent for \d+\s*s: gateway draining: update_paused"),
     CAUSE_UPDATE_PAUSED),
    # Fast refusal (t_8cc4d425): a runtime-parked profile answers admission at once —
    # no owner budget is spent — so the Dec 9 storm's dying line carries the verdict
    # itself, not a silence timeout. Same gate as the marker family: live evidence.
    (re.compile(r"gateway inaccessible: profile_parked"), CAUSE_PARKED),
)

#: ``<record>.<pid>.<nonce>.claim`` — the pid the recovering updater wrote
#: into the file NAME when it claimed the obligation (update_pause_record
#: claim shape).
_CLAIM_PID_RE = re.compile(r"\.(\d+)\.[0-9a-f]{4,}\.claim$")

#: ``gateway/status.py`` writes the gateway's runtime descriptor to
#: ``<root>/gateway_state.json``; the multiplexer publishes its runtime
#: parks there as ``parked_profiles`` (name -> reason). This is the ONLY
#: disk evidence a runtime park leaves — the ``gateway.parked`` marker
#: belongs to terminal config parks and is never written for it. A fresh
#: gateway boot re-publishes its own map (an empty map clears a dead run's
#: entries, run_runtime.py ``initialize_gateway_runtime``), so the map is
#: per-boot truth and needs no liveness probe of its own.
_RUNTIME_STATE_FILE = "gateway_state.json"


def owner_fault_cause(error_text: Optional[str]) -> Optional[str]:
    """Which owner-fault this stitched worker error reports, or None.

    The return value is a CANDIDATE cause; the healer only acts on it when
    :func:`owner_blocked_evidence` confirms the cause on disk right now.
    """
    text = (error_text or "").lower()[:4000]
    if not text:
        return None
    for rx, cause in _PATTERNS:
        if rx.search(text):
            return cause
    return None


def _hermes_root() -> Path:
    """The evidence root (``~/.hermes`` / ``$HERMES_HOME``), fail-open to a
    path that can never hold evidence."""
    try:
        from hermes_constants import get_default_hermes_root
        return Path(get_default_hermes_root())
    except Exception:  # health: allow BLE001 -- evidence-root lookup is a dispatch-safety boundary: no root means no evidence, which fails open to "not held"
        return Path(os.devnull)


def _pid_alive(pid: int) -> bool:
    """Liveness probe. Deliberately NOT ``os.kill(pid, 0)`` — that is a
    CTRL_C_EVENT sender on Windows (bpo-14484, repo footgun rule). psutil
    is a core dependency; the gateway wrapper is the repo's second reader.
    With no probe available the answer is ALIVE: a probe that cannot run
    must never declare a pause owner dead and auto-release members behind
    its back (conservative direction for the release path; the
    classification path still fails open through its own guards)."""
    if pid <= 0:
        return False
    try:
        import psutil
        return bool(psutil.pid_exists(pid))
    except ImportError:
        pass
    try:
        from gateway.status import _pid_exists
        return bool(_pid_exists(pid))
    except Exception:  # health: allow BLE001 -- no probe available -> assume alive (never auto-release behind an unprobed pause)
        return True


def _owner_pid(path: Path) -> Optional[int]:
    name = path.name
    if name.endswith(".claim"):
        m = _CLAIM_PID_RE.search(name)
        return int(m.group(1)) if m else None
    if name.endswith(".json"):
        try:
            body = json.loads(path.read_text(encoding="utf-8-sig"))
            return int((body.get("owner") or {}).get("pid") or 0) or None
        except Exception:  # health: allow BLE001 -- unreadable evidence is absent evidence; the probes fail open by contract
            return None
    return None


def update_pause_live(*, root: Optional[Path] = None) -> bool:
    """True while an update-pause record or claim names an OWNER THAT IS
    ALIVE. A pause whose owner died is stale by doctrine and holds nothing.
    """
    root = Path(root) if root is not None else _hermes_root()
    try:
        from hermes_cli.update_pause_record import RECORD_STEM
        candidates = list(root.glob(RECORD_STEM + "*"))
    except Exception:  # health: allow BLE001 -- evidence read failure fails open ("nothing is paused")
        return False
    for path in candidates:
        name = path.name
        if (name.endswith(".lock") or name.endswith(".accepted")
                or ".retired" in name or ".corrupt" in name):
            continue
        pid = _owner_pid(path)
        if pid is not None and _pid_alive(pid):
            return True
    return False


def _runtime_profile_parked(root: Path, assignee: str) -> bool:
    """True while the multiplexer's runtime map (root ``gateway_state.json``
    ``parked_profiles``) names *assignee* parked (t_8cc4d425, Dec 9 storm:
    ``profile_parked`` refusals with NO marker file on disk).

    Unreadable or malformed state is ABSENT evidence: the probe fails open
    to "the owner can work". Keys are profile names; both sides normalize
    the way ``gateway_runtime._parked_by_multiplexer`` does, so a
    title-cased assignee still matches its lowercase map key.
    """
    try:
        payload = json.loads((root / _RUNTIME_STATE_FILE).read_text(encoding="utf-8-sig"))
        parked = payload.get("parked_profiles")
    except (OSError, ValueError):
        return False
    if not isinstance(parked, dict):
        return False
    from hermes_cli.profiles import normalize_profile_name
    target = normalize_profile_name(str(assignee))
    return any(normalize_profile_name(str(name)) == target for name in parked)


def owner_blocked_evidence(cause: str, assignee: Optional[str],
                           *, root: Optional[Path] = None) -> bool:
    """Is *cause* LIVE for *assignee* right now?

    ``CAUSE_PARKED`` gates on the assignee's own marker OR the runtime
    ``parked_profiles`` map naming it (two park classes, two artifacts);
    ``CAUSE_UPDATE_PAUSED`` is fleet-wide and gates on a live-owner pause
    file. Unknown causes and missing assignees answer False (fail open).
    """
    root = Path(root) if root is not None else _hermes_root()
    try:
        if cause == CAUSE_PARKED:
            if not assignee or "/" in str(assignee) or ".." in str(assignee):
                return False
            from hermes_cli.profiles import parked_marker_path
            if parked_marker_path(root / "profiles" / str(assignee)).exists():
                return True
            return _runtime_profile_parked(root, str(assignee))
        if cause == CAUSE_UPDATE_PAUSED:
            return update_pause_live(root=root)
    except Exception:  # health: allow BLE001 -- evidence read failure fails open ("owner can work"); the crash ladder is the safe default
        return False
    return False


def fault_still_holding(assignees: Iterable[Optional[str]],
                        *, root: Optional[Path] = None) -> Optional[str]:
    """Named evidence still blocking these profiles, or None = cleared.

    Fleet-wide first: a live update pause holds every profile regardless
    of per-profile park evidence. Auto-release calls this on the member-card
    assignees; a profile neither marker-parked nor named by the runtime
    ``parked_profiles`` map (or an empty roster) clears.
    """
    root = Path(root) if root is not None else _hermes_root()
    if update_pause_live(root=root):
        return CAUSE_UPDATE_PAUSED
    for assignee in assignees:
        if owner_blocked_evidence(CAUSE_PARKED, assignee, root=root):
            return CAUSE_PARKED
    return None
