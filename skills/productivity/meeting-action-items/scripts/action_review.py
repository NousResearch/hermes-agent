#!/usr/bin/env python3
"""Review proposed meeting actions locally and start one scoped draft each.

Companion to minutes.py; it reads a meeting workspace and never edits
minutes.json, notes.md or sources.json.

  serve <ws> [--port N]   local interactive HTML review on 127.0.0.1: each
                          proposal shows its source span, editable owner and
                          due date, duplicate warnings and Start draft.
  start <ws> <id> [--owner O] [--due D]   the same Start from the shell.
  list <ws>               proposals with edits, duplicates and draft state.

Workspace files this script owns:
  review.json   owner/due edits, each bound to the revision it edits.
  drafts/<id>.json  one draft per action revision. Edits and Start hold
                minutes.py's workspace lock (.refresh.lock), so a refresh, a
                double-click or a racing second Start never yields a second
                draft; proposals with the same outcome share one draft.
  drafts/superseded/  drafts of an earlier revision of an action, moved aside
                when that action is started again; never shown as its draft.
Every proposal has a revision: a hash of the exact generated action (source
and quote included) and the meeting's title and date. Owner/due edits do not
change it; a refresh that changes the action does. The review page sends the
revision it showed with every edit and Start, and a mismatch is refused (409),
so a stale page can never edit, start or reopen a different action. The CLI
start addresses an action by its id alone. Once an action has a draft, its
owner and due are fixed: edits are refused.
The optional tickets.json ([{id, title, status, owner, due}], written by the
tracker reconcile step) marks a proposal as an existing ticket (same id, or
the same outcome); a ticket on any duplicate covers the whole group, which
then gets a review panel and never a draft, even if one was started before.

A draft carries only the selected action (outcome, owner, due, source span
and optional quote) plus the meeting title and date. Private notes, other
actions, transcript pointers and ticket data never enter it. Drafts are
local files: any write or send still needs its own approval. Stdlib only;
the server binds 127.0.0.1 and this script makes no outbound connection.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import html
import json
import os
import re
import runpy
import secrets
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MINUTES, NOTES, REVIEW, TICKETS, DRAFTS = "minutes.json", "notes.md", "review.json", "tickets.json", "drafts"
LOCK = ".refresh.lock"  # minutes.py's workspace lock; shared so refresh and Start serialize
LOCK_WAIT_S = 5.0
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
APPROVAL_NOTE = "Draft only. Any ticket write, message or send needs its own approval."


class Refused(Exception):
    """User-visible refusal; nothing changed."""

    def __init__(self, message: str, status: int = 409):
        super().__init__(message)
        self.status = status


def _read_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else default


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", str(text).lower()).split())


def _revision(cur: dict, action: dict) -> str:
    """Identity of one exact generated action in one meeting; user edits never change it."""
    raw = json.dumps({"meeting": [cur.get("title"), cur.get("date")], "action": action},
                     sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


@contextlib.contextmanager
def _locked(ws: Path):
    """Hold the workspace lock minutes.py takes, waiting briefly for a holder."""
    fd = os.open(ws / LOCK, os.O_CREAT | os.O_RDWR, 0o600)
    deadline = time.monotonic() + LOCK_WAIT_S
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise Refused("meeting workspace busy (a refresh or export is running); retry") from None
                time.sleep(0.02)
        yield
    finally:
        os.close(fd)  # closing the descriptor releases the lock


def _minutes(ws: Path) -> dict:
    cur = _read_json(ws / MINUTES, None)
    if cur is None:
        raise Refused(f"{ws} is not a meeting workspace (run minutes.py init)", 404)
    return cur


def _ticket_match(action: dict, tickets: list[dict]) -> dict | None:
    """The existing record this proposal is: same ticket id, else the same outcome."""
    want, outcome = action.get("ticket"), _norm(action.get("outcome", ""))
    for ticket in tickets:
        if want and want == ticket.get("id"):
            return ticket
    for ticket in tickets:
        if outcome and _norm(ticket.get("title", "")) == outcome:
            return ticket
    return None


def _draft_path(ws: Path, aid: str) -> Path:
    if not SAFE_ID.fullmatch(aid):
        raise Refused("Invalid draft identifier", 400)
    return ws / DRAFTS / f"{aid}.json"


def _current_draft(ws: Path, aid: str, revision: str) -> dict | None:
    """The stored draft for exactly this action revision; any other version is not its draft."""
    if not SAFE_ID.fullmatch(aid):
        return None
    draft = _read_json(_draft_path(ws, aid), None)
    if isinstance(draft, dict) and draft.get("revision") == revision \
            and (draft.get("action") or {}).get("id") == aid:
        return draft
    return None


def proposals(ws: Path) -> list[dict]:
    """Generated actions with revisions, edits, duplicates, ticket matches and draft state."""
    cur = _minutes(ws)
    edits = _read_json(ws / REVIEW, {}).get("edits", {})
    tickets = _read_json(ws / TICKETS, [])
    actions = cur["generated"]["actions"]
    seen: dict[str, str] = {}
    group_draft: dict[str, str] = {}  # one draft per duplicate group
    group_ticket: dict[str, dict] = {}  # a ticket on any duplicate covers the group
    for action in actions:
        key = _norm(action["outcome"])
        if _current_draft(ws, action["id"], _revision(cur, action)):
            group_draft.setdefault(key, action["id"])
        ticket = _ticket_match(action, tickets)
        if ticket:
            group_ticket.setdefault(key, ticket)
    rows = []
    for action in actions:
        rev = _revision(cur, action)
        edit = edits.get(action["id"])
        stale = bool(edit) and edit.get("base") != rev
        live = edit if edit and not stale else {}
        key = _norm(action["outcome"])
        rows.append({
            "id": action["id"], "revision": rev, "outcome": action["outcome"],
            "source": action.get("source", ""), "quote": action.get("quote", ""),
            "owner": live.get("owner", action.get("owner") or "unresolved"),
            "due": live.get("due", action.get("due") or "unresolved"),
            "edited": bool(live), "stale_edit": stale,
            "private_note": bool(action.get("private_note")),
            "duplicate_of": seen.get(key), "ticket": group_ticket.get(key),
            "draft_of": group_draft.get(key),
        })
        seen.setdefault(key, action["id"])
    return rows


def _row(ws: Path, aid: str, revision: str | None) -> dict:
    """The proposal a request names; a page's revision must still be the current one."""
    row = next((p for p in proposals(ws) if p["id"] == aid), None)
    if row is None:
        raise Refused(f"no proposed action {aid}", 404)
    if revision is not None and revision != row["revision"]:
        raise Refused(f"{aid} changed since this page loaded (the minutes were refreshed); "
                      "reload and review it again")
    return row


def _valid_date(text: str) -> bool:
    try:
        return bool(DATE_RE.match(text)) and 2000 <= datetime.date.fromisoformat(text).year <= 2199
    except ValueError:
        return False


def _check_fields(owner: str | None, due: str | None) -> None:
    if owner is not None and (not owner.strip() or len(owner) > 80 or "\n" in owner):
        raise Refused("owner must be a name of 1-80 characters or 'unresolved'", 400)
    if due is not None and due != "unresolved" and not _valid_date(due):
        raise Refused("due must be a YYYY-MM-DD date or 'unresolved'; never invent one", 400)


def save_edit(ws: Path, aid: str, owner: str | None, due: str | None, revision: str | None = None) -> dict:
    """Edit owner/due. ``revision`` (sent by the review page) must match the current action."""
    _check_fields(owner, due)
    _minutes(ws)
    with _locked(ws):
        row = _row(ws, aid, revision)
        if row["draft_of"]:
            raise Refused(f"{aid} already has a draft ({row['draft_of']}); its owner and due are fixed")
        _save_edit(ws, row, owner, due)
        return _row(ws, aid, row["revision"])


def _save_edit(ws: Path, row: dict, owner: str | None, due: str | None) -> None:
    review = _read_json(ws / REVIEW, {"edits": {}})
    edit = review["edits"].get(row["id"]) or {}
    if edit.get("base") != row["revision"]:
        edit = {}
    edit.update(base=row["revision"], at=time.time())
    if owner is not None:
        edit["owner"] = owner.strip()
    if due is not None:
        edit["due"] = due
    review["edits"][row["id"]] = edit
    _write_json(ws / REVIEW, review)


def _startable(row: dict, aid: str) -> dict:
    if row["ticket"]:
        raise Refused(f"{aid} matches existing ticket {row['ticket'].get('id')}: review it, "
                      "nothing is recreated")
    if row["private_note"]:
        raise Refused(f"{aid} repeats your private note; it stays yours and is never drafted")
    if not SAFE_ID.fullmatch(aid):
        raise Refused(f"{aid!r} is not a draftable action id (letters, digits, '.', '_', '-')", 400)
    return row


def start_draft(ws: Path, aid: str, owner: str | None = None, due: str | None = None,
                revision: str | None = None) -> tuple[dict, bool]:
    """Create the one draft for an action (or its duplicate group). Returns (draft, created).

    ``revision`` (sent by the review page) must match the current action, also
    when the draft already exists; the CLI passes None and addresses the id alone.
    """
    _check_fields(owner, due)
    _minutes(ws)
    with _locked(ws):  # serializes double presses, racing Starts and minutes.py refresh
        row = _startable(_row(ws, aid, revision), aid)  # tickets win over any draft
        if row["draft_of"]:  # already started, here or on a duplicate
            group = next(p for p in proposals(ws) if p["id"] == row["draft_of"])
            draft = _current_draft(ws, group["id"], group["revision"])
            if draft is None:
                raise Refused("The draft changed. Reload the proposals and review again.", 409)
            changed = [f for f, v in (("owner", owner), ("due", due))
                       if v is not None and (v.strip() if f == "owner" else v) != draft["action"][f]]
            if changed:
                raise Refused(f"{aid} already has a draft ({draft['draft_id']}); its "
                              f"{' and '.join(changed)} can no longer be edited")
            _check_draft_context(ws, draft)
            return draft, False
        if owner is not None or due is not None:
            _save_edit(ws, row, owner, due)
        return _write_draft(ws, aid), True


# Isolated Python (-I) omits the script directory from sys.path. Load the
# bundled minutes policy by absolute path, never from the meeting workspace.
_POLICY = runpy.run_path(str(Path(__file__).resolve().with_name("minutes.py")))


def _check_draft_context(ws: Path, draft: dict) -> None:
    private, _ = _POLICY["_notes"](ws)
    refs = _POLICY["_source_refs"](ws, _minutes(ws))
    context = draft["context"]
    span = context["source_span"]
    # The one permitted anchor is a timecode, optionally followed by a speaker.
    match = re.fullmatch(r"\[\d{1,2}:[0-5]\d(?::[0-5]\d)?\](?: +([\w '’.-]{1,80}))?", span)
    if not match or _POLICY["_quotes_private"](span, private):
        raise Refused("Review the source: use a timecode and optional speaker, not a private reference.")
    fields = [*draft["action"].values(), context["meeting"], context["date"], context["quote"], match[1] or ""]
    if not all(isinstance(v, str) for v in fields) or _POLICY["_field_leak"](fields, private, refs):
        raise Refused("Review the action and its context: private notes and source references cannot enter drafts.")


def _set_aside(ws: Path, aid: str) -> None:
    """Keep an earlier revision's draft, out of the way of the new one."""
    path = _draft_path(ws, aid)
    if not path.exists():
        return
    old = _read_json(path, {})
    rev = str(old.get("revision") or "unversioned") if isinstance(old, dict) else "unversioned"
    keep = ws / DRAFTS / "superseded"
    keep.mkdir(exist_ok=True)
    dest = keep / f"{aid}.{rev[:24]}.json"
    while dest.exists():
        dest = keep / f"{aid}.{rev[:24]}.{secrets.token_hex(3)}.json"
    os.replace(path, dest)


def _write_draft(ws: Path, aid: str) -> dict:
    row = next(p for p in proposals(ws) if p["id"] == aid)
    cur = _minutes(ws)
    draft = {
        "draft_id": f"draft-{aid}-{secrets.token_hex(4)}", "status": "draft", "created_at": time.time(),
        "revision": row["revision"],
        "action": {k: row[k] for k in ("id", "outcome", "owner", "due")},
        "context": {"meeting": cur["title"], "date": cur["date"], "source_span": row["source"],
                    "quote": row["quote"]},
        "approval": APPROVAL_NOTE, "external_effects": [],
    }
    _check_draft_context(ws, draft)
    (ws / DRAFTS).mkdir(exist_ok=True)
    _set_aside(ws, aid)
    _write_json(_draft_path(ws, aid), draft)  # atomic: readers never see a partial draft
    return draft


# --- HTML -----------------------------------------------------------------

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'nonce-{nonce}'; connect-src 'self'; form-action 'none'">
<title>Proposed actions - {title}</title><style>
body{{font:15px system-ui,sans-serif;margin:24px;max-width:980px;color:#1d232b}}
.card{{border:1px solid #cfd6de;border-radius:8px;padding:12px 16px;margin:12px 0}}
.card.sel{{border-color:#2457c5;box-shadow:0 0 0 2px #2457c533}}
.src{{color:#555;font-size:13px}} .src q{{font-style:italic}}
.warn{{background:#fff4d6;border-radius:4px;padding:4px 8px;margin:6px 0;font-size:13px}}
label{{margin-right:12px}} input[type=text],input[type=date]{{font:inherit;padding:2px 6px}}
button{{font:inherit;padding:4px 12px;margin-right:8px}} .ok{{color:#16733a}} .err{{color:#b3261e}}
#panel{{border:2px solid #2457c5;border-radius:8px;padding:12px 16px;display:none}} pre{{white-space:pre-wrap}}
</style></head><body>
<h1>Proposed actions</h1><p class="src">{title} - {date}. Local review only: nothing is sent; a draft
needs its own approval before any write or send.</p>
<div id="list"></div><div id="panel"></div>
<script nonce="{nonce}">
const TOKEN = {token};
let rows = {rows};
let selected = null;
const drafts = {{}};    // draft owner id -> {{draft, created}}, kept even when its row is not selected
const msgs = {{}};      // id -> [class, text], survives card re-renders
const starting = new Set();
const lastSent = {{}};  // id -> owner/due most recently queued for /edit
let chain = Promise.resolve();  // /edit, /start and review run one at a time, in click order
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}})[c]);
const byId = id => rows.find(r => r.id === id);
const group = r => r.duplicate_of || r.id;
const started = r => !r.ticket && !!r.draft_of;  // an existing ticket wins over a shared draft
const locked = r => started(r) || (!r.ticket && [...starting].some(id => group(byId(id)) === group(r)));
function enqueue(task) {{ const run = chain.then(task); chain = run.catch(() => {{}}); return run; }}
async function call(path, body) {{
  const r = await fetch(path, {{method: "POST", headers: {{"Content-Type": "application/json", "X-Review-Token": TOKEN}},
    body: JSON.stringify(body)}});
  const data = await r.json();
  if (!r.ok) {{
    const reason = String(data.error || r.status);
    const error = new Error(r.status === 409 && !/reload/i.test(reason) ? reason + ". Reload to review the latest proposals." : reason);
    error.status = r.status;
    throw error;
  }}
  return data;
}}
function note(id, cls, text) {{ msgs[id] = [cls, text]; }}
function card(p) {{
  const warns = [];
  if (p.duplicate_of) warns.push(`Possible duplicate of ${{esc(p.duplicate_of)}}`);
  if (p.ticket) warns.push(`Existing ticket ${{esc(p.ticket.id)}}: ${{esc(p.ticket.title)}} (${{esc(p.ticket.status)}}) - review it instead of creating a new one`);
  else if (p.draft_of) warns.push(p.draft_of === p.id ? "Draft started: owner and due are locked"
    : `Shares the draft started from ${{esc(p.draft_of)}}: owner and due are locked`);
  if (p.stale_edit) warns.push("Your earlier edit was dropped: the minutes changed this action");
  if (p.private_note) warns.push("Repeats your private note - it stays yours and is never drafted");
  const due = p.due === "unresolved" ? "" : p.due, ro = locked(p) ? "readonly" : "";
  const btn = p.ticket ? `<button data-act="review" data-id="${{esc(p.id)}}">Review existing ticket</button>`
    : p.draft_of ? `<button data-act="open" data-id="${{esc(p.id)}}">Open draft${{p.draft_of !== p.id ? ` (shared with ${{esc(p.draft_of)}})` : ""}}</button>`
    : `<button data-act="start" data-id="${{esc(p.id)}}" ${{p.private_note || starting.has(p.id) ? "disabled" : ""}}>Start draft</button>`;
  const sel = p.id === selected, m = msgs[p.id];
  return `<div class="card${{sel ? " sel" : ""}}" id="c-${{esc(p.id)}}"><label><input type="radio" name="sel" value="${{esc(p.id)}}" ${{sel ? "checked" : ""}}> <b>${{esc(p.id)}}</b></label>
  ${{esc(p.outcome)}}<div class="src">Source: ${{esc(p.source)}} ${{p.quote ? `<q>${{esc(p.quote)}}</q>` : ""}}</div>
  ${{warns.map(w => `<div class="warn">${{w}}</div>`).join("")}}
  <label>Owner <input type="text" data-f="owner" data-v="${{esc(p.owner)}}" value="${{esc(p.owner)}}" ${{ro}}></label>
  <label>Due <input type="date" data-f="due" data-v="${{esc(due)}}" value="${{esc(due)}}" ${{ro}}></label>
  ${{p.edited ? '<span class="ok">edited</span> ' : ""}}${{btn}}<span class="msg" id="m-${{esc(p.id)}}">${{m ? `<span class="${{m[0]}}"> ${{esc(m[1])}}</span>` : ""}}</span></div>`;
}}
function renderCard(p) {{  // replace one card, keeping unsaved typing and focus unless the fields are now locked
  const old = document.getElementById("c-" + p.id), keep = {{}};
  const tpl = document.createElement("template"); tpl.innerHTML = card(p).trim();
  const neu = tpl.content.firstElementChild;
  if (!old) return document.getElementById("list").append(neu);
  if (!locked(p)) old.querySelectorAll("[data-f]").forEach(i => {{ if (i.value !== i.dataset.v) keep[i.dataset.f] = i.value; }});
  for (const [f, v] of Object.entries(keep)) neu.querySelector(`[data-f=${{f}}]`).value = v;
  const act = old.contains(document.activeElement) ? document.activeElement : null;
  let caret = null;
  try {{ caret = act && [act.selectionStart, act.selectionEnd]; }} catch (e) {{ caret = null; }}
  // Chromium fires focusout synchronously while replacing the focused field. That is not a
  // user edit: retrying a rejected save here would trigger another refresh indefinitely.
  old.dataset.replacing = "1";
  old.replaceWith(neu);
  const again = act && act.dataset.f ? neu.querySelector(`[data-f=${{act.dataset.f}}]`) : null;
  if (again) {{ again.focus(); try {{ if (caret && caret[0] !== null) again.setSelectionRange(...caret); }} catch (e) {{}} }}
}}
function ticketPanel(row) {{
  const t = row.ticket;
  return `<h2>Existing ticket ${{esc(t.id)}}</h2><p>${{esc(t.title)}} - status ${{esc(t.status)}}, owner ${{esc(t.owner || "unknown")}}, due ${{esc(t.due || "unknown")}}</p>
  <p>Proposal ${{esc(row.id)}}: owner ${{esc(row.owner)}}, due ${{esc(row.due)}}. Nothing is created; any update to the ticket needs its own approval.</p>`;
}}
function draftPanel(row) {{
  const got = drafts[row.draft_of], shared = row.draft_of !== row.id ? ` (shared with ${{esc(row.draft_of)}})` : "";
  if (!got) return `<h2>Draft started${{shared}}</h2><p>Proposal ${{esc(row.id)}}. Press Open draft to view it.</p>`;
  const d = got.draft;
  return `<h2>Draft ${{esc(d.draft_id)}} ${{got.created ? "opened" : "(already open)"}}${{shared}}</h2><p>${{esc(d.approval)}}</p>
  <p><b>${{esc(d.action.outcome)}}</b> · ${{esc(d.action.owner)}} · Due ${{esc(d.action.due)}}</p>
  <p>${{esc(d.context.source_span)}} — ${{esc(d.context.quote)}}</p>
  <details><summary>View draft data</summary><pre id="draft-json">${{esc(JSON.stringify(d, null, 2))}}</pre></details>`;
}}
function syncPanel() {{  // the panel always describes the checked proposal, whatever response landed last
  const panel = document.getElementById("panel"), row = selected ? byId(selected) : null;
  document.querySelectorAll(".card").forEach(c => c.classList.toggle("sel", c.id === "c-" + selected));
  if (!row) {{ panel.style.display = "none"; panel.innerHTML = ""; delete panel.dataset.id; return; }}
  panel.dataset.id = row.id;
  panel.innerHTML = row.ticket ? ticketPanel(row) : row.draft_of ? draftPanel(row)
    : `<h2>${{esc(row.id)}}: no draft yet</h2><p>Owner ${{esc(row.owner)}}, due ${{esc(row.due)}}. Start draft creates one local draft; nothing is sent.</p>`;
  panel.style.display = "block";
}}
function refresh() {{ rows.forEach(renderCard); syncPanel(); }}
function fields(id) {{
  const c = document.getElementById("c-" + id);
  return {{owner: c.querySelector('[data-f=owner]').value || "unresolved", due: c.querySelector('[data-f=due]').value || "unresolved"}};
}}
document.addEventListener("change", ev => {{
  if (ev.target.name !== "sel") return;
  selected = ev.target.value;
  syncPanel();
}});
document.addEventListener("focusout", ev => {{  // commit an edit once, when the field is left
  const t = ev.target, c = t.closest && t.closest(".card");
  if (!c || c.dataset.replacing || !t.dataset.f || !t.isConnected || t.readOnly) return;
  const id = c.id.slice(2), want = fields(id), base = lastSent[id] || byId(id);
  if (want.owner === base.owner && want.due === base.due) return;  // nothing changed
  lastSent[id] = want;
  enqueue(async () => {{
    const row = byId(id);
    if (started(row)) {{ note(id, "err", " not saved: a draft already started, so owner and due are locked"); return; }}
    try {{
      const p = await call("/edit", {{id, revision: row.revision ?? null, ...want}});
      const cur = byId(id);
      rows = rows.map(r => r.id === id ? {{...p, draft_of: p.draft_of || cur.draft_of}} : r);  // a late row never un-starts
      if (started(byId(id))) note(id, "err", " not saved: a draft already started, so owner and due are locked");
      else note(id, "ok", " saved");
    }} catch (e) {{
      note(id, "err", e.message);
      // On a conflict, tabbing past another field must not resubmit the same rejected values.
      if (e.status === 409 && lastSent[id] === want) lastSent[id] = {{...want}};
    }} finally {{ if (lastSent[id] === want) delete lastSent[id]; refresh(); }}
  }});
}});
document.addEventListener("click", ev => {{
  const b = ev.target.closest("button[data-act]");
  if (!b) return;
  const id = b.dataset.id, radio = b.closest(".card").querySelector("input[name=sel]");
  if (!radio.checked) radio.click();  // the pressed proposal becomes the selected one
  if (b.dataset.act === "review") {{ enqueue(syncPanel); return; }}  // shown after queued saves settle
  if (starting.has(id)) return;  // a double-click starts one draft
  const typed = b.dataset.act === "start" ? fields(id) : {{}};
  starting.add(id); refresh();
  enqueue(async () => {{
    const row = byId(id);
    try {{
      const res = await call("/start", {{id, revision: row.revision ?? null, ...(started(row) ? {{}} : typed)}});
      const d = res.draft, of = d.action.id;
      drafts[of] = {{draft: d, created: res.created}};
      rows = rows.map(r => group(r) === group(row) || r.id === of
        ? {{...r, draft_of: r.draft_of || of, ...(r.id === of ? {{owner: d.action.owner, due: d.action.due}} : {{}})}} : r);
      if (res.created) note(of, "ok", " draft started");
    }} catch (e) {{ note(id, "err", e.message); }}
    finally {{ starting.delete(id); refresh(); }}
  }});
}});
refresh();
</script></body></html>"""


def render_page(ws: Path, token: str) -> str:
    cur = _minutes(ws)

    def js(obj) -> str:
        return json.dumps(obj).replace("<", "\\u003c")

    return PAGE.format(nonce=secrets.token_urlsafe(12), title=html.escape(cur["title"]),
                       date=html.escape(cur["date"]), token=js(token), rows=js(proposals(ws)))


def make_handler(ws: Path, token: str, port_ref: list):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # quiet: no request log
            pass

        def _send(self, status: int, body: str, ctype: str = "application/json") -> None:
            data = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", f"{ctype}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _host_ok(self) -> bool:  # blocks DNS-rebinding pages from reaching the server
            return self.headers.get("Host") in (f"127.0.0.1:{port_ref[0]}", f"localhost:{port_ref[0]}")

        def do_GET(self):
            if not self._host_ok() or self.path not in ("/", "/index.html"):
                return self._send(404, json.dumps({"error": "not found"}))
            self._send(200, render_page(ws, token), "text/html")

        def do_POST(self):
            if not self._host_ok() or not secrets.compare_digest(self.headers.get("X-Review-Token", ""), token):
                return self._send(403, json.dumps({"error": "forbidden"}))
            try:
                body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 65536)) or b"{}")
                aid, revision = str(body.get("id", "")), body.get("revision")
                if self.path in ("/edit", "/start") and (not isinstance(revision, str) or not revision):
                    raise Refused("revision required: reload the review page", 400)
                if self.path == "/edit":
                    out = save_edit(ws, aid, body.get("owner"), body.get("due"), revision)
                elif self.path == "/start":
                    draft, created = start_draft(ws, aid, body.get("owner"), body.get("due"), revision)
                    out = {"draft": draft, "created": created}
                else:
                    raise Refused("not found", 404)
            except Refused as exc:
                return self._send(exc.status, json.dumps({"error": str(exc)}))
            except (ValueError, TypeError):
                return self._send(400, json.dumps({"error": "bad request"}))
            self._send(200, json.dumps(out))

    return Handler


def cmd_serve(args) -> None:
    ws = Path(args.workspace)
    _minutes(ws)
    token, port_ref = secrets.token_urlsafe(24), [args.port]
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(ws, token, port_ref))
    port_ref[0] = server.server_address[1]
    print(f"review at http://127.0.0.1:{port_ref[0]}/  (local only; Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def cmd_start(args) -> None:
    draft, created = start_draft(Path(args.workspace), args.id, args.owner, args.due)
    print(f"{'started' if created else 'already started'} {draft['draft_id']} for {draft['action']['id']} "
          f"(owner {draft['action']['owner']}, due {draft['action']['due']}); {APPROVAL_NOTE}")


def cmd_list(args) -> None:
    for p in proposals(Path(args.workspace)):
        notes = [f"duplicate of {p['duplicate_of']}"] if p["duplicate_of"] else []
        notes += [f"existing ticket {p['ticket'].get('id')}"] if p["ticket"] else []
        notes += [f"draft {p['draft_of']}"] if p["draft_of"] else []
        print(f"{p['id']}: {p['outcome']} | owner {p['owner']} | due {p['due']} <- {p['source']}"
              + (f"  [{'; '.join(notes)}]" if notes else ""))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="action_review.py", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve"); s.add_argument("workspace"); s.add_argument("--port", type=int, default=0)
    s.set_defaults(fn=cmd_serve)
    s = sub.add_parser("start"); s.add_argument("workspace"); s.add_argument("id")
    s.add_argument("--owner"); s.add_argument("--due"); s.set_defaults(fn=cmd_start)
    s = sub.add_parser("list"); s.add_argument("workspace"); s.set_defaults(fn=cmd_list)
    args = p.parse_args(argv)
    try:
        args.fn(args)
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
