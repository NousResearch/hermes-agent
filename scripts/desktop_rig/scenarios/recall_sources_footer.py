"""The private "Sources supplied" footer under a reply that memory recall fed.

Installs a synthetic memory provider (``trailnotes``: five openable records, two count-only items) in the
leg home and selects it, sends one prompt, expands the footer under the reply and opens the three records.
It then revokes one record and deletes another in the provider's own store (file edits from the scenario,
outside the app) and opens both: the provider re-checks access at open time, so both read unavailable.
Records whether the reply's copy text carries any footer text, and the stored row's private receipt.

    just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/recall_sources_footer.py \\
        --expect "head.footer=True" --expect "head.opened=3" --expect "head.unavailable=2"
"""

import json
import sqlite3
import time

PLUGIN = '''
import json
from pathlib import Path

from agent.memory_provider import MemoryProvider, RecallEvidence


class TrailNotes(MemoryProvider):
    """Synthetic rig provider: one JSON file per record; a record whose ``access`` is not ``ok`` is unreadable."""

    @property
    def name(self):
        return "trailnotes"

    def is_available(self):
        return True

    def initialize(self, session_id, **kwargs):
        from hermes_constants import get_hermes_home
        self._dir = Path(kwargs.get("hermes_home") or get_hermes_home()) / "trailnotes"

    def get_tool_schemas(self):
        return []

    def _records(self):
        return [(p.stem, json.loads(p.read_text())) for p in sorted(self._dir.glob("*.json"))]

    def prefetch(self, query, *, session_id=""):
        return "\\n".join(f"- {r['title']}: {r['text']}" for _, r in self._records())

    def prefetch_evidence(self, query, *, session_id=""):
        items = [RecallEvidence(text=r["text"], recorded_at=r.get("date"), source=r["title"],
                                ref=ref if r.get("openable", True) else None) for ref, r in self._records()]
        return items

    def open_recall_source(self, ref):
        path = self._dir / f"{ref}.json"
        if not path.is_file():
            return None
        record = json.loads(path.read_text())
        if record.get("access", "ok") != "ok":
            return None
        return RecallEvidence(text=record["text"], recorded_at=record.get("date"), source=record["title"], ref=ref)
'''

RECORDS = {
    "a-trip": {"title": "Kyoto trip notes", "date": "2026-11-02", "text": "Flying to Kyoto on 3 March; prefers a window seat."},
    "b-diet": {"title": "Dietary note", "date": "2026-10-14", "text": "Vegetarian; avoid peanuts."},
    "c-budget": {"title": "Trip budget", "date": "2026-11-20", "text": "About 2,500 for the week, lodging included."},
    "d-team": {"title": "Shared team calendar", "date": "2026-09-30", "text": "Team offsite 5 March (shared by a colleague)."},
    "e-old": {"title": "Old hotel shortlist", "date": "2026-08-11", "text": "Three ryokan near Gion."},
    "f-chat1": {"title": "chat excerpt", "text": "Mentioned liking quiet temples.", "openable": False},
    "g-chat2": {"title": "chat excerpt", "text": "Asked about rail passes.", "openable": False},
}

FOOTER = '[data-slot="aui_msg-recall-sources"]'
VISIBLE = "[...document.querySelectorAll('[data-slot=\"composer-rich-input\"]')].find(e => e.getBoundingClientRect().width > 0)"


def _home(leg):
    return leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes"


def _seed(leg):
    home = _home(leg)
    plugin = home / "plugins" / "trailnotes"
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin / "__init__.py").write_text(PLUGIN, encoding="utf-8")
    store = home / "trailnotes"
    store.mkdir(exist_ok=True)
    for old in store.glob("*.json"):
        old.unlink()
    for ref, record in RECORDS.items():
        (store / f"{ref}.json").write_text(json.dumps(record), encoding="utf-8")
    config_path = home / "config.yaml"
    config = config_path.read_text(encoding="utf-8-sig")
    if "\nmemory:" not in f"\n{config}":  # the rig seed writes no memory block
        config_path.write_text(config.rstrip("\n") + "\nmemory:\n  provider: trailnotes\n", encoding="utf-8")


def _send(leg, text):
    leg.wait_for(f"!!{VISIBLE}", 60, "the composer")
    leg.eval(f"{VISIBLE}.focus()")
    leg.eval("document.execCommand('selectAll'); document.execCommand('delete')")
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.6)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def _open_row(leg, index):
    leg.eval(f"document.querySelectorAll('{FOOTER}')[0].querySelectorAll('[data-slot=recall-source-open]')[{index}].click()")


def _states(leg):
    return leg.eval(f"[...document.querySelectorAll('{FOOTER} [data-slot=recall-source-row] [data-state]')]"
                    ".map(e => e.dataset.state)")


def _receipt(leg, token):
    # health: allow HX015 -- read-only peek at a disposable rig leg's database, outside any Hermes process
    db = sqlite3.connect(f"file:{_home(leg) / 'state.db'}?mode=ro", uri=True)
    try:
        rows = db.execute("SELECT m.display_metadata FROM messages m JOIN messages u ON u.session_id = m.session_id "
                          "WHERE u.role = 'user' AND u.content LIKE ? AND m.role = 'assistant' "
                          "AND m.display_metadata LIKE '%recall_sources%'", (f"%{token}%",)).fetchall()
    finally:
        db.close()
    if not rows:
        return None
    receipt = json.loads(rows[-1][0])["recall_sources"]
    return {"items": len(receipt["items"]), "opaque": receipt["opaque"], "has_text": any("text" in i for i in receipt["items"])}


def run(leg):
    _seed(leg)
    token = f"r{int(time.time())}"
    leg.goto("/")
    time.sleep(1.5)
    leg.dismiss_first_run()
    leg.start_video(leg.out_dir / f"{leg.name}-video")
    _send(leg, f"Plan my Kyoto week from what you know about me ({token})")
    try:
        leg.wait_for("document.querySelectorAll('[data-slot=aui_msg-footer]').length > 0", 120, "the reply")
    except TimeoutError:
        leg.shot("no-reply")
        raise
    leg.wait_for("(async () => !(await import('/src/store/session.ts')).$busy.get())()", 120, "turn complete")
    try:
        leg.wait_for(f"!!document.querySelector('{FOOTER}')", 25, "the sources footer")
        footer = True
    except TimeoutError:
        footer = False
    leg.record("footer", footer)
    leg.hold(1.5)
    leg.shot("reply")
    if not footer:
        leg.record("receipt", _receipt(leg, token))
        leg.stop_video()
        return
    leg.record("collapsed_text", leg.eval(f"document.querySelector('{FOOTER}').innerText"))
    leg.eval(f"document.querySelector('{FOOTER} [data-slot=recall-sources-toggle]').click()")
    leg.hold(1.2)
    leg.shot("expanded")
    for index in range(3):
        _open_row(leg, index)
        leg.hold(1.0)
    leg.wait_for(f"[...document.querySelectorAll('{FOOTER} [data-state=open]')].length === 3", 20,
                 "three records open")
    leg.record("opened", len([s for s in _states(leg) if s == "open"]))
    leg.hold(1.0)
    leg.shot("three-open")
    # Outside the app: the colleague stops sharing one record, and another is deleted from the store.
    store = _home(leg) / "trailnotes"
    team = json.loads((store / "d-team.json").read_text(encoding="utf-8-sig"))
    (store / "d-team.json").write_text(json.dumps({**team, "access": "revoked"}), encoding="utf-8")
    (store / "e-old.json").unlink()
    _open_row(leg, 3)
    leg.hold(1.0)
    _open_row(leg, 4)
    leg.wait_for(f"[...document.querySelectorAll('{FOOTER} [data-state=unavailable]')].length === 2", 20,
                 "two records unavailable")
    leg.record("unavailable", len([s for s in _states(leg) if s == "unavailable"]))
    leg.record("opaque_text", leg.eval(f"[...document.querySelectorAll('{FOOTER} [data-slot=recall-source-opaque]')]"
                                       ".map(e => e.innerText).join(' | ')"))
    # Copy reads only the reply's text parts: the footer is not part of the message content.
    leg.record("reply_text", leg.eval("(async () => { const s = await import('/src/store/session.ts');"
                                      " const m = s.$messages.get().filter(x => x.role === 'assistant').pop();"
                                      " return m ? m.parts.filter(p => p.type === 'text').map(p => p.text).join('') : null })()"))
    leg.record("receipt", _receipt(leg, token))
    leg.hold(2.0)
    leg.shot("unavailable")
    leg.stop_video()
