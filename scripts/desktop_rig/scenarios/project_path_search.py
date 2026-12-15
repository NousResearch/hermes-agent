"""Sidebar search across chats, projects and file paths.

Two projects each hold a ``Notes.md``. The scenario searches ``Project A/Notes`` (a chat quoting that
path is listed too), opens the file, browses into ``Project B`` from a bare ``Project`` search, then
takes Project A's folder off the project and searches again. Records the path rows each search shows:

    just desktop-rig shoot scripts/desktop_rig/scenarios/project_path_search.py \\
        --expect "head.qualified=Project A/Notes.md" --expect "head.after_removal=" \\
        --expect "head.browse=Project B/Notes.md"

Set ``RIG_FRAMES=1`` to also save a frame every ~0.3 s for a video of the whole flow.
"""

import base64
import json
import os
import time
from pathlib import Path

SESSIONS = """(async () => { const s = await import('/src/store/session.ts');
  return s.$sessions.get().map(r => [r.id, r.message_count]) })()"""

SEARCH_INPUT = """[...document.querySelectorAll('.portal-sidebar input')]
  .find(e => e.getBoundingClientRect().width > 0 && /search/i.test(e.getAttribute('aria-label') || ''))"""

PATH_ROWS = """(() => [...document.querySelectorAll('[data-slot="project-path-results"] [data-kind]')]
  .map(e => e.querySelector('.portal-session-title').innerText))()"""

CHAT_ROWS = """(() => [...document.querySelectorAll('.portal-session-row')]
  .filter(e => !e.closest('[data-slot="project-path-results"]') && e.getBoundingClientRect().width > 0)
  .map(e => e.innerText.split('\\n')[0]))()"""

# The sidebar's "no match" note, when shown ("" otherwise).
EMPTY_NOTE = """(() => [...document.querySelectorAll('.portal-sidebar-empty')]
  .filter(e => e.getBoundingClientRect().width > 0).map(e => e.innerText).join(' '))()"""


class Frames:
    def __init__(self, leg):
        self.leg, self.n = leg, 0
        self.dir = Path(leg.out_dir) / f"{leg.name}-frames"
        self.on = os.environ.get("RIG_FRAMES") == "1"
        if self.on:
            self.dir.mkdir(parents=True, exist_ok=True)

    def take(self, seconds: float = 0.0) -> None:
        end = time.monotonic() + seconds
        while True:
            if self.on:
                data = self.leg.cdp("Page.captureScreenshot", format="png")["data"]
                (self.dir / f"{self.n:05d}.png").write_bytes(base64.b64decode(data))
                self.n += 1
            if time.monotonic() >= end:
                return
            time.sleep(0.3)


def rpc(leg, method: str, params: dict):
    return leg.eval(
        "(async () => (await import('/src/store/gateway.ts')).requestGatewayForProfile("
        f"'default', {json.dumps(method)}, {json.dumps({**params, 'profile': 'default'})}))()"
    )


def send(leg, text: str) -> None:
    leg.click(selector='[contenteditable="true"]')
    leg.cdp("Input.insertText", text=text)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def new_chat(leg, text: str) -> None:
    known = {sid for sid, _ in leg.eval(SESSIONS)}
    leg.goto("/")
    time.sleep(1.5)
    send(leg, text)
    leg.wait_for(
        f"{SESSIONS}.then(r => r.some(([id, n]) => !{json.dumps(sorted(known))}.includes(id) && n >= 2))",
        90, "the chat answered",
    )


def search(leg, frames: Frames, text: str) -> None:
    if not leg.eval(f"!!{SEARCH_INPUT}"):
        leg.click(selector='.portal-sidebar button[aria-label="Search chats"]')
    leg.wait_for(f"!!{SEARCH_INPUT}", 20, "the search field")
    leg.eval(f"(() => {{ const e = {SEARCH_INPUT}; e.focus(); e.select(); return true }})()")
    for ch in text:  # typed like a user, so the video shows the query build up
        leg.cdp("Input.insertText", text=ch)
        frames.take()


def path_rows(leg, frames: Frames, want: bool) -> list:
    """The path rows once the search settles (up to ~6 s when rows are expected)."""
    deadline = time.monotonic() + (6 if want else 2.5)
    rows = []
    while time.monotonic() < deadline:
        frames.take(0.3)
        rows = leg.eval(PATH_ROWS)
        if rows and want:
            break
    frames.take(1.0)
    return rows


def run(leg):
    frames = Frames(leg)
    leg.switch_machine(None)
    leg.goto("/")
    leg.dismiss_first_run()
    leg.assert_redesign_shell()

    tok = f"r{int(time.time())}"
    data = Path(leg.out_dir).parent / "ux14-data" / leg.name / tok
    for rel, text in {"alpha/Notes.md": "# Project A notes\n\nLaunch on Friday.\n", "alpha/docs/plan.md": "plan\n",
                      "beta/Notes.md": "# Project B notes\n\nBudget review.\n", "atlas/Budget.md": "budget\n"}.items():
        (data / rel).parent.mkdir(parents=True, exist_ok=True)
        (data / rel).write_text(text, encoding="utf-8")
    for project in rpc(leg, "projects.list", {})["projects"]:
        if project["name"] in ("Project A", "Project B", "Atlas"):
            rpc(leg, "projects.delete", {"id": project["id"]})
    pa = rpc(leg, "projects.create", {"name": "Project A", "folders": [str(data / "alpha")]})["project"]
    rpc(leg, "projects.create", {"name": "Project B", "folders": [str(data / "beta")]})
    rpc(leg, "projects.create", {"name": "Atlas", "folders": [str(data / "atlas")]})

    new_chat(leg, f"Summarize Project A/Notes.md for the launch post {tok}")
    leg.goto("/")
    frames.take(1.0)

    search(leg, frames, "Project A/Notes")
    leg.record("qualified", ",".join(path_rows(leg, frames, True)))
    leg.record("chats_beside", leg.eval(CHAT_ROWS))
    leg.shot("qualified-search")

    if leg.eval(PATH_ROWS):
        leg.eval("""document.querySelector('[data-slot="project-path-results"] [data-kind="file"]').click()""")
        leg.wait_for("document.body.innerText.includes('Launch on Friday')", 20, "the file preview")
        frames.take(1.5)
        leg.record("opened_preview", True)
        leg.shot("file-opened")

    # No chat, agent or project word matches "Atlas/Budget": only the path answers, so the sidebar
    # must list it instead of its "no match" note.
    search(leg, frames, "Atlas/Budget")
    leg.record("path_only", ",".join(path_rows(leg, frames, True)))
    leg.record("path_only_chats", leg.eval(CHAT_ROWS))
    leg.record("empty_note", leg.eval(EMPTY_NOTE))
    leg.shot("only-path-matches")

    # The same file name in the other project resolves to that project's own file.
    search(leg, frames, "Project B/Notes")
    leg.record("b_qualified", ",".join(path_rows(leg, frames, True)))
    leg.shot("b-qualified-search")
    if leg.eval(PATH_ROWS):
        leg.eval("""document.querySelector('[data-slot="project-path-results"] [data-kind="file"]').click()""")
        leg.wait_for("document.body.innerText.includes('Budget review')", 20, "Project B's file preview")
        frames.take(1.5)
        leg.record("b_opened", True)
        leg.shot("b-file-opened")

    search(leg, frames, "Project")
    leg.record("projects", ",".join(path_rows(leg, frames, True)))
    leg.shot("project-names")
    if leg.eval(PATH_ROWS):
        leg.eval("""[...document.querySelectorAll('[data-slot="project-path-results"] [data-kind="project"]')]
          .find(e => e.innerText.startsWith('Project B')).click()""")
        frames.take(0.5)
        leg.record("browse_query", leg.eval(f"{SEARCH_INPUT}.value"))
        leg.record("browse", ",".join(path_rows(leg, frames, True)))
        leg.shot("browse-project-b")

    rpc(leg, "projects.remove_folder", {"id": pa["id"], "path": str(data / "alpha")})
    search(leg, frames, "Project A/Notes")
    leg.record("after_removal", ",".join(path_rows(leg, frames, False)))
    leg.shot("folder-removed")
