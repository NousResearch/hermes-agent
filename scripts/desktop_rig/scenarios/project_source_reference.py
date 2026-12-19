"""``@source:`` in the composer: the project's approved sources, picked as a chip and sent.

Seeds the leg's ``projects.db`` with a project whose folder is the chat's workspace (the rig home)
and two approved files out of a larger folder (plus a saved reply), opens a chat, types ``@source:``
and records the popover rows, picks the first row, then sends and records the bubble:

    just desktop-rig shoot scripts/desktop_rig/scenarios/project_source_reference.py \\
        --expect "head.popover_has_brief=True" --expect "head.popover_has_private=False"
"""

import json
import time

from hermes_cli import projects_db as pdb

EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
DRAWER = '[data-slot="composer-completion-drawer"]'


def _key(leg, key, code, vk, text=None):
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=code, windowsVirtualKeyCode=vk,
                **({"text": text} if text and kind == "keyDown" else {}))
    time.sleep(0.3)


def _fresh_composer(leg):
    leg.goto("/")
    time.sleep(1.5)
    leg.dismiss_first_run()
    leg.wait_for(f"!!{VISIBLE}", 60, "the composer")
    leg.eval(f"{VISIBLE}.focus()")
    leg.eval("document.execCommand('selectAll'); document.execCommand('delete')")


def _seed(leg):
    """A project over the rig home (a rig chat's workspace) with two approved files of 43."""
    home = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes"
    cwd = str(home.parent)
    big = home.parent / "tracker-files"
    big.mkdir(exist_ok=True)
    for i in range(40):
        (big / f"log{i:02}.txt").write_text(f"filler {i}\n", encoding="utf-8")
    (big / "brief.md").write_text("# Brief\nShip the tracker by Friday.\n", encoding="utf-8")
    (big / "notes.txt").write_text("Launch notes: staging is green.\n", encoding="utf-8")
    (big / "private.txt").write_text("PRIVATE do not share\n", encoding="utf-8")
    with pdb.connect_closing(home / "projects.db") as conn:
        proj = pdb.project_for_path(conn, cwd)
        pid = proj.id if proj else pdb.create_project(conn, name="Tracker", folders=[cwd])
        pdb.add_file_source(conn, pid, str(big / "brief.md"))
        pdb.add_file_source(conn, pid, str(big / "notes.txt"))
        if pdb.get_source(conn, pid, "release-verdict") is None:
            pdb.add_reply_source(conn, pid, body="Release is go: 3 warnings, no errors.", label="release-verdict",
                                 session_id="seeded", message_id="1")
    return str(big)


def _rows(leg):
    return leg.eval(f"""(() => {{ const d = [...document.querySelectorAll('{DRAWER}')]
        .find(e => e.getBoundingClientRect().width > 0); return d ? d.innerText : '' }})()""") or ""


def run(leg):
    leg.assert_redesign_shell(timeout=120)
    _seed(leg)
    # A draft has no session for ``complete.path`` to resolve in: open the chat with a first turn.
    _fresh_composer(leg)
    leg.cdp("Input.insertText", text=f"Tracker kickoff r{int(time.time())}")
    _key(leg, "Enter", "Enter", 13, "\r")
    try:
        leg.wait_for("location.hash.length > 3", 60, "the new chat")
    except TimeoutError:
        leg.shot("no-chat")
        leg.record("page_text", leg.eval("document.body.innerText.slice(0, 1500)"))
        raise
    time.sleep(6)
    leg.eval(f"{VISIBLE}.focus()")
    leg.cdp("Input.insertText", text="@source:")
    time.sleep(2.5)
    rows = _rows(leg)
    leg.record("popover", json.dumps(rows))
    leg.record("popover_has_brief", "brief.md" in rows)
    leg.record("popover_has_private", "private.txt" in rows)
    leg.shot("source-popover")

    _key(leg, "Enter", "Enter", 13, "\r")
    time.sleep(0.8)
    leg.cdp("Input.insertText", text=" what is the deadline?")
    time.sleep(0.5)
    leg.record("composer_chip", leg.eval(f"""(() => {{ const e = {VISIBLE};
        const c = e && e.querySelector('[data-ref]'); return c ? c.getAttribute('data-ref') + ':' + c.innerText.trim() : null }})()"""))
    leg.shot("source-chip")

    _key(leg, "Enter", "Enter", 13, "\r")
    leg.wait_text("what is the deadline?", 30)
    time.sleep(4)
    leg.record("bubble_source_chips", leg.eval("""document.querySelectorAll('[data-message-role="user"] [data-ref="source"], [data-role="user"] [data-ref="source"]').length"""))
    leg.shot("source-sent")
