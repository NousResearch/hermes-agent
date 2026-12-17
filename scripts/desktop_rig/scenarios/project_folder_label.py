"""Status-bar folder label after filing a chat into a project from another folder (#164194).

Creates a project ``Shop <token>`` whose only folder is ``<fx>/shop``, starts a chat in
``<fx>/notes`` and files it into the project with the sidebar's Move-to-project membership
write (``persistPortalSessionMembership``: membership only, cwd untouched). Then opens a new
chat in ``<fx>/notes`` and records the status-bar workspace label, plus a control new chat in
``<fx>/shop``. ``<fx>`` is ``$RIG_FX`` (default: a per-run dir under the system scratch dir):

    RIG_FX=<dir> just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/project_folder_label.py \\
        --expect "head.notes_label=notes" --expect "head.shop_is_project=True"

Folder selection is setup (store setters), not the feature under test.
"""

import json
import os
import tempfile
import time
from pathlib import Path

SESSIONS = """(async () => { const s = await import('/src/store/session.ts');
  return s.$sessions.get().map(r => [r.id, r.message_count]) })()"""

# The workspace item is the status bar's entry naming either the folder leaf or a project.
LABEL = """(() => { const lines = [...document.querySelectorAll('[data-slot="portal-status-bar-chip"]')]
    .map(e => e.innerText.trim());
  return lines.find(s => s === 'notes' || s.startsWith('Shop ')) || null })()"""


def send(leg, text: str) -> None:
    leg.click(selector='[contenteditable="true"]')
    leg.cdp("Input.insertText", text=text)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def open_draft_in(leg, cwd: str) -> None:
    leg.goto("/")
    time.sleep(1.5)
    leg.eval(f"""(async () => {{ const s = await import('/src/store/session.ts');
      s.setCurrentCwd({json.dumps(cwd)}); s.setCurrentCwdExplicit(true);
      s.setNewChatWorkspaceTarget({json.dumps(cwd)}); return true }})()""")
    leg.wait_for(f"(async () => (await import('/src/store/session.ts')).$currentCwd.get() === {json.dumps(cwd)})()",
                 20, f"draft cwd {cwd}")


def new_chat_in(leg, cwd: str, text: str) -> str:
    known = {sid for sid, _ in leg.eval(SESSIONS)}
    open_draft_in(leg, cwd)
    send(leg, text)
    leg.wait_for(f"{SESSIONS}.then(r => r.some(([id]) => !{json.dumps(sorted(known))}.includes(id)))", 60, "chat listed")
    chat = next(sid for sid, _ in leg.eval(SESSIONS) if sid not in known)
    leg.wait_for(f"{SESSIONS}.then(r => r.some(([id, n]) => id === {json.dumps(chat)} && n >= 2))", 60, "answered")
    return chat


CHIPS = """[...document.querySelectorAll('[data-slot="portal-status-bar-chip"]')].map(e => e.innerText.trim())"""


def create_project(leg, name: str, folder: Path) -> str:
    return leg.eval(f"""(async () => {{ const p = await import('/src/store/projects.ts');
      const made = await p.createProject({{ name: {json.dumps(name)}, folders: [{json.dumps(str(folder))}],
        primaryPath: {json.dumps(str(folder))} }});
      return made && made.id }})()""")


def file_chat(leg, chat: str, project: str) -> bool:
    """Move to project: the sidebar's membership-only write (cwd untouched)."""
    return leg.eval(f"""(async () => {{
      const g = await import('/src/store/gateway.ts');
      const m = await import('/src/store/portal-projects-sync.ts');
      const owner = {{ connectionId: g.activeGatewayConnectionId(), profile: 'default' }};
      return await m.persistPortalSessionMembership(owner, {json.dumps(chat)},
        {{ state: 'assigned', project_id: {json.dumps(project)} }}) }})()""")


def label_for(leg, cwd: str) -> dict:
    return leg.eval(f"""(async () => {{ const p = await import('/src/store/projects.ts');
      const tree = p.$projectTree.get();
      return {{ name: p.projectNameForCwd({json.dumps(cwd)}), id: p.projectIdForCwd({json.dumps(cwd)}),
        ids: tree.map(n => n.id) }} }})()""")


def run(leg) -> None:
    token = f"r{int(time.time())}"
    fx = Path(os.environ.get("RIG_FX") or tempfile.mkdtemp(prefix="rig-project-label-"))
    # Per-run parents: a re-shoot on the same `up` may not re-declare an owned folder.
    shop, notes = fx / leg.name / token / "shop", fx / leg.name / token / "notes"
    shop.mkdir(parents=True, exist_ok=True)
    notes.mkdir(parents=True, exist_ok=True)
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    leg.wait_for("(async () => (await import('/src/store/session.ts')).$gatewayState.get() === 'open')()", 90,
                 "the gateway connection")

    project = leg.eval(f"""(async () => {{ const p = await import('/src/store/projects.ts');
      const made = await p.createProject({{ name: 'Shop {token}', folders: [{json.dumps(str(shop))}],
        primaryPath: {json.dumps(str(shop))} }});
      return made && made.id }})()""")
    leg.record("project_created", bool(project))

    filed = new_chat_in(leg, str(notes), f"{token} filed chat")
    landed = leg.eval(f"""(async () => {{
      const g = await import('/src/store/gateway.ts');
      const m = await import('/src/store/portal-projects-sync.ts');
      const owner = {{ connectionId: g.activeGatewayConnectionId(), profile: 'default' }};
      return await m.persistPortalSessionMembership(owner, {json.dumps(filed)},
        {{ state: 'assigned', project_id: {json.dumps(project)} }}) }})()""")
    leg.record("membership_landed", landed)

    leg.eval("(async () => { await (await import('/src/store/projects.ts')).refreshProjectTree(); return true })()")
    leg.wait_for(f"(async () => (await import('/src/store/projects.ts')).$projectTree.get()"
                 f".some(n => n.id === {json.dumps(project)}))()", 60, "project in tree")
    leg.record("tree_folders", leg.eval(f"""(async () => {{ const p = await import('/src/store/projects.ts');
      const n = p.$projectTree.get().find(n => n.id === {json.dumps(project)});
      return n ? JSON.stringify({{ folders: n.folders ?? 'absent',
        lanes: n.repos.map(r => r.path) }}) : null }})()"""))

    open_draft_in(leg, str(shop))
    leg.record("shop_is_project", label_for(leg, str(shop))["id"] == project)

    open_draft_in(leg, str(notes))
    time.sleep(1.5)
    match = label_for(leg, str(notes))
    leg.record("notes_store_name", match["name"])
    leg.record("notes_store_project", "filed project" if match["id"] == project else str(match["id"]))
    leg.wait_for(f"!!{LABEL}", 30, "the status-bar workspace label")
    time.sleep(1)
    leg.record("notes_label", "Shop" if (leg.eval(LABEL) or "").startswith("Shop ") else leg.eval(LABEL))
    leg.shot("notes-new-chat")

    # NFC-declared folder opened through its NFD spelling (macOS pickers), and its child.
    cafe = fx / leg.name / token / "caf\u00e9"
    cafe.mkdir(parents=True, exist_ok=True)
    cafe_id = create_project(leg, f"Cafe {token}", cafe)
    nfd = str(cafe).replace("caf\u00e9", "cafe\u0301")
    leg.record("nfd_is_project", label_for(leg, nfd)["id"] == cafe_id)
    leg.record("nfd_child_is_project", label_for(leg, f"{nfd}/src")["id"] == cafe_id)

    # A parent project's lane filed from inside a nested project's folder.
    root = fx / leg.name / token / "root"
    deep = root / "child" / "deep"
    deep.mkdir(parents=True, exist_ok=True)
    parent_id = create_project(leg, f"Parent {token}", root)
    file_chat(leg, new_chat_in(leg, str(deep), f"{token} deep chat"), parent_id)
    child_id = create_project(leg, f"Child {token}", root / "child")
    leg.eval("(async () => { await (await import('/src/store/projects.ts')).refreshProjectTree(); return true })()")
    time.sleep(2)
    hit = label_for(leg, str(deep))["id"]
    leg.record("deep_owner", {child_id: "child", parent_id: "parent"}.get(hit, str(hit)))
    open_draft_in(leg, str(deep))
    time.sleep(2)
    leg.record("deep_label", next((s.split(" ")[0] for s in leg.eval(CHIPS) if s.startswith(("Child ", "Parent "))), None))
    leg.shot("nested-new-chat")
