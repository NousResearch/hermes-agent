"""A bot in a group chat opens a page in the preview pane; closed, it is told that nothing opened.

Creates a group chat of two agents on the leg's own gateway, opens it, and has one bot call
``desktop_preview``. Records what the tool answered the bot and whether the page is on screen, first with
the group chat in front, then with it closed. ``RIG_MACHINE=<label>`` runs it on a saved machine.

    just desktop-rig shoot scripts/desktop_rig/scenarios/group_chat_preview.py \\
        --expect "head.shown_page=True" --expect "head.closed_error=True"
"""

import json
import os
import sqlite3
import time

PAGE = "<!doctype html><title>Plan</title><body style='font:28px sans-serif;padding:40px'><h1>Garden plan {tag}</h1><p>Opened by a bot in this group chat.</p><button>Water {tag}</button>"
OPEN = "(await import('/src/plugins/hermes-bots/group-chat-view.tsx'))"


def tool_answers(leg, tag: str) -> list[str]:
    """Every ``desktop_preview`` answer naming *tag*, from the backends' own state.db files."""
    found = []
    for db in sorted((leg.out_dir.parent / "legs" / leg.name).glob("**/.hermes/**/state.db")):
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
            rows = conn.execute("select content from messages where role='tool' order by id").fetchall()
        found += [str(row[0]) for row in rows if tag in str(row[0]) or "preview pane" in str(row[0])
                  or "preview action request" in str(row[0])]
    return found


def ask_bot(leg, room: str, route: str, call: dict, before: int, tag: str,
            tool: str = "desktop_preview") -> str:
    mark = "rig-tool-call: " + json.dumps({"name": "tool_call", "arguments": {"calls": [{"name": tool, "arguments": call}]}})
    leg.eval(f"""(async () => {{ const g = await import('/src/plugins/hermes-bots/canonical-groups.ts')
      return g.canonicalGroupRequest({route}, 'groups.send', {{ room_id: {json.dumps(room)}, event_id: crypto.randomUUID(),
        payload: {{ text: {json.dumps("@scout show the plan. " + mark)}, thread_id: crypto.randomUUID() }} }}) }})()""")
    deadline = time.time() + 120
    while time.time() < deadline:
        answers = tool_answers(leg, tag)
        if len(answers) > before:
            return answers[-1]
        time.sleep(1)
    raise RuntimeError("the bot never got an answer from " + tool)


def run(leg):
    leg.switch_machine(os.environ.get("RIG_MACHINE") or None)
    leg.goto("/")
    leg.dismiss_first_run()
    tag = f"r{int(time.time())}"
    folder = leg.out_dir.parent / "group-preview" / leg.name
    folder.mkdir(parents=True, exist_ok=True)
    page = folder / f"plan-{tag}.html"
    page.write_text(PAGE.format(tag=tag), encoding="utf-8")

    route = leg.eval("""(async () => { const { host } = await import('/src/sdk/index.ts')
      const active = (await import('/src/store/session.ts')).$connection.get()?.connectionId || 'local'
      const r = (await host.profileRoutes()).find(r => r.connectionId === active && (r.targetProfile || r.profile) === 'default')
      const list = await host.requestProfile(r, 'profiles.list', { include_sessions: false })
      if (!list.profiles.some(p => p.name === 'scout')) await host.requestProfile(r, 'profiles.create', { name: 'scout' })
      return { connectionId: r.connectionId, profile: 'default' } })()""")
    leg.record("route", route)
    route = json.dumps(route)
    room = f"room-{tag}"
    leg.eval(f"""(async () => {{ const g = await import('/src/plugins/hermes-bots/canonical-groups.ts')
      const registry = await import('/src/plugins/hermes-bots/canonical-group-registry.tsx')
      const made = await g.canonicalGroupRequest({route}, 'groups.create', {{ room_id: {json.dumps(room)}, name: 'Garden {tag}',
        members: [{{ member_id: 'm-default', profile: 'default', handle: 'hermes' }}, {{ member_id: 'm-scout', profile: 'scout', handle: 'scout' }}] }})
      const key = registry.bindGatewayGroupRoom({{ binding: {{ ...{route}, roomId: {json.dumps(room)}, roomName: 'Garden {tag}' }}, room: made.room }})
      window.__roomKey = key;
      {OPEN}.openGroupChat(key, 'key'); return key }})()""")
    leg.wait_text(f"Garden {tag}", 60)
    time.sleep(3)
    leg.dismiss_first_run()

    answer = ask_bot(leg, room, route, {"action": "open", "url": str(page), "label": "Plan"}, len(tool_answers(leg, tag)), tag)
    leg.record("shown_answer", answer)
    leg.record("shown_success", '"success": true' in answer.replace('\\"', '"'))
    time.sleep(5)
    leg.record("shown_page", bool(leg.eval(f"""(async () => {{ const p = await import('/src/store/preview.ts')
      return p.$visiblePreviewTabs.get().some(t => String(t.target.path || t.target.url).includes('{tag}')) }})()""")))
    leg.shot("group-chat-open")

    if leg.records["shown_page"]:
        read = ask_bot(leg, room, route, {"action": "read"}, len(tool_answers(leg, tag)), tag)
        leg.record("read_answer", read)
        acted = ask_bot(leg, room, route, {"action": "elements"}, len(tool_answers(leg, tag)), tag, "drive_preview")
        leg.record("act_answer", acted)

    leg.eval("(async () => { const g = await import('/src/plugins/hermes-bots/group-panes.ts'); g.closeGroupChatMainTab(window.__roomKey); return true })()")
    leg.goto("/")
    time.sleep(3)
    closed = ask_bot(leg, room, route, {"action": "open", "url": str(page)}, len(tool_answers(leg, tag)), tag)
    leg.record("closed_answer", closed)
    leg.record("closed_error", "showing this group chat" in closed)
