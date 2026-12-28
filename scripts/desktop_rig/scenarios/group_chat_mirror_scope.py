"""A classic group chat between this computer's agents must not reach a shared machine.

Seeds, through the real gateways' ``profiles.configure``, a "Team box" mirror that already
holds another Desktop's private room (the leak), and a classic room on this computer whose
member is this computer's own agent. Then runs the Desktop's own reconnect path
(``handleSessionsGatewayTransition``: pull, publish to every connected machine) and records
what each machine's mirror holds and what this Desktop shows.

    just desktop-rig shoot scripts/desktop_rig/scenarios/group_chat_mirror_scope.py \\
        --expect "head.team_has_private=False" --expect "head.team_has_leak=False" \\
        --expect "head.adopted_leak=False" --expect "head.local_has_private=True"
"""

import json
import time

KEY = "hermes-bots-groups"

SETUP = """(async () => {
  const { host } = await import('/src/sdk/index.ts')
  const routes = (await host.profileRoutes()).filter(r => (r.targetProfile || r.profile) === 'default')
  const out = []
  for (const route of routes) {
    const list = await host.requestProfile(route, 'profiles.list', { include_sessions: false })
    const row = (list.profiles || []).find(p => p.name === 'default') || {}
    out.push({ connectionId: route.connectionId, installId: list.install_id || '',
      revision: (row.ui_meta_revisions || {})[%(key)s] || 0, profiles: (list.profiles || []).map(p => p.name) })
  }
  return out
})()"""


def mirror_rooms(connection_id: str) -> str:
    return f"""(async () => {{
      const {{ host }} = await import('/src/sdk/index.ts')
      const route = (await host.profileRoutes()).find(r => r.connectionId === {json.dumps(connection_id)} && (r.targetProfile || r.profile) === 'default')
      const list = await host.requestProfile(route, 'profiles.list', {{ include_sessions: false }})
      const row = (list.profiles || []).find(p => p.name === 'default') || {{}}
      return Object.values(((row.ui_meta || {{}})[{json.dumps(KEY)}] || {{}}).rooms || {{}}).map(r => r.name)
    }})()"""


def run(leg):
    leg.switch_machine(None)
    leg.dismiss_first_run()
    tag = f"r{int(time.time())}"
    machines = leg.eval(SETUP % {"key": json.dumps(KEY)})
    leg.record("machines", machines)
    local = next(m for m in machines if "default" in m["profiles"] and m["connectionId"] in ("local", ""))
    team = next(m for m in machines if m is not local)

    leak = {"name": f"Raul private {tag}", "roomId": f"leak-{tag}", "revision": 1,
            "members": [{"name": "raul-finance"}, {"name": "raul-ops"}],
            "log": [{"id": f"leak:{tag}", "at": 1, "from": {"kind": "user", "name": "You"}, "text": "private numbers"}]}
    leg.eval(f"""(async () => {{
      const {{ host }} = await import('/src/sdk/index.ts')
      const route = (await host.profileRoutes()).find(r => r.connectionId === {json.dumps(team['connectionId'])} && (r.targetProfile || r.profile) === 'default')
      return host.requestProfile(route, 'profiles.configure', {{ name: 'default',
        ui_meta: {{ {json.dumps(KEY)}: {{ version: 3, updatedAt: 1, rooms: {{ {json.dumps('id:leak-' + tag)}: {json.dumps(leak)} }} }} }},
        ui_meta_expected_revisions: {{ {json.dumps(KEY)}: {team['revision']} }} }})
    }})()""")

    private = f"Private {tag}"
    leg.eval(f"""(async () => {{
      const chat = await import('/src/plugins/hermes-bots/group-chat.ts')
      chat.$groupChats.set({{ ...chat.$groupChats.get(), {json.dumps(private)}: {{ roomId: {json.dumps('p-' + tag)}, engine: 'desktop',
        // Stored the way older builds seat members: this Desktop's connection
        // ids, remoteSource, no install_id; driven here (a watermark).
        members: [{{ name: 'default', connectionId: {json.dumps(local['connectionId'])}, remoteSource: true, sourceScoped: true }},
                  {{ name: 'default', connectionId: 'laptop', connectionLabel: 'Laptop', remoteSource: true, sourceScoped: true }}],
        log: [{{ id: {json.dumps('p:' + tag)}, at: Date.now(), from: {{ kind: 'user', name: 'You' }}, text: 'budget for next quarter' }}],
        sessions: {{}}, watermarks: {{ default: 1 }}, syncRevision: 0 }} }})
      chat.scheduleGroupChatServerSync(chat.$groupChats.get(), {{ changedRooms: [{json.dumps(private)}] }})
      return true
    }})()""")
    time.sleep(6)
    # The Desktop's own reconnect path: pull, then publish to every connected machine.
    leg.eval("""(async () => { const chat = await import('/src/plugins/hermes-bots/group-chat.ts');
      chat.handleSessionsGatewayTransition(); return true })()""")
    time.sleep(8)

    team_rooms = leg.eval(mirror_rooms(team["connectionId"]))
    local_rooms = leg.eval(mirror_rooms(local["connectionId"]))
    held = leg.eval("""(async () => { const chat = await import('/src/plugins/hermes-bots/group-chat.ts');
      return Object.keys(chat.$groupChats.get()) })()""")
    leg.record("team_mirror", team_rooms)
    leg.record("local_mirror", local_rooms)
    leg.record("desktop_rooms", held)
    leg.record("team_has_private", private in team_rooms)
    leg.record("team_has_leak", leak["name"] in team_rooms)
    leg.record("local_has_private", private in local_rooms)
    leg.record("adopted_leak", leak["name"] in held)
    leg.goto("/")
    time.sleep(2)
    leg.shot("sidebar")
