"""Connections drawer for a signed-in hosted app whose tool listing is empty, failed, or non-empty.

The rig home has no Nous identity, so the scenario answers the page's five connector reads
(`connectors.list|catalog|accounts|policy.get|tools`) at the window's gateway client with one
signed-in Google Drive account, in the generated contract's shapes; every other RPC still reaches
the leg's real backend. Nothing touches a real account. Records the drawer header label and the
Access card text in each state:

    just desktop-rig shoot scripts/desktop_rig/scenarios/connections_access.py \\
        --expect "head.empty_header=SIGNED IN" --expect "head.found_header=CONNECTED"

(The status label is upper-cased by CSS, so `innerText` reads it upper-case.)
"""

import json
import time

ACCOUNT = {
    "active": True,
    "alias": "Work",
    "connection_id": "ca_rig_work",
    "connector": "googledrive",
    "created_at": "2026-12-01T00:00:00Z",
    "label": "Google Drive account",
    "status": "active",
    "updated_at": "2026-12-01T00:00:00Z",
}

TOOL = {
    "categories": ["Files"],
    "deprecated": False,
    "description": "Find files by name.",
    "facet": "read",
    "hints": [],
    "name": "Find files",
    "no_auth": False,
    "slug": "GOOGLEDRIVE_FIND_FILE",
}

# Installs (once) a wrapper on the gateway client's prototype that answers connector reads from
# window.__rigConnectors; `tools` is a list, or the string "fail" for a listing that errors.
STAGE = """(async () => {
  const gw = await import('/src/store/gateway.ts')
  const client = gw.activeGateway()
  if (!client) return 'no gateway'
  const proto = Object.getPrototypeOf(client)
  window.__rigConnectors = { account: %(account)s, tools: %(tools)s }
  if (!proto.__rigWrapped) {
    const real = proto.request
    proto.request = function (method, params, ...rest) {
      const rig = window.__rigConnectors
      const answers = {
        'connectors.list': () => ({ available: true, connectors: [{ connected: true, connection_status: 'active',
          connector: 'googledrive', enabled: true, gateway_disabled_tools: [], status_reason: null }] }),
        'connectors.catalog': () => ({ connectors: [{ category: 'productivity', description: 'Files and folders',
          logo_url: null, name: 'Google Drive', slug: 'googledrive' }] }),
        'connectors.accounts': () => ({ accounts: [rig.account] }),
        'connectors.policy.get': () => ({ effective: { issued_at_ms: 0, mode: 'unrestricted', revision: 'rig', version: 1 },
          layers: [{ body: { mode: 'unrestricted' }, kind: 'member', revision: 'rig' }] }),
        'connectors.tools': () => {
          if (rig.tools === 'fail') throw Object.assign(new Error('The connector gateway request failed.'), { code: 5000 })
          return { connector: 'googledrive', etag: 'rig', fetched_at: Date.now() / 1000, source: 'live', stale: false,
                   toolkit_version: 'rig', tools: rig.tools }
        }
      }
      const answer = answers[method]
      if (!answer) return real.call(this, method, params, ...rest)
      return new Promise((resolve, reject) => { try { resolve(answer()) } catch (e) { reject(e) } })
    }
    proto.__rigWrapped = true
  }
  const { queryClient } = await import('/src/lib/query-client.ts')
  // Re-read through the staged client: connector reads are persisted and long-lived, so a plain
  // invalidate or remove would rehydrate the leg's real (signed-out) answers.
  // Each stage starts from no saved tool listing: the drawer seeds a new read from the saved one,
  // and a failed read keeps an earlier listing on screen.
  const persist = await import('/src/app/capabilities/connectors/data/persist.ts')
  persist.clearPersisted('default')
  queryClient.removeQueries({ predicate: q => q.queryKey[0] === 'connectors' && q.queryKey[2] === 'tools' })
  await queryClient.refetchQueries({ queryKey: ['connectors'], type: 'all' }).catch(() => undefined)
  return 'staged'
})()"""

DRIVE_ROW = ".conn-app-trigger[data-rig-drive]"

MARK_DRIVE = """[...document.querySelectorAll('.conn-app-trigger')]
  .find(e => e.innerText.includes('Google Drive'))?.setAttribute('data-rig-drive', '')"""

SHEET = """document.querySelector('[data-slot="connection-sheet"]')"""

HEADER = f"""(() => {SHEET}?.querySelector('.status-label')?.innerText.trim() ?? null)()"""

ACCESS = f"""(() => {{
  const card = [...({SHEET}?.querySelectorAll('section') ?? [])].find(s => s.querySelector('h3')?.innerText.trim() === 'Access')
  return card ? card.innerText.trim() : null
}})()"""

CLOSE = f"""{SHEET}?.querySelector('button[aria-label="Close"]')?.click()"""


def _open_drive(leg, tools, label: str) -> None:
    leg.eval(CLOSE)
    time.sleep(0.8)
    leg.record(f"{label}_stage", leg.eval(STAGE % {"account": json.dumps(ACCOUNT), "tools": json.dumps(tools)}))
    leg.wait_for(f"(() => {{ {MARK_DRIVE}; return !!document.querySelector('{DRIVE_ROW}') }})()", 30, "Drive row")
    leg.click(selector=DRIVE_ROW)
    leg.wait_for(f"!!{SHEET}", 20, "drawer")
    # Let the tool read settle (a failed read retries before it reports).
    leg.wait_for(f"""(() => {{ const t = {SHEET}?.innerText ?? ''; return !t.includes('Looking for tools') }})()""", 30, "tool read")
    time.sleep(1.0)
    leg.record(f"{label}_header", leg.eval(HEADER))
    leg.record(f"{label}_access", leg.eval(ACCESS))
    leg.shot(f"drive-{label}")


def run(leg):
    leg.switch_machine(None)
    leg.goto("/")
    leg.dismiss_first_run()
    # Through the sidebar link: a bare hash change leaves the welcome pane painted over the page.
    leg.click("Connections", timeout=60)
    _open_drive(leg, "fail", "failed")
    _open_drive(leg, [], "empty")
    _open_drive(leg, [TOOL], "found")
