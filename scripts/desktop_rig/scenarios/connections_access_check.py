"""Connections drawer: test a connected app's access as one chosen account, then draft from it.

The rig home has no Nous identity, so the scenario answers the page's connector reads and the
access-check RPCs (`connectors.checks`, `connectors.check`) at the window's gateway client, in the
generated contract's shapes, for a Gmail app with two signed-in accounts (`work`, `home`) and a
Google Drive app with no read-only test. Nothing touches a real account and no item content exists:
the check answers carry a status only, like the real handler. Every other RPC (new chat, composer)
reaches the leg's real backend. Records, per stage, the Access card text:

    just desktop-rig shoot scripts/desktop_rig/scenarios/connections_access_check.py --run <id> \\
        --expect "<head>.form_run_disabled=True" --expect "<head>.ok_status=ok"

With ``RIG_VIDEO=1`` in the environment the head leg's flow is also screencast to
``<run>/shots/<leg>-check-flow/`` (JPEG frames + timestamps) for an MP4.
"""

import base64
import json
import os
import threading
import time
from pathlib import Path

from websockets.sync.client import connect

ACCOUNTS = {
    "gmail": [
        {"active": True, "alias": "work", "connection_id": "ca_rig_work", "connector": "gmail",
         "created_at": "2026-12-01T00:00:00Z", "label": "Gmail account", "status": "active",
         "updated_at": "2026-12-01T00:00:00Z"},
        {"active": True, "alias": "home", "connection_id": "ca_rig_home", "connector": "gmail",
         "created_at": "2026-12-02T00:00:00Z", "label": "Gmail account", "status": "active",
         "updated_at": "2026-12-02T00:00:00Z"},
    ],
    "googledrive": [
        {"active": True, "alias": None, "connection_id": "ca_rig_drive", "connector": "googledrive",
         "created_at": "2026-12-01T00:00:00Z", "label": "Google Drive account", "status": "active",
         "updated_at": "2026-12-01T00:00:00Z"},
    ],
}


def _tool(slug, name, facet):
    return {"categories": ["Mail"], "deprecated": False, "description": name, "facet": facet, "hints": [],
            "name": name, "no_auth": False, "slug": slug}


TOOLS = {
    "gmail": [_tool("GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID", "Fetch message by ID", "read"),
              _tool("GMAIL_SEND_EMAIL", "Send email", "write")],
    "googledrive": [_tool("GOOGLEDRIVE_UPLOAD_FILE", "Upload file", "write")],
}

NAMES = {"gmail": "Gmail", "googledrive": "Google Drive"}

# What the real handler answers for each app: Gmail is on Hermes' read-only list, Drive is not.
READ_TOOLS = {"gmail": ["GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID"], "googledrive": []}

STAGE = """(async () => {
  const gw = await import('/src/store/gateway.ts')
  const client = gw.activeGateway()
  if (!client) return 'no gateway'
  const proto = Object.getPrototypeOf(client)
  window.__rigCheck = %(state)s
  if (!proto.__rigCheckWrapped) {
    const real = proto.request
    proto.request = function (method, params, ...rest) {
      const rig = window.__rigCheck
      const now = Date.now() / 1000
      window.__rigRecords ??= { gmail: { home: { account: 'home', expires_at: now - 86400, last_checked_at: now - 2 * 86400,
        last_status: 'ok', last_success_at: now - 2 * 86400 } } }
      const record = (account, status, success) => ({ account, expires_at: success ? success + 86400 : null,
        last_checked_at: now, last_status: status, last_success_at: success })
      const answers = {
        'connectors.list': () => ({ available: true, connectors: rig.apps.map(connector => ({ connected: true,
          connection_status: 'active', connector, enabled: true, gateway_disabled_tools: [], status_reason: null })) }),
        'connectors.catalog': () => ({ connectors: rig.apps.map(slug => ({ category: 'productivity',
          description: rig.names[slug], logo_url: null, name: rig.names[slug], slug })) }),
        'connectors.accounts': () => ({ accounts: rig.apps.flatMap(slug => rig.accounts[slug]) }),
        'connectors.policy.get': () => ({ effective: { issued_at_ms: 0, mode: 'unrestricted', revision: 'rig', version: 1 },
          layers: [{ body: { mode: 'unrestricted' }, kind: 'member', revision: 'rig' }] }),
        'connectors.tools': () => ({ connector: params.slug, etag: 'rig', fetched_at: now, source: 'network', stale: false,
          toolkit_version: 'rig', tools: rig.tools[params.slug] ?? [] }),
        // Like the real store: per app and account, the last check and the last success, never content.
        'connectors.checks': () => ({ read_tools: rig.readTools[params.slug] ?? [],
          records: Object.values(window.__rigRecords[params.slug] ?? {}) }),
        'connectors.check': () => {
          window.__rigCheckCalls = [...(window.__rigCheckCalls ?? []), params]
          const answer = rig.answer
          const key = params.account ?? ''
          const app = (window.__rigRecords[params.slug] ??= {})
          const success = answer.status === 'ok' ? now : (app[key]?.last_success_at ?? null)
          app[key] = record(key, answer.status, success)
          return { answered_by: answer.answered_by, message: '', status: answer.status, record: app[key] }
        }
      }
      const answer = answers[method]
      if (!answer) return real.call(this, method, params, ...rest)
      return new Promise((resolve, reject) => { try { resolve(answer()) } catch (e) { reject(e) } })
    }
    proto.__rigCheckWrapped = true
  }
  const { queryClient } = await import('/src/lib/query-client.ts')
  const persist = await import('/src/app/capabilities/connectors/data/persist.ts')
  persist.clearPersisted('default')
  queryClient.removeQueries({ predicate: q => q.queryKey[0] === 'connectors' && ['tools', 'checks'].includes(q.queryKey[2]) })
  await queryClient.refetchQueries({ queryKey: ['connectors'], type: 'all' }).catch(() => undefined)
  return 'staged'
})()"""

SHEET = """document.querySelector('[data-slot="connection-sheet"]')"""
CARD = f"""[...({SHEET}?.querySelectorAll('section') ?? [])].find(s => s.querySelector('h3')?.innerText.trim() === 'Access')"""
ACCESS = f"(() => {{ const c = {CARD}; return c ? c.innerText.trim() : null }})()"
CLOSE = f"""{SHEET}?.querySelector('button[aria-label="Close"]')?.click()"""


def _state(answer):
    return json.dumps({"accounts": ACCOUNTS, "answer": answer, "apps": ["gmail", "googledrive"], "names": NAMES,
                       "readTools": READ_TOOLS, "tools": TOOLS})


def _card_button(leg, label: str, timeout: float = 20) -> None:
    finder = (f"[...(({CARD})?.querySelectorAll('button') ?? [])].find(b => b.getBoundingClientRect().width > 0 "
              f"&& (b.innerText || b.getAttribute('aria-label') || '').trim() === {json.dumps(label)})")
    leg.wait_for(f"(() => !!({finder}))()", timeout, f"Access card button {label!r}")
    leg._press(leg._center(finder))
    time.sleep(0.6)


def _type(leg, aria: str, text: str) -> None:
    leg.click(selector=f'input[aria-label="{aria}"]')
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.3)


def _open_app(leg, slug: str, answer) -> None:
    leg.eval(CLOSE)
    time.sleep(0.8)
    leg.record(f"{slug}_stage", leg.eval(STAGE % {"state": _state(answer)}))
    name = NAMES[slug]
    mark = (f"[...document.querySelectorAll('.conn-app-trigger')].find(e => e.innerText.includes({json.dumps(name)}))"
            f"?.setAttribute('data-rig-app', {json.dumps(slug)})")
    row = f'.conn-app-trigger[data-rig-app="{slug}"]'
    leg.wait_for(f"(() => {{ {mark}; return !!document.querySelector('{row}') }})()", 30, f"{name} row")
    leg.click(selector=row)
    leg.wait_for(f"!!{SHEET}", 20, "drawer")
    leg.wait_for(f"""(() => !({SHEET}?.innerText ?? '').includes('Looking for tools'))()""", 30, "tool read")
    time.sleep(1.2)


def _run_check(leg, account: str, field: str, value: str) -> None:
    _card_button(leg, "Test access…")
    _card_button(leg, account)
    _type(leg, "Item field (for example message_id)", field)
    _type(leg, "Item ID", value)
    leg.eval(f"({CARD})?.querySelector('[role=checkbox]')?.click()")
    time.sleep(0.4)
    _card_button(leg, "Run test")
    leg.wait_for(f"(() => !!({CARD})?.querySelector('[data-check-status]'))()", 20, "check result")
    time.sleep(0.8)


class _Screencast:
    """Frames of the leg's page from a second CDP session (the drive session keeps its own socket)."""

    def __init__(self, leg, out: Path):
        sock = leg._ws.socket.getpeername()
        self._ws = connect(f"ws://{sock[0]}:{sock[1]}{leg._ws.request.path}", max_size=128 * 1024 * 1024)
        self._out = out
        out.mkdir(parents=True, exist_ok=True)
        self._stop = threading.Event()
        self._frames: list[tuple[str, float]] = []
        self._ws.send(json.dumps({"id": 1, "method": "Page.startScreencast",
                                  "params": {"format": "jpeg", "quality": 90, "everyNthFrame": 1}}))
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

    def _pump(self):
        n = 0
        while not self._stop.is_set():
            try:
                msg = json.loads(self._ws.recv(timeout=0.5))
            except TimeoutError:
                continue
            except Exception:
                return
            if msg.get("method") != "Page.screencastFrame":
                continue
            params = msg["params"]
            n += 1
            name = f"f{n:05d}.jpg"
            (self._out / name).write_bytes(base64.b64decode(params["data"]))
            self._frames.append((name, params["metadata"].get("timestamp") or time.time()))
            self._ws.send(json.dumps({"id": 10_000 + n, "method": "Page.screencastFrameAck",
                                      "params": {"sessionId": params["sessionId"]}}))

    def stop(self) -> int:
        time.sleep(1.5)
        self._stop.set()
        self._thread.join(timeout=5)
        self._ws.close()
        (self._out / "frames.json").write_text(json.dumps(self._frames))
        return len(self._frames)


def run(leg):
    leg.switch_machine(None)
    leg.goto("/")
    leg.dismiss_first_run()
    leg.click("Connections", timeout=60)

    # Drive: no read-only test, refused before anything is sent.
    _open_app(leg, "googledrive", {"status": "ok", "answered_by": None})
    leg.record("drive_access", leg.eval(ACCESS))
    leg.shot("drive-no-check")

    # Gmail: two signed-in accounts; home's last success is two days old.
    _open_app(leg, "gmail", {"status": "ok", "answered_by": "home"})
    leg.record("gmail_access", leg.eval(ACCESS))
    leg.shot("gmail-access")
    if leg.eval(ACCESS) is None or "Test access" not in (leg.eval(ACCESS) or ""):
        return  # a build without the check: the before leg stops at its drawer
    cast = _Screencast(leg, leg.out_dir / f"{leg.name}-check-flow") if os.environ.get("RIG_VIDEO") else None
    time.sleep(1.0)
    _card_button(leg, "Test access…")
    leg.eval(f"({CARD})?.querySelector('[role=checkbox]')?.click()")
    time.sleep(0.6)
    leg.record("form_run_disabled", leg.eval(
        f"[...(({CARD})?.querySelectorAll('button') ?? [])].find(b => b.innerText.trim() === 'Run test')?.disabled"))
    leg.shot("gmail-form-no-account")
    _card_button(leg, "home")
    _type(leg, "Item field (for example message_id)", "message_id")
    _type(leg, "Item ID", "rig-msg-1")
    time.sleep(0.8)
    _card_button(leg, "Run test")
    leg.wait_for(f"(() => !!({CARD})?.querySelector('[data-check-status]'))()", 20, "check result")
    time.sleep(1.2)
    leg.record("ok_status", leg.eval(f"({CARD})?.querySelector('[data-check-status]')?.dataset.checkStatus"))
    leg.record("ok_request", leg.eval("JSON.stringify(window.__rigCheckCalls?.at(-1) ?? null)"))
    leg.record("ok_access", leg.eval(ACCESS))
    leg.shot("gmail-check-ok")
    _card_button(leg, "Draft a reply as home")
    leg.wait_for("""(async () => { const c = await import('/src/store/composer.ts');
        return c.$composerDraft.get().includes('connector_alias home') })()""", 20, "draft in composer")
    time.sleep(2.0)
    leg.record("draft_text", leg.eval("(async () => (await import('/src/store/composer.ts')).$composerDraft.get())()"))
    leg.shot("draft-unsent")
    if cast:
        leg.record("video_frames", cast.stop())

    # A read another account answered: never counted, never switched.
    leg.click("Connections", timeout=30)
    _open_app(leg, "gmail", {"status": "wrong_account", "answered_by": "work"})
    _run_check(leg, "home", "message_id", "rig-msg-1")
    leg.record("wrong_status", leg.eval(f"({CARD})?.querySelector('[data-check-status]')?.dataset.checkStatus"))
    leg.record("wrong_access", leg.eval(ACCESS))
    leg.shot("gmail-check-wrong-account")

    # A sign-in the provider refused for this account: the missing permission and only its own repair.
    _open_app(leg, "gmail", {"status": "not_signed_in", "answered_by": None})
    _run_check(leg, "work", "message_id", "rig-msg-2")
    leg.record("denied_status", leg.eval(f"({CARD})?.querySelector('[data-check-status]')?.dataset.checkStatus"))
    leg.record("denied_access", leg.eval(ACCESS))
    leg.shot("gmail-check-denied")
