"""Connections drawer: test a connected app's access as one chosen account, then draft an unsent reply.

The rig home has no Nous identity, so the scenario answers the page's connector reads and the
access-check RPCs (`connectors.checks`, `connectors.check`, `connectors.draft`) at the window's
gateway client, in the generated contract's shapes. The app is Gmail with two signed-in accounts
(`work`, `home`), Google Drive with no single-item read, Linear signed in with an empty tool list,
and Notion with a named (`team`) and an unnamed account. Nothing touches a real account. The check answers carry a
status only, like the real handler; the draft text is a fixed rig string, labelled as staged in the PR.
Every other RPC reaches the leg's real backend. Records, per stage, the Access card text:

    just desktop-rig shoot scripts/desktop_rig/scenarios/connections_access_check.py --run <id> \\
        --expect "<head>.form_run_disabled=True" --expect "<head>.ok_status=ok" --expect "<head>.draft_state=unsent" \\
        --expect "<head>.wrong_item_status=wrong_item" --expect "<head>.blocked_stale_success=False" \\
        --expect "<head>.ambiguous_status=ambiguous_account" --expect "<head>.linear_signed_in_empty=True" \\
        --expect "<head>.history_failed_untested=False"

With ``RIG_VIDEO=1`` in the environment the head leg's flow is also screencast to
``<run>/shots/<leg>-check-flow/`` (JPEG frames + timestamps) for an MP4.
"""

import base64
import json
import os
import threading
import time
from pathlib import Path

from websockets.exceptions import ConnectionClosed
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
    # Signed in, and the tool listing came back empty: neither healthy nor expired.
    "linear": [
        {"active": True, "alias": None, "connection_id": "ca_rig_linear", "connector": "linear",
         "created_at": "2026-12-01T00:00:00Z", "label": "Linear account", "status": "active",
         "updated_at": "2026-12-01T00:00:00Z"},
    ],
    # An unnamed account beside a named one: the gateway reports only names, so it cannot be traced.
    "notion": [
        {"active": False, "alias": "team", "connection_id": "ca_rig_team", "connector": "notion",
         "created_at": "2026-12-01T00:00:00Z", "label": "Notion account", "status": "active",
         "updated_at": "2026-12-01T00:00:00Z"},
        {"active": True, "alias": None, "connection_id": "ca_rig_notion", "connector": "notion",
         "created_at": "2026-12-03T00:00:00Z", "label": "Notion account", "status": "active",
         "updated_at": "2026-12-03T00:00:00Z"},
    ],
}


def _tool(slug, name, facet):
    return {"categories": ["Mail"], "deprecated": False, "description": name, "facet": facet, "hints": [],
            "name": name, "no_auth": False, "slug": slug}


TOOLS = {
    "gmail": [_tool("GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID", "Fetch message by ID", "read"),
              _tool("GMAIL_LIST_MESSAGES", "List messages", "read"),
              _tool("GMAIL_SEND_EMAIL", "Send email", "write")],
    "googledrive": [_tool("GOOGLEDRIVE_UPLOAD_FILE", "Upload file", "write")],
    "linear": [],
    "notion": [_tool("NOTION_RETRIEVE_PAGE", "Retrieve page", "read")],
}

NAMES = {"gmail": "Gmail", "googledrive": "Google Drive", "linear": "Linear", "notion": "Notion"}

# What the real handler answers: Gmail, Linear and Notion each have one single-item read; Drive has none.
ITEM_TOOLS = {"gmail": [{"argument": "message_id", "tool": "GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID"}], "googledrive": [],
              "linear": [{"argument": "issue_id", "tool": "LINEAR_GET_LINEAR_ISSUE"}],
              "notion": [{"argument": "page_id", "tool": "NOTION_RETRIEVE_PAGE"}]}

# Staged, labelled in the PR: the rig has no real mailbox and no real model behind the draft.
DRAFT = "Hi Sam,\n\nThanks for the agenda. Friday at 10 works for me; I will bring the Q4 numbers.\n\nBest,\nAlex"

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
      // home's last success is two days old; ca_rig_old_work is a removed account that was also named "work".
      window.__rigRecords ??= { gmail: {
        ca_rig_home: { account: 'home', connection_id: 'ca_rig_home', expires_at: now - 86400,
          last_checked_at: now - 2 * 86400, last_status: 'ok', last_success_at: now - 2 * 86400 },
        ca_rig_old_work: { account: 'work', connection_id: 'ca_rig_old_work', expires_at: now + 86000,
          last_checked_at: now - 400, last_status: 'ok', last_success_at: now - 400 } } }
      const alias = id => (rig.accounts[params.slug] ?? []).find(a => a.connection_id === id)?.alias ?? null
      const check = answer => {
        window.__rigCheckCalls = [...(window.__rigCheckCalls ?? []), { method, ...params }]
        const app = (window.__rigRecords[params.slug] ??= {})
        const prior = app[params.connection_id]?.last_success_at ?? null
        const success = answer.status === 'ok' ? now : prior
        app[params.connection_id] = { account: alias(params.connection_id), connection_id: params.connection_id,
          expires_at: success ? success + 86400 : null, last_checked_at: now, last_status: answer.status, last_success_at: success }
        return { account: alias(params.connection_id), answered_by: answer.answered_by, message: '', status: answer.status,
          record: app[params.connection_id] }
      }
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
        // Like the real store: per app and connection id, the last check and the last success, never content.
        'connectors.checks': () => {
          if (rig.checksFail) throw new Error('rig: test history unavailable')
          return { item_tools: rig.itemTools[params.slug] ?? [], records: Object.values(window.__rigRecords[params.slug] ?? {}) }
        },
        'connectors.check': () => check(rig.answer),
        'connectors.draft': () => {
          const result = check(rig.draftAnswer ?? rig.answer)
          return { check: result, draft: result.status === 'ok' ? rig.draft : null, draft_failed: false }
        }
      }
      const answer = answers[method]
      if (!answer) return real.call(this, method, params, ...rest)
      return new Promise((resolve, reject) => setTimeout(() => { try { resolve(answer()) } catch (e) { reject(e) } }, 350))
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
STATUS = f"({CARD})?.querySelector('[data-check-status]')?.dataset.checkStatus ?? null"
ITEM = "Item ID (message_id)"


def _state(answer, draft_answer=None, checks_fail=False):
    return json.dumps({"accounts": ACCOUNTS, "answer": answer, "apps": list(NAMES), "checksFail": checks_fail,
                       "draft": DRAFT, "draftAnswer": draft_answer, "itemTools": ITEM_TOOLS, "names": NAMES,
                       "tools": TOOLS})


def _card_button(leg, label: str, timeout: float = 20) -> None:
    finder = (f"[...(({CARD})?.querySelectorAll('button') ?? [])].find(b => b.getBoundingClientRect().width > 0 "
              f"&& (b.innerText || b.getAttribute('aria-label') || '').trim() === {json.dumps(label)})")
    leg.wait_for(f"(() => !!({finder}))()", timeout, f"Access card button {label!r}")
    leg._press(leg._center(finder))
    time.sleep(0.6)


def _type(leg, aria: str, text: str, clear: bool = False) -> None:
    leg.click(selector=f'input[aria-label="{aria}"]')
    if clear:
        leg.eval(f"""document.querySelector('input[aria-label="{aria}"]').select()""")
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.4)


def _consent(leg) -> None:
    leg.eval(f"({CARD})?.querySelector('[role=checkbox]')?.click()")
    time.sleep(0.4)


def _open_app(leg, slug: str, answer, draft_answer=None, checks_fail=False) -> None:
    leg.eval(CLOSE)
    time.sleep(0.8)
    leg.record(f"{slug}_stage", leg.eval(STAGE % {"state": _state(answer, draft_answer, checks_fail)}))
    name = NAMES[slug]
    mark = (f"[...document.querySelectorAll('.conn-app-trigger')].find(e => e.innerText.includes({json.dumps(name)}))"
            f"?.setAttribute('data-rig-app', {json.dumps(slug)})")
    row = f'.conn-app-trigger[data-rig-app="{slug}"]'
    leg.wait_for(f"(() => {{ {mark}; return !!document.querySelector('{row}') }})()", 30, f"{name} row")
    leg.click(selector=row)
    leg.wait_for(f"!!{SHEET}", 20, "drawer")
    leg.wait_for(f"""(() => !({SHEET}?.innerText ?? '').includes('Looking for tools'))()""", 30, "tool read")
    time.sleep(1.2)


def _run_check(leg, account: str, item: str, field: str = ITEM) -> None:
    _card_button(leg, "Test access…")
    _card_button(leg, account)
    _type(leg, field, item)
    _consent(leg)
    _card_button(leg, "Run test")
    leg.wait_for(f"(() => !!({STATUS}))()", 20, "check result")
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
            except (ConnectionClosed, OSError):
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
        (self._out / "frames.json").write_text(json.dumps(self._frames), encoding="utf-8")
        return len(self._frames)


def _check_and_draft(leg) -> None:
    """The head flow: pick home, name one item, consent, read, edit (result drops), read again, draft."""
    _card_button(leg, "Test access…")
    _consent(leg)
    leg.record("form_run_disabled", leg.eval(
        f"[...(({CARD})?.querySelectorAll('button') ?? [])].find(b => b.innerText.trim() === 'Run test')?.disabled"))
    leg.shot("gmail-form-no-account")
    _card_button(leg, "home")
    _type(leg, ITEM, "rig-msg-1")
    leg.record("consent_after_edit", leg.eval(f"({CARD})?.querySelector('[role=checkbox]')?.getAttribute('aria-checked')"))
    _consent(leg)
    _card_button(leg, "Run test")
    leg.wait_for(f"(() => !!({STATUS}))()", 20, "check result")
    time.sleep(1.0)
    leg.record("ok_status", leg.eval(STATUS))
    leg.record("ok_request", leg.eval("JSON.stringify(window.__rigCheckCalls?.at(-1) ?? null)"))
    leg.record("ok_access", leg.eval(ACCESS))
    leg.shot("gmail-check-ok")

    # Editing the item drops the result: a draft can only come from the item that was read.
    _type(leg, ITEM, "rig-msg-9", clear=True)
    time.sleep(0.6)
    leg.record("edited_status", leg.eval(STATUS))
    leg.shot("gmail-check-edited")
    _type(leg, ITEM, "rig-msg-1", clear=True)
    _consent(leg)
    _card_button(leg, "Run test")
    leg.wait_for(f"(() => !!({STATUS}))()", 20, "check result again")
    time.sleep(0.8)

    _card_button(leg, "Draft a reply as home")
    leg.wait_for(f"(() => !!({CARD})?.querySelector('[data-draft]'))()", 20, "draft")
    time.sleep(1.2)
    leg.record("draft_state", leg.eval(f"({CARD})?.querySelector('[data-draft]')?.dataset.draft"))
    leg.record("draft_request", leg.eval("JSON.stringify(window.__rigCheckCalls?.at(-1) ?? null)"))
    leg.record("draft_text", leg.eval(f"({CARD})?.querySelector('[data-draft] textarea')?.value ?? null"))
    leg.record("draft_send_buttons", leg.eval(
        f"[...(({CARD})?.querySelectorAll('button') ?? [])].filter(b => /^Send/.test(b.innerText.trim())).length"))
    leg.record("draft_access", leg.eval(ACCESS))
    leg.shot("gmail-draft-unsent")


def _signed_in_empty(leg, shot: str) -> None:
    _open_app(leg, "linear", {"status": "ok", "answered_by": None})
    access = leg.eval(ACCESS) or ""
    leg.record("linear_access", access)
    leg.record("linear_signed_in_empty", "Signed in" in access and "No tools found" in access
               and "Connected" not in access and "sign in again" not in access)
    leg.shot(shot)


def run(leg):
    leg.switch_machine(None)
    leg.goto("/")
    leg.dismiss_first_run()
    leg.click("Connections", timeout=60)

    # Drive: no single-item read, refused before anything is sent.
    _open_app(leg, "googledrive", {"status": "ok", "answered_by": None})
    leg.record("drive_access", leg.eval(ACCESS))
    leg.shot("drive-no-check")

    # Linear: a valid sign-in whose tool listing came back empty. Never expired, never healthy.
    _signed_in_empty(leg, "linear-signed-in-no-tools")

    # Gmail: two signed-in accounts; home's last success is two days old, and a removed account
    # that was also called "work" left a fresh success that the current work account must not inherit.
    _open_app(leg, "gmail", {"status": "ok", "answered_by": "home"})
    leg.record("gmail_access", leg.eval(ACCESS))
    leg.record("work_line", leg.eval(f"({CARD})?.querySelector('[data-check-account=\"ca_rig_work\"]')?.innerText ?? null"))
    leg.shot("gmail-access")
    if leg.eval(ACCESS) is None or "Test access" not in (leg.eval(ACCESS) or ""):
        return  # a build without the check: the before leg stops at its drawer
    cast = _Screencast(leg, leg.out_dir / f"{leg.name}-check-flow") if os.environ.get("RIG_VIDEO") else None
    time.sleep(1.0)
    _check_and_draft(leg)

    # A read another account answered: never counted, never switched, no draft offered.
    leg.click("Connections", timeout=30)
    _open_app(leg, "gmail", {"status": "wrong_account", "answered_by": "work"})
    _run_check(leg, "home", "rig-msg-1")
    leg.record("wrong_status", leg.eval(STATUS))
    leg.record("wrong_access", leg.eval(ACCESS))
    leg.shot("gmail-check-wrong-account")

    # A read that returned no item proves nothing.
    _open_app(leg, "gmail", {"status": "empty", "answered_by": "work"})
    _run_check(leg, "work", "rig-msg-2")
    leg.record("empty_status", leg.eval(STATUS))
    leg.shot("gmail-check-empty")

    # An answer about another message proves nothing about the one named.
    _open_app(leg, "gmail", {"status": "wrong_item", "answered_by": "home"})
    _run_check(leg, "home", "rig-msg-3")
    leg.record("wrong_item_status", leg.eval(STATUS))
    leg.shot("gmail-check-wrong-item")

    # The check worked, but the account lost its sign-in before the draft: no draft, no other account,
    # and the newer failure replaces the earlier success line.
    _open_app(leg, "gmail", {"status": "ok", "answered_by": "home"}, {"status": "not_signed_in", "answered_by": None})
    _run_check(leg, "home", "rig-msg-1")
    _card_button(leg, "Draft a reply as home")
    leg.wait_for(f"(() => !!({CARD})?.querySelector('[data-draft]'))()", 20, "draft blocked")
    time.sleep(1.0)
    leg.record("blocked_state", leg.eval(f"({CARD})?.querySelector('[data-draft]')?.dataset.draft"))
    blocked = leg.eval(ACCESS) or ""
    leg.record("blocked_access", blocked)
    leg.record("blocked_stale_success", "home read the item." in blocked)
    leg.shot("gmail-draft-blocked")

    # Notion: the unnamed account beside "team" is refused before anything is read.
    _open_app(leg, "notion", {"status": "ambiguous_account", "answered_by": None})
    _run_check(leg, "Notion account", "59833787-2cf9-4fdf-8782-e53db20768a5", "Item ID (page_id)")
    leg.record("ambiguous_status", leg.eval(STATUS))
    leg.record("ambiguous_access", leg.eval(ACCESS))
    leg.shot("notion-check-ambiguous")

    # The test history failed to load: no account is shown as untested, and a retry is offered.
    _open_app(leg, "gmail", {"status": "ok", "answered_by": "home"}, checks_fail=True)
    leg.wait_for(f"(() => !!({CARD})?.querySelector('[data-check-history=\"failed\"]'))()", 30, "history failed")
    time.sleep(0.8)
    history = leg.eval(ACCESS) or ""
    leg.record("history_failed_access", history)
    leg.record("history_failed_untested", "not tested yet" in history)
    leg.shot("gmail-history-failed")

    # And the signed-in, empty-listing state on this head, in the recording.
    _signed_in_empty(leg, "linear-signed-in-no-tools-flow")
    if cast:
        leg.record("video_frames", cast.stop())
