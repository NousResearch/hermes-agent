r"""The context popover beside the focused route's plan allowance.

On clean legs send two local fake turns, tile the first chat beside the second and stage a
subscription catalog only for the primary chat. Click left, right, left. The visible chat IDs
and order must stay fixed while the active row follows focus. Main ignores the staged windows;
head must show them only on the primary pane. No real provider or sign-in is involved::

    just desktop-rig shoot scripts/desktop_rig/scenarios/context_plan_allowance.py \
        --expect "head.local_section=None" --expect "head.plan_section_ok=True" \
        --expect "head.focus_ok=True" --expect "head.plan_restored=True"
"""

import json
import time

EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
POPOVER = '[data-slot="context-usage-panel"]'
SECTION = '[data-slot="context-allowance"]'

# The staged route, in the exact shape ``hermes_cli/inventory.py::_apply_usage`` puts on a
# single-account provider row (``usage.windows``: label, used_percent, ISO resets_at).
STAGE = """(async () => {
  const { queryClient } = await import('/src/lib/query-client.ts')
  const { modelOptionsQueryKey } = await import('/src/lib/model-options.ts')
  const { $activeGatewayProfile } = await import('/src/store/profile.ts')
  const { $activeSessionId, $connection } = await import('/src/store/session.ts')
  const key = modelOptionsQueryKey($activeGatewayProfile.get(), $activeSessionId.get(), $connection.get()?.connectionId)
  const now = Date.now()
  const prior = queryClient.getQueryData(key)
  queryClient.setQueryData(key, {
    ...(prior || {}),
    provider: 'openai-codex',
    providers: [
      ...((prior && prior.providers) || []).filter(row => row.slug !== 'openai-codex'),
      { authenticated: true, name: 'OpenAI Codex', slug: 'openai-codex', usage: { windows: [
        { label: '5-hour session', resets_at: new Date(now + 3 * 3600e3 + 120e3).toISOString(), used_percent: 12 },
        { label: 'Weekly', resets_at: new Date(now + 4 * 86400e3 + 3600e3).toISOString(), used_percent: 34 }
      ] } }
    ]
  })
  return JSON.stringify(key)
})()"""


def _key(leg, key, code, vk, text=None):
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=code, windowsVirtualKeyCode=vk,
                **({"text": text} if text and kind == "keyDown" else {}))
    time.sleep(0.3)


def _meter(leg):
    """The status bar's context meter button (its label is the `used / max` token readout)."""
    return """[...document.querySelectorAll('button[aria-haspopup="menu"]')]
        .find(b => /\\d\\s*\\/\\s*\\d|…/.test(b.innerText) && b.getBoundingClientRect().bottom > innerHeight - 60)"""


def _open_popover(leg):
    _key(leg, "Escape", "Escape", 27)
    leg.wait_for(f"!!({_meter(leg)})", 30, "the context meter")
    leg.eval(f"({_meter(leg)}).click()")
    leg.wait_for(f"!!document.querySelector('{POPOVER}')", 15, "the context popover")
    time.sleep(1.0)


CHAT_IDS = "(async () => (await import('/src/store/session.ts')).$sessions.get().map(row => row.id))()"
FOCUS = """(async () => {
  const { $sessions } = await import('/src/store/session.ts')
  const { $focusedStoredSessionId } = await import('/src/store/session-focus.ts')
  const rows = $sessions.get()
  const visible = [...document.querySelectorAll('.portal-session-open')].filter(el => el.offsetWidth)
  const ids = visible.map(el => rows.find(row => row.preview === el.innerText)?.id)
  return { focused: $focusedStoredSessionId.get(), ids,
    selected: ids.filter((id, i) => visible[i].ariaCurrent === 'page') }
})()"""


def _send_chat(leg, title):
    before = leg.eval(CHAT_IDS)
    leg.eval("document.querySelector('.portal-new-session-main').click()")
    leg.wait_for(f"!!{VISIBLE}", 30, "the composer")
    leg.eval(f"{VISIBLE}.focus()")
    leg.cdp("Input.insertText", text=title)
    time.sleep(0.4)
    _key(leg, "Enter", "Enter", 13, "\r")
    created = leg.wait_for(
        f"(async () => (await {CHAT_IDS}).find(id => !{json.dumps(before)}.includes(id)))()",
        30, "the new session")
    leg.wait_for("(async () => !(await import('/src/store/session.ts')).$busy.get())()", 30, "turn complete")
    return created


def _focus(leg, index, name):
    _key(leg, "Escape", "Escape", 27)
    point = leg.eval(f"""(() => {{
      const rect = [...document.querySelectorAll('{EDITOR}')].filter(el => el.offsetWidth)
        .map(el => el.getBoundingClientRect()).sort((a, b) => a.x - b.x)[{index}]
      return {{ x: rect.x + 20, y: rect.y + rect.height / 2 }}
    }})()""")
    for event in ("mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=event, button="left", clickCount=1, **point)
    _open_popover(leg)
    state = leg.eval(FOCUS)
    leg.record(name, state)
    leg.shot(name)
    return state


def run(leg):
    leg.goto("/")
    leg.dismiss_first_run()
    leg.assert_redesign_shell(timeout=120)
    leg.eval("""(async () => { const p = await import('/src/store/statusbar-prefs.ts');
        p.setStatusbarItemVisible('context-usage', true);
        (await import('/src/store/portal-status-bar.ts')).setPortalStatusBarOpen(true) })()""")
    local = _send_chat(leg, "Local notes")
    primary = _send_chat(leg, "Plan the release")
    leg.record("session_ids", [primary, local])
    leg.record("staged_key", leg.eval(STAGE))
    leg.eval(f"""(async () => (await import('/src/store/session-states.ts'))
      .openSessionTile({json.dumps(local)}, 'right', 'workspace'))()""")
    leg.wait_for(f"[...document.querySelectorAll('{EDITOR}')].filter(el => el.offsetWidth).length === 2",
                 30, "both composers")

    left = _focus(leg, 0, "focus-plan-pane")
    section = leg.dom_text(SECTION)
    leg.record("plan_popover", leg.dom_text(POPOVER))
    leg.record("plan_section", section)
    leg.record("plan_has_section", section is not None)
    leg.record("plan_section_ok", bool(section) and all(part in section for part in (
        "Plan allowance", "OpenAI Codex", "12% used", "34% used", "A new chat frees context, not allowance.")))
    leg.record("rows", json.dumps(leg.eval(f"[...document.querySelectorAll('{SECTION} li')].map(li => li.innerText)")))
    right = _focus(leg, 1, "focus-local-pane")
    leg.record("local_popover", leg.dom_text(POPOVER))
    leg.record("local_section", leg.dom_text(SECTION))
    back = _focus(leg, 0, "return-plan-pane")
    restored = leg.dom_text(SECTION) or ""
    # Reset countdowns can cross a minute boundary between shots.
    leg.record("plan_restored", all(part in restored for part in ("OpenAI Codex", "12% used", "34% used")))
    leg.record("focus_ok", all(state["ids"] == [primary, local] and state["focused"] == expected
                               and state["selected"] == [expected]
                               for state, expected in ((left, primary), (right, local), (back, primary))))
