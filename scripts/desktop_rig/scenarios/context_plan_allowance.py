"""The context popover beside the focused route's plan allowance.

Sends one turn on the rig's fake local route, opens the status bar's context meter and shoots the
popover: a local route has no allowance, so no plan section. Then stages a subscription route the
way the gateway's ``model.options`` reports one (a provider row with usage windows), written into
the renderer's model-catalog cache for the focused session only: the rig has no subscription
provider to sign in to. The popover is opened again and shot. Main ignores that row; head draws the
plan section from it::

    just desktop-rig shoot scripts/desktop_rig/scenarios/context_plan_allowance.py \\
        --expect "head.local_section=None" --expect "head.plan_has_section=True"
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
  const { $activeSessionId } = await import('/src/store/session.ts')
  const key = modelOptionsQueryKey($activeGatewayProfile.get(), $activeSessionId.get())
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


def run(leg):
    token = f"r{int(time.time())}"
    leg.goto("/")
    time.sleep(1.5)
    leg.dismiss_first_run()
    leg.assert_redesign_shell(timeout=120)
    leg.eval("""(async () => { const p = await import('/src/store/statusbar-prefs.ts');
        p.setStatusbarItemVisible('context-usage', true);
        (await import('/src/store/portal-status-bar.ts')).setPortalStatusBarOpen(true) })()""")
    leg.wait_for(f"!!{VISIBLE}", 30, "the composer")
    leg.eval(f"{VISIBLE}.focus()")
    leg.cdp("Input.insertText", text=f"Plan the release notes {token}")
    time.sleep(0.4)
    _key(leg, "Enter", "Enter", 13, "\r")
    leg.wait_text(token, 30)
    time.sleep(6)

    _open_popover(leg)
    leg.record("local_popover", leg.dom_text(POPOVER))
    leg.record("local_section", leg.dom_text(SECTION))
    leg.shot("local-route")

    leg.record("staged_key", leg.eval(STAGE))
    time.sleep(0.5)
    _open_popover(leg)
    section = leg.dom_text(SECTION)
    leg.record("plan_popover", leg.dom_text(POPOVER))
    leg.record("plan_section", section)
    leg.record("plan_has_section", section is not None)
    leg.record("plan_section_ok", bool(section) and all(part in section for part in (
        "Plan allowance", "OpenAI Codex", "12% used", "34% used", "A new chat frees context, not allowance.")))
    leg.shot("subscription-route")
    leg.record("rows", json.dumps(leg.eval(f"[...document.querySelectorAll('{SECTION} li')].map(li => li.innerText)")))
