"""Try asking starters on a turned-off connector, and declining a plugin install after a starter.

1. Seeds a local MCP server named ``github`` that is turned off (``enabled: false``; its command is
   never run), opens its dialog on the Connectors page and records the starter section's state and
   note before anything is chosen. Chooses the starter and records the new chat's draft, that
   nothing was sent, every install/enable/connect/send RPC the click caused, and that the server is
   still off afterwards.
2. Opens ElevenLabs Music (not installed on the rig home) in the plugin catalog with its reviewed
   starters staged into the feed, chooses one, then presses Install and declines the consent
   dialog. Records that no install ran and the drafted chat still holds the sentence.

    just desktop-rig shoot scripts/desktop_rig/scenarios/capability_starters.py \\
        --expect "head.connector_readiness=blocked" --expect "head.connector_draft_matches=True" \\
        --expect "head.connector_sent=0" --expect "head.connector_rpcs=none" \\
        --expect "head.connector_still_off=True"

When a ``rig_recorder.py`` sits beside this file, the take is also recorded as continuous video.
"""

import json
import time
from pathlib import Path

SERVER = "github"
PLUGIN = "elevenlabs-music"
CARD = "Elevenlabs Music"
PLUGIN_STARTERS = [
    "Write and generate a 30-second upbeat instrumental for a product demo",
    "Make a short acoustic song from the lyrics I paste next",
    "Split my last song into vocals and accompaniment",
]

SEED_SERVER = """(async () => { const m = await import('/src/api/mcp.ts');
  await m.saveMcpServers({ __SERVER__: { command: 'false', enabled: false } }); return true })()""".replace(
    "__SERVER__", json.dumps(SERVER))

SERVER_ENABLED = """(async () => { const r = await window.hermesDesktop.api({ path: '/api/mcp/servers' });
  const rows = r?.servers ?? r; const row = Array.isArray(rows) ? rows.find(s => s.name === __SERVER__) : rows?.[__SERVER__];
  return row ? row.enabled !== false : null })()""".replace("__SERVER__", json.dumps(SERVER))

SESSIONS = """(async () => { const s = await import('/src/store/session.ts');
  return s.$sessions.get().map(r => [r.id, r.message_count]) })()"""

DRAFT = """(async () => { const e = [...document.querySelectorAll('[data-slot="composer-rich-input"]')]
  .find(x => x.getBoundingClientRect().width > 0); return e ? e.innerText.trim() : null })()"""

TRACK_RPCS = """(() => { window.__starterRpcs = []; if (!window.__starterSend) { window.__starterSend = WebSocket.prototype.send;
  WebSocket.prototype.send = function (data) { const m = String(data).match(/"method":"([^"]+)"/);
    if (m && window.__starterRpcs) window.__starterRpcs.push(m[1]); return window.__starterSend.call(this, data) } }
  const api = window.hermesDesktop.api; if (!window.__starterApi) { window.__starterApi = api;
    window.hermesDesktop.api = (req) => { window.__starterRpcs.push(`${req.method || 'GET'} ${req.path}`); return api(req) } }
  return true })()"""

RISKY = ("install", "enable", "connect", "auth", "prompt.submit", "send", "PUT ", "POST ")

PATCH_FEED = """(async () => {
  const prompts = __PROMPTS__; const real = window.__starterRealFetch || window.fetch.bind(window);
  window.__starterRealFetch = real;
  window.fetch = async (input, init) => { const url = typeof input === 'string' ? input : input.url;
    const res = await real(input, init); if (!String(url).endsWith('/docs/api/plugins.json')) return res;
    const rows = await res.json(); for (const row of rows) if (row.name === __PLUGIN__) row.starterPrompts = prompts;
    return new Response(JSON.stringify(rows), { status: 200, headers: { 'content-type': 'application/json' } }) };
  const { queryClient } = await import('/src/lib/query-client.ts');
  queryClient.removeQueries({ queryKey: ['public-catalog'] }); return true })()""".replace(
    "__PROMPTS__", json.dumps(PLUGIN_STARTERS)).replace("__PLUGIN__", json.dumps(PLUGIN))


def recorder(leg):
    path = Path(__file__).with_name("rig_recorder.py")
    if not path.exists():
        return None
    import importlib.util

    spec = importlib.util.spec_from_file_location("rig_recorder", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Recorder(leg)


def run(leg):
    video = recorder(leg)
    try:
        connector(leg)
        skill(leg)
        plugin_decline(leg)
    finally:
        if video:
            leg.record("video_frames", video.stop())


def risky(leg) -> str:
    rpcs = leg.eval("window.__starterRpcs || []") or []
    return ",".join(m for m in rpcs if any(k in m for k in RISKY)) or "none"


def choose_starter(leg, prefix: str, expected: str):
    known = {sid for sid, _ in leg.eval(SESSIONS)}
    leg.eval(TRACK_RPCS)
    leg.eval("document.querySelector('[data-starter-prompt]').click()")
    try:
        leg.wait_for(f"{DRAFT}.then(d => d === {json.dumps(expected)})", 20, "the staged draft")
    except TimeoutError as exc:  # keep the readback: a missing draft is the finding
        leg.record(f"{prefix}_draft_error", str(exc)[:200])
    time.sleep(2.0)
    leg.record(f"{prefix}_draft_matches", leg.eval(f"{DRAFT}.then(d => d === {json.dumps(expected)})"))
    leg.record(f"{prefix}_sent", sum(n for sid, n in leg.eval(SESSIONS) if sid not in known))
    leg.record(f"{prefix}_rpcs", risky(leg))


def connector(leg):
    leg.goto("/")
    leg.dismiss_first_run()
    leg.eval(SEED_SERVER)
    leg.goto("/connections?tab=connectors")
    # The app's row on the Connections page (its card in the classic page), opened by its own control.
    sel = (
        "([...document.querySelectorAll('[data-connector=\"github\"] button')][0] || "
        "[...document.querySelectorAll('button, [role=button]')].find(e => e.getBoundingClientRect().width > 0 && "
        "/^GitHub\\b/.test(e.innerText.trim())))"
    )
    leg.wait_for(f"!!{sel}", 60, "the github connector")
    time.sleep(1.0)
    leg.eval(f"{sel}.click()")
    leg.wait_for("!!document.querySelector('[data-slot=\"connection-sheet\"], [role=dialog]')", 20, "the connector sheet")
    time.sleep(2.0)
    readiness = leg.eval("document.querySelector('[data-catalog-starters]')?.getAttribute('data-catalog-starters') ?? 'none'")
    leg.record("connector_readiness", readiness)
    leg.record("connector_note", leg.eval("document.querySelector('[data-starter-readiness]')?.textContent ?? ''"))
    leg.record("connector_header_status", leg.eval(
        "document.querySelector('[data-slot=\"connection-sheet\"] .status-label')?.textContent.trim() ?? ''"))
    leg.eval("document.querySelector('[data-connector-starters]')?.scrollIntoView({block: 'center'})")
    time.sleep(0.8)
    leg.shot("connector-dialog")
    if readiness == "none":
        return
    prompt = leg.eval("document.querySelector('[data-starter-prompt]')?.innerText.trim()")
    choose_starter(leg, "connector", prompt)
    leg.record("connector_draft_notice", leg.eval(
        "document.querySelector('[data-slot=\"composer-starter-disabled\"]')?.innerText.trim() ?? ''"))
    leg.record("connector_still_off", leg.eval(SERVER_ENABLED) is False)
    leg.shot("connector-drafted")


def plugin_decline(leg):
    leg.eval(PATCH_FEED)
    leg.goto("/capabilities?tab=plugins")
    time.sleep(2)
    set_search(leg, "")
    card = f"[...document.querySelectorAll('button')].find(e => e.getBoundingClientRect().width > 0 && e.innerText.trim() === {json.dumps(CARD)})"
    leg.wait_for(f"!!{card}", 60, f"{CARD} card")
    leg.eval(f"{card}.click()")
    leg.wait_for("!!document.querySelector('[data-starter-prompt]') || document.body.innerText.includes('Reviewed commit')", 30, "plugin detail")
    time.sleep(1.5)
    if not leg.eval("!!document.querySelector('[data-starter-prompt]')"):
        leg.record("plugin_readiness", "none")
        return
    leg.record("plugin_readiness", leg.eval("document.querySelector('[data-catalog-starters]').getAttribute('data-catalog-starters')"))
    choose_starter(leg, "plugin", PLUGIN_STARTERS[0])
    # Back to the same plugin's page, press the Install inside it, and decline that plugin's consent.
    leg.eval(TRACK_RPCS)
    leg.goto("/capabilities?tab=plugins")
    leg.wait_for(f"!!{card}", 60, f"{CARD} card again")
    leg.eval(f"{card}.click()")
    leg.wait_for("!!document.querySelector('[data-starter-prompt]')", 30, f"{CARD} detail again")
    time.sleep(1.0)
    detail = "(document.querySelector('[data-catalog-starters]').closest('[role=dialog]') || document)"
    leg.record("plugin_detail_has_starters", leg.eval(f"{detail}.querySelectorAll('[data-starter-prompt]').length"))
    install = f"[...{detail}.querySelectorAll('button')].find(b => b.getBoundingClientRect().width > 0 && /^install$/i.test(b.innerText.trim()))"
    if not leg.eval(f"!!{install}"):
        leg.record("plugin_decline", "no install button in the plugin's own page")
        return
    leg.eval(f"{install}.click()")
    # The consent is the dialog offering Cancel beside Install (the plugin page itself offers neither).
    consent = ("[...document.querySelectorAll('[role=dialog]')].find(d => "
               "[...d.querySelectorAll('button')].some(b => /^cancel$/i.test(b.innerText.trim())))")
    leg.wait_for(f"!!{consent}", 20, "the install consent")
    time.sleep(1.0)
    title = leg.eval(f"{consent}.querySelector('h2')?.innerText.trim() ?? ''")
    leg.record("plugin_consent_title", title)
    leg.record("plugin_consent_matches", title == PLUGIN)
    leg.shot("plugin-consent")
    cancel = f"[...{consent}.querySelectorAll('button')].find(b => b.getBoundingClientRect().width > 0 && /^cancel$/i.test(b.innerText.trim()))"
    if title != PLUGIN or not leg.eval(f"!!{cancel}"):
        leg.eval("document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true}))")
        leg.record("plugin_decline", "consent did not name the starter's plugin")
        return
    leg.eval(f"{cancel}.click()")
    time.sleep(2.0)
    leg.record("plugin_decline", "declined")
    leg.record("plugin_decline_rpcs", risky(leg))
    leg.record("plugin_installed_after", leg.eval(
        "(async () => { const r = await window.__starterApi({ path: '/api/plugins' }).catch(() => null);"
        " return JSON.stringify(r ?? '').includes(" + json.dumps(PLUGIN) + ") })()"))
    leg.goto("/")
    time.sleep(2.0)
    leg.record("plugin_draft_after_decline", leg.eval(f"{DRAFT}.then(d => d === {json.dumps(PLUGIN_STARTERS[0])})"))
    leg.shot("plugin-draft-kept")


SKILL = "arxiv"

SEARCH = "[...document.querySelectorAll('main input, input[type=search], input')].find(i => i.getBoundingClientRect().width > 0 && i.type !== 'checkbox')"


def set_search(leg, value: str) -> None:
    """Type into the market's search box the way a user's keystrokes land (React reads `input`)."""
    if leg.eval(f"!!{SEARCH}"):
        leg.eval(f"(() => {{ const i = {SEARCH}; const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;"
                 f" set.call(i, {json.dumps(value)}); i.dispatchEvent(new Event('input', {{bubbles: true}})); return true }})()")
        time.sleep(1.5)


def skill(leg):
    leg.goto("/capabilities?tab=skills")
    time.sleep(2.5)
    set_search(leg, SKILL)
    # A card's first line is its title ("Arxiv"); the rest is its description.
    card = (f"[...document.querySelectorAll('button, [role=button]')].find(e => e.getBoundingClientRect().width > 0 && "
            f"e.innerText.trim().split('\\n')[0].trim().toLowerCase() === {json.dumps(SKILL)})")
    leg.wait_for(f"!!{card}", 40, "the arxiv skill card")
    leg.eval(f"{card}.click()")
    time.sleep(2.0)
    readiness = leg.eval("document.querySelector('[data-catalog-starters]')?.getAttribute('data-catalog-starters') ?? 'none'")
    leg.record("skill_readiness", readiness)
    leg.eval("document.querySelector('[data-catalog-starters]')?.scrollIntoView({block: 'center'})")
    time.sleep(0.8)
    leg.shot("skill-detail")
    if readiness == "none":
        leg.eval("document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true}))")
        set_search(leg, "")
        return
    prompt = leg.eval("document.querySelector('[data-starter-prompt]')?.innerText.trim()")
    choose_starter(leg, "skill", prompt)
    leg.shot("skill-drafted")
    leg.goto("/capabilities?tab=skills")
    time.sleep(1.5)
    set_search(leg, "")
