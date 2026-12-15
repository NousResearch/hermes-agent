"""Plugin catalog "Try asking" starters (choose one on an uninstalled plugin, keep the draft).

Serves both legs the same plugin feed: the published one, with Meshy's ``starterPrompts`` taken
from this tree's ``plugin-catalog/meshy.yaml`` the way ``apps/docs/scripts/extract-plugins.py``
emits them (the published feed only gains the key once the catalog change deploys). Opens Meshy's
catalog detail (not installed on the seeded home), records whether starters show, then chooses the
first one and records the new chat's composer draft and that nothing was sent:

    just desktop-rig shoot scripts/desktop_rig/scenarios/catalog_starter_prompts.py \\
        --expect "head.starter_readiness=uninstalled" --expect "head.starter_count=3" \\
        --expect "head.draft_matches=True" --expect "head.sent_messages=0"
"""

import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def meshy_starters() -> list[str]:
    lines = (ROOT / "plugin-catalog" / "meshy.yaml").read_text(encoding="utf-8-sig").splitlines()
    start = lines.index("starter_prompts:") + 1
    out = []
    for line in lines[start:]:
        if not line.startswith("  - "):
            break
        out.append(line[4:].strip().strip('"'))
    return out


PATCH_FEED = """(async () => {
  const prompts = %s;
  const real = window.__starterRealFetch || window.fetch.bind(window);
  window.__starterRealFetch = real;
  window.fetch = async (input, init) => {
    const url = typeof input === 'string' ? input : input.url;
    const res = await real(input, init);
    if (!String(url).endsWith('/docs/api/plugins.json')) return res;
    const rows = await res.json();
    for (const row of rows) if (row.name === 'meshy') row.starterPrompts = prompts;
    return new Response(JSON.stringify(rows), { status: 200, headers: { 'content-type': 'application/json' } });
  };
  const { queryClient } = await import('/src/lib/query-client.ts');
  queryClient.removeQueries({ queryKey: ['public-catalog'] });
  return true
})()"""

SESSIONS = """(async () => { const s = await import('/src/store/session.ts');
  return s.$sessions.get().map(r => [r.id, r.message_count]) })()"""

DRAFT = """(async () => { const c = await import('/src/store/composer.ts'); return c.$composerDraft.get() })()"""


def run(leg):
    prompts = meshy_starters()
    leg.goto("/")
    leg.dismiss_first_run()
    leg.eval(PATCH_FEED % json.dumps(prompts))
    leg.goto("/capabilities?tab=plugins")
    time.sleep(2)
    # Browse the catalog and open Meshy's detail through its own card.
    for label in ("Browse", "Discover", "Catalog"):
        if leg.eval(f"[...document.querySelectorAll('button,[role=tab]')].some(e => e.innerText.trim() === {json.dumps(label)} && e.getBoundingClientRect().width > 0)"):
            leg.click(label)
            break
    time.sleep(2)
    leg.eval("""(() => { const i = [...document.querySelectorAll('input')].find(e => e.getBoundingClientRect().width > 0
        && /search/i.test((e.getAttribute('placeholder') || '') + (e.getAttribute('aria-label') || ''))); if (i) i.focus(); return !!i })()""")
    leg.cdp("Input.insertText", text="meshy")
    time.sleep(2)
    leg.wait_for("""[...document.querySelectorAll('button,[role=button],a')].some(e => e.getBoundingClientRect().width > 0
        && /^Meshy\\b/.test(e.innerText.trim()))""", 60, "Meshy card")
    leg.eval("""(() => { const b = [...document.querySelectorAll('button,[role=button],a')].find(e => e.getBoundingClientRect().width > 0
        && /^Meshy\\b/.test(e.innerText.trim())); b.click(); return true })()""")
    leg.wait_for("document.body.innerText.includes('Reviewed commit') || document.body.innerText.includes('MESHY_API_KEY')", 30, "Meshy detail")
    time.sleep(1.5)
    readiness = leg.eval("document.querySelector('[data-catalog-starters]')?.getAttribute('data-catalog-starters') ?? 'none'")
    count = leg.eval("document.querySelectorAll('[data-starter-prompt]').length")
    leg.record("starter_readiness", readiness)
    leg.record("starter_count", count)
    leg.record("starter_note", leg.dom_text("[data-starter-readiness]"))
    leg.eval("document.querySelector('[data-catalog-starters]')?.scrollIntoView({block: 'center'})")
    time.sleep(0.8)
    leg.shot("meshy-detail")
    if not count:
        return
    known = {sid for sid, _ in leg.eval(SESSIONS)}
    # Every gateway RPC the click causes, to show it installs, enables and sends nothing.
    leg.eval("""(() => { window.__starterRpcs = []; const send = WebSocket.prototype.send;
        WebSocket.prototype.send = function (data) { const m = String(data).match(/"method":"([^"]+)"/);
          if (m) window.__starterRpcs.push(m[1]); return send.call(this, data) }; return true })()""")
    leg.eval("document.querySelector('[data-starter-prompt]').click()")
    leg.wait_for(f"{DRAFT}.then(d => d === {json.dumps(prompts[0])})", 20, "the staged draft")
    time.sleep(2.5)
    leg.record("draft_matches", leg.eval(f"{DRAFT}.then(d => d === {json.dumps(prompts[0])})"))
    leg.record("route", leg.eval("location.hash"))
    sent = sum(n for sid, n in leg.eval(SESSIONS) if sid not in known)
    leg.record("sent_messages", sent)
    rpcs = leg.eval("window.__starterRpcs || []")
    leg.record("install_or_send_rpcs", ",".join(m for m in rpcs if any(k in m for k in ("install", "enable", "prompt.submit", "send"))) or "none")
    leg.shot("starter-drafted")
