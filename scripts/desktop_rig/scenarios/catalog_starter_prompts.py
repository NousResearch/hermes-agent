"""Plugin catalog "Try asking" starters (choose one on an uninstalled plugin, keep the draft).

Serves both legs the same plugin feed: the published one, with ElevenLabs Music's ``starterPrompts``
taken from this tree's ``plugin-catalog/elevenlabs-music.yaml`` the way ``apps/docs/scripts/extract-plugins.py``
emits them, or the reviewed examples below while the catalog entry does not carry them yet (the
published feed only gains the key once the catalog change deploys). When a ``rig_recorder.py`` sits
beside this file, the take is also recorded as continuous video. Opens its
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
PLUGIN = "elevenlabs-music"
# The card title the Desktop derives from the feed row.
CARD = "Elevenlabs Music"


# The entry's reviewed examples, used while the catalog file has none of its own.
FALLBACK_STARTERS = [
    "Write and generate a 30-second upbeat instrumental for a product demo",
    "Make a short acoustic song from the lyrics I paste next",
    "Split my last song into vocals and accompaniment",
]


def plugin_starters() -> list[str]:
    lines = (ROOT / "plugin-catalog" / f"{PLUGIN}.yaml").read_text(encoding="utf-8-sig").splitlines()
    if "starter_prompts:" not in lines:
        return FALLBACK_STARTERS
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
    for (const row of rows) if (row.name === %s) row.starterPrompts = prompts;
    return new Response(JSON.stringify(rows), { status: 200, headers: { 'content-type': 'application/json' } });
  };
  const { queryClient } = await import('/src/lib/query-client.ts');
  queryClient.removeQueries({ queryKey: ['public-catalog'] });
  return true
})()"""

SESSIONS = """(async () => { const s = await import('/src/store/session.ts');
  return s.$sessions.get().map(r => [r.id, r.message_count]) })()"""

# What the user sees in the main composer (the editor owns its text; no store mirrors it).
DRAFT = """(async () => { const e = [...document.querySelectorAll('[data-slot="composer-rich-input"]')]
  .find(x => x.getBoundingClientRect().width > 0); return e ? e.innerText.trim() : null })()"""


def recorder(leg):
    """A continuous recording of the take when the optional recorder module is present."""
    path = Path(__file__).with_name("rig_recorder.py")
    if not path.exists():
        return None
    import importlib.util

    spec = importlib.util.spec_from_file_location("rig_recorder", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Recorder(leg)


def run(leg):
    video = recorder(leg)
    try:
        steps(leg)
    finally:
        if video:
            leg.record("video_frames", video.stop())


def steps(leg):
    prompts = plugin_starters()
    leg.goto("/")
    leg.dismiss_first_run()
    leg.eval(PATCH_FEED % (json.dumps(prompts), json.dumps(PLUGIN)))
    leg.goto("/capabilities?tab=plugins")
    time.sleep(2)
    # Open the plugin's detail through its own catalog card.
    card = f"[...document.querySelectorAll('button')].find(e => e.getBoundingClientRect().width > 0 && e.innerText.trim() === {json.dumps(CARD)})"
    leg.wait_for(f"!!{card}", 60, f"{CARD} card")
    leg.eval(f"{card}.click()")
    leg.wait_for("document.body.innerText.includes('ELEVENLABS_API_KEY') || document.body.innerText.includes('Reviewed commit')", 30, f"{CARD} detail")
    time.sleep(1.5)
    readiness = leg.eval("document.querySelector('[data-catalog-starters]')?.getAttribute('data-catalog-starters') ?? 'none'")
    count = leg.eval("document.querySelectorAll('[data-starter-prompt]').length")
    leg.record("starter_readiness", readiness)
    leg.record("starter_count", count)
    leg.record("starter_note", leg.dom_text("[data-starter-readiness]"))
    leg.eval("document.querySelector('[data-catalog-starters]')?.scrollIntoView({block: 'center'})")
    time.sleep(0.8)
    leg.shot("plugin-detail")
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
