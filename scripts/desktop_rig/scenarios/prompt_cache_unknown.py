"""The prompt-cache pill on a route with no known cache window (the rig's default loopback endpoint: a local
server, warm until evicted, so no countdown) after a reply that reported its cache and one that named no cache
counter at all. Records whether a pill shows, whether it opens a menu, and the drilldown's text:

    just desktop-rig shoot scripts/desktop_rig/scenarios/prompt_cache_unknown.py \\
        --expect "head.menu=True" --expect "head.pill=Cache"
"""

import time
from pathlib import Path

from scripts.desktop_rig.shoot import load_scenario

_miss = load_scenario(Path(__file__).with_name("prompt_cache_miss.py"))
DONE_COUNT, MENU, PILL, VISIBLE, _key, _open, _send = (
    _miss.DONE_COUNT, _miss.MENU, _miss.PILL, _miss.VISIBLE, _miss._key, _miss._open, _miss._send)


def run(leg):
    _key(leg, "Escape", "Escape", 27)
    leg.goto("/")
    time.sleep(1.5)
    leg.dismiss_first_run()
    leg.wait_for(f"!!{VISIBLE}", 60, "the composer")
    token, done = f"r{int(time.time())}", int(leg.eval(DONE_COUNT))
    _send(leg, f"{token} write the prefix [cache:0/9000]", done + 1)
    _send(leg, f"{token} a reply with no cache counter", done + 2)
    time.sleep(1.0)
    pill = leg.eval(f"(() => {{ const p = {PILL}; return p ? p.innerText.trim() : null }})()")
    leg.record("pill", pill)
    leg.shot("statusbar")
    if pill is None:
        leg.record("menu", False)
        return
    _open(leg)
    menu = leg.eval(f"(() => {{ const m = {MENU}; return m ? m.innerText : null }})()")
    leg.record("menu", menu is not None)
    leg.record("menu_text", menu)
    time.sleep(1.0)
    leg.shot("drilldown")
    _key(leg, "Escape", "Escape", 27)
