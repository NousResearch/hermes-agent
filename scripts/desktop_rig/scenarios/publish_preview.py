"""Publish an HTML preview for an explicit audience, then update and withdraw it.

Installs a synthetic publish-host plugin into the leg's own home (two hosts on a loopback HTTP
server that enforces viewers itself: one enforcing only-me, named people and public, one
public-only), enables it through the same route Settings uses, opens an app in the preview
rail and, where the leg has the Publish dialog, publishes it to one named viewer, edits it,
releases an update to the same link and withdraws it. Every step reads the loopback host back
as an allowed and a disallowed viewer:

    just desktop-rig shoot scripts/desktop_rig/scenarios/publish_preview.py \\
        --expect "main.publish_button=False" --expect "head.publish_button=True"

``PUBLISH_VIDEO=<dir>`` also records the page into ``<dir>/<leg>/``.
"""

import json
import os
import shutil
import urllib.error
import urllib.request
from pathlib import Path

PLUGIN = '''
import json, sys
from pathlib import Path
import hermes_cli
sys.path.insert(0, str(Path(hermes_cli.__file__).resolve().parent.parent))

def register(ctx):
    if not hasattr(ctx, "register_publish_host"):
        return
    from hermes_constants import get_hermes_home
    from tests.agent.loopback_publish_host import LoopbackHost, LoopbackServer
    server = LoopbackServer()
    (get_hermes_home() / "loopback-publish.json").write_text(json.dumps({"base": server.base}), encoding="utf-8")
    ctx.register_publish_host(LoopbackHost(server, name="loopback"))
    ctx.register_publish_host(LoopbackHost(server, name="pubonly", enforces=["public"]))
'''

TRIGGER = '[data-testid="publish-trigger"]'
DIALOG = '[data-testid="publish-dialog"]'
ALLOWED, STRANGER = "mate@example.test", "stranger@example.test"


def _home(leg) -> Path:
    from scripts.desktop_rig import seed

    return seed.home_dirs(leg.out_dir.parent / "legs" / leg.name)["hermes_home"]


def _fetch(url: str, viewer: str) -> str:
    request = urllib.request.Request(url, headers={"X-Viewer": viewer})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return f"{response.status}:{response.read().decode()}"
    except urllib.error.HTTPError as exc:
        return str(exc.code)


def _api(leg, path: str, body: dict | None = None):
    req = {"path": path, **({"method": "POST", "body": body} if body is not None else {})}
    return leg.eval(f"window.hermesDesktop.api({json.dumps(req)}).then(r => JSON.stringify(r), e => 'ERR ' + e.message)")


def run(leg):
    home = _home(leg)
    plugin = home / "plugins" / "loopback-publish"
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin / "plugin.yaml").write_text('name: loopback-publish\nversion: "0.1.0"\ndescription: Synthetic loopback publish host\n', encoding="utf-8")
    (plugin / "__init__.py").write_text(PLUGIN, encoding="utf-8")
    leg.record("enable", str(_api(leg, "/api/dashboard/agent-plugins/loopback-publish/enable", {}))[:80])

    folder = leg.out_dir.parent / "publish" / leg.name / "team-dashboard"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    page = folder / "index.html"
    page.write_text("<h1 style='font-family:sans-serif'>Team dashboard v1</h1>", encoding="utf-8")
    video = os.environ.get("PUBLISH_VIDEO")
    if video:
        leg.start_video(Path(video) / leg.name)
    try:
        _drive(leg, page, home)
    finally:
        if video:
            leg.record("video_frames", str(leg.stop_video()))


def _open(leg, path: Path) -> None:
    leg.eval(f"""(async () => {{
        const lp = await import('/src/lib/local-preview.ts');
        const store = await import('/src/store/preview.ts');
        const target = await lp.normalizeOrLocalPreviewTarget({json.dumps(str(path))});
        if (!target) throw new Error('no preview target');
        store.openPreview(target); return true }})()""")


def _dialog_text(leg) -> str:
    return leg.eval(f"(document.querySelector({json.dumps(DIALOG)})?.innerText || '')")


def _open_dialog(leg) -> None:
    leg.click(selector=TRIGGER)
    leg.wait_for(f"""(() => {{ const d = document.querySelector({json.dumps(DIALOG)});
        return !!d && !/Checking installed/.test(d.innerText) }})()""", 60, "the publish dialog")
    leg.hold(1.0)


def _close_dialog(leg) -> None:
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    leg.hold(0.8)


MASK = r"""(() => {
    if (window.__rigPathMask) return true;
    const re = /(file:\/\/)?\/home\/[^/\s]+\/[^\s]*?\/(publish\/[a-z]+\/)/g;
    const fix = s => s.replace(re, '~/projects/');
    const sweep = () => {
        const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
        for (let n = walk.nextNode(); n; n = walk.nextNode()) { if (re.test(n.data)) n.data = fix(n.data); re.lastIndex = 0 }
        for (const i of document.querySelectorAll('input')) { if (re.test(i.value)) i.value = fix(i.value); re.lastIndex = 0 }
    };
    window.__rigPathMask = setInterval(sweep, 50);
    new MutationObserver(sweep).observe(document.body, {subtree: true, childList: true, characterData: true});
    return true })()"""


def _drive(leg, page: Path, home: Path) -> None:
    # Media only: show the rig's scratch folder as ~/projects so no local username reaches a shot.
    leg.eval(MASK)
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    _open(leg, page)
    leg.hold(4.0)
    has = bool(leg.eval(f"""[...document.querySelectorAll({json.dumps(TRIGGER)})]
        .some(e => e.getBoundingClientRect().width > 0)"""))
    leg.record("publish_button", has)
    leg.shot("preview")
    if not has:
        return

    _open_dialog(leg)
    offered = leg.eval("""[...document.querySelectorAll('[data-audience]')]
        .map(e => e.dataset.audience + (e.querySelector('input').disabled ? '-' : '+')).join(',')""")
    leg.record("audiences", offered)
    leg.shot("dialog")

    # A public-only host is never offered for named people: only "loopback" enforces it.
    leg.click(selector='[data-audience="named_people"] input')
    leg.hold(0.5)
    leg.click(selector='[data-testid="publish-viewers"]')
    leg.cdp("Input.insertText", text=ALLOWED)
    leg.hold(0.8)
    leg.record("disclosure", leg.dom_text('[data-testid="publish-disclosure"]'))
    leg.shot("named-people")
    leg.click(selector='[data-testid="publish-release"]')
    leg.wait_for("!!document.querySelector('[data-testid=\"publication-record\"] [data-state=\"live\"]')", 60, "live")
    leg.hold(1.0)
    leg.shot("live")
    record = json.loads((home / "publications.json").read_text(encoding="utf-8-sig"))
    url = next(iter(record.values()))["url"]
    leg.record("v1_allowed", _fetch(url, ALLOWED))
    leg.record("v1_stranger", _fetch(url, STRANGER))
    _close_dialog(leg)

    page.write_text("<h1 style='font-family:sans-serif'>Team dashboard v2</h1>", encoding="utf-8")
    _open_dialog(leg)
    leg.wait_for("!!document.querySelector('[data-state=\"draft\"]')", 30, "draft badge")
    leg.record("draft_text", leg.dom_text('[data-testid="publication-record"]'))
    leg.record("draft_link_serves", _fetch(url, ALLOWED))
    leg.shot("draft")
    leg.click(selector='[data-testid="publish-release"]')
    leg.wait_for("""(() => { const r = document.querySelector('[data-testid="publication-record"]');
        return !!r && /revision 2/.test(r.innerText) && !!r.querySelector('[data-state="live"]') })()""", 60, "rev 2")
    leg.hold(1.0)
    leg.shot("updated")
    record = next(iter(json.loads((home / "publications.json").read_text(encoding="utf-8-sig")).values()))
    leg.record("same_link", record["url"] == url)
    leg.record("v2_allowed", _fetch(url, ALLOWED))

    leg.click(selector='[data-testid="publish-withdraw"]')
    leg.wait_for("!!document.querySelector('[data-state=\"withdrawn\"]')", 60, "withdrawn")
    leg.hold(1.0)
    leg.shot("withdrawn")
    leg.record("after_withdraw", _fetch(url, ALLOWED))
    leg.record("source_kept", page.read_text(encoding="utf-8-sig").endswith("v2</h1>"))
    leg.record("dialog_text", _dialog_text(leg)[:400])
