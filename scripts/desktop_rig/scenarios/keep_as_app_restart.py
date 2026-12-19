"""Keep a tracker, quit and relaunch Desktop, reopen it from Library → Apps, update its page (DEV-058).

Unlike ``keep_as_app.py`` (gateway SIGKILL + renderer reload), this quits the leg's Electron
process tree and launches a fresh one on the same user data and home: a real Desktop restart.
It also restarts the leg's gateway once while the Apps tab is open and records whether the
list filled in on its own (``list_unaided``) before falling back to pressing Retry.

The recording is cut at the restart (the old window's socket dies with it); each segment is
continuous and the cut is labelled in the published media.
"""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import time
from pathlib import Path

from websockets.exceptions import ConnectionClosed

_spec = importlib.util.spec_from_file_location("keep_as_app", Path(__file__).with_name("keep_as_app.py"))
assert _spec and _spec.loader
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

UNAIDED_S = 20


def _rig():
    from scripts.desktop_rig import procs, rig, trees
    from scripts.desktop_rig.cdp import Leg
    from scripts.desktop_rig.rig import WINDOW
    return procs, rig, trees, Leg, WINDOW


LIST = '[data-slot="kept-apps"] [data-app-id]'
DETAIL = '[data-slot="kept-app-view"]'


def caption(leg, text: str) -> None:
    """A rig caption over the window (pointer-events none), so cuts and fallbacks read in the video."""
    leg.eval(f"""(() => {{ let c = document.getElementById('rig-caption');
      if (!c) {{ c = document.createElement('div'); c.id = 'rig-caption';
        c.style.cssText = 'position:fixed;left:12px;bottom:12px;z-index:2147483647;pointer-events:none;'
          + 'background:#111c;color:#fff;font:600 13px system-ui;padding:6px 10px;border-radius:6px';
        document.body.appendChild(c); }}
      c.textContent = {json.dumps('RIG: ' + text)};
      if (!window.__rigScrub) {{ const home = {json.dumps(str(Path.home()))};
        const fix = n => {{ if (n.nodeType === 3 && n.data.includes(home)) n.data = n.data.split(home).join('~'); }};
        const walk = r => {{ const w = document.createTreeWalker(r, NodeFilter.SHOW_TEXT); let n; while ((n = w.nextNode())) fix(n); }};
        walk(document.body);
        window.__rigScrub = new MutationObserver(ms => ms.forEach(m => {{ fix(m.target); m.addedNodes.forEach(a => a.nodeType === 1 ? walk(a) : fix(a)); }}));
        window.__rigScrub.observe(document.body, {{ subtree: true, childList: true, characterData: true }}); }} }})()""")


def show_apps_list(leg, timeout: float = 30) -> None:
    """Leave an open app (its own Back button), then the Apps tab; the list must be on screen."""
    if leg.eval(base.visible(DETAIL)):
        leg.eval(f"document.querySelector({json.dumps(DETAIL + ' .library-back')}).click()")
        leg.wait_for(f"!document.querySelector({json.dumps(DETAIL)})", 15, "leaving the app view")
    leg.goto("/artifacts?tab=apps")
    leg.wait_for(base.visible(LIST), timeout, "the Apps list")


def apps_list_after_gateway_restart(leg) -> None:
    """Gateway killed and the renderer reloaded on the Apps tab: does the list fill without Retry?"""
    show_apps_list(leg)
    caption(leg, "gateway SIGKILL + renderer reload (reconnect test)")
    leg.hold(1.5)
    base.restart_gateway(leg)
    leg.hold(1.0)
    base.reload(leg)
    leg.goto("/artifacts?tab=apps")
    caption(leg, f"after reconnect: waiting up to {UNAIDED_S}s with no clicks")
    deadline = time.monotonic() + UNAIDED_S
    while time.monotonic() < deadline and not leg.eval(base.visible(LIST)):
        leg.hold(1.0)
    unaided = bool(leg.eval(base.visible(LIST)))
    leg.record("list_unaided", unaided)
    leg.record("retry_visible", bool(leg.eval(base.visible(base.RETRY))))
    leg.shot("apps-after-gateway-restart")
    if not unaided:
        caption(leg, "FALLBACK: list did not fill by itself; rig presses Retry")
        leg.hold(1.5)
        deadline = time.monotonic() + 60
        while not leg.eval(base.visible(LIST)):
            if time.monotonic() > deadline:
                raise TimeoutError(f"[{leg.name}] the Apps list never came back after Retry")
            if leg.eval(base.visible(base.RETRY)):
                leg.record("fallback_retry_pressed", True)
                leg.eval(f"document.querySelector({json.dumps(base.RETRY)}).click()")
            leg.hold(1.5)
    leg.record("list_after_reconnect", True)
    leg.hold(1.5)


def _relaunch_env(rig, run, row, node_env) -> dict:
    """The leg's launch env without seeding again: the home, user data and install link are the
    ones the first launch made and used (re-seeding would reset them, and the link already exists)."""
    seed = rig.seed
    saved = seed.seed_home, seed.seed_app_user_data, seed.link_install_record
    seed.seed_home = seed.seed_app_user_data = seed.link_install_record = lambda *a, **k: None
    try:
        return rig._electron_env(run, row, node_env)
    finally:
        seed.seed_home, seed.seed_app_user_data, seed.link_install_record = saved


def restart_desktop(leg):
    """Quit this leg's Electron (and the gateway it spawned), launch a fresh one, return a new Leg."""
    procs, rig, trees, Leg, window = _rig()
    from scripts.desktop_rig import paths
    run = rig.Run.load(leg.out_dir.parent.name.removeprefix(paths.RUN_PREFIX))
    row = next(r for r in run.state["legs"] if r["name"] == leg.name)
    old = [rec for rec in run.records() if rec.name == f"{leg.name}-electron" and procs.is_alive(rec)]
    shots, records = dict(leg.shots), dict(leg.records)
    leg.close()
    for rec in old:
        procs.stop_root_first(rec, run.id)
    pid_file = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes" / "gateway.pid"
    try:
        os.kill(json.loads(pid_file.read_text(encoding="utf-8-sig"))["pid"], signal.SIGTERM)
    except (OSError, ValueError, KeyError):
        pass
    time.sleep(3)
    width, height = window
    node_env = trees.node_env()
    desktop = Path(row["tree"]) / "apps" / "desktop"
    electron = run.spawn(f"{leg.name}-electron", [
        row["electron"], ".", "--no-sandbox", f"--user-data-dir={run.dir / 'legs' / leg.name / 'ud'}",
        "--ozone-platform=headless", f"--ozone-override-screen-size={width},{height}", "--disable-gpu",
    ], env=_relaunch_env(rig, run, row, node_env), cwd=desktop)
    ws = rig._wait_page(row["cdp_port"], row["dev_server"], electron)
    fresh = Leg(leg.name, ws, leg.out_dir, window)
    fresh.shots.update(shots)
    fresh.records.update(records)
    fresh.records["desktop_restarted_old_pids"] = [rec.pid for rec in old]
    fresh.records["desktop_restarted_new_pid"] = electron.pid
    fresh.assert_redesign_shell(timeout=120)
    time.sleep(4)
    fresh.dismiss_first_run()
    return fresh


def run(leg):
    video = os.environ.get("KEEP_APP_VIDEO")
    current = {"leg": leg}
    if video:
        leg.start_video(Path(video) / f"{leg.name}-1-before-restart")
    try:
        _drive(current, video)
    finally:
        (leg.out_dir.parent / "reply.txt").unlink(missing_ok=True)
        now = current["leg"]
        if video:
            try:  # a leg closed by a failed restart has no socket: keep the original error
                now.record("video_frames_last", str(now.stop_video()))
            except (ConnectionClosed, RuntimeError) as exc:
                now.record("video_stop_error", repr(exc))
        if now is not leg:
            leg.shots.update(now.shots)
            leg.records.update(now.records)
            now.close()


def _drive(current: dict, video: str | None) -> None:
    leg = current["leg"]
    tag = f"r{int(time.time())}"
    (leg.out_dir.parent / "reply.txt").write_text(base.reply(base.V1), encoding="utf-8")
    leg.goto("/")
    leg.dismiss_first_run()
    caption(leg, "fake model + isolated rig home; home-dir paths shown as ~")
    base.send(leg, f"Make me a reading tracker {tag}")
    base.open_card(leg, 1)
    leg.wait_for("location.hash.length > 3 && !location.hash.startsWith('#/?')", 30, "the chat's own route")
    chat = leg.eval("location.hash")
    leg.hold(1.5)
    leg.click(selector='[data-slot="keep-as-app"]')
    leg.wait_for(base.visible('[data-slot="keep-app-form"]'), 30, "the Keep as app dialog")
    leg.record("dialog_network_default", leg.eval(
        "document.querySelector('[data-slot=\"keep-app-network\"] [role=\"checkbox\"]').getAttribute('aria-checked')"))
    leg.record("dialog_offline_limit", bool(leg.eval(base.visible('[data-slot="keep-app-offline-limit"]'))))
    leg.hold(1.0)
    leg.shot("keep-dialog")
    base.click_button(leg, "Keep app", "document.querySelector('[role=\"dialog\"]')")
    leg.wait_text("App kept", 30)
    base.open_from_library(leg)
    base.type_in_app(leg, "Dune")
    leg.hold(2.0)
    leg.shot("app-with-entry")
    leg.record("books_saved", json.loads(base.saved(leg).get("books", "[]")))

    apps_list_after_gateway_restart(leg)

    caption(leg, "CUT: quitting Desktop (Electron + its gateway); recording resumes in the relaunched window")
    leg.hold(2.0)
    if video:
        leg.record("video_frames_1", str(leg.stop_video()))
    leg = current["leg"] = restart_desktop(leg)
    if video:
        leg.start_video(Path(video) / f"{leg.name}-2-after-restart")
    caption(leg, "relaunched Desktop (new Electron process, same app data)")
    leg.hold(1.5)
    leg.shot("after-desktop-restart")
    base.open_from_library(leg)
    leg.shot("reopened-after-desktop-restart")
    leg.record("books_after_restart", json.loads(base.saved(leg).get("books", "[]")))
    caption(leg, "reopened from Library → Apps after the restart")
    leg.hold(1.0)
    leg.record("view_offline_limit", bool(leg.eval(base.visible('[data-slot="kept-app-offline-limit"]'))))

    (leg.out_dir.parent / "reply.txt").write_text(base.reply(base.V2), encoding="utf-8")
    leg.eval(f"location.hash = {json.dumps(chat)}")
    leg.wait_for(base.visible('[data-slot="aui_artifact-card"]'), 60, "the chat's tracker card")
    leg.hold(1.0)
    base.send(leg, f"Make the header blue {tag}")
    base.open_card(leg, 2)
    leg.wait_for("""[...document.querySelectorAll('[data-slot="keep-as-app"]')].some(b => b.innerText.includes('Update app'))""",
                 30, "Update app on the new version")
    leg.click(selector='[data-slot="keep-as-app"]')
    leg.wait_for(base.visible('[data-slot="keep-app-form"]'), 30, "the Update dialog")
    leg.record("update_network_default", leg.eval(
        "document.querySelector('[data-slot=\"keep-app-network\"] [role=\"checkbox\"]').getAttribute('aria-checked')"))
    leg.hold(1.0)
    leg.shot("update-dialog")
    base.click_button(leg, "Update app", "document.querySelector('[role=\"dialog\"]')")
    leg.wait_text("App kept", 30)
    base.open_from_library(leg)
    caption(leg, "after cosmetic update: entry kept, internet still off")
    leg.hold(1.0)
    leg.shot("updated-app")
    meta = json.loads(base.app_files(leg)[-1].read_text(encoding="utf-8-sig"))
    leg.record("revision", meta["revision"])
    leg.record("network_meta_after_update", meta.get("network"))
    leg.record("upkeep_after_update", meta.get("upkeep"))
    leg.record("books_after_update", json.loads(base.saved(leg).get("books", "[]")))
    leg.hold(2.0)
    leg.record("network_after_update", base.saved(leg).get("network_v2", "none"))
