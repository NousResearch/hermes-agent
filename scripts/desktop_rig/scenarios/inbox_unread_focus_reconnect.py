"""An Inbox result is read only once seen, and a newer mark-unread from another client survives focus and reconnect.

Seeds synthetic Inbox results into each leg's store, then drives the real app and a second client (a
separate process on its own gateway socket, standing in for a phone):

A. Open a result by route while the window is in the background (``document.hasFocus`` reports false:
   headless Electron has no window manager to unfocus it). The other client marks it unread again. The
   window is brought forward, then the gateway socket drops and reconnects. Finally the person clicks
   the result in the Inbox (the deliberate open that should read it).
B. The gateway stalls (SIGSTOP), the person clicks a result and leaves before its transcript shows.
C. A same-id result in another profile: click it in the default profile while the gateway is stalled,
   switch to the other profile, let the gateway go; the other profile's result must stay unread.

Every read state is the other client's answer from the leg's gateway, not the app's own store.

    just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/inbox_unread_focus_reconnect.py \\
        --expect "head.a_after_focus=True" --expect "head.a_after_reconnect=True" \\
        --expect "head.a_after_deliberate_open=False" --expect "head.b_after_abandon=True"
"""

import json
import os
import shutil
import signal
import subprocess
import time
import uuid
from pathlib import Path

# Synthetic results only. A result is a cron session carrying the Inbox marker in its model config.
SEED = r"""
import json, sys, time
sys.path.insert(0, sys.argv[1])
from hermes_state import SessionDB
db = SessionDB()
for sid, name, preview in json.loads(sys.argv[2]):
    db.create_session(sid, 'cron')
    db.append_message(sid, 'user', f'Run the scheduled job "{name}".')
    db.append_message(sid, 'assistant', preview)
    db._store.sessions.patch_model_config(sid, {'cron_inbox': {
        'job_id': name.lower().replace(' ', '-'), 'job_name': name, 'delivered_at': time.time(), 'preview': preview}})
    db.end_session(sid, 'cron_complete')
    db._store.sessions.set_read(sid, False)
db.close()
"""

# The second client: attaches to the leg's running gateway (never starts one) and sends canonical RPCs.
CLIENT = r"""
import asyncio, json, sys
sys.path.insert(0, sys.argv[1])
calls = json.loads(sys.argv[2])
async def main():
    from hermes_constants import get_hermes_home
    from hermes_cli.gateway_client import connect_gateway
    from hermes_cli.gateway_runtime import discover_gateway_endpoint, gateway_profile_home
    receipt = discover_gateway_endpoint(gateway_profile_home(get_hermes_home()), timeout=10)
    out = []
    async with connect_gateway(endpoint=receipt.endpoint) as client:
        for method, params in calls:
            try:
                out.append(await client.rpc(method, **params))
            except Exception as exc:
                out.append({'error': type(exc).__name__, 'detail': str(exc)[:300]})
    print(json.dumps(out))
asyncio.run(main())
"""

SOCKETS = """(() => { if (window.__rigSockets) return true; window.__rigSockets = new Set();
  const send = WebSocket.prototype.send;
  WebSocket.prototype.send = function (...a) { if (String(this.url).includes('/api/ws')) window.__rigSockets.add(this);
    return send.apply(this, a) }; return true })()"""

GATEWAY_OPEN = """(async () => (await import('/src/store/session.ts')).$gatewayState.get())()"""


def _ctx(leg):
    run_dir = Path(leg.out_dir).parent
    row = next(r for r in json.loads((run_dir / "state.json").read_text(encoding="utf-8-sig"))["legs"] if r["name"] == leg.name)
    home = run_dir / "legs" / leg.name / "home"
    return row["tree"], row.get("python") or shutil.which("python3"), home


def _py(leg, code: str, arg: object, hermes_home: Path | None = None) -> str:
    tree, python, home = _ctx(leg)
    env = {"PATH": "/usr/bin:/bin", "HOME": str(home), "LANG": "C.UTF-8",
           "HERMES_HOME": str(hermes_home or home / ".hermes")}
    out = subprocess.run([python, "-I", "-c", code, tree, json.dumps(arg)], env=env, cwd=tree,
                         capture_output=True, text=True, timeout=120, encoding="utf-8", check=False)
    if out.returncode:
        raise RuntimeError(out.stderr[-1200:])
    return out.stdout.strip()


def client(leg, *calls, hermes_home: Path | None = None) -> list:
    return json.loads(_py(leg, CLIENT, [list(c) for c in calls], hermes_home).splitlines()[-1])


def listed(leg, sid: str, hermes_home: Path | None = None) -> object:
    """The other client's Inbox row for *sid* (the seeded results are the newest, so the first page)."""
    [answer] = client(leg, ("inbox.list", {"limit": 50}), hermes_home=hermes_home)
    return next((i for i in answer.get("items") or [] if i.get("session_id") == sid), answer)


def unread(leg, sid: str, hermes_home: Path | None = None) -> object:
    row = listed(leg, sid, hermes_home)
    return row["unread"] if "unread" in row else row


def app_unread(leg, sid: str, profile: str) -> object:
    """*profile*'s row for *sid* as its gateway answers the app (a named profile's Inbox is routed by the
    app; the second client above attaches to the default profile only)."""
    return leg.eval(f"""(async () => {{ const g = await import('/src/store/gateway.ts');
      try {{ const r = await g.requestGatewayForAgent(null, {json.dumps(profile)}, 'inbox.list', {{limit: 50}});
        const i = (r?.items ?? []).find(x => x.session_id === {json.dumps(sid)}); return i ? i.unread : 'unlisted' }}
      catch (e) {{ return 'error: ' + String(e?.message ?? e).slice(0, 200) }} }})()""")


def revision(leg, sid: str) -> object:
    return listed(leg, sid).get("read_revision")


def gateway_pid(leg) -> int:
    return json.loads((_ctx(leg)[2] / ".hermes" / "gateway.pid").read_text(encoding="utf-8-sig"))["pid"]


def transcript_shown(preview: str) -> str:
    return (f"[...document.querySelectorAll('[data-chat-surface]')]"
            f".some(e => e.getBoundingClientRect().width > 0 && e.innerText.includes({json.dumps(preview)}))")


def open_inbox(leg, name: str) -> None:
    leg.goto("/inbox")
    leg.wait_text(name, 60)
    time.sleep(1)


def click_row(leg, name: str) -> None:
    point = leg.eval(f"""(() => {{ const b = [...document.querySelectorAll('button')]
      .find(e => e.getBoundingClientRect().width > 0 && e.innerText.includes({json.dumps(name)}));
      if (!b) return null; b.scrollIntoView({{block: 'center'}}); const r = b.getBoundingClientRect();
      return [r.x + r.width / 2, r.y + r.height / 2] }})()""")
    if not point:
        raise RuntimeError(f"no Inbox row {name!r}")
    for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], button="left", clickCount=1)


def caption(leg, text: str) -> None:
    """A label drawn over the take so the video says which step is running (click-through, no focus)."""
    leg.eval(f"""(() => {{ let c = document.getElementById('__rig_caption');
      if (!c) {{ c = document.createElement('div'); c.id = '__rig_caption'; document.body.appendChild(c);
        Object.assign(c.style, {{position: 'fixed', left: '50%', bottom: '18px', transform: 'translateX(-50%)',
          zIndex: 2147483647, pointerEvents: 'none', background: 'rgba(20,20,28,.88)', color: '#fff',
          font: '600 15px system-ui', padding: '8px 14px', borderRadius: '8px', maxWidth: '80%'}}) }}
      c.textContent = {json.dumps(f"[{leg.name}] " + text)}; return true }})()""")


def set_focus(leg, focused: bool) -> None:
    flag = "true" if focused else "false"
    leg.eval(f"""(() => {{ document.hasFocus = () => {flag};
      window.dispatchEvent(new Event({'"focus"' if focused else '"blur"'}));
      document.dispatchEvent(new Event('visibilitychange'));
      return document.hasFocus() }})()""")


def drop_socket(leg) -> None:
    """Close only the gateway socket (never Vite's), then wait for the app to dial a fresh one."""
    closed = leg.eval("(() => { let n = 0; for (const s of window.__rigSockets) { s.close(); n++ } "
                      "window.__rigSockets.clear(); return n })()")
    leg.record("reconnect_sockets_closed", closed)
    deadline = time.time() + 30
    seen_down = False
    while time.time() < deadline:
        state = leg.eval(GATEWAY_OPEN)
        seen_down = seen_down or state != "open"
        if seen_down and state == "open":
            break
        time.sleep(0.25)
    leg.record("reconnect_seen_down", seen_down)
    leg.wait_for(f"{GATEWAY_OPEN}.then(s => s === 'open')", 60, "gateway reopened")


def part_a(leg, tag: str) -> None:
    sid, name, preview = f"cron_focus_{tag}", "Weekly report", "Weekly report: 3 tickets closed, 1 waiting on review."
    _py(leg, SEED, [[sid, name, preview]])
    open_inbox(leg, name)
    leg.record("a_before_open", unread(leg, sid))
    leg.shot("a1-inbox-unread")

    caption(leg, "Window in the background; result opened by its link")
    set_focus(leg, False)
    leg.eval(f"location.hash = '#/{sid}'")
    leg.wait_for(transcript_shown(preview), 60, "route transcript")
    time.sleep(3)
    leg.record("a_after_background_open", unread(leg, sid))

    caption(leg, "Another client marks it unread again")
    [mark] = client(leg, ("inbox.read", {"session_id": sid, "read": False}))
    leg.record("a_other_client_mark", {k: mark.get(k) for k in ("applied", "unread", "read_revision", "error")})
    time.sleep(3)

    caption(leg, "Window brought forward (focus)")
    set_focus(leg, True)
    time.sleep(5)
    leg.record("a_after_focus", unread(leg, sid))
    leg.shot("a2-after-focus")

    caption(leg, "Gateway socket drops and reconnects")
    drop_socket(leg)
    time.sleep(6)
    leg.record("a_after_reconnect", unread(leg, sid))
    leg.shot("a3-after-reconnect")

    caption(leg, "The person clicks the result in the Inbox")
    open_inbox(leg, name)
    click_row(leg, name)
    leg.wait_for(transcript_shown(preview), 60, "deliberate transcript")
    time.sleep(4)
    leg.record("a_after_deliberate_open", unread(leg, sid))
    leg.record("a_final_revision", revision(leg, sid))
    leg.shot("a4-after-deliberate-open")


def part_b(leg, tag: str) -> None:
    sid, name, preview = f"cron_stall_{tag}", "Disk usage scan", "Disk usage scan: /var is 91% full, logs are the cause."
    _py(leg, SEED, [[sid, name, preview]])
    open_inbox(leg, name)
    caption(leg, "Gateway stalls; the person clicks a result, then leaves before it shows")
    pid = gateway_pid(leg)
    os.kill(pid, signal.SIGSTOP)
    try:
        click_row(leg, name)
        time.sleep(3)
        leg.record("b_transcript_shown_while_stalled", leg.eval(transcript_shown(preview)))
        leg.shot("b1-stalled-open")
        leg.goto("/inbox")
        time.sleep(1)
    finally:
        os.kill(pid, signal.SIGCONT)
    time.sleep(6)
    leg.record("b_after_abandon", unread(leg, sid))
    leg.shot("b2-after-abandon")


def part_c(leg, tag: str) -> None:
    """Same stored id in two profiles: the default profile's click must not read the other's result."""
    _tree, _python, home = _ctx(leg)
    work = home / ".hermes" / "profiles" / "work"
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy(home / ".hermes" / "config.yaml", work / "config.yaml")
    sid, name, preview = f"cron_same_{tag}", "Same id check", "Same id check: both profiles filed this run id."
    _py(leg, SEED, [[sid, name, preview]])
    _py(leg, SEED, [[sid, name, preview]], hermes_home=work)
    leg.record("c_work_before", app_unread(leg, sid, "work"))
    leg.eval("(async () => { await (await import('/src/store/profile.ts')).refreshProfiles(); return true })()")
    open_inbox(leg, name)
    caption(leg, "Click a result, switch to the other profile before it shows")
    pid = gateway_pid(leg)
    os.kill(pid, signal.SIGSTOP)
    try:
        click_row(leg, name)
        time.sleep(0.5)
        leg.eval("(async () => { (await import('/src/store/profile.ts')).selectProfile('work'); return true })()")
        time.sleep(1)
    finally:
        os.kill(pid, signal.SIGCONT)
    time.sleep(8)
    leg.record("c_active_profile", leg.eval(
        "(async () => (await import('/src/store/profile.ts')).$activeGatewayProfile.get())()"))
    leg.record("c_work_after_switch", app_unread(leg, sid, "work"))
    leg.record("c_default_after_switch", unread(leg, sid))
    leg.shot("c1-after-profile-switch")
    leg.eval("(async () => { (await import('/src/store/profile.ts')).selectProfile('default'); return true })()")
    time.sleep(4)


def run(leg):
    leg.switch_machine(None)
    leg.dismiss_first_run()
    leg.eval(SOCKETS)
    tag = uuid.uuid4().hex[:8]
    leg.record("tag", tag)
    for part in (part_a, part_b, part_c):
        try:
            part(leg, tag)
        except Exception as exc:  # health: allow BLE001 -- a failed part is recorded and the next part still runs
            leg.record(f"{part.__name__}_error", f"{type(exc).__name__}: {str(exc)[:400]}")
            try:
                os.kill(gateway_pid(leg), signal.SIGCONT)
                set_focus(leg, True)
            except (OSError, RuntimeError) as cleanup:  # recorded: the next part's records depend on it
                leg.record(f"{part.__name__}_cleanup_error", f"{type(cleanup).__name__}: {str(cleanup)[:200]}")
    caption(leg, "done")
