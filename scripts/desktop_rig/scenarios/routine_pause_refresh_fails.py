"""Pause a routine while the list re-read after it fails: does the routine show it is paused?

Each leg creates a real routine on its own gateway, opens it on the Routines page, then fails only the
list re-reads (``GET /api/cron/jobs``) at the renderer's REST transport. The Pause click itself goes to
the real backend, whose stored job is read back afterwards. Finally the fault is lifted and the list is
re-read, so the head leg's "not refreshed yet" note must clear:

    just desktop-rig shoot scripts/desktop_rig/scenarios/routine_pause_refresh_fails.py \\
        --expect "head.after_chip=PAUSED" --expect "head.fault_installed=True" --expect "head.backend_enabled=False"
"""

import json
import time

NOTE = "document.querySelector('[data-slot=\"routine-awaiting-refresh\"]')?.innerText ?? null"
TOASTS = """[...document.querySelectorAll('[data-sonner-toast], [role="status"], [data-slot="toast"]')]
  .map(e => e.innerText.trim()).filter(Boolean)"""


def _js(leg, body: str):
    return leg.eval(f"(async () => {{ {body} }})()")


def _detail_badge(leg) -> str:
    return leg.eval(
        "document.querySelector('.routines-detail .status-label')?.innerText.trim() ?? null"
    )


def _fail_list_reads(leg) -> bool:
    lines = leg.eval("fetch('/src/api/client.ts').then(r => r.text()).then(t => t.split('\\n'))")
    line = next(i for i, text in enumerate(lines) if "function callApiCoalesced(" in text)
    leg.cdp("Debugger.enable")
    condition = (
        "(window.__failCronList && (request.method ?? 'GET').toUpperCase() === 'GET'"
        " && /^\\/api\\/cron\\/jobs(\\?|$)/.test(request.path)"
        " && (request.path = '/api/cron/jobs-unreachable'), false)"
    )
    leg.cdp("Debugger.setBreakpointByUrl", urlRegex=r"/src/api/client\.ts", lineNumber=line + 1, condition=condition)
    leg.eval("window.__failCronList = true")
    return leg.eval(
        "(async () => { const api = await import('/src/hermes.ts');"
        " try { await api.getCronJobs('all'); return false } catch { return true } })()"
    )


def run(leg):
    token = f"r{int(time.time())}"
    name = f"Morning brief {token}"
    leg.goto("/cron")
    leg.dismiss_first_run()
    leg.assert_redesign_shell(timeout=120)

    created = _js(
        leg,
        "const api = await import('/src/hermes.ts');"
        f" const job = await api.createCronJob({{ name: {json.dumps(name)}, prompt: 'Summarize my day',"
        " schedule: '0 9 * * *', deliver: 'local' });"
        " const actions = await import('/src/app/cron/cron-actions.ts');"
        " await actions.refreshCronJobs('all'); return { id: job.id, profile: job.profile ?? null }",
    )
    leg.record("created", created)

    # A repeat shoot reopens the last routine's page: go back to the list first.
    leg.eval(
        "(() => { const d = document.querySelector('.routines-detail'); if (!d) return false;"
        " const b = d.querySelector('nav button, [aria-label=\"breadcrumb\"] button'); b?.click(); return !!b })()"
    )
    time.sleep(1)

    leg.wait_for(f"document.body.innerText.includes({json.dumps(name)})", 30, "the routine in the list")
    leg.eval(
        "(() => { const row = [...document.querySelectorAll('.routines-row')]"
        f".find(r => r.innerText.includes({json.dumps(name)})); row.click(); return true }})()"
    )
    leg.wait_for("!!document.querySelector('.routines-detail')", 20, "the routine's page")
    time.sleep(1.5)
    leg.record("before_chip", _detail_badge(leg))
    leg.shot("before-pause")

    # Fail every later list re-read like a dropped link. The REST bridge is frozen by contextBridge, so a
    # never-pausing breakpoint condition in the renderer's REST entry point re-aims only a list read
    # (GET /api/cron/jobs) at a path the real backend answers 404 to; every other call is untouched.
    installed = _fail_list_reads(leg)
    leg.record("fault_installed", installed)

    leg.eval(
        "(() => { const b = [...document.querySelectorAll('.routines-detail button[aria-label]')]"
        ".find(x => /^pause/i.test(x.getAttribute('aria-label'))); b.click(); return !!b })()"
    )
    time.sleep(3)
    leg.record("after_chip", _detail_badge(leg))
    leg.record("after_note", leg.eval(NOTE))
    leg.record("after_toasts", leg.eval(TOASTS))
    leg.record(
        "after_button",
        leg.eval(
            "[...document.querySelectorAll('.routines-detail button[aria-label]')].map(b => b.getAttribute('aria-label'))"
            ".filter(t => /^(pause|resume)/i.test(t))[0] ?? null"
        ),
    )
    backend = _js(
        leg,
        f"const api = await import('/src/hermes.ts');"
        f" const job = await api.getCronJob({json.dumps(created['id'])}); return job.enabled",
    )
    leg.record("backend_enabled", backend)
    leg.shot("after-pause-refresh-failed")

    leg.eval("window.__failCronList = false")
    _js(leg, "const a = await import('/src/app/cron/cron-actions.ts'); await a.refreshCronJobs('all'); return true")
    time.sleep(1.5)
    leg.record("refreshed_chip", _detail_badge(leg))
    leg.record("refreshed_note", leg.eval(NOTE))
    leg.shot("after-refresh")
