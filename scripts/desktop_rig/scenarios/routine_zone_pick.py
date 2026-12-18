"""Pin a new routine to New York time from the routine sheet, then edit its instruction.

Each leg opens New routine › Blank, sets "Every day" at 09:00 and, where the sheet offers it, picks
America/New York. It shoots the sheet with the zone preview, creates the routine, reads the stored job
back from the leg's own gateway (timezone + next run), then edits only the instruction and reads the
zone back again:

    just desktop-rig shoot scripts/desktop_rig/scenarios/routine_zone_pick.py \\
        --expect "head.stored_zone=America/New_York" --expect "head.zone_after_edit=America/New_York"
"""

import json
import time

SHEET = "document.querySelector('[role=\"dialog\"]')"


def _set_time(leg, value: str) -> None:
    leg.eval(
        "(() => { const i = document.querySelector('[role=\"dialog\"] input[type=\"time\"]'); if (!i) return false;"
        " const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;"
        f" set.call(i, {json.dumps(value)}); i.dispatchEvent(new Event('input', {{ bubbles: true }}));"
        " i.dispatchEvent(new Event('change', { bubbles: true })); return true })()"
    )


def _pick_option(leg, trigger: str, text: str) -> None:
    leg.click(selector=trigger)
    leg.wait_for("document.querySelectorAll('[role=\"option\"]').length > 0", 10, "the options")
    found = leg.eval(
        "(() => { const o = [...document.querySelectorAll('[role=\"option\"]')]"
        f".find(e => e.innerText.trim() === {json.dumps(text)}); if (!o) return false;"
        " o.setAttribute('data-rig-pick', '1'); o.scrollIntoView({ block: 'center' }); return true })()"
    )
    if not found:
        raise RuntimeError(f"[{leg.name}] no option {text!r}")
    time.sleep(0.4)
    leg.click(selector='[data-rig-pick="1"]')
    time.sleep(0.5)


def _set_text(leg, selector: str, value: str) -> None:
    leg.eval(
        f"(() => {{ const e = document.querySelector({json.dumps(selector)});"
        " const proto = e instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;"
        " Object.getOwnPropertyDescriptor(proto, 'value').set.call(e, " + json.dumps(value) + ");"
        " e.dispatchEvent(new Event('input', { bubbles: true })); return true })()"
    )


def _stored(leg, job_id: str) -> dict:
    return leg.eval(
        "(async () => { const api = await import('/src/hermes.ts');"
        f" const j = await api.getCronJob({json.dumps(job_id)});"
        " return { timezone: j.timezone ?? null, next_run_at: j.next_run_at ?? null, prompt: j.prompt } })()"
    )


def run(leg):
    token = f"z{int(time.time())}"
    name = f"Standup notes {token}"
    leg.goto("/cron")
    leg.dismiss_first_run()
    leg.assert_redesign_shell(timeout=120)
    # A fresh page: toasts an earlier shoot left on this leg would cover the sheet.
    leg.cdp("Page.reload")
    time.sleep(3)
    leg.assert_redesign_shell(timeout=120)
    time.sleep(4)  # the boot splash fades out over the already-rendered shell
    leg.dismiss_first_run()
    leg.eval(
        "(() => { const d = document.querySelector('.routines-detail'); if (!d) return false;"
        " d.querySelector('nav button')?.click(); return true })()"
    )
    time.sleep(1)

    leg.wait_for("[...document.querySelectorAll('button')].some(b => b.innerText.trim() === 'New routine')", 30, "New routine")
    leg.click("New routine")
    leg.wait_for(f"!!{SHEET}", 15, "the routine sheet")
    leg.click(selector='[role="dialog"] label.routines-tile')
    time.sleep(0.6)
    _set_text(leg, "#routine-name", name)
    _set_text(leg, "#routine-instruction", "Collect what the team shipped yesterday")
    _pick_option(leg, '[role="dialog"] [aria-label="Frequency"]', "Every day")
    _set_time(leg, "09:00")

    has_zone = bool(leg.eval("!!document.getElementById('routine-timezone')"))
    leg.record("has_zone_field", has_zone)
    if has_zone:
        _pick_option(leg, "#routine-timezone", "America/New York")
        leg.record(
            "zone_preview",
            leg.eval("document.querySelector('[data-slot=\"routine-zone-preview\"]')?.innerText ?? null"),
        )
        leg.record(
            "first_run_line",
            leg.eval("document.querySelector('.routines-first-run')?.innerText ?? null"),
        )
    leg.eval("document.querySelector('[data-sheet-scroll]')?.scrollTo({ top: 0 })")
    time.sleep(0.6)
    leg.shot("sheet")

    leg.click(selector='[role="dialog"] button[type="submit"]')
    leg.wait_for(f"!{SHEET}", 20, "the sheet to close after Create")
    time.sleep(1.5)
    job_id = leg.eval(
        "(async () => { const s = await import('/src/store/cron.ts');"
        f" return s.$cronJobs.get().find(j => j.name === {json.dumps(name)})?.id ?? null }})()"
    )
    leg.record("job_id", job_id)
    stored = _stored(leg, job_id)
    leg.record("stored_zone", stored["timezone"])
    leg.record("stored_next_run_at", stored["next_run_at"])
    leg.shot("created")

    # Edit only the instruction: the zone must survive.
    leg.click(selector='.routines-detail button[aria-label="Edit routine"], .routines-detail button[aria-label="Edit"]')
    leg.wait_for(f"!!{SHEET}", 15, "the edit sheet")
    leg.record("edit_zone_shown", leg.eval("document.getElementById('routine-timezone')?.innerText ?? null"))
    _set_text(leg, "#routine-instruction", "Collect what the team shipped yesterday and what is blocked")
    leg.click(selector='[role="dialog"] button[type="submit"]')
    leg.wait_for(f"!{SHEET}", 20, "the sheet to close after Save")
    time.sleep(1)
    after = _stored(leg, job_id)
    leg.record("zone_after_edit", after["timezone"])
    leg.record("prompt_after_edit", after["prompt"])
