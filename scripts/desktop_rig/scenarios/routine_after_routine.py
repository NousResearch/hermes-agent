"""A routine that runs after another one, made in the Routines sheet.

Seeds one routine to follow, opens New routine -> Blank and lists the Frequency choices. A leg that
offers "After another routine" picks it, chooses the seeded routine, shoots the sheet, saves, and shoots
the routine's page; a leg without it (main) shoots the open menu. The stored schedule is read back:

    just desktop-rig shoot scripts/desktop_rig/scenarios/routine_after_routine.py \\
        --expect "main.offered=False" --expect "head.offered=True" --expect "head.stored_kind=after"
"""

import json
import time

CHOICE = "After another routine"

SEED = """(async () => { const api = await import('/src/hermes.ts');
  await api.createCronJob({ name: %s, prompt: 'Collect the overnight news', schedule: '0 7 * * *' }, 'default');
  return true })()"""

JOB = """(async () => { const api = await import('/src/hermes.ts');
  const job = (await api.getCronJobs('all')).find(j => j.name === %s);
  return job ? { kind: job.schedule.kind, follows: job.schedule.job_name, next: job.next_run_at ?? null } : null })()"""

OPTIONS = "[...document.querySelectorAll('[role=option]')].map(e => e.innerText.trim())"


def type_into(leg, selector: str, text: str) -> None:
    leg.click(selector=selector)
    leg.cdp("Input.insertText", text=text)


def pick(leg, box: str, option: str) -> None:
    leg.click(selector=box)
    leg.wait_for(f"{OPTIONS}.includes({json.dumps(option)})", 20, option)
    leg.eval(f"""[...document.querySelectorAll('[role=option]')].find(e => e.innerText.trim() === {json.dumps(option)})
      .setAttribute('data-rig-option', '')""")
    leg.click(selector="[data-rig-option]")
    leg.wait_for("!document.querySelector('[role=option]')", 20, "the menu to close")


def run(leg) -> None:
    token = str(int(time.time()))
    source, name = f"Morning news {token}", f"Top three stories {token}"
    leg.goto("/cron")
    leg.dismiss_first_run()
    time.sleep(2)
    leg.eval(SEED % json.dumps(source))
    leg.goto("/")
    leg.goto("/cron")
    leg.wait_text(source, 40)
    for _ in range(3):
        leg.click("New routine", timeout=40)
        try:
            leg.wait_for("!!document.querySelector('[role=dialog]')", 10, "sheet")
            break
        except TimeoutError:
            continue
    leg.wait_text("Create your own routine", 20)
    leg.eval("""(() => { const r = document.querySelector('[role=dialog] input[type=radio], [role=dialog] [role=radio]');
      (r.closest('label') || r).setAttribute('data-rig-blank', ''); return true })()""")
    leg.click(selector="[data-rig-blank]")
    leg.wait_for("!!document.getElementById('routine-instruction')", 20, "the routine fields")
    type_into(leg, "#routine-name", name)
    type_into(leg, "#routine-instruction", "Pick the three stories that matter and say why")
    leg.click(selector="#routine-frequency [role=combobox]")
    leg.wait_for(f"{OPTIONS}.includes('Every day')", 20, "options")
    offered = CHOICE in leg.eval(OPTIONS)
    leg.record("offered", offered)
    time.sleep(0.5)
    leg.shot("choices")
    if not offered:
        return
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    leg.cdp("Input.dispatchKeyEvent", type="keyUp", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    leg.wait_for("!document.querySelector('[role=option]')", 20, "the menu to close")
    pick(leg, "#routine-frequency [role=combobox]", CHOICE)
    pick(leg, ".routines-when-routine", source)
    leg.wait_text(f"After \u201c{source}\u201d has a result", 20)
    time.sleep(0.8)
    leg.shot("sheet")
    leg.click("Create routine")
    leg.wait_for("!document.querySelector('[role=dialog]')", 30, "the sheet to close")
    leg.wait_for(f"{JOB % json.dumps(name)}.then(j => !!j)", 30, "the saved routine")
    job = leg.eval(JOB % json.dumps(name))
    leg.record("stored_kind", job["kind"])
    leg.record("follows_seeded", job["follows"] == source)
    leg.record("next_run_at", job["next"] or "")
    time.sleep(2)
    leg.shot("saved")
