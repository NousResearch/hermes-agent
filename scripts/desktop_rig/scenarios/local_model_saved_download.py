"""Settings > Providers > Local Models with an interrupted catalog download on disk.

Seed each leg first with a partial the way a killed transfer leaves it (sparse ``.part`` +
``.ranges`` sidecar in the leg home's ``cache/partials``), then shoot the model's row and, where
the row offers it, press Start over:

    just desktop-rig shoot scripts/desktop_rig/scenarios/local_model_saved_download.py \\
        --expect "head.saved_line_present=True" --expect "head.after_start_over_saved=False"

MODEL is the seeded catalog display name (``LOCAL_MODEL_NAME``, default "Qwen3.8 27B").
"""

import os

MODEL = os.environ.get("LOCAL_MODEL_NAME", "Qwen3.8 27B")
ROW = f"""(() => {{
  const title = [...document.querySelectorAll('span')].find(e => e.innerText.trim().startsWith({MODEL!r})
    && e.closest('[data-slot="list-row"], li, .grid, div'))
  if (!title) return null
  let row = title
  while (row && !row.querySelector('button')) row = row.parentElement
  return row
}})()"""


def _row_text(leg):
    return leg.eval(f"(() => {{ const r = {ROW}; return r ? r.innerText : null }})()")


def run(leg):
    leg.goto("/settings?tab=providers&pview=local")
    leg.dismiss_first_run()
    leg.goto("/settings?tab=providers&pview=local")
    # A machine with no model yet leads with the one-click setup card; the catalog is behind it.
    leg.wait_for(f"document.body.innerText.includes('Let me choose') || {ROW} !== null", 90, "Local Models pane")
    if leg.eval("document.body.innerText.includes('Let me choose')"):
        leg.click("Let me choose")
    leg.wait_for(f"{ROW} !== null", 90, f"{MODEL} row")
    leg.eval(f"(() => {{ const r = {ROW}; r.scrollIntoView({{block: 'center'}}); }})()")
    text = _row_text(leg) or ""
    leg.record("row_text", text)
    leg.record("saved_line_present", "already saved from an earlier download" in text)
    leg.shot("local-model-row")
    has_start_over = leg.eval(
        f"(() => {{ const r = {ROW}; return [...r.querySelectorAll('button')].some(b => b.innerText.includes('Start over')) }})()")
    leg.record("start_over_offered", bool(has_start_over))
    if not has_start_over:
        return
    # window.confirm is a native modal CDP cannot answer; accept it for this one click.
    leg.eval("window.confirm = () => true")
    leg.eval(
        f"(() => {{ const r = {ROW}; [...r.querySelectorAll('button')].find(b => b.innerText.includes('Start over')).click() }})()")
    leg.wait_for(f"(() => {{ const r = {ROW}; return r && !r.innerText.includes('already saved') }})()", 30,
                 "row after Start over")
    after = _row_text(leg) or ""
    leg.record("after_start_over_text", after)
    leg.record("after_start_over_saved", "already saved" in after)
    leg.shot("local-model-row-after-start-over")
