"""Sidebar search past the loaded page: project-filed hits on two agents, an archived project, an unfiled chat.

    just desktop-rig up --leg base=<merge-base> --leg head=$PWD
    just desktop-rig shoot --run <run> scripts/desktop_rig/scenarios/sidebar_search_projects.py

Setup (outside the UI, disclosed): in this leg's own disposable home, a second profile ``beta``
is created (its directory and the rig's model config), and ``seed_project_search.py`` runs once
per profile with this leg's tree interpreter and that profile's own ``HERMES_HOME``: two projects
via ``projects_db.create_project``, three old chats titled ``Orbit<N> <Agent> <kind> plan``, then
newer filler chats so the old ones sit past the loaded page. Membership is filed through the
Desktop's own ``PATCH /api/sessions/<id>`` ``project_membership`` write (Move to project); only
then is the second project archived via ``projects_db.archive_project``.

Recorded by ``rig_recorder`` from the reload on: the old chats are absent before the search, then
a real search for ``Orbit<N>`` lists each agent's three chats; the records say where each landed
(project section, loose) and whether it wears the archived-project tag.
"""

import importlib.util
import json
import shutil
import subprocess
import time
from pathlib import Path

_spec = importlib.util.spec_from_file_location("rig_recorder", Path(__file__).with_name("rig_recorder.py"))
_rec = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rec)

SEED = Path(__file__).with_name("seed_project_search.py")
AGENTS = {"Alpha": None, "Beta": "beta"}  # label -> profile (None = the leg's default profile)
FILLER = 70

SEARCH_INPUT = """[...document.querySelectorAll('.portal-sidebar input')]
  .find(e => e.getBoundingClientRect().width > 0 && /search/i.test(e.getAttribute('aria-label') || ''))"""

# Where a visible row with this title sits: the project section it is inside (by its header text), and its tags.
PLACE = """(() => { const item = [...document.querySelectorAll('.portal-session-item')]
  .find(e => e.getBoundingClientRect().width > 0 && e.innerText.includes(%s));
  if (!item) return null;
  const group = item.closest('[data-slot="portal-project-group"]');
  const header = group ? group.querySelector('[data-slot="portal-project-row"]') : null;
  const archivedTag = item.querySelector('[data-slot="session-archived-tag"]');
  return { project: header ? header.innerText.split('\\n')[0].trim() : null,
           tag: archivedTag ? archivedTag.innerText.trim() : null } })()"""


def leg_state(leg) -> tuple[dict, Path]:
    run_dir = Path(leg.out_dir).parent
    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8-sig"))
    return next(entry for entry in state["legs"] if entry["name"] == leg.name), run_dir


def profile_home(run_dir: Path, leg, profile: str | None) -> Path:
    home = run_dir / "legs" / leg.name / "home" / ".hermes"
    if profile is None:
        return home
    target = home / "profiles" / profile
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy(home / "config.yaml", target / "config.yaml")
    return target


def seed(leg_entry: dict, home: Path, *args: str) -> dict:
    env = {"HOME": str(home.parent if home.name == ".hermes" else home), "HERMES_HOME": str(home),
           "PYTHONPATH": leg_entry["tree"], "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}
    out = subprocess.run([leg_entry["python"], str(SEED), *args], env=env, cwd=leg_entry["tree"],
                         capture_output=True, text=True, timeout=120, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def file_chat(leg, sid: str, project_id: str, profile: str | None) -> object:
    scope = json.dumps(profile) if profile else "undefined"
    return leg.eval(f"""(async () => {{ const s = await import('/src/api/sessions.ts');
      const write = s.mutateSessionHttp({json.dumps(sid)}, 'PATCH',
        {{ project_membership: {{ state: 'assigned', project_id: {json.dumps(project_id)} }} }}, {scope});
      try {{ const r = await Promise.race([write, new Promise((_, no) => setTimeout(() => no('timeout'), 30000))]);
        return r && (r.project_id ?? r.project_membership ?? 'ok') }} catch (e) {{ return 'error: ' + e }} }})()""")


def search(leg, text: str) -> None:
    if not leg.eval(f"!!{SEARCH_INPUT}"):
        leg.click(selector='.portal-sidebar button[aria-label="Search chats"]')
    leg.wait_for(f"!!{SEARCH_INPUT}", 20, "the search field")
    leg.eval(f"(() => {{ const i = {SEARCH_INPUT}; i.focus(); i.select(); return true }})()")
    leg.cdp("Input.insertText", text=text)


def run(leg):
    leg.switch_machine(None)
    leg.goto("/")
    leg.dismiss_first_run()
    tok = f"{int(time.time()) % 100000}"
    entry, run_dir = leg_state(leg)
    seeded = {}
    for label, profile in AGENTS.items():
        home = profile_home(run_dir, leg, profile)
        seeded[label] = seed(entry, home, label, tok, str(FILLER))
        seeded[label]["profile"] = profile
    for label, info in seeded.items():
        chats, projects = info["chats"], info["projects"]
        leg.record(f"{label}.file_filed", file_chat(leg, chats["filed"], projects["live"], info["profile"]))
        leg.record(f"{label}.file_archived", file_chat(leg, chats["archived"], projects["old"], info["profile"]))
        seed(entry, profile_home(run_dir, leg, info["profile"]), "--archive", projects["old"])

    leg.eval("location.reload()")
    time.sleep(6)
    leg.goto("/")
    leg.assert_redesign_shell()
    recorder = _rec.Recorder(leg)
    try:
        time.sleep(3)
        text = leg.eval("document.querySelector('.portal-sidebar')?.innerText || ''")
        leg.record("absent_before_search", f"Orbit{tok}" not in text)
        leg.shot("before-search")
        search(leg, f"Orbit{tok}")
        leg.wait_for(f"document.querySelector('.portal-sidebar').innerText.includes('Orbit{tok} Beta')", 40, "beta's hits")
        time.sleep(3)
        for label in AGENTS:
            for kind in ("filed", "archived", "unfiled"):
                place = leg.eval(PLACE % json.dumps(f"Orbit{tok} {label} {kind} plan"))
                leg.record(f"{label}.{kind}", place)
        leg.shot("search-results")
        time.sleep(1)
    finally:
        leg.record("video_frames", recorder.stop())
