"""Which agent Ask Hermes asks, with two machines, two agents here and a group chat.

From each screen it asks one question in the command palette, then finds that question in the
databases of every agent on both machines and records what the row said and where it landed.
Needs exactly one saved machine:

    just desktop-rig up --leg head=. --machine "Studio=HEAD"
    just desktop-rig shoot scripts/desktop_rig/scenarios/palette_ask_destination.py \\
        --expect "head.group_landed=here/default" --expect "head.remote-chat_landed=Studio/default"
"""

import json
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from palette_ask_hermes import COMPOSER, enter, key, palette, close_palette

ROW = """(() => { const row = [...document.querySelectorAll('[role=dialog] [cmdk-item]')]
  .find(e => e.innerText.startsWith('Ask Hermes')); return row ? [...row.querySelectorAll(':scope > span')].map(e => e.innerText.trim()) : null })()"""
READY = """!!document.querySelector('[role=dialog] [cmdk-item][aria-selected="true"]')?.innerText.startsWith('Ask Hermes')"""
GROUP = """(async () => {
  const home = { connectionId: 'local', profile: 'default' };
  const data = await import('/src/plugins/hermes-bots/data.ts'); await data.primeRoster();
  const { durableGroupChatMembers } = await import('/src/plugins/hermes-bots/group-membership.ts');
  const members = durableGroupChatMembers(data.$lastRoster.get().filter(bot => bot.connectionId === 'local'));
  const { createCanonicalGroup } = await import('/src/plugins/hermes-bots/canonical-groups.ts');
  const created = await createCanonicalGroup(home, 'Picnic room', members);
  (await import('/src/plugins/hermes-bots/canonical-group-registry.tsx')).registerCanonicalGroup(home, created.room, { created: true });
  return members.length })()"""


def landed(leg, text: str) -> str:
    """The machine/agent whose database holds *text* as a user message."""
    root = leg.out_dir.parent / "legs" / leg.name
    (studio,) = (root / "machines").iterdir()
    homes = {"here": root / "home/.hermes", "Studio": studio / "home/.hermes"}
    found = []
    for machine, home in homes.items():
        for db in [home / "state.db", *home.glob("profiles/*/state.db")]:
            if not db.is_file():
                continue
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            count = con.execute("select count(*) from messages where role = 'user' and content = ?", (text,)).fetchone()[0]
            con.close()
            found += [f"{machine}/{'default' if db.parent == home else db.parent.name}"] * count
    return ", ".join(found) or "nowhere"


def wait_landed(leg, text: str) -> str:
    for _ in range(40):
        where = landed(leg, text)
        if where != "nowhere":
            return where
        time.sleep(0.5)
    return "nowhere"


def start_chat(leg, connection: str, profile: str, text: str) -> None:
    owner = {"connectionId": connection, "profile": profile}
    leg.eval(f"(async () => (await import('/src/store/profile.ts')).newSessionInAgent({json.dumps(owner)}))()")
    time.sleep(4)
    leg.eval(f"({COMPOSER}).focus()")
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.5)
    enter(leg)
    where = wait_landed(leg, text)
    leg.record(f"setup_{text.split(' ')[0]}", where)
    time.sleep(2)


def open_chat(leg, title: str) -> None:
    leg.goto("/")
    row = f'[data-slot="row-button"][aria-label^="{title}"]'
    for _ in range(4):
        if leg.eval(f"!!document.querySelector({json.dumps(row)})"):
            break
        leg.eval("[...document.querySelectorAll('button')].filter(e => e.innerText.startsWith('Show more')).forEach(e => e.click())")
        time.sleep(1.5)
    leg.click(selector=row)
    time.sleep(2)


def open_group(leg) -> None:
    leg.click(selector='[data-slot="canonical-group-row"][aria-label="Picnic room"]')
    time.sleep(2.5)


def ask(leg, name: str, tok: str, shot: bool = True) -> None:
    text = f"where is the {name} setting {tok}"
    palette(leg, text)
    leg.wait_for(READY, 60, "every list to load, which lets the row be chosen")
    leg.record(f"{name}_row", leg.eval(ROW))
    if shot:
        leg.shot(f"{name}-row")
    enter(leg)
    leg.record(f"{name}_landed", wait_landed(leg, text))
    time.sleep(2)
    if shot:
        leg.shot(f"{name}-sent")
    close_palette(leg)


def new_chat_target(leg) -> str:
    """Press the New chat shortcut and read which agent the fresh chat belongs to."""
    key(leg, "n", 78, modifiers=2)
    time.sleep(3)
    return leg.eval("""(async () => { const p = await import('/src/store/profile.ts');
      const r = p.resolveNewChatOwnerRoute(); return r ? r.connectionId + '/' + r.profile : null })()""")


def run(leg):
    leg.switch_machine(None)
    leg.goto("/")
    leg.dismiss_first_run()
    leg.assert_redesign_shell()
    tok = f"r{int(time.time())}"
    studio = leg.eval("""(async () => (await import('/src/store/connections.ts')).$connectionsRegistry.get()
      .connections.find(c => c.label === 'Studio').id)()""")
    leg.eval("""(async () => { const { createProfile } = await import('/src/api/profiles.ts');
      await createProfile({ name: 'scout' }).catch(error => { if (!/exist/i.test(String(error))) throw error });
      await (await import('/src/store/profile.ts')).refreshActiveProfile?.() })()""")
    config = leg.out_dir.parent / "legs" / leg.name / "home/.hermes/profiles/scout/config.yaml"
    held = config.read_text(encoding="utf-8-sig") if config.is_file() else ""
    if "auxiliary:" not in held:  # keep the chats findable by the title they start with
        config.write_text(held + "\nauxiliary:\n  title_generation:\n    enabled: false\n", encoding="utf-8")
    leg.eval("location.reload()")
    time.sleep(8)
    leg.assert_redesign_shell()
    leg.dismiss_first_run()
    start_chat(leg, "local", "default", f"Budget {tok}")
    leg.dismiss_first_run()
    start_chat(leg, "local", "scout", f"Trail {tok}")
    start_chat(leg, studio, "default", f"Warehouse {tok}")
    if not leg.eval("""!!document.querySelector('[data-slot="canonical-group-row"][aria-label="Picnic room"]')"""):
        leg.record("group_members", leg.eval(GROUP))
    leg.switch_machine(None)

    open_chat(leg, f"Warehouse {tok}")
    ask(leg, "remote-chat", tok)
    open_chat(leg, f"Trail {tok}")
    ask(leg, "second-agent", tok)

    # The review's steps: a remote chat, then a group chat of this device's agents.
    open_chat(leg, f"Warehouse {tok}")
    open_group(leg)
    leg.start_video(leg.out_dir / f"{leg.name}-group")
    leg.hold(1)
    ask(leg, "group", tok)
    leg.stop_video()

    for name, route in (("settings", "/settings"), ("library", "/artifacts"), ("agents", "/profiles"),
                        ("agent-page", "/settings?agentProfile=scout&connection=local")):
        open_chat(leg, f"Warehouse {tok}")
        leg.goto(route)
        time.sleep(2)
        ask(leg, name, tok)

    # Another chat comes to the front after the row was drawn and before React draws it again.
    open_chat(leg, f"Budget {tok}")
    open_chat(leg, f"Warehouse {tok}")
    text = f"where is the switched setting {tok}"
    palette(leg, text)
    leg.wait_for(READY, 60, "the row")
    leg.record("switched_row", leg.eval(ROW))
    leg.eval(f"""(async () => {{ const s = await import('/src/store/session.ts');
      const budget = s.$sessions.get().find(r => (r.title || r.preview || '').startsWith({json.dumps(f"Budget {tok}")})).id;
      s.$selectedStoredSessionId.set(budget);
      [...document.querySelectorAll('[role=dialog] [cmdk-item]')].find(e => e.innerText.startsWith('Ask Hermes')).click() }})()""")
    leg.record("switched_landed", wait_landed(leg, text))
    close_palette(leg)

    # Where the New chat shortcut goes from the same screens. It re-homes the window, so each starts over.
    # (On the Agents page the shortcut opens New agent instead.)
    for name, route in (("settings", "/settings"), ("library", "/artifacts"), ("group", None)):
        leg.switch_machine(None)
        open_chat(leg, f"Warehouse {tok}")
        if route:
            leg.goto(route)
        else:
            open_group(leg)
        time.sleep(2)
        leg.record(f"{name}_new_chat", str(new_chat_target(leg)).replace(studio, "Studio").replace("local/", "here/"))

    # That last New chat left the window on the other machine: a group still asks this device.
    open_group(leg)
    ask(leg, "group-window-remote", tok, shot=False)
