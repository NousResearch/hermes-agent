"""How many clicks from the Settings home to six settings people look for, and for which agent.

Real clicks from the home to each setting and Back again, at normal and phone width, for this
device's default agent, a second agent here, and an agent on another machine. A build without the
home's agent rows takes the way it has: the Agents list, the agent, its sheet, More settings.
Needs one saved machine:

    just desktop-rig up --leg main=origin/main --leg head=. --machine "Studio=HEAD"
    just desktop-rig shoot scripts/desktop_rig/scenarios/settings_home_agent_pages.py \\
        --expect "head.most_clicks=2" --expect "head.back=home" --expect "head.studio_saved=77"
"""

import json
import time

HOME = "[data-slot=settings-home]"
# setting -> (home row, the agent page's row and sheet link on a build without home rows, folded)
SETTINGS = {
    "approvals.timeout": ("Safety & Approvals", "Ask before acting", True),
    "checkpoints.enabled": ("Safety & Approvals", "Ask before acting", False),
    "timezone": ("Chat", "Conversation style", False),
    "display.show_reasoning": ("Chat", "Conversation style", False),
    "memory.memory_char_limit": ("Memory & Context", "Memory", True),
    "browser.allow_private_urls": ("Browser & Logins", None, True),
}


def press(leg, scope: str, title: str, clicks: list) -> bool:
    """Click the control in *scope* whose first line is *title*; False when there is none."""
    mark = f"""(() => {{ document.querySelectorAll('[data-rig-target]').forEach(e => e.removeAttribute('data-rig-target'));
      const e = [...document.querySelectorAll({json.dumps(scope)})].find(e => e.getBoundingClientRect().width > 0
        && (e.innerText || e.getAttribute('aria-label') || '').trim().split('\\n')[0].trim() === {json.dumps(title)});
      if (e) e.setAttribute('data-rig-target', ''); return !!e }})()"""
    try:
        leg.wait_for(mark, 12, title)
    except TimeoutError:
        return False
    leg.click(selector="[data-rig-target]")
    clicks.append(title)
    leg.hold(1.2)
    return True


def on_home(leg) -> None:
    leg.goto("/settings")
    leg.wait_for(f"!!document.querySelector('{HOME}')", 20, "the Settings home")
    leg.eval("[...document.querySelectorAll('[data-slot=settings-home-banner] button')][0]?.click()")
    time.sleep(0.8)


def visible(leg, key: str) -> bool:
    """The setting's own row is on screen, not folded and not covered."""
    row = json.dumps(f"setting-field-{key}")
    return bool(leg.eval(f"""(() => {{ const e = document.getElementById({row}); if (!e || e.closest('details:not([open])')) return false;
      e.scrollIntoView({{ block: 'center' }}); const r = e.getBoundingClientRect();
      const hit = document.elementFromPoint(r.x + 24, r.y + r.height / 2);
      return r.height > 0 && !!hit && (e.contains(hit) || hit.contains(e)) }})()"""))


def reach(leg, key: str) -> list:
    row, sheet, folded = SETTINGS[key]
    clicks: list = []
    on_home(leg)
    if leg.eval("[...document.querySelectorAll('.settings-home-row')].some(e => e.innerText.startsWith('Voice'))"):
        press(leg, ".settings-home-row", row, clicks)
    else:
        press(leg, "[data-slot=settings-home-agent-settings-link]", "Go to agent settings", clicks)
        press(leg, ".agent-directory-card", "Hermes", clicks)
        press(leg, ".agent-management button", sheet or "Website logins", clicks)
        press(leg, ".agent-sheet-more", "More settings", clicks) if sheet else None
    leg.hold(1.5)
    if folded and not visible(leg, key):
        press(leg, "summary", "Advanced", clicks)
    try:
        leg.wait_for(f"!!document.getElementById('setting-field-{key}')", 12, key)
    except TimeoutError:
        clicks.append("NOT FOUND")
    if not visible(leg, key):
        clicks.append("NOT VISIBLE")
    return clicks


def back(leg) -> str:
    """Back from an agent page with the app's own shortcut, Alt+Left."""
    for kind in ("rawKeyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="ArrowLeft", code="ArrowLeft", windowsVirtualKeyCode=37, modifiers=1)
    leg.hold(1.5)
    return "home" if leg.eval(f"!!document.querySelector('{HOME}')") else str(leg.eval("location.hash"))


def size(leg, width: int, height: int) -> None:
    leg.cdp("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1, mobile=False)
    time.sleep(1.5)


def use_agent(leg, connection: str, profile: str) -> None:
    owner = json.dumps({"connectionId": connection, "profile": profile})
    leg.eval(f"(async () => (await import('/src/store/profile.ts')).newSessionInAgent({owner}))()")
    leg.wait_for(f"""(async () => {{ const p = await import('/src/store/profile.ts'); const c = await import('/src/store/connections.ts');
      return p.$activeGatewayProfile.get() === {json.dumps(profile)} && (c.$activeConnectionId.get() ?? 'local') === {json.dumps(connection)} }})()""", 40, f"{profile} on {connection}")
    time.sleep(3)


def group(leg):
    return leg.eval("""[...document.querySelectorAll('[data-slot=settings-home] h2, [data-slot=settings-home] h3')]
      .map(e => e.innerText.trim()).filter(t => t.startsWith('Settings for'))""")


def set_timeout(leg, value: str) -> dict:
    """Type a new approval timeout on the page that is open and return the route it was typed on."""
    leg.eval("""(() => { const e = document.querySelector('[id="setting-field-approvals.timeout"] input'); e.focus(); e.select() })()""")
    leg.cdp("Input.insertText", text=value)
    leg.hold(3)
    return leg.eval("Object.fromEntries(new URLSearchParams(location.hash.split('?')[1]))")


def saved(leg, connection: str, profile: str):
    scope = json.dumps({"connectionId": connection, "profile": profile})
    return leg.eval(f"""(async () => (await (await import('/src/api/config.ts')).getHermesConfigRecord({scope})).approvals?.timeout)()""")


def run(leg):
    leg.switch_machine(None)
    leg.dismiss_first_run()
    leg.eval("""(async () => { const { createProfile } = await import('/src/api/profiles.ts');
      await createProfile({ name: 'scout' }).catch(error => { if (!/exist/i.test(String(error))) throw error });
      await (await import('/src/store/profile.ts')).refreshActiveProfile?.() })()""")
    time.sleep(2)
    leg.dismiss_first_run()

    counts, backs = [], []
    for name, width, height in (("wide", 1440, 900), ("phone", 390, 844)):
        size(leg, width, height)
        on_home(leg)
        leg.record(f"{name}_group", group(leg))
        leg.shot(f"{name}-home")
        for key in SETTINGS:
            clicks = reach(leg, key)
            counts.append(99 if "NOT" in " ".join(clicks) else len(clicks))
            leg.record(f"{name}_{key}", " > ".join(clicks))
            leg.shot(f"{name}-{key}")
            backs.append(back(leg))
    size(leg, 1440, 900)
    reach(leg, "timezone")
    press(leg, "[data-slot=global-nav] button, [data-slot=global-nav] a", "Settings", [])
    leg.hold(1.5)
    leg.record("rail_settings", bool(leg.eval(f"!!document.querySelector('{HOME}')")))
    leg.record("most_clicks", max(counts))
    leg.record("back", "home" if set(backs) == {"home"} else sorted(set(backs)))

    studio = leg.eval("""(async () => (await import('/src/store/connections.ts')).$connectionsRegistry.get()
      .connections.find(c => c.label === 'Studio').id)()""")
    for name, connection, profile, value in (("scout", "local", "scout", "55"), ("studio", studio, "default", "77")):
        leg.goto("/")
        use_agent(leg, connection, profile)
        on_home(leg)
        leg.record(f"{name}_group", group(leg))
        leg.shot(f"{name}-home")
        clicks = reach(leg, "approvals.timeout")
        leg.record(f"{name}_path", " > ".join(clicks))
        leg.record(f"{name}_page_trail", leg.eval("document.querySelector('.portal-page-breadcrumb')?.innerText ?? null"))
        if "NOT FOUND" in clicks:
            leg.shot(f"{name}-timeout")
            continue
        route = set_timeout(leg, value)
        leg.record(f"{name}_route", [str(route.get("connection")).replace(studio, "Studio"), route.get("agentProfile")])
        leg.shot(f"{name}-timeout")
        leg.record(f"{name}_saved", saved(leg, connection, profile))
    leg.record("default_untouched", saved(leg, "local", "default"))
    leg.switch_machine(None)
