"""Approval cards in a named bot's chat, answered with the keyboard only and read as a screen reader reads them.

Makes a second agent named Ada, opens her bot chat, and has the fake model (``steps.json``, see
scripts/desktop_rig/fake_provider.py) ask for one command, then with a helper for two at once, with the message box
popped out of the chat. No pointer touches a card: Tab reaches it and Enter presses Reject. It records each card's name from Chromium's accessibility tree, every line put into a live
region (repeats included) and where the keyboard lands:

    just desktop-rig up --leg a11ybase=origin/main --leg a11yhead=.
    just desktop-rig shoot --run <run> scripts/desktop_rig/scenarios/approval_keyboard_a11y.py \\
        --expect "a11yhead.one_card=Ada asks to run a command" --expect "a11yhead.one_arrivals=1" \\
        --expect "a11yhead.one_focus_after=this chat's message box" --expect "a11yhead.two_arrivals=2" \\
        --expect "a11yhead.two_first_focus_after=card: Ada asks to run a command · 2 of 2" \\
        --expect "a11yhead.two_focus_after=this chat's message box, popped out"
"""

import json
import time

ONE = "Please clear out the old build folder"
TWO = "Now tidy up the images and the audio"


def _call(name: str, **arguments) -> str:
    return "rig-tool-call: " + json.dumps({"name": name, "arguments": arguments})


# One agent asks for one thing at a time, so a helper it started asks beside it.
HELPER = "Clear the unused images"
TWO_STEPS = " ".join([_call("delegate_task", tasks=[{"goal": HELPER}]), _call("terminal", command="sleep 6"),
                      _call("terminal", command="rm -rf ./tmp-audio")])
STEPS = {ONE: "I need to delete it. > rm -rf ./old-build | I left the build folder alone.",
         HELPER: "> rm -rf ./tmp-images | I left the images alone.",
         TWO: TWO_STEPS + " | I left both folders alone."}

CARD = """[...document.querySelectorAll('[data-slot="tool-approval-card"]')]
  .find(e => e.getBoundingClientRect().width > 0 && !e.closest('[aria-hidden=true],[inert]'))"""
EDITOR = """[...document.querySelectorAll('[data-slot="composer-rich-input"]')]
  .find(e => e.getBoundingClientRect().width > 0 && !e.closest('[inert]'))"""

# What a screen reader reads: an atomic region whole, once per change; any other region each added line.
# Nothing is dropped for having been said before, so a line announced twice is counted twice.
WATCH = """(() => {
  window.__spoken = [];
  if (window.__watching) return;
  window.__watching = true;
  const LIVE = '[aria-live]:not([aria-live=off]),[role=status],[role=alert],[role=log]';
  const say = text => { text = (text || '').trim(); if (text) window.__spoken.push(text) };
  new MutationObserver(records => {
    const whole = new Set();
    for (const {addedNodes, target, type} of records) {
      const at = target.nodeType === 1 ? target : target.parentElement, region = at?.closest(LIVE);
      if (region && region.getAttribute('aria-atomic') !== 'false' && !region.matches('[role=log]')) whole.add(region);
      else if (region && type === 'characterData') say(target.data);
      else for (const node of addedNodes) {
        if (region) say(node.textContent);
        else if (node.nodeType === 1) for (const e of [node, ...node.querySelectorAll('*')]) if (e.matches(LIVE)) whole.add(e);
      }
    }
    for (const region of whole) if (region.isConnected) say(region.textContent);
  }).observe(document.body, {subtree: true, childList: true, characterData: true}) })()"""

FOCUS = """(() => {
  const at = document.activeElement, stack = [...document.querySelectorAll('[data-slot="tool-approval-stack"]')]
    .find(e => e.closest('[data-composer-surface-id]')?.getBoundingClientRect().width > 0);
  if (!at || at === document.body) return 'the page body (lost)';
  const card = at.closest('[data-slot="tool-approval-card"]');
  if (card) return 'card: ' + (at === card ? card.getAttribute('aria-label') : at.getAttribute('aria-label') || at.innerText.trim());
  const host = at.closest('[data-composer-owner]');
  if (!host || !at.matches('[data-slot="composer-rich-input"]')) return at.tagName + ' ' + (at.getAttribute('aria-label') || at.innerText || '').trim().slice(0, 60);
  const mine = host.dataset.composerOwner === stack?.closest('[data-composer-surface-id]').dataset.composerSurfaceId;
  return (mine ? "this chat's message box" : 'another message box') + (host.parentElement === document.body ? ', popped out' : '') })()"""


def _key(leg, key: str, vk: int, shift: bool = False) -> None:
    # Enter carries its character: a focused button is pressed by it, and rawKeyDown never sends one.
    down = {"type": "keyDown", "text": "\r"} if key == "Enter" else {"type": "rawKeyDown"}
    for event in (down, {"type": "keyUp"}):
        leg.cdp("Input.dispatchKeyEvent", key=key, code=key, windowsVirtualKeyCode=vk, modifiers=8 if shift else 0, **event)
    time.sleep(0.25)


def _open_ada(leg) -> None:
    """Make the agent Ada with manual approvals, then open her bot chat."""
    home = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes"
    ada = home / "profiles" / "ada"
    leg.eval("""(async () => { const { createProfile } = await import('/src/api/profiles.ts');
      await createProfile({ name: 'ada' }).catch(error => { if (!/exist/i.test(String(error))) throw error }) })()""")
    config = (home / "config.yaml").read_text(encoding="utf-8-sig")
    model = config[config.index("model:"):config.index("nous:")]
    (ada / "config.yaml").write_text(model + "approvals:\n  mode: manual\n", encoding="utf-8")
    (ada / "SOUL.md").write_text("You are Ada.\n", encoding="utf-8")
    (ada / "profile.yaml").write_text("display_name: Ada\nui_meta:\n  hermes-bots:\n    title: Ada\n", encoding="utf-8")
    leg.eval("""(async () => { const data = await import('/src/plugins/hermes-bots/data.ts');
      for (let i = 0; i < 30; i++) { await data.primeRoster();
        const bot = (data.$lastRoster.get() || []).find(row => row.name === 'ada');
        const { openBotCanonicalChat } = await import('/src/plugins/hermes-bots/canonical-chat.ts');
        // The gateway takes a moment to serve an agent that was just made.
        if (bot && await openBotCanonicalChat(bot).catch(() => null)) return true;
        await new Promise(done => setTimeout(done, 1000)) }
      throw new Error('Ada’s chat never opened') })()""")
    time.sleep(4)
    leg.dismiss_first_run()


def _ask(leg, name: str, text: str, cards: int) -> None:
    """Send *text*, wait for its cards, and read what was announced and what the front card is called."""
    leg.wait_for(f"!!({EDITOR})", 60, "the message box")
    leg.eval(f"({EDITOR}).focus()")
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.5)
    leg.eval(WATCH)
    _key(leg, "Enter", 13)
    leg.wait_for(f"!!({CARD})", 90, "the approval card")
    leg.wait_for(f"Number(({CARD}).closest('[data-stack-count]').dataset.stackCount) >= {cards}", 30, f"{cards} cards")
    time.sleep(2)
    spoken = leg.eval("window.__spoken.splice(0)")
    leg.record(f"{name}_spoken", spoken)
    leg.record(f"{name}_arrivals", sum(1 for line in spoken if "Approval needed" in line or "Needs your input" in line))
    leg.cdp("Accessibility.enable")
    node = leg.cdp("Runtime.evaluate", expression=CARD)["result"]
    own = leg.cdp("Accessibility.getPartialAXTree", objectId=node["objectId"], fetchRelatives=False)["nodes"][0]
    leg.record(f"{name}_card", own.get("name", {}).get("value") or "(no name)")
    leg.record(f"{name}_card_description", own.get("description", {}).get("value") or "(none)")


def _reject(leg, name: str, last: bool) -> None:
    """Tab to Reject (backwards from the message box, forwards from the card), press Enter, and record
    the announcement and the focus."""
    back = not leg.eval(f"({CARD}) === document.activeElement")
    if back:  # main leaves the keyboard nowhere after an answer; start again from the message box
        leg.eval(f"({EDITOR}).focus()")
    for _ in range(25):
        if leg.eval("document.activeElement?.matches('[data-approval-deny]')"):
            break
        _key(leg, "Tab", 9, shift=back)
    else:
        raise RuntimeError(f"[{leg.name}] Tab never reached Reject; focus is on {leg.eval(FOCUS)}")
    leg.shot(f"{name}-reject-focused")
    front = leg.eval(f"({CARD}).dataset.requestId")
    _key(leg, "Enter", 13)
    leg.wait_for(f"({CARD})?.dataset.requestId !== {json.dumps(front)}", 30, "the answered card to leave")
    time.sleep(3 if last else 1.5)
    leg.record(f"{name}_after", leg.eval("window.__spoken.splice(0)"))
    leg.record(f"{name}_focus_after", leg.eval(FOCUS))
    leg.shot(f"{name}-answered")


def run(leg):
    (leg.out_dir.parent / "steps.json").write_text(json.dumps(STEPS), encoding="utf-8")
    leg.dismiss_first_run()
    _open_ada(leg)
    _ask(leg, "one", ONE, 1)
    _reject(leg, "one", last=True)

    # Settings > Appearance offers the pop-out; the scenario sets the same two saved choices.
    leg.eval("""(async () => { const p = await import('/src/store/composer-popout.ts');
      p.setComposerPopoutGesturesEnabled(true); p.setComposerPoppedOut(true) })()""")
    time.sleep(1.5)
    _ask(leg, "two", TWO, 2)
    _reject(leg, "two_first", last=False)
    _reject(leg, "two", last=True)
    leg.eval("(async () => (await import('/src/store/composer-popout.ts')).setComposerPopoutGesturesEnabled(false))()")
