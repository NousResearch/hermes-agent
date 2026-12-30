"""Open a long stored chat, page back through its history, and count render crashes.

Seed the chat first (any session with a few hundred tool-heavy rows works). The scenario
watches for the error-boundary fallback even when it only flashes for a frame, and counts
``useClientLookup`` / fiber-unmount errors the transcript logs while the chat loads and
while older pages are prepended:

    just desktop-rig shoot scripts/desktop_rig/scenarios/long_chat_open.py \
        --expect "head.lookup_errors=0" --expect "head.fallback_flashes=0"
"""

import os

CHAT = os.environ.get("RIG_CHAT", "Long tool chat")
NEWEST = os.environ.get("RIG_NEWEST", "Answer 119")

WATCH = """(() => {
  if (window.__rigWatch) return true
  const w = window.__rigWatch = { errors: [], flashes: 0 }
  const keep = args => {
    const text = args.map(a => (a && a.message) || String(a)).join(' ')
    if (/useClientLookup|unmount a fiber|failed to render/.test(text)) w.errors.push(text.slice(0, 200))
  }
  const err = console.error.bind(console)
  console.error = (...args) => { keep(args); err(...args) }
  window.addEventListener('error', e => keep([e.error || e.message]))
  new MutationObserver(() => {
    if (document.body.innerText.includes('failed to render')) w.flashes += 1
  }).observe(document.body, { childList: true, subtree: true, characterData: true })
  return true
})()"""

SCROLL_TOP = """(() => {
  const box = [...document.querySelectorAll('*')]
    .filter(e => e.scrollHeight > e.clientHeight + 50 && /auto|scroll/.test(getComputedStyle(e).overflowY)
      && e.querySelector('[data-message-id], [data-role]'))
    .sort((a, b) => b.scrollHeight - a.scrollHeight)[0]
  if (!box) return null
  box.scrollTop = 0
  box.dispatchEvent(new Event('scroll'))
  return box.scrollHeight
})()"""

OLDEST_VISIBLE = """(() => {
  const n = [...document.body.innerText.matchAll(/Answer (\\d+)\\./g)].map(m => +m[1])
  return n.length ? Math.min(...n) : null
})()"""


COMPOSER = """(() => {
  const el = [...document.querySelectorAll('textarea, [contenteditable="true"]')]
    .find(e => e.getBoundingClientRect().width > 200)
  if (!el) return false
  el.focus()
  return true
})()"""

MESSAGE_IDS = "[...document.querySelectorAll('[data-message-id]')].map(e => e.getAttribute('data-message-id'))"


NEWEST_ID = """(() => {
  const el = [...document.querySelectorAll('[data-message-id]')]
    .filter(e => e.innerText.includes(%r)).pop()
  return el ? el.getAttribute('data-message-id') : null
})()"""


def send(leg, text):
    leg.wait_for(COMPOSER, 30, "the composer")
    leg.cdp("Input.insertText", text=text)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def run(leg):
    leg.switch_machine(None)
    leg.goto("/")
    leg.eval(WATCH)
    leg.click(CHAT)
    leg.wait_text(NEWEST, 60)
    leg.eval("new Promise(r => setTimeout(r, 3000))")
    leg.record("errors_after_open", list(leg.eval("window.__rigWatch.errors")))
    leg.shot("chat-open")
    leg.record("ids_before_send", leg.eval(MESSAGE_IDS)[-4:])
    for turn in range(int(os.environ.get("RIG_TURNS", "2"))):
        send(leg, f"rig follow-up {turn}")
        leg.eval("new Promise(r => setTimeout(r, 8000))")
    leg.record("ids_after_send", leg.eval(MESSAGE_IDS)[-6:])
    leg.record("errors_after_send", list(leg.eval("window.__rigWatch.errors"))[:6])
    leg.shot("chat-after-reply")
    leg.record("newest_id_before_paging", leg.eval(NEWEST_ID % NEWEST))
    leg.record("rows_before_paging", len(leg.eval(MESSAGE_IDS)))
    for _ in range(8):
        leg.eval(SCROLL_TOP)
        leg.eval("new Promise(r => setTimeout(r, 1500))")
    leg.record("rows_after_paging", len(leg.eval(MESSAGE_IDS)))
    leg.record("newest_id_after_paging", leg.eval(NEWEST_ID % NEWEST))
    leg.record("oldest_answer_loaded", leg.eval(OLDEST_VISIBLE))
    watch = leg.eval("window.__rigWatch")
    leg.record("lookup_errors", sum("useClientLookup" in e for e in watch["errors"]))
    leg.record("fiber_errors", sum("unmount a fiber" in e for e in watch["errors"]))
    leg.record("fallback_flashes", watch["flashes"])
    leg.record("error_samples", watch["errors"][:6])
    leg.shot("chat-paged-back")
