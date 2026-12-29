// First USEFUL progress: when does the user see evidence of the work, not just an echo?
//
// `first-token` stops at the first growth of an assistant row, which a "Waiting for …" placeholder
// satisfies in ~100 ms however long the real work takes. This scenario replays a tool-first turn
// and times, from Enter, the acknowledgement, the first evidence (text only this turn's work can
// produce, once it is on screen), the complete answer, and how long the finished answer took to paint after the model
// finished. Each frame is classified in the page (shown / evidence / final / working), so no
// transcript text crosses CDP; output is durations only (lib/progress.mjs). Every turn carries a
// unique `[turn:<id>]` tag, and the model's completion is matched by that id in the provider log,
// so concurrent runs sharing one log never lend each other a completion time.
//
// Fixtures: `cold` (first turn of a new chat), `warm` (next turn in that chat), `reconnect` (a turn
// right after the app re-dials its gateway, the Reconnect action's path). Opt-in `stalled`: the
// re-dialled socket holds the turn's own answer frames (from the frame completing `--answer`) for
// `--hold-ms` (default 2500) after the model finished, so the delay must land in paint_lag_ms, not in
// generation; a stalled sample whose hold never fired is rejected. A reconnect or stalled turn
// only counts after a real re-dial (a new socket opened and connected); with --provider-log every
// turn must find its own completion.
//
// Spend-free against a desktop-rig leg, whose fake model replays `[replay:tool-first]` as a
// terminal `sleep 2` call and then a streamed `REPLAY-ANSWER …`:
//
//   node scripts/perf/run.mjs first-progress --port <leg cdp> --dev-port <leg vite> \
//     --provider-log <rig run>/requests.jsonl
//
// Against another backend pass `--prompt`, `--evidence 'a|b'` and `--answer` for its own replay (the answer
// always counts as evidence too: qualifyingMarkers).

import { requireDriver, SELECTORS, sleep, typeIntoComposer } from '../lib/cdp.mjs'
import { assertComposerHolds, waitForComposerReady } from '../lib/composer-ready.mjs'
import { handBack, ownerWire, readOwner, settleOwnedTurn } from '../lib/owned-turn.mjs'
import { progressTimeline } from '../lib/progress.mjs'
import { summarize } from '../lib/stats.mjs'
import { completionAt, newRunId, turnId } from '../lib/turn-log.mjs'

const REPLAY = {
  prompt: 'time a tool-first turn [replay:tool-first]',
  evidence: 'sleep 2|REPLAY-ANSWER',
  answer: 'REPLAY-ANSWER the tool-first replay finished and the result is ready.'
}

// Samples the MEASURED turn only, at the animation frame after each DOM change, session change, scroll or resize, and
// classifies it in the page: { at, bound, ambiguous, front, shown, evidence, final, working }. A sample is
// kept when its class changes.
// Which turn is measured comes from the app's own send, never from what the screen happens to show:
//   session : the gateway session of the app's prompt.submit carrying this turn's generated [turn:<id>]
//             tag (lib/owned-turn.mjs ownerWire, the record cleanup also uses). Unbound until that request
//             is sent; ambiguous if the tag was submitted more than once or into more than one session.
//   pair    : read only while that session is the chat in front (`activeSession()`), and only the pair
//             whose user message holds the tag; two such pairs are ambiguous. Another chat in front, a
//             newer pair, a completed chat with the same prompt and answer: none is this turn. Before the
//             send is bound (a new chat creates its session first) the tagged echo counts as `shown` only.
//   working : that session's own busy state (`sessionBusy`), never the foreground chat's.
// `shown` reads the whole pair (the user's own echo is acknowledgement). `evidence` reads the work: the
// pair's text outside its user message(s), so a tool row naming the replayed command counts. The answer is
// read only in what the assistant wrote for the user, its reply text parts (SELECTORS.replyContent inside
// an assistant message), per message (its data-message-id) in paint order: `replies` is
// [{ message, answers: [bool per reply text part] }]. A tool row, status line or reasoning holding the
// answer text is evidence, never the answer. Which reply part is the turn's FINAL answer is decided only once
// the turn has settled (turnSegments, attributeFinal).
// With `inView(el, text)` (the recorder's textInView) every useful-progress text goes through ONE visibility decision:
// each answer part records whether its answer is on screen (`visible`, so final is credited only where it was seen),
// and `evidenceSeen` says whether any qualifying evidence text is on screen: true if one is, false if none is (only
// mounted, scrolled away, clipped, collapsed or covered), null when that cannot be established. Each marker is looked
// up in the deepest elements of the work whose text holds it, so a long container intersecting the viewport never
// stands in for the text itself. `evidence` stays the structural fact (some qualifying text is mounted).
// Self-contained: serialized into the page.
export function classifyPair(pair, { evidence, answer, userSelector, assistantSelector, replySelector, inView = null }) {
  if (!pair) {
    return inView ? { shown: false, evidence: false, evidenceSeen: false, replies: [] } : { shown: false, evidence: false, replies: [] }
  }

  // the work: the pair's elements holding no user message (each with its painted text)
  const units = []

  const visit = el => {
    if (el.matches(userSelector)) {
      return ''
    }

    if (!el.querySelector(userSelector)) {
      units.push(el)

      return el.innerText
    }

    return [...el.children].map(visit).join('\n')
  }

  const work = visit(pair)

  const replies = [...pair.querySelectorAll(assistantSelector)].map(a => {
    const parts = [...a.querySelectorAll(replySelector)]
    const answers = parts.map(r => r.innerText.includes(answer))

    // with `inView`: for each part holding the answer, whether that answer is in the transcript viewport (true /
    // false), or null when that cannot be established; null for the other parts
    return inView
      ? { message: a.getAttribute('data-message-id'), answers, visible: parts.map((r, i) => (answers[i] ? inView(r, answer) : null)) }
      : { message: a.getAttribute('data-message-id'), answers }
  })

  const mounted = evidence.some(e => work.includes(e))
  const result = { shown: pair.innerText.trim() !== '', evidence: mounted, replies }

  if (!inView) {
    return result
  }

  // the deepest elements of the work holding a marker in their painted text (no child element holds it whole)
  const holders = (el, marker) => {
    if (!el.innerText.includes(marker)) {
      return []
    }

    const deeper = [...el.children].flatMap(c => holders(c, marker))

    return deeper.length ? deeper : [el]
  }

  let seen = false

  for (const marker of evidence) {
    for (const el of units.flatMap(u => holders(u, marker))) {
      const v = inView(el, marker)

      if (v === true) {
        return { ...result, evidenceSeen: true }
      }

      if (v === null) {
        seen = null
      }
    }
  }

  return { ...result, evidenceSeen: mounted ? seen : false }
}

// Is this text (the answer in a reply part, or an evidence marker in the element holding it) on screen? true / false,
// or null when it cannot be established: the one visibility decision for all useful progress. The renderer keeps
// recent turns mounted off screen and holds the reader's scroll (list.tsx, use-reader-hold.ts), so a mounted element,
// or a long container intersecting the viewport, is not seen text. Every occurrence of the text in the element counts
// (true if any is seen). Read-only, never scrolls:
//   * its transcript viewport (the closest `viewportSelector` ancestor) and a visible document, else null;
//   * the text's own range inside the element (its text nodes' concatenation), else null;
//   * each line box of that range clipped by the window, the viewport and every ancestor up to it that clips
//     (overflow other than visible), and a hit test at points of each clipped box that lands inside the part
//     (so the composer, a sticky bubble or another overlay covering it does not count): true if any lands, else
//     false (scrolled away, clipped, hidden, collapsed or covered). The hit stack is read top down and an element
//     whose own box paints nothing there (no text of its own, not replaced, transparent background, no image,
//     inset shadow, visible border or backdrop filter) hides nothing and is looked through: the transcript's
//     wheel-scroll shield (use-wheel-scroll-hover-rest) and the composer dock's transparent padding take hit tests
//     over a line the reader can see.
// Self-contained: serialized into the page.
export function textInView(part, text, viewportSelector, doc) {
  const view = doc.defaultView
  const viewport = part.closest(viewportSelector)

  if (!viewport || !view || doc.visibilityState !== 'visible') {
    return null
  }

  const walker = doc.createTreeWalker(part, 4) // NodeFilter.SHOW_TEXT
  const nodes = []
  let painted = ''

  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    nodes.push({ node, start: painted.length })
    painted += node.data
  }

  const starts = []

  for (let k = painted.indexOf(text); k >= 0; k = painted.indexOf(text, k + 1)) {
    starts.push(k)
  }

  if (starts.length === 0) {
    return null
  }

  const at = offset => {
    const hit = nodes.findLast(n => n.start <= offset) ?? nodes[0]

    return [hit.node, Math.min(offset - hit.start, hit.node.data.length)]
  }

  if (typeof part.checkVisibility === 'function' && !part.checkVisibility({ opacityProperty: true, visibilityProperty: true })) {
    return false
  }

  const meet = (a, b) => ({ left: Math.max(a.left, b.left), top: Math.max(a.top, b.top), right: Math.min(a.right, b.right), bottom: Math.min(a.bottom, b.bottom) })
  let clip = meet({ left: 0, top: 0, right: view.innerWidth, bottom: view.innerHeight }, viewport.getBoundingClientRect())

  for (let el = part.parentElement; el && el !== viewport; el = el.parentElement) {
    const style = view.getComputedStyle(el)

    if (style.overflowX !== 'visible' || style.overflowY !== 'visible') {
      clip = meet(clip, el.getBoundingClientRect())
    }
  }

  // Does this element's OWN box paint over the point (its descendants are separate entries of the hit stack)? Its own
  // text, a replaced element, a background, an inset shadow, a visible border or a backdrop filter paint; a
  // container that is only a transparent box around other elements (the composer dock's padding, the wheel-scroll
  // shield) paints nothing of its own and is looked through.
  const none = c => !c || c === 'transparent' || /^rgba\(.*,\s*0\)$/.test(c) || /\/\s*0\)$/.test(c)
  const replaced = /^(IMG|VIDEO|CANVAS|SVG|IFRAME|EMBED|OBJECT|INPUT|TEXTAREA|SELECT|BUTTON)$/i
  const clear = el => {
    if (replaced.test(el.tagName || '') || [...(el.childNodes || [])].some(n => n.nodeType === 3 && n.data.trim() !== '')) {
      return false
    }

    const st = view.getComputedStyle(el)

    return none(st.backgroundColor) && st.backgroundImage === 'none' && !/inset/.test(st.boxShadow || '') &&
      (!st.backdropFilter || st.backdropFilter === 'none') &&
      ['Top', 'Right', 'Bottom', 'Left'].every(side => !(parseFloat(st[`border${side}Width`]) > 0) || none(st[`border${side}Color`]))
  }

  const sees = (x, y) => {
    const stack = typeof doc.elementsFromPoint === 'function' ? doc.elementsFromPoint(x, y) : [doc.elementFromPoint(x, y)]

    for (const el of stack) {
      if (!el) {
        return false
      }

      if (part.contains(el)) {
        return true
      }

      if (!clear(el)) {
        return false
      }
    }

    return false
  }

  for (const from of starts) {
    const range = doc.createRange()
    range.setStart(...at(from))
    range.setEnd(...at(from + text.length))

    for (const box of range.getClientRects()) {
      const seen = meet(box, clip)

      if (seen.right - seen.left < 1 || seen.bottom - seen.top < 1) {
        continue
      }

      const y = (seen.top + seen.bottom) / 2
      const xs = [(seen.left + seen.right) / 2, seen.left + 1, seen.right - 1]

      if (xs.some(x => sees(x, y))) {
        return true
      }
    }
  }

  return false
}

// The turn's reply text segments, keyed by message/part structure, never by text: `<tool calls before it>.<its
// ordinal among the text parts after that many calls>` over the turn's messages (turnParts: [{ id, parts:
// [{ kind: 'text' | 'tool' | 'other', empty }] }]). The key survives the live bubbles being replaced by the
// stored merged message (new message ids, same parts) and tells a note before a tool call from the final
// text after it, whatever either says. Returns { byMessage: { [id]: [key per non-empty text part] }, last }.
// Self-contained: serialized into the page.
export function turnSegments(parts) {
  const byMessage = {}
  const ordinal = {}
  let tools = 0
  let last = null

  for (const message of parts || []) {
    const keys = []

    for (const part of message.parts) {
      if (part.kind === 'tool') {
        tools += 1
      } else if (part.kind === 'text' && !part.empty) {
        ordinal[tools] = (ordinal[tools] ?? -1) + 1
        last = `${tools}.${ordinal[tools]}`
        keys.push(last)
      }
    }

    byMessage[message.id] = keys
  }

  return { byMessage, last }
}

// The segment keys a sample shows holding the answer: each painted reply text part mapped to its part by
// its own message's data-message-id and its place among that message's non-empty text parts. While the turn
// works nothing folds and the store may be ahead of the paint by parts appended at the end, so parts align
// from the start; once it has settled, notes may have folded away ahead of the final text, so they align from
// the end. A message the store does not hold, or with more painted parts than stored ones, maps to nothing.
// Self-contained: serialized into the page.
// `which` picks the parts: 'answer' (painted holding the answer), 'visible' (and that answer in the viewport) or
// 'unknown' (holding it, its visibility not established; a frame recorded without visibility counts as unknown).
export function answerSegments(replies, segments, working, which = 'answer') {
  const keys = []

  for (const { message, answers, visible } of replies) {
    const texts = segments.byMessage[message]

    if (!texts || answers.length > texts.length) {
      continue
    }

    const offset = working ? 0 : texts.length - answers.length
    const seen = i => (visible ? visible[i] : null)
    const pick = (has, i) => has && (which === 'answer' || (which === 'visible' ? seen(i) === true : seen(i) !== true && seen(i) !== false))
    answers.forEach((has, i) => pick(has, i) && keys.push(texts[offset + i]))
  }

  return keys.sort()
}

// The measured turn's identity in the page: { bound, ambiguous, session, pair }. Self-contained.
export function measuredTurn(tag, record, drive, root, { pairSelector, userSelector }) {
  const tagged = () => [...root.querySelectorAll(pairSelector)].filter(p => [...p.querySelectorAll(userSelector)].some(u => u.innerText.includes(tag)))

  if (!record || record.submits === 0 || record.sessions.length === 0) {
    // Before the send (a new chat's session is created first) only the echo of the typed prompt can be
    // painted: the one pair holding this run's tag, read for acknowledgement only.
    const pairs = tagged()

    return { bound: false, ambiguous: pairs.length > 1, session: null, pair: pairs.length === 1 ? pairs[0] : null }
  }

  if (record.submits > 1 || record.sessions.length > 1) {
    return { bound: true, ambiguous: true, session: null, pair: null }
  }

  const session = record.sessions[0]
  const submission = record.submissions?.[0] ?? null

  if (drive.activeSession() !== session) {
    return { bound: true, ambiguous: false, session, submission, pair: null }
  }

  const pairs = tagged()

  return { bound: true, ambiguous: pairs.length > 1, session, submission, pair: pairs.length === 1 ? pairs[0] : null }
}

export const recorder = (tag, { evidence, answer }) => `(async () => {
  window.__FIRST_PROGRESS__?.stop()
  const drive = window.__PERF_DRIVE__
  const tag = ${JSON.stringify(tag)}
  const opts = { evidence: ${JSON.stringify(evidence)}, answer: ${JSON.stringify(answer)}, userSelector: ${JSON.stringify(SELECTORS.userMessage)},
    assistantSelector: ${JSON.stringify(SELECTORS.assistantMessage)}, replySelector: ${JSON.stringify(SELECTORS.replyContent)}, pairSelector: ${JSON.stringify(SELECTORS.turnPair)} }
  const classify = ${classifyPair.toString()}
  const measured = ${measuredTurn.toString()}
  const turnSegments = ${turnSegments.toString()}
  const answerSegments = ${answerSegments.toString()}
  const attributeFinal = ${attributeFinal.toString()}
  const textInView = ${textInView.toString()}
  const viewportSelector = ${JSON.stringify(SELECTORS.threadViewport)}
  opts.inView = (el, text) => textInView(el, text, viewportSelector, document)
  const frames = []
  let queued = false
  // byMessage: the latest part structure seen for each of the turn's messages (the store can lag the paint)
  const state = { armed: false, live: true, frames, byMessage: {} }
  const read = () => {
    const record = window.__PERF_OWNERS__ && window.__PERF_OWNERS__.tags[tag]
    const own = measured(tag, record, drive, document, opts)
    const working = own.session === null ? true : drive.sessionBusy(own.session)
    // the turn's own messages and parts, only while its pair is in front: the store, found by this send's
    // submission id, which exists only once the send is bound and unambiguous
    const segments = turnSegments(own.pair && own.submission ? drive.turnParts(own.submission) : null)
    return { own, working, segments }
  }
  // The final segment, once the turn has settled: the last text part of the turn (after its last tool call).
  state.finalSegment = () => {
    const { working, segments } = read()
    return working ? null : segments.last
  }
  // Retrospective attribution of the recorded frames (see attributeFinal).
  state.attributed = () => attributeFinal(frames, state.finalSegment(), state.byMessage)
  const sample = () => {
    queued = false
    // a callback queued before stop() never adds a sample to a stopped recording
    if (!state.live) return
    const { own, working, segments } = read()
    state.watch(own.pair)
    const seen = classify(own.pair, opts)
    Object.assign(state.byMessage, segments.byMessage)
    // unbound: the echo acknowledges; evidence and the answer count only once the send is bound (and its pair
    // in front). replies: what this frame paints (which reply parts of which message hold the answer), the
    // observation only; which segment is final, and so which frame first painted it, is decided after the turn
    // settles, so a note painted now can never be credited as the final answer.
    // evidence: qualifying text of the work ON SCREEN (the same textInView decision as final); evidenceMounted: only
    // mounted (diagnostic); evidenceUnverified: mounted where its visibility cannot be established (refuses the turn
    // if it comes before the first seen evidence, see visibilityGap)
    const f = { at: Date.now(), bound: own.bound, ambiguous: own.ambiguous, front: own.pair !== null, shown: seen.shown,
      evidence: own.bound && seen.evidenceSeen === true, evidenceMounted: own.bound && seen.evidence,
      evidenceUnverified: own.bound && seen.evidence && seen.evidenceSeen === null,
      replies: own.pair && own.submission ? seen.replies : [], working }
    const last = frames[frames.length - 1]
    if (!last || ['bound', 'ambiguous', 'front', 'shown', 'evidence', 'evidenceMounted', 'evidenceUnverified', 'working'].some(k => last[k] !== f[k]) || JSON.stringify(last.replies) !== JSON.stringify(f.replies)) frames.push(f)
  }
  const schedule = () => { if (!queued && state.live) { queued = true; requestAnimationFrame(sample) } }
  const observer = new MutationObserver(schedule)
  observer.observe(document.body, { subtree: true, childList: true, characterData: true, attributes: true })
  const unlisten = drive.onSessionChange(schedule)
  // what moves the answer into or out of view without a DOM mutation: the reader scrolling (any scroller, so
  // capture), the window or the transcript viewport changing size
  const scrolled = () => schedule()
  document.addEventListener('scroll', scrolled, { capture: true, passive: true })
  window.addEventListener('resize', scrolled, { passive: true })
  const resized = typeof ResizeObserver === 'function' ? new ResizeObserver(schedule) : null
  let watched = null
  state.watch = pair => {
    const viewport = pair && pair.closest(viewportSelector)
    if (resized && viewport !== watched) { resized.disconnect(); watched = viewport; if (viewport) { resized.observe(viewport); if (viewport.firstElementChild) resized.observe(viewport.firstElementChild) } }
  }
  state.stop = () => {
    state.armed = false; state.live = false; observer.disconnect(); unlisten()
    document.removeEventListener('scroll', scrolled, { capture: true }); window.removeEventListener('resize', scrolled); resized?.disconnect()
  }
  window.__FIRST_PROGRESS__ = state
  sample()
  return true
})()`

// This turn's completion (epoch ms) from the provider log, matched by its own turn id. A retried
// answer request logs the same turn again; the latest line is the answer the window painted.
export const generationDoneAt = (providerLog, turn) => completionAt(providerLog, turn, 'answer')

/** This scenario's run id (lib/turn-log.mjs): distinct across legs started in the same millisecond. */
export const firstProgressRunId = () => newRunId('fp')

// A new chat in main, by the New chat chord (session.new, mod+N). Clicking the sidebar's New chat
// button once main holds a chat opens the draft as a tab instead (Advanced mode, HADESK-437) and
// leaves main's draft key unrotated, so round two and every later new chat would fail.
export async function newChat(cdp) {
  const before = await cdp.eval('window.__PERF_DRIVE__.freshDraftKey()')
  const modifiers = process.platform === 'darwin' ? 4 : 2
  const key = { key: 'n', code: 'KeyN', windowsVirtualKeyCode: 78, modifiers }
  await cdp.send('Input.dispatchKeyEvent', { type: 'rawKeyDown', ...key })
  await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', ...key })
  const ok = await cdp.eval(`(async () => {
    const deadline = performance.now() + 5000
    while (performance.now() < deadline && window.__PERF_DRIVE__.freshDraftKey() === ${JSON.stringify(before)}) {
      await new Promise(resolve => requestAnimationFrame(resolve))
    }
    return window.__PERF_DRIVE__.freshDraftKey() !== ${JSON.stringify(before)}
  })()`)

  if (!ok) {
    throw new Error('could not open a new chat (the New chat chord never rotated the draft)')
  }

  await sleep(500)
}

// Which inbound frame starts the stalled fixture's hold: only the measured turn's own answer.
// The measured session is bound from the app's own prompt.submit request whose params.text carries
// this turn's `[turn:<id>]` tag (its params.session_id), never from whichever event arrives first:
// a global sessions.changed (session_id "") or another session's event can precede the turn's frames.
// The trigger is the configured answer text, accumulated over that session's answer events
// (message.delta / message.complete), so it is independent of the evidence markers and of a split
// across deltas. `state` reports whether and when the hold fired: a stalled sample is only accepted
// if it did. Self-contained: serialized into the page.
export function holdGate(answer, turnTag) {
  const state = { session: null, fired: false, firedAt: null, heldFrames: 0 }
  let text = ''

  const parse = data => {
    try {
      return JSON.parse(data)
    } catch {
      return null
    }
  }

  return {
    state,
    // The app's request for this turn: {"method": "prompt.submit", "params": {"session_id", "text", ...}}.
    // Other requests also carry the text (prompt.history.add sends it before the submit) and are ignored.
    sent(data) {
      const frame = state.session === null && typeof data === 'string' && data.includes(turnTag) ? parse(data) : null
      const params = frame && frame.method === 'prompt.submit' ? frame.params : null

      if (params && typeof params.session_id === 'string' && params.session_id && typeof params.text === 'string' && params.text.includes(turnTag)) {
        state.session = params.session_id
      }
    },
    received(data) {
      if (state.fired) {
        return true
      }

      const frame = parse(data)
      const params = frame && frame.method === 'event' ? frame.params : null

      if (!state.session || !params || params.session_id !== state.session) {
        return false
      }

      if (params.type !== 'message.delta' && params.type !== 'message.complete') {
        return false
      }

      const chunk = String((params.payload && params.payload.text) || '')
      text = params.type === 'message.complete' ? text + '\n' + chunk : text + chunk

      if (text.includes(answer) || chunk.includes(answer)) {
        state.fired = true
        state.firedAt = Date.now()
      }

      return state.fired
    }
  }
}

// The Reconnect action's path: re-dial the active gateway, then wait for the socket to open.
// Returns how many WebSockets the renderer opened meanwhile and whether it came back connected,
// proving a real re-dial. With
// `holdMs`, the new socket holds every inbound frame from the measured turn's own answer (holdGate,
// bound by `turnTag`; order kept): a delivery stall AFTER the model finished. window.__FP_HOLD__
// reports the gate. A plain redial restores it.
async function redial(cdp, { holdMs = 0, answer = '', turnTag = '' } = {}) {
  return cdp.eval(`(async () => {
    const Native = window.WebSocket
    const holdMs = ${Number(holdMs)}
    const answer = ${JSON.stringify(answer)}
    const turnTag = ${JSON.stringify(turnTag)}
    let opened = 0
    window.__FP_HOLD__ = null
    const withHold = ws => {
      let held = false
      const gate = (${holdGate.toString()})(answer, turnTag)
      window.__FP_HOLD__ = gate.state
      const send = ws.send.bind(ws)
      ws.send = data => {
        try { gate.sent(data) } catch {}
        return send(data)
      }
      const seen = new WeakSet()
      const wrap = handler => function (event) {
        // one gate step per frame, however many handlers see it
        if (!seen.has(event) && typeof event.data === 'string') {
          seen.add(event)
          if (!held && window.__FIRST_PROGRESS__?.armed === true) held = gate.received(event.data)
          if (held) gate.state.heldFrames += 1
        }
        if (held) setTimeout(() => handler.call(this, event), holdMs)
        else handler.call(this, event)
      }
      const add = ws.addEventListener.bind(ws)
      ws.addEventListener = (type, handler, options) =>
        add(type, type === 'message' && typeof handler === 'function' ? wrap(handler) : handler, options)
      Object.defineProperty(ws, 'onmessage', { configurable: true, get: () => null, set: handler => add('message', wrap(handler)) })
      return ws
    }
    window.WebSocket = new Proxy(Native, {
      construct(target, args) {
        opened += 1
        const ws = new target(...args)
        return holdMs > 0 && answer && turnTag ? withHold(ws) : ws
      }
    })
    try {
      await window.__PERF_DRIVE__.reconnect({ forceRevalidate: true })
      const deadline = performance.now() + 20000
      while (performance.now() < deadline && !window.__PERF_DRIVE__.connected()) {
        await new Promise(resolve => setTimeout(resolve, 100))
      }
    } finally {
      window.WebSocket = Native
    }
    return { opened, connected: window.__PERF_DRIVE__.connected() }
  })()`)
}

async function turn(cdp, { prompt, evidence, answer, providerLog, timeoutMs, readyTimeoutMs }, turnId) {
  const readiness = await waitForComposerReady(cdp, { timeoutMs: readyTimeoutMs })
  const tag = `[turn:${turnId}]`
  const text = `${tag} ${prompt}`
  await typeIntoComposer(cdp, text, { cps: 120 })
  await assertComposerHolds(cdp, text)
  // which run this prompt starts, from the app's own wire (lib/owned-turn.mjs); the recorder samples only it
  await cdp.eval(ownerWire(tag))
  await cdp.eval(recorder(tag, { evidence, answer }))
  let frames = null
  let settled = false
  let unseen = false
  let submitAt

  try {
    await cdp.eval('window.__FIRST_PROGRESS__.armed = true')
    submitAt = Date.now()
    await cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 })
    await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 })

    const deadline = Date.now() + timeoutMs
    let settledSince = null

    while (Date.now() < deadline) {
      await sleep(200)
      const state = await cdp.eval(`(() => {
        const f = window.__FIRST_PROGRESS__.attributed()
        const last = f[f.length - 1]
        const first = f.findIndex(x => x.final)
        const unknown = f.findIndex(x => x.unverified)
        const proof = f.findIndex(x => x.evidence)
        const unproven = f.findIndex(x => x.evidenceUnverified)
        return { n: f.length, ambiguous: f.some(x => x.ambiguous),
          unverifiable: (unknown >= 0 && (first < 0 || unknown < first)) || (unproven >= 0 && (proof < 0 || unproven < proof)),
          done: !!last && last.bound && !last.ambiguous && last.front && last.painted && !last.working && first >= 0,
          unseen: !!last && last.bound && !last.ambiguous && last.front && last.painted && !last.working && first < 0 }
      })()`)
      unseen = state.unseen

      if (state.ambiguous || state.unverifiable) {
        break
      }

      if (state.done) {
        settledSince = settledSince?.n === state.n ? settledSince : { n: state.n, at: Date.now() }

        if (Date.now() - settledSince.at >= 1200) {
          settled = true
          break
        }
      }
    }
  } finally {
    // the recorder (and the hold's arming) never outlives its turn, whatever ended it
    frames = await cdp.eval('(() => { const s = window.__FIRST_PROGRESS__; const frames = s.attributed(); s.stop(); return frames })()').catch(() => null)
  }

  if (frames?.some(f => f.ambiguous)) {
    throw new Error(`turn ${turnId}: which run or which pair is this turn's became ambiguous (its tag was submitted more than once or into more than one chat, or two pairs hold it); not measured`)
  }

  const unverifiable = frames ? visibilityGap(frames) : null

  if (unverifiable) {
    throw new Error(`turn ${turnId}: ${unverifiable}; not measured`)
  }

  if (!settled && unseen) {
    throw new Error(`turn ${turnId}: its final answer was painted and the chat idle, but the answer never came into the transcript viewport within ${timeoutMs} ms (the reader stayed elsewhere); not measured`)
  }

  if (!settled) {
    throw new Error(`turn ${turnId} did not settle within ${timeoutMs} ms (its own answer painted in its own chat, in front, and that chat idle); its timeline is incomplete`)
  }

  const submits = (await cdp.eval(readOwner(tag)))?.submits ?? 0

  if (submits !== 1) {
    throw new Error(`turn ${turnId} reached prompt.submit ${submits} times; one Enter must submit it exactly once`)
  }

  return {
    turn: turnId,
    ready_wait_ms: readiness.waited_ms,
    splashes_closed: readiness.splashes_closed,
    ...progressTimeline(frames, { submitAt, generationDoneAt: generationDoneAt(providerLog, turnId) })
  }
}

// Retrospective attribution, once the turn has settled: each frame's painted reply parts mapped to segments
// with the latest part structure seen for their message (byMessage: the store can lag the paint by a frame or
// more, so a frame is never judged by the store of its own moment), `answer` the segments it painted holding
// the answer, and `final` when that includes the settled turn's final segment. final_ms is so the first paint
// of the answer in the final segment: never a note's paint, never the idle time. No final segment (still
// working, ambiguous, not in front): no frame is final. Self-contained: serialized into the page.
//   painted   : the frame paints the final segment's answer (anywhere in the mounted transcript);
//   final     : and that answer is in the transcript viewport (textInView): final_ms is the first such frame,
//               so an answer kept mounted off screen while the reader looks elsewhere is credited when it comes
//               into view, not when it was painted;
//   unverified: it paints it but its visibility could not be established; such a frame before the first final one
//               makes the turn unmeasurable (turnGap), never a guess either way.
export function attributeFinal(frames, finalSegment, byMessage) {
  return frames.map(f => {
    const replies = f.replies || []
    const answer = answerSegments(replies, { byMessage }, f.working)
    const has = which => Boolean(finalSegment) && answerSegments(replies, { byMessage }, f.working, which).includes(finalSegment)

    return { ...f, answer, painted: has('answer'), final: has('visible'), unverified: has('unknown') }
  })
}

/**
 * The texts whose sight is evidence: the configured markers and always the answer itself (evidence is the tool row
 * naming the command OR the answer), so a turn whose tool row was never on screen (the reader away until it was folded
 * into "Worked for") still has its evidence at the first frame showing the answer, never at a mounted, unseen row.
 */
export function qualifyingMarkers(evidence, answer) {
  return evidence.includes(answer) ? evidence : [...evidence, answer]
}

/**
 * Why the recorded frames cannot be measured for visibility, or null: an unverifiable paint of the final answer, or of
 * the evidence, before the first frame where that text was seen (one rule for all useful progress).
 */
export function visibilityGap(frames) {
  const before = (unknown, seen) => {
    const u = frames.findIndex(unknown)
    const s = frames.findIndex(seen)

    return u >= 0 && (s < 0 || u < s)
  }

  if (before(f => f.evidenceUnverified, f => f.evidence)) {
    return 'its first evidence was painted where its visibility in the transcript viewport could not be established'
  }

  return before(f => f.unverified, f => f.final)
    ? 'its final answer was painted where its visibility in the transcript viewport could not be established'
    : null
}

/**
 * Why a finished turn's timeline cannot be used, or null. Checked per turn inside the run's protected
 * section, so a rejected turn waits for idle and no later prompt is typed after it.
 */
export function turnGap(timeline, withProviderLog) {
  if (timeline.evidence_ms === null || timeline.final_ms === null || timeline.settled_ms === null) {
    return `no evidence/answer/settled state painted for turn ${timeline.turn}; is the replay backend connected?`
  }

  if (withProviderLog && timeline.generation_ms === null) {
    return `no model completion logged for turn ${timeline.turn} in --provider-log`
  }

  return null
}

const p50 = (timelines, key) => {
  const values = timelines.map(t => t[key]).filter(v => v !== null)

  return values.length ? summarize(values).p50 : null
}

// The __PERF_DRIVE__ methods first-progress and the helpers it reaches (composer-ready, idle/cleanup,
// redial, new chat) call.
export const FIRST_PROGRESS_DRIVE = ['activeSession', 'sessionBusy', 'onSessionChange', 'turnParts', 'connected', 'freshDraftKey', 'reconnect', 'sessionsLoading', 'workingSessions']

export default {
  name: 'first-progress',
  tier: 'backend',
  description: 'Enter → acknowledgement, first evidence of the work, complete answer, settled (tool-first replay).',
  async run(cdp, opts = {}) {
    const rounds = Number(opts.rounds ?? 2)
    const fixtures = String(opts.fixtures ?? 'cold,warm,reconnect').split(',')
    const evidence = String(opts.evidence ?? REPLAY.evidence).split('|')
    const prompt = opts.prompt ?? REPLAY.prompt
    const answer = opts.answer ?? REPLAY.answer
    const turnOpts = { prompt, evidence: qualifyingMarkers(evidence, answer), answer, providerLog: opts['provider-log'], timeoutMs: Number(opts.timeoutMs ?? 60000), readyTimeoutMs: Number(opts['ready-timeout-ms'] ?? 30000) }
    // after a failure: how long the turn may settle on its own, then how long its Stop may take
    const cleanupOpts = { graceMs: Number(opts['cleanup-ms'] ?? 90000), stopWaitMs: Number(opts['stop-wait-ms'] ?? 30000) }

    if (fixtures[0] !== 'cold') {
      throw new Error('fixtures must start with cold: each round opens a new chat first')
    }

    // Everything the page side reads or drives goes through the bundled perf surface (dev and --prod alike);
    // a renderer without it (a normal production build, an older bundle) is refused before any prompt.
    await requireDriver(cdp, FIRST_PROGRESS_DRIVE)

    if (evidence.some(e => prompt.includes(e))) {
      throw new Error('an evidence marker appears in the prompt; the echo would count as progress')
    }

    await cdp.send('Runtime.enable')
    const byFixture = Object.fromEntries(fixtures.map(f => [f, []]))
    const redials = []

    if (fixtures.includes('stalled') && !turnOpts.providerLog) {
      throw new Error('the stalled fixture needs --provider-log: paint lag is measured against the model finishing')
    }

    const runId = firstProgressRunId()
    let n = 0

    for (let round = 0; round < rounds; round++) {
      await newChat(cdp)

      for (const fixture of fixtures) {
        n += 1
        const id = turnId(runId, n)
        const stalled = fixture === 'stalled'

        try {
          if (fixture === 'reconnect' || stalled) {
            const hold = stalled ? { holdMs: Number(opts['hold-ms'] ?? 2500), answer, turnTag: `[turn:${id}]` } : {}
            const dial = await redial(cdp, hold)
            redials.push({ fixture, ...dial })

            if (dial.opened < 1 || !dial.connected) {
              throw new Error(`${fixture}: the gateway re-dial did not open and connect a new socket (${JSON.stringify(dial)})`)
            }
          }

          const timeline = await turn(cdp, turnOpts, id)
          const gap = turnGap(timeline, Boolean(turnOpts.providerLog))

          if (gap) {
            throw new Error(`${fixture}: ${gap}`) // rejected here, inside the protected section, after idle
          }

          if (stalled) {
            timeline.hold = await cdp.eval('window.__FP_HOLD__ ? { ...window.__FP_HOLD__ } : null')

            if (!timeline.hold?.fired) {
              throw new Error(`stalled: the hold never fired on turn ${id}'s own answer, so no delay was applied (${JSON.stringify(timeline.hold)})`)
            }
          }

          byFixture[fixture].push(timeline)
        } catch (error) {
          // hand back an idle app whatever failed: wait, then stop this turn's own work if it is still
          // live; the original error escapes only once idle, else an explicit cleanup failure does
          throw handBack(error, await settleOwnedTurn(cdp, `[turn:${id}]`, cleanupOpts))
        } finally {
          if (stalled) {
            // the held socket must never outlive its turn, also when the turn or its log read threw
            const dial = await redial(cdp).catch(error => ({ error: String(error?.message ?? error) }))
            redials.push({ fixture: 'stalled-restore', ...dial })
          }
        }
      }
    }

    const metrics = {}

    for (const [fixture, timelines] of Object.entries(byFixture)) {
      for (const key of ['ack_ms', 'evidence_ms', 'final_ms', 'settled_ms', 'paint_lag_ms', 'paint_lag_raw_ms']) {
        const value = p50(timelines, key)

        if (value !== null) {
          metrics[`${fixture}_${key.replace(/_ms$/, '')}_p50_ms`] = value
        }
      }

      metrics[`${fixture}_blank_episodes`] = timelines.reduce((sum, t) => sum + t.blank_episodes, 0)
      metrics[`${fixture}_blank_ms`] = timelines.reduce((sum, t) => sum + t.blank_ms, 0)
    }

    return { metrics, detail: { rounds, fixtures: byFixture, redial_sockets_opened: redials } }
  }
}
