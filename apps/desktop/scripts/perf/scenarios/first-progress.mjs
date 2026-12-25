// First USEFUL progress: when does the user see evidence of the work, not just an echo?
//
// `first-token` stops at the first growth of an assistant row, which a "Waiting for …" placeholder
// satisfies in ~100 ms however long the real work takes. This scenario replays a tool-first turn
// and times, from Enter, the acknowledgement, the first evidence (text only this turn's work can
// produce), the complete answer, and how long the finished answer took to paint after the model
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
// Against another backend pass `--prompt`, `--evidence 'a|b'` and `--answer` for its own replay.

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

// Samples the MEASURED turn only, at the animation frame after each DOM change or session change, and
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
// the turn has settled (turnSegments, attributeFinal). Self-contained: serialized into the page.
export function classifyPair(pair, { evidence, answer, userSelector, assistantSelector, replySelector }) {
  if (!pair) {
    return { shown: false, evidence: false, replies: [] }
  }

  const visit = el => {
    if (el.matches(userSelector)) {
      return ''
    }

    if (!el.querySelector(userSelector)) {
      return el.innerText
    }

    return [...el.children].map(visit).join('\n')
  }

  const work = visit(pair)

  const replies = [...pair.querySelectorAll(assistantSelector)].map(a => ({
    message: a.getAttribute('data-message-id'),
    answers: [...a.querySelectorAll(replySelector)].map(r => r.innerText.includes(answer))
  }))

  return { shown: pair.innerText.trim() !== '', evidence: evidence.some(e => work.includes(e)), replies }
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
export function answerSegments(replies, segments, working) {
  const keys = []

  for (const { message, answers } of replies) {
    const texts = segments.byMessage[message]

    if (!texts || answers.length > texts.length) {
      continue
    }

    const offset = working ? 0 : texts.length - answers.length
    answers.forEach((has, i) => has && keys.push(texts[offset + i]))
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
    const seen = classify(own.pair, opts)
    Object.assign(state.byMessage, segments.byMessage)
    // unbound: the echo acknowledges; evidence and the answer count only once the send is bound (and its pair
    // in front). replies: what this frame paints (which reply parts of which message hold the answer), the
    // observation only; which segment is final, and so which frame first painted it, is decided after the turn
    // settles, so a note painted now can never be credited as the final answer.
    const f = { at: Date.now(), bound: own.bound, ambiguous: own.ambiguous, front: own.pair !== null, shown: seen.shown,
      evidence: own.bound && seen.evidence, replies: own.pair && own.submission ? seen.replies : [], working }
    const last = frames[frames.length - 1]
    if (!last || ['bound', 'ambiguous', 'front', 'shown', 'evidence', 'working'].some(k => last[k] !== f[k]) || JSON.stringify(last.replies) !== JSON.stringify(f.replies)) frames.push(f)
  }
  const schedule = () => { if (!queued && state.live) { queued = true; requestAnimationFrame(sample) } }
  const observer = new MutationObserver(schedule)
  observer.observe(document.body, { subtree: true, childList: true, characterData: true, attributes: true })
  const unlisten = drive.onSessionChange(schedule)
  state.stop = () => { state.armed = false; state.live = false; observer.disconnect(); unlisten() }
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
        return { n: f.length, ambiguous: f.some(x => x.ambiguous), done: !!last && last.bound && !last.ambiguous && last.front && last.final && !last.working }
      })()`)

      if (state.ambiguous) {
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
export function attributeFinal(frames, finalSegment, byMessage) {
  return frames.map(f => {
    const answer = answerSegments(f.replies || [], { byMessage }, f.working)

    return { ...f, answer, final: Boolean(finalSegment) && answer.includes(finalSegment) }
  })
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
    const turnOpts = { prompt, evidence, answer, providerLog: opts['provider-log'], timeoutMs: Number(opts.timeoutMs ?? 60000), readyTimeoutMs: Number(opts['ready-timeout-ms'] ?? 30000) }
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
