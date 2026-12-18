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
// re-dialled socket holds the answer's frames for `--hold-ms` (default 2500) after the model
// finished, so the delay must land in paint_lag_ms, not in generation. A reconnect or stalled turn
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

import { existsSync, readFileSync } from 'node:fs'

import { SELECTORS, sleep, typeIntoComposer } from '../lib/cdp.mjs'
import { assertComposerHolds, waitForComposerReady } from '../lib/composer-ready.mjs'
import { progressTimeline } from '../lib/progress.mjs'
import { summarize } from '../lib/stats.mjs'

const REPLAY = {
  prompt: 'time a tool-first turn [replay:tool-first]',
  evidence: 'sleep 2|REPLAY-ANSWER',
  answer: 'REPLAY-ANSWER the tool-first replay finished and the result is ready.'
}

// Samples only the NEWEST turn at the animation frame after each DOM change and classifies it in
// the page: { at, shown, evidence, final, working }. A sample is kept when its class changes.
const recorder = (baseTurns, { evidence, answer }) => `(async () => {
  window.__FIRST_PROGRESS__?.stop()
  const { $busy } = await import('/src/store/session.ts')
  const evidence = ${JSON.stringify(evidence)}
  const answer = ${JSON.stringify(answer)}
  const frames = []
  let queued = false
  const sample = () => {
    queued = false
    const turns = document.querySelectorAll(${JSON.stringify(SELECTORS.turnPair)})
    const text = turns.length > ${baseTurns} ? turns[turns.length - 1].innerText : ''
    const f = { at: Date.now(), shown: text.trim() !== '', evidence: evidence.some(e => text.includes(e)), final: text.includes(answer), working: $busy.get() === true }
    const last = frames[frames.length - 1]
    if (!last || last.shown !== f.shown || last.evidence !== f.evidence || last.final !== f.final || last.working !== f.working) frames.push(f)
  }
  const observer = new MutationObserver(() => {
    if (!queued) { queued = true; requestAnimationFrame(sample) }
  })
  observer.observe(document.body, { subtree: true, childList: true, characterData: true, attributes: true })
  const unlisten = $busy.listen(() => { if (!queued) { queued = true; requestAnimationFrame(sample) } })
  sample()
  const state = { armed: false, frames, stop: () => { state.armed = false; observer.disconnect(); unlisten() } }
  window.__FIRST_PROGRESS__ = state
  return true
})()`

// This turn's completion (epoch ms) from the provider log, matched by its own turn id.
export function generationDoneAt(providerLog, turnId) {
  if (!providerLog || !existsSync(providerLog)) {
    return null
  }

  const entry = readFileSync(providerLog, 'utf8')
    .split('\n')
    .filter(line => line.trim())
    .map(line => JSON.parse(line))
    .find(e => e.replay === 'answer' && e.turn === turnId)

  return entry ? entry.done_t * 1000 : null
}

export async function newChat(cdp) {
  const ok = await cdp.eval(`(async () => {
    const before = window.__PERF_DRIVE__.freshDraftKey()
    const button = [...document.querySelectorAll('button[aria-label]')]
      .find(el => /^(new chat|new session)$/i.test((el.getAttribute('aria-label') || '').trim()))
    if (!button) return false
    button.click()
    const deadline = performance.now() + 5000
    while (performance.now() < deadline && window.__PERF_DRIVE__.freshDraftKey() === before) {
      await new Promise(resolve => requestAnimationFrame(resolve))
    }
    return window.__PERF_DRIVE__.freshDraftKey() !== before
  })()`)

  if (!ok) {
    throw new Error('could not open a new chat (no "New chat" button or the draft never rotated)')
  }

  await sleep(500)
}

// The Reconnect action's path: re-dial the active gateway, then wait for the socket to open.
// Returns how many WebSockets the renderer opened meanwhile and whether it came back connected,
// proving a real re-dial. With
// `holdMs`, the new socket holds every inbound frame from the first one of the measured turn that
// carries `holdFrom` (order kept): a delivery stall AFTER the model finished. A plain redial restores it.
async function redial(cdp, { holdMs = 0, holdFrom = '' } = {}) {
  return cdp.eval(`(async () => {
    const Native = window.WebSocket
    const holdMs = ${Number(holdMs)}
    const holdFrom = ${JSON.stringify(holdFrom)}
    let opened = 0
    const withHold = ws => {
      let held = false
      const wrap = handler => function (event) {
        held = held || (window.__FIRST_PROGRESS__?.armed === true && typeof event.data === 'string' && event.data.includes(holdFrom))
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
        return holdMs > 0 && holdFrom ? withHold(ws) : ws
      }
    })
    try {
      const { reconnectGateway } = await import('/src/store/gateway-reconnect.ts')
      await reconnectGateway({ forceRevalidate: true })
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
  const baseTurns = await cdp.eval(`document.querySelectorAll(${JSON.stringify(SELECTORS.turnPair)}).length`)
  const text = `[turn:${turnId}] ${prompt}`
  await typeIntoComposer(cdp, text, { cps: 120 })
  await assertComposerHolds(cdp, text)
  await cdp.eval(recorder(baseTurns, { evidence, answer }))
  await cdp.eval('window.__FIRST_PROGRESS__.armed = true')
  const submitAt = Date.now()
  await cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 })
  await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 })

  const deadline = Date.now() + timeoutMs
  let settledSince = null

  while (Date.now() < deadline) {
    await sleep(200)
    const state = await cdp.eval(`(() => {
      const f = window.__FIRST_PROGRESS__.frames
      const last = f[f.length - 1]
      return { n: f.length, done: !!last && last.final && !last.working }
    })()`)

    if (state.done) {
      settledSince = settledSince?.n === state.n ? settledSince : { n: state.n, at: Date.now() }

      if (Date.now() - settledSince.at >= 1200) {
        break
      }
    }
  }

  const frames = await cdp.eval('(() => { window.__FIRST_PROGRESS__.stop(); return window.__FIRST_PROGRESS__.frames })()')

  return {
    turn: turnId,
    ready_wait_ms: readiness.waited_ms,
    splashes_closed: readiness.splashes_closed,
    ...progressTimeline(frames, { submitAt, generationDoneAt: generationDoneAt(providerLog, turnId) })
  }
}

const p50 = (timelines, key) => {
  const values = timelines.map(t => t[key]).filter(v => v !== null)

  return values.length ? summarize(values).p50 : null
}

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

    if (fixtures[0] !== 'cold') {
      throw new Error('fixtures must start with cold: each round opens a new chat first')
    }

    if (evidence.some(e => prompt.includes(e))) {
      throw new Error('an evidence marker appears in the prompt; the echo would count as progress')
    }

    await cdp.send('Runtime.enable')
    const byFixture = Object.fromEntries(fixtures.map(f => [f, []]))
    const redials = []

    if (fixtures.includes('stalled') && !turnOpts.providerLog) {
      throw new Error('the stalled fixture needs --provider-log: paint lag is measured against the model finishing')
    }

    const runId = Date.now().toString(36)
    let n = 0

    for (let round = 0; round < rounds; round++) {
      await newChat(cdp)

      for (const fixture of fixtures) {
        if (fixture === 'reconnect' || fixture === 'stalled') {
          const hold = fixture === 'stalled' ? { holdMs: Number(opts['hold-ms'] ?? 2500), holdFrom: evidence[evidence.length - 1] } : {}
          const dial = await redial(cdp, hold)
          redials.push({ fixture, ...dial })

          if (dial.opened < 1 || !dial.connected) {
            throw new Error(`${fixture}: the gateway re-dial did not open and connect a new socket (${JSON.stringify(dial)})`)
          }
        }

        n += 1
        byFixture[fixture].push(await turn(cdp, turnOpts, `fp${runId}${n}`))

        if (fixture === 'stalled') {
          const dial = await redial(cdp)
          redials.push({ fixture: 'stalled-restore', ...dial })
        }
      }
    }

    const missing = Object.entries(byFixture).filter(([, ts]) => ts.some(t => t.evidence_ms === null || t.final_ms === null || t.settled_ms === null))

    if (missing.length) {
      throw new Error(`no evidence/answer/settled state painted for ${missing.map(([f]) => f).join(', ')}; is the replay backend connected?`)
    }

    const unmatched = Object.values(byFixture).flat().filter(t => turnOpts.providerLog && t.generation_ms === null)

    if (unmatched.length) {
      throw new Error(`no model completion logged for turn(s) ${unmatched.map(t => t.turn).join(', ')} in --provider-log`)
    }

    const metrics = {}

    for (const [fixture, timelines] of Object.entries(byFixture)) {
      for (const key of ['ack_ms', 'evidence_ms', 'final_ms', 'settled_ms', 'paint_lag_ms']) {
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
