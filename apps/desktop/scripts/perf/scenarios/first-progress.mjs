// First USEFUL progress: when does the user see evidence of the work, not just an echo?
//
// `first-token` stops at the first growth of an assistant row, which a "Waiting for …" placeholder
// satisfies in ~100 ms however long the real work takes. This scenario replays a tool-first turn
// and times, from Enter, the acknowledgement, the first evidence (text only this turn's work can
// produce), the complete answer, and how long the finished answer took to paint after the model
// finished. Output is durations only (lib/progress.mjs); no transcript text is recorded.
//
// Fixtures: `cold` (first turn of a new chat), `warm` (next turn in that chat), `reconnect` (a turn
// right after the app re-dials its gateway, the Reconnect action's path). Opt-in `stalled`: the
// re-dialled socket holds the answer's frames for `--hold-ms` (default 2500) after the model
// finished, so the delay must land in paint_lag_ms, not in generation.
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
import { progressTimeline } from '../lib/progress.mjs'
import { summarize } from '../lib/stats.mjs'

const REPLAY = {
  prompt: 'time a tool-first turn [replay:tool-first]',
  evidence: 'sleep 2|REPLAY-ANSWER',
  answer: 'REPLAY-ANSWER the tool-first replay finished and the result is ready.'
}

// Samples only the NEWEST turn, stamped at the animation frame after each DOM change.
const recorder = baseTurns => `(() => {
  window.__FIRST_PROGRESS__?.stop()
  const frames = []
  let queued = false
  const sample = () => {
    queued = false
    const turns = document.querySelectorAll(${JSON.stringify(SELECTORS.turnPair)})
    const text = turns.length > ${baseTurns} ? turns[turns.length - 1].innerText : ''
    if (!frames.length || frames[frames.length - 1].text !== text) frames.push({ at: Date.now(), text })
  }
  const observer = new MutationObserver(() => {
    if (!queued) { queued = true; requestAnimationFrame(sample) }
  })
  observer.observe(document.body, { subtree: true, childList: true, characterData: true })
  sample()
  const state = { armed: false, frames, stop: () => { state.armed = false; observer.disconnect() } }
  window.__FIRST_PROGRESS__ = state
  return true
})()`

function generationDoneAt(providerLog, submitAt) {
  if (!providerLog || !existsSync(providerLog)) {
    return null
  }

  for (const line of readFileSync(providerLog, 'utf8').split('\n')) {
    const entry = line.trim() ? JSON.parse(line) : null

    if (entry?.replay === 'answer' && entry.done_t * 1000 >= submitAt) {
      return entry.done_t * 1000
    }
  }

  return null
}

async function newChat(cdp) {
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
// Returns how many WebSockets the renderer opened meanwhile, proving a real re-dial. With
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
    return opened
  })()`)
}

async function turn(cdp, { prompt, evidence, answer, providerLog, timeoutMs }) {
  const baseTurns = await cdp.eval(`document.querySelectorAll(${JSON.stringify(SELECTORS.turnPair)}).length`)
  await typeIntoComposer(cdp, prompt, { cps: 120 })
  await cdp.eval(recorder(baseTurns))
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
      return { n: f.length, done: f.some(x => x.text.includes(${JSON.stringify(answer)})) }
    })()`)

    if (state.done) {
      settledSince = settledSince?.n === state.n ? settledSince : { n: state.n, at: Date.now() }

      if (Date.now() - settledSince.at >= 1200) {
        break
      }
    }
  }

  const frames = await cdp.eval('(() => { window.__FIRST_PROGRESS__.stop(); return window.__FIRST_PROGRESS__.frames })()')

  return progressTimeline(frames, { submitAt, evidence, answer, generationDoneAt: generationDoneAt(providerLog, submitAt) })
}

const p50 = (timelines, key) => {
  const values = timelines.map(t => t[key]).filter(v => v !== null)

  return values.length ? summarize(values).p50 : null
}

export default {
  name: 'first-progress',
  tier: 'backend',
  description: 'Enter → acknowledgement, first evidence of the work, complete answer (tool-first replay).',
  async run(cdp, opts = {}) {
    const rounds = Number(opts.rounds ?? 2)
    const fixtures = String(opts.fixtures ?? 'cold,warm,reconnect').split(',')
    const evidence = String(opts.evidence ?? REPLAY.evidence).split('|')
    const prompt = opts.prompt ?? REPLAY.prompt
    const answer = opts.answer ?? REPLAY.answer
    const turnOpts = { prompt, evidence, answer, providerLog: opts['provider-log'], timeoutMs: Number(opts.timeoutMs ?? 60000) }

    if (fixtures[0] !== 'cold') {
      throw new Error('fixtures must start with cold: each round opens a new chat first')
    }

    if (evidence.some(e => prompt.includes(e))) {
      throw new Error('an evidence marker appears in the prompt; the echo would count as progress')
    }

    await cdp.send('Runtime.enable')
    const byFixture = Object.fromEntries(fixtures.map(f => [f, []]))
    const redials = []

    for (let round = 0; round < rounds; round++) {
      await newChat(cdp)

      for (const fixture of fixtures) {
        if (fixture === 'reconnect' || fixture === 'stalled') {
          const hold = fixture === 'stalled' ? { holdMs: Number(opts['hold-ms'] ?? 2500), holdFrom: evidence[evidence.length - 1] } : {}
          redials.push(await redial(cdp, hold))
        }

        byFixture[fixture].push(await turn(cdp, turnOpts))

        if (fixture === 'stalled') {
          redials.push(await redial(cdp))
        }
      }
    }

    const missing = Object.entries(byFixture).filter(([, ts]) => ts.some(t => t.evidence_ms === null || t.final_ms === null))

    if (missing.length) {
      throw new Error(`no evidence/answer painted for ${missing.map(([f]) => f).join(', ')}; is the replay backend connected?`)
    }

    const metrics = {}

    for (const [fixture, timelines] of Object.entries(byFixture)) {
      for (const key of ['ack_ms', 'evidence_ms', 'final_ms', 'paint_lag_ms']) {
        const value = p50(timelines, key)

        if (value !== null) {
          metrics[`${fixture}_${key.replace(/_ms$/, '')}_p50_ms`] = value
        }
      }

      metrics[`${fixture}_blank_frames`] = timelines.reduce((sum, t) => sum + t.blank_frames, 0)
    }

    return { metrics, detail: { rounds, fixtures: byFixture, redial_sockets_opened: redials } }
  }
}
