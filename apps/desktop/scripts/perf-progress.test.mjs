import { Terminal } from '@xterm/xterm'
import { mkdtempSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { runInNewContext } from 'node:vm'

import { describe, expect, it, vi } from 'vitest'

import { SELECTORS } from './perf/lib/cdp.mjs'
import { waitForComposerReady } from './perf/lib/composer-ready.mjs'
import { progressTimeline } from './perf/lib/progress.mjs'
import busyWorkspace, { brokenState, busyToken, missingLoad, send, streamDoneAt, writesShown } from './perf/scenarios/busy-workspace.mjs'
import firstProgress, { answerInView, answerSegments, attributeFinal, classifyPair, firstProgressRunId, generationDoneAt, holdGate, measuredTurn, recorder, turnGap, turnSegments, visibilityGap } from './perf/scenarios/first-progress.mjs'
import { turnId } from './perf/lib/turn-log.mjs'
import { handBack, ownedRun, ownerWire, readOwner, stopFrame } from './perf/lib/owned-turn.mjs'
import { makeTerminalReader } from '../src/app/right-sidebar/terminal/buffer.ts'

const SUBMIT = 1_000_000

// One in-page classified sample: shown / evidence / final / working.
const frame = (dt, shown, { evidence = false, final = false, working = true } = {}) => ({
  at: SUBMIT + dt,
  shown,
  evidence,
  final,
  working
})

describe('first useful progress timeline', () => {
  it('counts the echo and a "Waiting for" placeholder as acknowledgement, never as evidence', () => {
    const t = progressTimeline(
      [
        frame(-40, false, { working: false }),
        frame(120, true),
        frame(3300, true, { evidence: true }),
        frame(6400, true, { evidence: true, final: true }),
        frame(6550, true, { evidence: true, final: true, working: false })
      ],
      { submitAt: SUBMIT }
    )

    expect(t).toMatchObject({ ack_ms: 120, evidence_ms: 3300, final_ms: 6400, settled_ms: 6550, blank_episodes: 0 })
  })

  it('reports a finished answer that reaches the screen late as paint lag, apart from generation', () => {
    const t = progressTimeline(
      [frame(100, true), frame(4900, true, { evidence: true, final: true, working: false })],
      { submitAt: SUBMIT, generationDoneAt: SUBMIT + 2500 }
    )

    expect(t).toMatchObject({ evidence_ms: 4900, generation_ms: 2500, final_ms: 4900, paint_lag_ms: 2400 })
  })

  it('keeps the signed paint lag beside the floored one, so a log offset is never read as zero', () => {
    const t = progressTimeline(
      [frame(100, true), frame(3000, true, { evidence: true, final: true, working: false })],
      { submitAt: SUBMIT, generationDoneAt: SUBMIT + 3050 }
    )

    expect(t).toMatchObject({ final_ms: 3000, generation_ms: 3050, paint_lag_ms: 0, paint_lag_raw_ms: -50 })
  })

  it('measures how long the acknowledged turn stayed blank, not just how often it vanished', () => {
    const t = progressTimeline(
      [
        frame(100, true),
        frame(900, false),
        frame(1900, true),
        frame(2000, false),
        frame(2040, true),
        frame(3000, true, { evidence: true, final: true, working: false })
      ],
      { submitAt: SUBMIT }
    )

    expect(t).toMatchObject({ blank_episodes: 2, blank_ms: 1040 })
  })

  it("takes the model's completion from this turn's own log line, never another run's earlier one", () => {
    const log = join(mkdtempSync(join(tmpdir(), 'perf-progress-')), 'requests.jsonl')
    const line = (turn, doneT) => JSON.stringify({ replay: 'answer', turn, done_t: doneT })
    // Another leg's turn finished first, after this turn was submitted.
    writeFileSync(log, [line('other-leg', 1001.5), line('mine', 1003), ''].join('\n'))

    expect(generationDoneAt(log, 'mine')).toBe(1_003_000)
    expect(generationDoneAt(log, 'absent')).toBeNull()
  })

  it('takes the latest completion when the same turn is logged again, as a retried answer is', () => {
    const log = join(mkdtempSync(join(tmpdir(), 'perf-progress-')), 'requests.jsonl')
    const line = (turn, doneT) => JSON.stringify({ replay: 'answer', turn, done_t: doneT })
    // A, B, A, C five times over: turn A is answered again each cycle, each time later.
    const cycles = Array.from({ length: 5 }, (_, i) => [
      line('A', 1000 + 10 * i), line('B', 1001 + 10 * i), line('A', 1002 + 10 * i), line('C', 1003 + 10 * i)
    ]).flat()
    writeFileSync(log, [...cycles, ''].join('\n'))

    expect(generationDoneAt(log, 'A')).toBe(1_042_000)
    expect(generationDoneAt(log, 'C')).toBe(1_043_000)
  })

  it("busy-workspace takes its stream's latest completion too, never another kind of line", () => {
    const log = join(mkdtempSync(join(tmpdir(), 'perf-progress-')), 'requests.jsonl')
    const line = (turn, replay, doneT) => JSON.stringify({ replay, turn, done_t: doneT })
    writeFileSync(log, [line('busy1', 'long-code', 1000), line('busy1', 'heavy-tool', 1001), line('other', 'long-code', 1002),
      line('busy1', 'long-code', 1003), line('busy1', 'heavy-tool', 1004), ''].join('\n'))

    expect(streamDoneAt(log, 'busy1')).toBe(1_003_000)
    expect(streamDoneAt(log, 'absent')).toBeNull()
  })
})

describe('busy workspace run validity', () => {
  const lines = { written: 40, lines: [40, 40], seen: [40, 40] }
  const busyRun = (overrides = {}) => ({
    draft_exact: [true, true],
    dropped_edits: 0,
    active_chat_is_a: [true, true],
    pinned_before: true,
    pinned_after: [true, true],
    agent_terminals: 2,
    terminal_lines_while_typing: lines,
    terminal_lines_at_end: lines,
    terminal_lines_drained: lines,
    tool_rows_in_a: 4,
    stream_overlapped: { typing: true, switch_away: true, switch_back: true, profile_away: true, profile_back: true, review_reopen: true },
    ...overrides
  })

  it('rejects a busy run whose Review reopen ended after the stream, or whose draft changed after Review', () => {
    expect(missingLoad(busyRun())).toEqual([])
    expect(brokenState('busy', busyRun())).toEqual([])

    const lateReview = busyRun({ stream_overlapped: { ...busyRun().stream_overlapped, review_reopen: false } })
    expect(missingLoad(lateReview).join()).toMatch(/finished before every action ended/)

    const lostAfterReview = busyRun({ draft_exact: [true, false], dropped_edits: 3, pinned_after: [true, false] })
    expect(brokenState('busy', lostAfterReview)).toEqual([
      'busy: draft changed after Review (3 chars lost)',
      'busy: transcript scroll pin lost after Review'
    ])
  })
})

// A page that answers the readiness probe from a script of states and records the keys it receives.
const scriptedPage = states => {
  let i = 0
  const keys = []

  return {
    keys,
    eval: async () => states[Math.min(i++, states.length - 1)],
    send: async (method, params) => {
      if (method === 'Input.dispatchKeyEvent' && params.type === 'keyDown') {
        keys.push(params.key)
      }
    }
  }
}

const readyState = { connected: true, sessionsSettled: true, splash: null, composer: true, inert: false, focused: true }
const fakeClock = () => {
  let t = 0

  return { now: () => t, pause: async ms => void (t += ms) }
}

describe('composer readiness gate', () => {
  it('closes a Discovery splash and waits for real composer focus before typing', async () => {
    const page = scriptedPage([
      { ...readyState, connected: false, focused: false },
      { ...readyState, splash: 'first-time', inert: true, focused: false },
      readyState,
      readyState
    ])

    const result = await waitForComposerReady(page, { timeoutMs: 5000, ...fakeClock() })

    expect(page.keys).toEqual(['Escape'])
    expect(result.splashes_closed).toEqual(['first-time'])
  })

  it('fails within its bound and names what was missing', async () => {
    const page = scriptedPage([{ ...readyState, focused: false }])

    await expect(waitForComposerReady(page, { timeoutMs: 1000, ...fakeClock() })).rejects.toThrow(
      /composer not ready after 1000 ms: .*"focused":false/
    )
  })
})

describe('busy workspace background delivery', () => {
  // Real xterm with the agent terminal's 1,000-row scrollback in a narrow pane: each write wraps, so
  // old writes are evicted long before 540 have arrived. Sampled every 40 writes (2 s at 50 ms).
  async function deliver(cols, { drop = null } = {}) {
    const term = new Terminal({ allowProposedApi: true, cols, rows: 24, scrollback: 1000 })
    const read = makeTerminalReader(term)
    const seen = new Set()
    let held = 0

    for (let n = 1; n <= 540; n++) {
      if (n !== drop) {
        await new Promise(resolve => term.write(`background result ${n} ${'x'.repeat(60)}\r\n`, resolve))
      }

      if (n % 40 === 0 || n === 540) {
        const found = writesShown(read({ start: 0, count: 100000 }).text)
        found.forEach(x => seen.add(x))
        held = found.length
      }
    }

    term.dispose()

    return { written: 540, lines: [held, held], seen: [seen.size, seen.size] }
  }

  const run = drained => ({
    agent_terminals: 2,
    terminal_lines_while_typing: drained,
    terminal_lines_at_end: drained,
    terminal_lines_drained: drained,
    tool_rows_in_a: 4,
    stream_overlapped: { typing: true }
  })

  it.each([50, 40, 16])('counts every write once it was shown, though scrollback evicted it (%i columns)', async cols => {
    const drained = await deliver(cols)

    expect(drained.lines[0]).toBeLessThan(540) // evicted: the old held-lines check failed this run
    expect(drained.seen).toEqual([540, 540])
    expect(missingLoad(run(drained))).toEqual([])
  })

  it('still fails a run where one write never arrived', async () => {
    const drained = await deliver(40, { drop: 300 })

    expect(drained.seen).toEqual([539, 539])
    expect(missingLoad(run(drained)).join()).toMatch(/background output lost/)
  })
})

describe('busy workspace typing gate', () => {
  // A fresh home: the Discovery splash holds focus until Escape; text typed before lands nowhere.
  const splashPage = () => {
    const page = { splash: true, composer: '', keys: [] }
    page.eval = async expr => {
      if (expr.includes('typeof d[m]')) return [] // requireDriver
      if (expr.includes('sessionsSettled')) {
        return { connected: true, sessionsSettled: true, splash: page.splash ? 'first-time' : null, composer: true,
          inert: page.splash, focused: !page.splash }
      }

      if (expr.includes('holds:')) {
        // the real check, run against a document whose composer holds what reached it
        const document = { activeElement: null, querySelector: sel => (sel === SELECTORS.composer ? { innerText: page.composer } : null) }

        return runInNewContext(expr, { document })
      }

      return true
    }
    page.send = async (method, params) => {
      if (method === 'Input.insertText' && !page.splash) page.composer += params.text
      if (method === 'Input.dispatchKeyEvent' && params.type === 'keyDown') {
        page.keys.push({ key: params.key, composer: page.composer })
        if (params.key === 'Escape') page.splash = false
      }
    }

    return page
  }

  it('closes the splash before typing and submits only what the composer holds', async () => {
    const page = splashPage()

    await send(page, 'busy B run1', { readyTimeoutMs: 5000 })

    expect(page.keys).toEqual([{ key: 'Escape', composer: '' }, { key: 'Enter', composer: 'busy B run1' }])
  })
})

describe('stalled fixture hold trigger', () => {
  const event = (type, session, payload) => JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type, session_id: session, payload } })
  const ANSWER = 'REPLAY-ANSWER the tool-first replay finished and the result is ready.'
  const TAG = '[turn:fpmjju5zwb1a2b3c4d-2]'
  const submit = (session, tag = TAG) =>
    JSON.stringify({ jsonrpc: '2.0', id: 9, method: 'prompt.submit', params: { session_id: session, text: `${tag} time a tool-first turn`, submission_id: 'u1' } })
  // the measured session S: tool row, then its answer split across deltas, then complete
  const own = [event('tool.start', 'S', { name: 'terminal' }), event('tool.complete', 'S', { name: 'terminal' }),
    event('message.delta', 'S', { text: 'REPLAY-ANSWER the tool-first replay fin' }),
    event('message.delta', 'S', { text: 'ished and the result is ready.' }), event('message.complete', 'S', { text: ANSWER })]
  const run = (gate, inbound) => inbound.map(f => gate.received(f))

  it.each([
    ['a global sessions.changed (session_id "")', event('sessions.changed', '')],
    ['another session\'s event', event('message.start', 'F', {})],
    ['another session\'s answer naming the marker', event('message.delta', 'F', { text: ANSWER })],
    ['a session.active_list reply previewing an old answer', JSON.stringify({ jsonrpc: '2.0', id: 7, result: { sessions: [{ id: 'old', preview: ANSWER }] } })]
  ])('binds the measured session from its own submit, whatever arrives first: %s', (_, first) => {
    const gate = holdGate(ANSWER, TAG)
    gate.sent(submit('S'))

    expect(run(gate, [first, ...own])).toEqual([false, false, false, false, true, true])
    expect(gate.state).toMatchObject({ session: 'S', fired: true })
  })

  it('fires on the answer, independent of the evidence markers (a tool-only --evidence changes nothing)', () => {
    // C9 passed evidence[last] ("sleep 2" with --evidence 'sleep 2') as the trigger; the gate now takes the answer
    const gate = holdGate(ANSWER, TAG)
    gate.sent(submit('S'))

    expect(run(gate, own).indexOf(true)).toBe(3)
  })

  // Shapes recorded on the real wire of a Desktop run: the app sends
  // prompt.history.add with the same text just before prompt.submit.
  const historyAdd = JSON.stringify({ jsonrpc: '2.0', id: 62, method: 'prompt.history.add', params: { profile: 'default', text: `${TAG} time a tool-first turn` } })
  const realSubmit = JSON.stringify({ jsonrpc: '2.0', id: 66, method: 'prompt.submit',
    params: { session_id: 'S', text: `${TAG} time a tool-first turn [replay:tool-first]`, submission_id: 'd5a8', profile: 'default', clarify_batch: true, surface: 'desktop' } })

  it.each([
    ['the real prompt.history.add', historyAdd],
    ['another method naming a session and the tag directly', JSON.stringify({ jsonrpc: '2.0', id: 3, method: 'session.title', params: { session_id: 'D', text: TAG } })],
    ['another method nesting a session and the tag', JSON.stringify({ jsonrpc: '2.0', id: 4, method: 'session.note', params: { meta: { session_id: 'D', text: TAG } } })],
    ['a prompt.submit whose session and tag sit only in a nested object', JSON.stringify({ jsonrpc: '2.0', id: 5, method: 'prompt.submit', params: { session_id: 'D', text: 'other turn', meta: { session_id: 'D2', text: TAG } } })]
  ])('binds from the prompt.submit request only, ignoring a decoy sent before it: %s', (_, decoy) => {
    const gate = holdGate(ANSWER, TAG)
    gate.sent(decoy)
    expect(gate.state.session).toBeNull()
    gate.sent(realSubmit)

    expect(gate.state.session).toBe('S')
    expect(run(gate, own)).toEqual([false, false, false, true, true])
  })

  it('never fires, and says so, when no outbound frame named this turn', () => {
    const gate = holdGate(ANSWER, TAG)
    gate.sent(submit('S', '[turn:another-run-1]'))

    expect(run(gate, own)).toEqual([false, false, false, false, false])
    expect(gate.state).toMatchObject({ session: null, fired: false })
  })
})

describe('turn ids across legs sharing one provider log', () => {
  const NOW = 1_766_570_000_123
  const TURN_TAG = /^[A-Za-z0-9_-]{1,64}$/

  it('mints distinct ids for runs started in the same millisecond, and each run reads its own completion', () => {
    const spy = vi.spyOn(Date, 'now').mockReturnValue(NOW)
    let a, b, busyA, busyB

    try {
      a = turnId(firstProgressRunId(), 1)
      b = turnId(firstProgressRunId(), 1)
      busyA = busyToken('busy')
      busyB = busyToken('busy')
    } finally {
      spy.mockRestore()
    }

    expect(a).not.toBe(b)
    expect(busyA).not.toBe(busyB)
    for (const id of [a, b, busyA, busyB]) expect(id).toMatch(TURN_TAG)

    // A finishes, B finishes before A reads; A's answer is then retried (same id, latest line wins)
    const log = join(mkdtempSync(join(tmpdir(), 'perf-progress-')), 'requests.jsonl')
    const line = (turn, replay, doneT) => JSON.stringify({ turn, replay, done_t: doneT })
    writeFileSync(log, [line(a, 'answer', 100), line(busyA, 'long-code', 200), line(b, 'answer', 101.5), line(busyB, 'long-code', 203),
      line(a, 'answer', 100.25), ''].join('\n'))

    expect(generationDoneAt(log, a)).toBe(100_250)
    expect(generationDoneAt(log, b)).toBe(101_500)
    expect(streamDoneAt(log, busyA)).toBe(200_000)
    expect(streamDoneAt(log, busyB)).toBe(203_000)
  })

  it('reports a malformed provider log instead of reading around it', () => {
    const log = join(mkdtempSync(join(tmpdir(), 'perf-progress-')), 'requests.jsonl')
    writeFileSync(log, '{"turn": "x", "replay": "answer", "done_t": 1}\n{"broken": \n')

    expect(() => generationDoneAt(log, 'x')).toThrow(SyntaxError)
  })

  it('reads around a line the provider is still writing, but not around a complete malformed one', () => {
    const log = join(mkdtempSync(join(tmpdir(), 'perf-progress-')), 'requests.jsonl')
    const done = JSON.stringify({ turn: 'x', replay: 'answer', done_t: 1 })
    // the provider is mid-append: the next line's prefix is on disk, its rest and newline are not
    writeFileSync(log, `${done}\n{"t": 179`)
    expect(generationDoneAt(log, 'x')).toBe(1_000)
    expect(streamDoneAt(log, 'x')).toBeNull()

    // once a line is complete it is judged: a malformed one still throws
    writeFileSync(log, `${done}\n{"t": 179\n`)
    expect(() => generationDoneAt(log, 'x')).toThrow(SyntaxError)
  })

  it('a matching line without a finite numeric done_t is no completion, never NaN (Astra R6 note)', () => {
    const log = join(mkdtempSync(join(tmpdir(), 'perf-progress-')), 'requests.jsonl')
    for (const bad of [{}, { done_t: null }, { done_t: '1.5' }, { done_t: Number.MAX_VALUE * 10 }]) {
      // an earlier complete line does not stand in for the turn's latest one
      writeFileSync(log, `${JSON.stringify({ turn: 'x', replay: 'answer', done_t: 1 })}\n${JSON.stringify({ turn: 'x', replay: 'answer', ...bad })}\n`)
      expect(generationDoneAt(log, 'x')).toBeNull()
      expect(turnGap({ turn: 'x', evidence_ms: 1, final_ms: 2, settled_ms: 3, generation_ms: null }, true)).toMatch(/no model completion/)
    }
  })
})

describe('first-progress attribution: the user echo is acknowledgement only', () => {
  const USER = '[data-slot="aui_user-message-root"]'
  const ASSISTANT = '[data-slot="aui_assistant-message-root"]'
  const REPLY = '[data-reply-content]'
  const ANSWER = 'REPLAY-ANSWER the tool-first replay finished and the result is ready.'
  // A minimal element: innerText is what it paints; children are elements; `slot` picks the selector it matches.
  const SLOT = { user: USER, assistant: ASSISTANT, reply: REPLY }
  const el = (slot, innerText, children = []) => {
    const node = {
      slot, children,
      get innerText() { return children.length ? children.map(c => c.innerText).join('\n') : innerText },
      matches: sel => SLOT[slot] === sel,
      querySelector: sel => node.querySelectorAll(sel)[0] ?? null,
      querySelectorAll: sel => children.flatMap(c => [...(c.matches(sel) ? [c] : []), ...c.querySelectorAll(sel)])
    }
    return node
  }
  const echo = el('user', `[turn:fpmz0a1b2c3d4-1] Reply exactly: ${ANSWER} [replay:tool-first]`)
  const asst = (id, parts) => Object.assign(el('assistant', '', parts), { getAttribute: a => (a === 'data-message-id' ? id : null) })
  const pairAt = parts => el('pair', '', [echo, asst('m1', parts)])
  const tool = el('tool', 'terminal  sleep 2')
  const reply = el('reply', ANSWER)
  const opts = { evidence: ['sleep 2'], answer: ANSWER, userSelector: USER, assistantSelector: ASSISTANT, replySelector: REPLY }
  const has = c => c.replies.some(r => r.answers.some(Boolean))

  it('classifies echo, tool and answer in paint order from the work only', () => {
    const steps = [pairAt([]), pairAt([tool]), pairAt([tool, reply])].map(p => classifyPair(p, opts))
    expect(steps).toEqual([
      { shown: true, evidence: false, replies: [{ message: 'm1', answers: [] }] },
      { shown: true, evidence: true, replies: [{ message: 'm1', answers: [] }] },
      { shown: true, evidence: true, replies: [{ message: 'm1', answers: [true] }] }
    ])

    // one reply text part after the tool: that segment ("1.0") is the final one
    const segments = turnSegments([{ id: 'm1', parts: [{ kind: 'tool', empty: true }, { kind: 'text', empty: false }] }])
    const submitAt = 1_000
    // the recorder's own classification carries each answer part's visibility (here: in view)
    const seen = [pairAt([]), pairAt([tool]), pairAt([tool, reply])].map(p => classifyPair(p, { ...opts, inView: () => true }))
    expect(seen[2].replies).toEqual([{ message: 'm1', answers: [true], visible: [true] }])
    const frames = attributeFinal(seen.map((c, i) => ({ at: submitAt + [200, 900, 3700][i], shown: c.shown, evidence: c.evidence,
      replies: c.replies, working: i < 2 })), segments.last, segments.byMessage)
    const t = progressTimeline(frames, { submitAt, generationDoneAt: submitAt + 3650 })
    expect(t).toMatchObject({ ack_ms: 200, evidence_ms: 900, final_ms: 3700, paint_lag_raw_ms: 50 })
  })

  it('never takes the generated turn tag in the echo as evidence', () => {
    expect(classifyPair(pairAt([]), { ...opts, evidence: ['turn:fp'] })).toMatchObject({ shown: true, evidence: false })
  })

  it('a tool row, status line or reasoning holding the answer text is evidence, never the delivered answer (Astra r5)', () => {
    const answer = 'sleep 2'
    const status = el('status', 'Worked for 3s · sleep 2')
    const thought = el('reasoning', 'I will run sleep 2')
    const c1 = classifyPair(pairAt([tool, status, thought]), { ...opts, evidence: [answer], answer })
    expect([c1.evidence, has(c1)]).toEqual([true, false])
    // the provider's own different answer painted: still not this answer
    const c2 = classifyPair(pairAt([tool, reply]), { ...opts, evidence: [answer], answer })
    expect([c2.evidence, has(c2)]).toEqual([true, false])
    // a reply that really says it is the answer, even with the same text as the tool row
    expect(has(classifyPair(pairAt([tool, el('reply', 'Ran sleep 2 and it finished.')]), { ...opts, evidence: [answer], answer }))).toBe(true)
  })

  it('reply text outside an assistant message (the user\'s own quotable text) is not the answer', () => {
    const pair = el('pair', '', [el('user', '', [el('reply', ANSWER)]), asst('m1', [tool])])
    const c = classifyPair(pair, opts)
    expect([c.evidence, has(c)]).toEqual([true, false])
  })
})

describe('first-progress final segment: decided once the turn settles, by message/part structure (p27)', () => {
  const T = kind => ({ kind, empty: kind !== 'text' })
  const text = { kind: 'text', empty: false }
  // the live view: the note's bubble (note, its tool call), then the final text's bubble; the stored view
  // replaces both with one merged message (new id) holding the same parts
  const live = [{ id: 'live-1', parts: [text, T('tool')] }, { id: 'live-2', parts: [text] }]
  const stored = [{ id: 'row-2', parts: [T('other'), text, T('tool'), text] }]

  it('keys each reply text part by the tool calls before it and its place after them, never by its text', () => {
    expect(turnSegments(live)).toEqual({ byMessage: { 'live-1': ['0.0'], 'live-2': ['1.0'] }, last: '1.0' })
    expect(turnSegments(stored)).toEqual({ byMessage: { 'row-2': ['0.0', '1.0'] }, last: '1.0' })
    // repeated tools, two texts after the last one, a reasoning part, an empty continuation: the last text is final
    const many = [{ id: 'm', parts: [text, T('tool'), T('tool'), { kind: 'text', empty: true }, T('other'), text, text] }]
    expect(turnSegments(many)).toEqual({ byMessage: { m: ['0.0', '2.0', '2.1'] }, last: '2.1' })
    // no tool at all: one text, final
    expect(turnSegments([{ id: 'm', parts: [text] }]).last).toBe('0.0')
    expect(turnSegments(null)).toEqual({ byMessage: {}, last: null })
  })

  it('maps painted reply parts to their segment: from the start while working, from the end once folded', () => {
    const seg = turnSegments(stored)
    // working, store ahead of the paint by the final text: the one painted part is the note
    expect(answerSegments([{ message: 'row-2', answers: [true] }], seg, true)).toEqual(['0.0'])
    // settled and the note folded away: the one painted part is the final text
    expect(answerSegments([{ message: 'row-2', answers: [true] }], seg, false)).toEqual(['1.0'])
    // the same text before and after the tool: two segments, both holding it
    expect(answerSegments([{ message: 'live-1', answers: [true] }, { message: 'live-2', answers: [true] }], turnSegments(live), true)).toEqual(['0.0', '1.0'])
    // a message the store does not hold, or more painted parts than stored ones, maps to nothing
    expect(answerSegments([{ message: 'other', answers: [true] }, { message: 'live-2', answers: [true, true] }], turnSegments(live), true)).toEqual([])
  })

  it('credits the first paint of the answer in the final segment, never a note\'s paint or the idle time', () => {
    // accumulated as the recorder does: the live view's structure, then the stored view's
    const byMessage = { ...turnSegments(live).byMessage, ...turnSegments(stored).byMessage }
    const r = (message, answers) => ({ message, answers, visible: answers.map(a => (a ? true : null)) })
    const frames = [
      { at: 100, replies: [r('live-1', [true])], working: true },                        // the note holds the answer
      { at: 200, replies: [r('live-1', [true]), r('live-2', [])], working: true },       // tool row; final bubble empty
      { at: 300, replies: [r('live-1', [true]), r('live-2', [true])], working: true },   // the final text: first final paint
      { at: 400, replies: [r('live-1', [true]), r('live-2', [true])], working: false },  // idle
      { at: 500, replies: [r('row-2', [true])], working: false }                         // stored view, note folded
    ]
    const attributed = attributeFinal(frames, '1.0', byMessage)
    expect(attributed.map(f => f.answer)).toEqual([['0.0'], ['0.0'], ['0.0', '1.0'], ['0.0', '1.0'], ['1.0']])
    const t = progressTimeline(attributed, { submitAt: 0 })
    expect([t.final_ms, t.settled_ms]).toEqual([300, 400])
    // note-only: the final text never holds the answer, nothing is final
    const noteOnly = frames.map(f => ({ ...f, replies: f.replies.map(x => (x.message === 'live-1' ? x : r(x.message, x.answers.map(() => false)))) }))
    expect(attributeFinal(noteOnly, '1.0', byMessage).some(f => f.final)).toBe(false)
    // no settled final segment (still working, ambiguous, not in front): nothing is final
    expect(attributeFinal(frames, null, byMessage).some(f => f.final)).toBe(false)
  })

  it('judges each frame by the latest part structure, not the store of its moment (the store can lag the paint)', () => {
    // when the final text first painted the store still held its message without the text part; it caught up
    // by the next sample: the first paint is credited, not the sample after it
    const latest = turnSegments([{ id: 'live-1', parts: [text, T('tool')] }, { id: 'live-2', parts: [text] }]).byMessage
    const frames = [
      { at: 300, replies: [{ message: 'live-1', answers: [true], visible: [true] }, { message: 'live-2', answers: [true], visible: [true] }], working: true },
      { at: 450, replies: [{ message: 'live-1', answers: [true], visible: [true] }, { message: 'live-2', answers: [true], visible: [true] }], working: false }
    ]
    expect(progressTimeline(attributeFinal(frames, '1.0', latest), { submitAt: 0 }).final_ms).toBe(300)
  })
})

describe('first-progress final answer: credited when it is in the transcript viewport, not when it is mounted (Astra R6 #1)', () => {
  const VIEWPORT = '[data-slot="aui_thread-viewport"]'
  const ANSWER = 'REPLAY-ANSWER the tool-first replay finished and the result is ready.'
  // A minimal laid-out DOM for answerInView: `box` is an element's client rect, text nodes carry `data`, the range
  // over the answer returns `lines` (its line boxes), and the hit test returns `top(x, y)`.
  const rect = (top, bottom, left = 0, right = 900) => ({ top, bottom, left, right, width: right - left, height: bottom - top })
  // `stack`: elements a hit test meets above the answer (elementsFromPoint order) inside the `covered` band
  function world({ lines, viewport = rect(0, 800), clipAncestor = null, covered = null, stack = null, texts = ['Done: ', ANSWER], hidden = false, detached = false, invisible = false }) {
    const make = (box, parent, extra = {}) => ({ parentElement: parent, getBoundingClientRect: () => box, ...extra })
    const vp = make(viewport, null)
    const wrap = make(clipAncestor ?? rect(-1e6, 1e6), vp, { overflow: clipAncestor ? 'hidden' : 'visible' })
    const part = make(rect(0, 0), wrap, {
      closest: sel => (sel === VIEWPORT && !detached ? vp : null),
      contains: el => el === part || el === inner,
      ...(invisible ? { checkVisibility: () => false } : {})
    })
    const inner = { parentElement: part }
    const nodes = texts.map(data => ({ data }))
    const doc = {
      visibilityState: hidden ? 'hidden' : 'visible',
      defaultView: { innerWidth: 1400, innerHeight: 1000, getComputedStyle: el => ({ overflowX: 'visible', overflowY: el.overflow ?? 'visible', ...el.style }) },
      createTreeWalker: () => { let i = -1; return { nextNode: () => nodes[++i] ?? null } },
      createRange: () => ({ setStart() {}, setEnd() {}, getClientRects: () => lines }),
      elementFromPoint: (x, y) => (covered && y >= covered.top && y <= covered.bottom ? { parentElement: null } : inner),
      ...(stack ? { elementsFromPoint: (x, y) => (covered && y >= covered.top && y <= covered.bottom ? [...stack, inner] : [inner]) } : {})
    }
    return { part, doc }
  }
  const inView = opts => { const { part, doc } = world(opts); return answerInView(part, ANSWER, VIEWPORT, doc) }

  it('is true only when a line box of the answer itself is inside the viewport, unclipped and on top', () => {
    expect(inView({ lines: [rect(300, 320)] })).toBe(true)
    // scrolled away: kept mounted below (or above) the viewport the reader is looking at
    expect(inView({ lines: [rect(1500, 1520)] })).toBe(false)
    expect(inView({ lines: [rect(-400, -380)] })).toBe(false)
    // a long answer partly in view: its first line is
    expect(inView({ lines: [rect(790, 810), rect(810, 830)] })).toBe(true)
    // clipped by an ancestor that scrolls or hides its overflow (a collapsed block), though inside the viewport
    expect(inView({ lines: [rect(300, 320)], clipAncestor: rect(0, 200) })).toBe(false)
    // covered: the composer, a sticky bubble or another layer is on top of it
    expect(inView({ lines: [rect(700, 720)], covered: rect(650, 800) })).toBe(false)
    // a layer whose own box paints nothing (the wheel-scroll shield, the composer dock's transparent padding around
    // its children) hides nothing; one that paints over the line does
    const paints = { backgroundColor: 'rgba(0, 0, 0, 0)', backgroundImage: 'none', boxShadow: 'none', backdropFilter: 'none',
      borderTopWidth: '0px', borderRightWidth: '0px', borderBottomWidth: '0px', borderLeftWidth: '0px' }
    const shield = { tagName: 'DIV', childNodes: [], style: paints }
    const dock = { tagName: 'DIV', childNodes: [{ nodeType: 1 }, { nodeType: 3, data: '\n ' }], style: { ...paints, boxShadow: 'rgba(0, 0, 0, 0.2) 0px 4px 12px 0px' } }
    const over = stack => inView({ lines: [rect(700, 720)], covered: rect(0, 800), stack })
    expect(over([shield])).toBe(true)
    expect(over([dock, shield])).toBe(true)
    expect(over([{ ...shield, style: { ...paints, backgroundColor: 'rgb(255, 255, 255)' } }])).toBe(false)
    expect(over([{ ...shield, style: { ...paints, backgroundColor: 'oklab(0.2 0 0 / 0)' } }])).toBe(true)
    expect(over([{ ...shield, style: { ...paints, backgroundImage: 'linear-gradient(transparent, black)' } }])).toBe(false)
    expect(over([{ ...shield, style: { ...paints, backdropFilter: 'blur(8px)' } }])).toBe(false)
    expect(over([{ ...shield, style: { ...paints, boxShadow: 'rgb(0, 0, 0) 0px 0px 0px 40px inset' } }])).toBe(false)
    expect(over([{ ...shield, childNodes: [{ nodeType: 3, data: 'Jump to latest' }] }])).toBe(false)
    expect(over([{ ...shield, tagName: 'BUTTON' }])).toBe(false)
    expect(over([{ ...shield, style: { ...paints, borderTopWidth: '1px', borderTopColor: 'rgb(0, 0, 0)' } }])).toBe(false)
    // hidden by visibility / opacity
    expect(inView({ lines: [rect(300, 320)], invisible: true })).toBe(false)
    // collapsed: no line box at all
    expect(inView({ lines: [] })).toBe(false)
  })

  it('a container that intersects the viewport does not make its answer seen: only the answer\'s own range counts', () => {
    // the reply part spans the viewport (a long reply), but the answer sentence sits far below it
    expect(inView({ lines: [rect(2400, 2420)], texts: ['A long reply. '.repeat(200), ANSWER] })).toBe(false)
  })

  it('is null, never a guess, when its viewport, its text or the document cannot be read', () => {
    expect(inView({ lines: [rect(300, 320)], detached: true })).toBeNull()
    expect(inView({ lines: [rect(300, 320)], hidden: true })).toBeNull()
    // the answer split by markup the text nodes do not reproduce: its range cannot be found
    expect(inView({ lines: [rect(300, 320)], texts: ['REPLAY-ANSWER the tool-first', ' replay  finished'] })).toBeNull()
  })

  const segments = turnSegments([{ id: 'm1', parts: [{ kind: 'tool', empty: true }, { kind: 'text', empty: false }] }])
  const f = (at, visible, working = true) => ({ at, working, replies: [{ message: 'm1', answers: [true], visible: [visible] }] })

  it('credits the first frame with the final segment in view: true first paint, or the return of a reader who scrolled away', () => {
    // in view when painted: final at the paint (true first paint preserved)
    const first = progressTimeline(attributeFinal([f(300, true), f(400, true, false)], '1.0', segments.byMessage), { submitAt: 0, generationDoneAt: 280 })
    expect([first.final_ms, first.settled_ms, first.paint_lag_raw_ms]).toEqual([300, 400, 20])
    // painted while the reader looked at an earlier exchange, settled there, then scrolled back: final at the return
    const away = attributeFinal([f(300, false), f(400, false, false), f(5200, true, false)], '1.0', segments.byMessage)
    expect(away.map(x => [x.painted, x.final])).toEqual([[true, false], [true, false], [true, true]])
    const t = progressTimeline(away, { submitAt: 0, generationDoneAt: 280 })
    expect([t.final_ms, t.settled_ms, t.paint_lag_raw_ms]).toEqual([5200, 5200, 4920])
    expect(visibilityGap(away)).toBeNull()
    // seen, then the reader scrolled away again: still credited at the first sight; settled reads the painted answer
    const seenThenAway = progressTimeline(attributeFinal([f(300, true), f(400, false, false)], '1.0', segments.byMessage), { submitAt: 0 })
    expect([seenThenAway.final_ms, seenThenAway.settled_ms]).toEqual([300, 400])
    // never in view: nothing is final
    expect(attributeFinal([f(300, false), f(400, false, false)], '1.0', segments.byMessage).some(x => x.final)).toBe(false)
  })

  it('an unverifiable paint before the first seen one makes the turn unmeasurable; after it, it changes nothing', () => {
    expect(visibilityGap(attributeFinal([f(300, null), f(500, true, false)], '1.0', segments.byMessage))).toMatch(/could not be established/)
    expect(visibilityGap(attributeFinal([f(300, null, false)], '1.0', segments.byMessage))).toMatch(/could not be established/)
    expect(visibilityGap(attributeFinal([f(300, true), f(500, null, false)], '1.0', segments.byMessage))).toBeNull()
    // a frame recorded without any visibility (an older recorder) is unverifiable, never assumed seen
    const bare = [{ at: 300, working: false, replies: [{ message: 'm1', answers: [true] }] }]
    expect(attributeFinal(bare, '1.0', segments.byMessage)[0]).toMatchObject({ painted: true, final: false, unverified: true })
    // an earlier note in view holding the same text is not the final segment
    const note = turnSegments([{ id: 'm1', parts: [{ kind: 'text', empty: false }, { kind: 'tool', empty: true }, { kind: 'text', empty: false }] }])
    const noteSeen = [{ at: 300, working: false, replies: [{ message: 'm1', answers: [true, true], visible: [true, false] }] }]
    expect(attributeFinal(noteSeen, note.last, note.byMessage)[0]).toMatchObject({ painted: true, final: false })
  })

  // The recorder page code itself, in a scripted page: a scroll moves the answer into view WITHOUT any DOM mutation
  // and must still produce a sample; a callback queued before stop() never samples after it; stop() unsubscribes.
  it('samples a scroll that brings the answer into view without a DOM mutation, and nothing after stop', () => {
    const TAG = '[turn:fpvis-1]'
    let now = 10_000
    let scroll = 0
    let working = true
    const raf = []
    const listeners = { doc: new Map(), win: new Map() }
    const removed = []
    const el = (sel, text = '', children = [], extra = {}) => {
      const node = { sel, text, children, parentElement: null, attrs: {}, ...extra }
      children.forEach(c => { c.parentElement = node })
      node.matches = s => s === sel
      node.querySelectorAll = s => node.children.flatMap(c => [...(c.matches(s) ? [c] : []), ...c.querySelectorAll(s)])
      node.querySelector = s => node.querySelectorAll(s)[0] ?? null
      node.closest = s => { for (let e = node; e; e = e.parentElement) if (e.matches(s)) return e; return null }
      node.contains = o => { for (let e = o; e; e = e.parentElement) if (e === node) return true; return false }
      node.getAttribute = a => node.attrs[a] ?? null
      Object.defineProperty(node, 'innerText', { get: () => (node.children.length ? node.children.map(c => c.innerText).join('\n') : node.text) })
      Object.defineProperty(node, 'textContent', { get: () => node.innerText })
      Object.defineProperty(node, 'firstElementChild', { get: () => node.children[0] ?? null })
      node.getBoundingClientRect = extra.box ?? (() => rect(0, 0))
      return node
    }
    const user = el('[data-slot="aui_user-message-root"]', `${TAG} time a tool-first turn`)
    const toolRow = el('tool', 'terminal  sleep 2')
    const assistant = el('[data-slot="aui_assistant-message-root"]', '', [toolRow])
    assistant.attrs['data-message-id'] = 'm1'
    const pair = el('[data-slot="aui_turn-pair"]', '', [user, assistant])
    const content = el('[data-slot="aui_thread-content"]', '', [pair])
    const viewport = el(VIEWPORT, '', [content], { box: () => rect(0, 800) })
    const body = el('body', '', [viewport])
    const answerBox = () => rect(1500 - scroll, 1520 - scroll)
    const reply = el('[data-reply-content]', ANSWER, [], { box: answerBox })
    reply.textNode = { data: ANSWER }
    let mutate = null
    class MO { constructor(cb) { this.cb = cb; mutate = () => cb([]) } observe() {} disconnect() { mutate = () => {} } }
    class RO { observe() {} disconnect() {} }
    const doc = {
      body, visibilityState: 'visible',
      querySelectorAll: s => body.querySelectorAll(s),
      addEventListener: (type, fn) => listeners.doc.set(type, fn),
      removeEventListener: (type, fn) => { removed.push(['doc', type, fn === listeners.doc.get(type)]); listeners.doc.delete(type) },
      createTreeWalker: root => { const texts = root.textNode ? [root.textNode] : []; let i = -1; return { nextNode: () => texts[++i] ?? null } },
      createRange: () => ({ setStart() {}, setEnd() {}, getClientRects: () => [answerBox()] }),
      elementFromPoint: (x, y) => { const b = answerBox(); return y >= b.top && y <= b.bottom ? reply : viewport }
    }
    const win = {
      innerWidth: 1400, innerHeight: 1000,
      getComputedStyle: () => ({ overflowX: 'visible', overflowY: 'visible' }),
      addEventListener: (type, fn) => listeners.win.set(type, fn),
      removeEventListener: (type, fn) => { removed.push(['win', type, fn === listeners.win.get(type)]); listeners.win.delete(type) },
      __PERF_OWNERS__: { tags: { [TAG]: { submits: 1, sessions: ['s1'], submissions: ['sub1'] } } },
      __PERF_DRIVE__: {
        activeSession: () => 's1', sessionBusy: () => working, onSessionChange: () => () => {},
        turnParts: () => [{ id: 'm1', parts: [{ kind: 'tool', empty: true }, { kind: 'text', empty: false }] }]
      }
    }
    doc.defaultView = win
    const ctx = { window: win, document: doc, MutationObserver: MO, ResizeObserver: RO, requestAnimationFrame: cb => raf.push(cb),
      Date: { now: () => (now += 100) }, JSON, Object, Math, String, Array, Boolean }
    runInNewContext(recorder(TAG, { evidence: ['sleep 2'], answer: ANSWER }), ctx)
    const state = win.__FIRST_PROGRESS__
    const flush = () => raf.splice(0).forEach(cb => cb())
    state.armed = true
    // the answer paints, off screen below the reader (a DOM mutation), and the turn settles there
    assistant.children.push(reply); reply.parentElement = assistant
    mutate(); flush()
    working = false
    mutate(); flush()
    expect(state.attributed().some(x => x.final)).toBe(false)
    expect(state.attributed().at(-1)).toMatchObject({ painted: true, final: false, working: false })
    // the reader scrolls it into view: no DOM mutation at all, only the scroll event
    scroll = 1000
    listeners.doc.get('scroll')(); flush()
    const frames = state.attributed()
    expect(frames.at(-1)).toMatchObject({ painted: true, final: true })
    expect(frames.filter(x => x.final)).toHaveLength(1)
    // a callback queued just before stop() never adds a sample, and stop() unsubscribes every source it added
    scroll = 0
    listeners.doc.get('scroll')()
    const n = state.frames.length
    state.stop(); flush()
    expect(state.frames).toHaveLength(n)
    expect(removed).toEqual([['doc', 'scroll', true], ['win', 'resize', true]])
    expect(listeners.doc.size + listeners.win.size).toBe(0)
  })
})

describe('first-progress measured turn: bound by its own prompt.submit and chat, never by what is in front', () => {
  const TAG = '[turn:fpid-1]'
  const PAIR = '[data-slot="aui_turn-pair"]'
  const USER = '[data-slot="aui_user-message-root"]'
  const sel = { pairSelector: PAIR, userSelector: USER }
  const user = text => ({ innerText: text })
  const pair = text => ({ users: [user(text)], querySelectorAll: s => (s === USER ? [user(text)] : []) })
  const root = pairs => ({ querySelectorAll: s => (s === PAIR ? pairs : []) })
  const drive = active => ({ activeSession: () => active })
  const rec = (submits, sessions) => ({ submits, sessions })

  it('is unbound until the tagged prompt.submit is on the wire; meanwhile only its own echo is offered', () => {
    const echo = pair(TAG)
    expect(measuredTurn(TAG, null, drive(null), root([pair('[turn:fpold-1]'), echo]), sel)).toEqual({ bound: false, ambiguous: false, session: null, pair: echo })
    expect(measuredTurn(TAG, rec(0, []), drive('f1'), root([pair('[turn:fpold-1]')]), sel)).toEqual({ bound: false, ambiguous: false, session: null, pair: null })
    expect(measuredTurn(TAG, rec(0, []), drive(null), root([echo, pair(TAG)]), sel)).toMatchObject({ bound: false, ambiguous: true, pair: null })
  })

  it('reads only its own pair while its own chat is in front, whatever is newest', () => {
    const own = pair(`${TAG} time a tool-first turn`)
    const newer = pair('[turn:fpid-2] a later turn')
    expect(measuredTurn(TAG, rec(1, ['s1']), drive('s1'), root([own, newer]), sel)).toEqual({ bound: true, ambiguous: false, session: 's1', submission: null, pair: own })
  })

  it('another chat in front, even one with the same prompt and answer, is not this turn', () => {
    const foreign = pair('[turn:fpold-1] time a tool-first turn')
    expect(measuredTurn(TAG, rec(1, ['s1']), drive('f1'), root([foreign]), sel)).toEqual({ bound: true, ambiguous: false, session: 's1', submission: null, pair: null })
    // a stale DOM still holding the pair while the front chat is another session is not read either
    expect(measuredTurn(TAG, rec(1, ['s1']), drive('f1'), root([pair(TAG)]), sel).pair).toBeNull()
  })

  it('a tag submitted twice or into two chats, or held by two pairs, is ambiguous and never read', () => {
    expect(measuredTurn(TAG, rec(2, ['s1']), drive('s1'), root([pair(TAG)]), sel)).toMatchObject({ ambiguous: true, pair: null })
    expect(measuredTurn(TAG, rec(1, ['s1', 's2']), drive('s1'), root([pair(TAG)]), sel)).toMatchObject({ ambiguous: true, pair: null })
    expect(measuredTurn(TAG, rec(1, ['s1']), drive('s1'), root([pair(TAG), pair(TAG)]), sel)).toMatchObject({ ambiguous: true, pair: null })
  })
})

describe('owned-turn wire: the page code itself on a scripted socket (Astra r4 #1)', () => {
  // ownerWire/readOwner/stopFrame run as the renderer runs them; frames go through the wrapped send and
  // the socket's own message listeners, shaped like the canonical wire the real app speaks.
  const TAG = '[turn:fpwire-1]'
  function wire() {
    class FakeSocket {
      constructor() { this.sent = []; this.listeners = []; this.readyState = 1 }
      addEventListener(type, fn) { if (type === 'message') this.listeners.push(fn) }
    }
    FakeSocket.prototype.send = function (data) { this.sent.push(JSON.parse(data)) }
    const ctx = { window: {}, WebSocket: FakeSocket, JSON, Object, Math, String, Array, Set }
    const run = src => runInNewContext(src, ctx)
    run(ownerWire(TAG))
    const socket = new FakeSocket()
    const deliver = frame => socket.listeners.forEach(fn => fn({ data: JSON.stringify({ jsonrpc: '2.0', ...frame }) }))
    return {
      socket,
      out: (id, method, params) => socket.send(JSON.stringify({ jsonrpc: '2.0', id, method, params })),
      reply: (id, result) => deliver({ id, result }),
      refuse: (id, reason) => deliver({ id, error: { code: 4009, message: 'refused', data: { reason } } }),
      event: (type, params, payload = {}) => deliver({ method: 'event', params: { type, ...params, payload } }),
      read: () => run(readOwner(TAG)),
      stop: () => run(stopFrame(TAG)),
      interrupts: () => socket.sent.filter(f => f.method === 'session.interrupt')
    }
  }
  const submitA = w => {
    w.out(7, 'prompt.submit', { session_id: 's1', text: `${TAG} [[stream: 800]]`, submission_id: 'sub1', profile: 'default' })
    w.reply(7, { status: 'queued', admission_id: 'adm1', execution_generation: null })
    w.event('message.start', { session_id: 's1', admission_id: 'adm1', execution_generation: 1 }, { user_submission_id: 'sub1', turn_id: 't1' })
  }

  it('stops a still-running measured run with session.interrupt fenced to its generation, no hold_queue, on its socket', () => {
    const w = wire()
    submitA(w)
    w.event('message.start', { session_id: 'f1', admission_id: 'admF', execution_generation: 5 }) // another chat: not ours, no effect
    expect(w.stop()).toEqual({ sent: true, session: 's1', generation: 1, reason: null })
    const [frame] = w.interrupts()
    expect(frame).toMatchObject({ jsonrpc: '2.0', method: 'session.interrupt', params: { session_id: 's1', execution_generation: 1, profile: 'default' } })
    expect(Object.keys(frame.params).sort()).toEqual(['execution_generation', 'profile', 'session_id'])
    expect(frame.id).toMatch(/^perf-stop-/)
    w.reply(frame.id, { execution_state: 'idle', execution_generation: 1 })
    expect(w.read().stop.reply).toEqual({ refused: false, state: 'idle', generation: 1 })
  })

  it('the reviewer\'s witness: once the measured run completed and the follow-up started, nothing is sent', () => {
    const w = wire()
    submitA(w)
    w.event('message.complete', { session_id: 's1', admission_id: 'adm1', execution_generation: 1 }, { status: 'complete' })
    w.out(8, 'prompt.submit', { session_id: 's1', text: 'user follow-up [[stream: 800]]', submission_id: 'sub2', profile: 'default' })
    w.reply(8, { status: 'queued', admission_id: 'adm2' })
    w.event('message.start', { session_id: 's1', admission_id: 'adm2', execution_generation: 2 }, { user_submission_id: 'sub2' })
    expect(w.read()).toMatchObject({ ended: true, laterStarts: [2], laterInput: ['prompt.submit'], runs: [{ session: 's1', generation: 1 }] })
    expect(w.stop()).toMatchObject({ sent: false, generation: 1, reason: expect.stringMatching(/already ended/) })
    expect(w.interrupts()).toEqual([])
  })

  it('a redirect (or steer) into the measured chat makes its run not provably ours', () => {
    const w = wire()
    submitA(w)
    w.out(9, 'session.redirect', { session_id: 's1', text: 'user follow-up', execution_generation: 1 })
    expect(w.stop()).toMatchObject({ sent: false, reason: expect.stringMatching(/other input \(session.redirect\)/) })
    expect(w.interrupts()).toEqual([])
  })

  it('binds the run by submission id when message.start arrives before the submit reply', () => {
    const w = wire()
    w.out(7, 'prompt.submit', { session_id: 's1', text: `${TAG} hi`, submission_id: 'sub1' })
    w.event('message.start', { session_id: 's1', admission_id: 'adm1', execution_generation: 3 }, { user_submission_id: 'sub1' })
    w.reply(7, { status: 'queued', admission_id: 'adm1' })
    expect(ownedRun(w.read())).toEqual({ session: 's1', generation: 3, reason: null })
  })

  it('records the gateway\'s stale_generation refusal', () => {
    const w = wire()
    submitA(w)
    w.stop()
    w.refuse(w.interrupts()[0].id, 'stale_generation')
    expect(w.read().stop.reply).toEqual({ refused: true, reason: 'stale_generation' })
  })
})

describe('scenarios refuse a renderer without the perf probe before touching the app (Greptile 5054126428)', () => {
  // The scenario's own page expressions run in a page realm (node:vm) whose window has only `have`.
  const pageWith = have => {
    const sent = []
    const window = { __PERF_DRIVE__: Object.fromEntries(have.map(m => [m, () => true])) }
    return { sent, eval: async expr => runInNewContext(expr, { window }), send: async (...a) => { sent.push(a) } }
  }

  it.each([
    ['first-progress', () => firstProgress.run, { fixtures: 'cold', rounds: 1 }],
    ['busy-workspace', () => busyWorkspace.run, { 'review-cwd': '/r', profile: 'second', 'provider-log': '/l' }]
  ])('%s refuses a renderer lacking the methods before it types or submits anything', async (_, run, opts) => {
    const page = pageWith(['busy', 'connected', 'readTerminals'])
    await expect(run()(page, opts)).rejects.toThrow(/__PERF_DRIVE__ lacks/)
    expect(page.sent).toEqual([])
  })
})

describe('first-progress turn exits', () => {
  // A scripted renderer for run(): every turn starts working at Enter; the chat goes idle only after
  // `idleAfterPolls` idle checks (the live turn outlives the timeout). It logs the order of events.
  // `owner`: the wire record for the turn (null = its prompt.submit was never seen); the measured run is
  // generation 1 of session s1. The stop is the page's own decision (ownedRun) and the gateway's fence:
  // it lands only while generation `p.gen` is the measured one. `stopWorks`: whether a landed stop ends it;
  // `foreignAfterStop`: other work stays live; `successorAfterPolls`: the measured run ends and the user's
  // follow-up (generation 2) starts in s1 during the grace; `raceSuccessor`: it starts between the page's
  // decision and the gateway applying the stop.
  const record = extra => ({
    submits: 1, sessions: ['s1'], submissions: ['sub1'], admissions: ['adm1'], profile: 'default', envelope: { jsonrpc: '2.0' },
    runs: [{ session: 's1', generation: 1 }], ended: false, laterStarts: [], laterInput: [], stop: null, ...extra
  })
  function page({ settles, idleAfterPolls = 3, owner = record(), stopWorks = true, foreignAfterStop = false, successorAfterPolls = null, raceSuccessor = false, ambiguous = false }) {
    const p = { events: [], working: false, polls: 0, enters: 0, draft: 0, escapes: 0, stops: [], gen: 1, owner }
    p.eval = async expr => {
      if (expr.includes('typeof d[m]')) return p.lacking ?? [] // requireDriver
      if (expr.includes("'perf-stop-'")) {
        const own = ownedRun(p.owner)
        if (!own.session) return { sent: false, generation: own.generation, reason: own.reason }
        p.events.push('stop'); p.stops.push({ session: own.session, generation: own.generation })
        if (raceSuccessor) { p.owner.ended = true; p.owner.laterStarts.push(2); p.gen = 2 }
        const lands = p.working && p.gen === own.generation
        p.owner.stop = { reply: lands ? { refused: false } : { refused: true, reason: 'stale_generation' } }
        if (lands && foreignAfterStop) { p.foreign = true; p.owner.ended = true } else if (lands && stopWorks) { p.working = false; p.owner.ended = true }
        return { sent: true, session: own.session, generation: own.generation, reason: null }
      }
      if (expr.includes('window.__PERF_OWNERS__.tags[')) return p.owner && JSON.parse(JSON.stringify(p.owner))
      if (expr.includes('freshDraftKey()') && !expr.includes('async')) return `d${p.draft}`
      if (expr.includes('freshDraftKey()')) { p.draft += 1; return true }
      if (expr.includes('sessionsSettled')) return { connected: true, sessionsSettled: true, splash: null, composer: true, inert: false, focused: true }
      if (expr.includes('holds:')) return { holds: true, composerLength: 1, activeElement: null, splash: null }
      if (expr.includes('querySelectorAll') && expr.endsWith('.length')) return 0
      if (expr.includes('workingSessions()')) {
        p.events.push('idle-check')
        ++p.polls
        if (successorAfterPolls !== null && p.polls === successorAfterPolls && p.gen === 1) {
          p.owner.ended = true; p.owner.laterStarts.push(2); p.gen = 2 // the user's follow-up runs on, unbounded
        }
        if (p.working && !p.foreign && p.gen === 1 && p.polls >= idleAfterPolls) p.working = false
        return !p.working
      }
      if (expr.includes('.stop(); return')) {
        p.events.push('recorder-stopped')
        const at = p.submitAt
        if (ambiguous) return [{ at: at + 100, shown: false, evidence: false, final: false, working: true, ambiguous: true }]
        return settles ? [{ at: at + 100, shown: true, evidence: false, final: false, working: true },
          { at: at + 300, shown: true, evidence: true, final: false, working: true },
          { at: at + 500, shown: true, evidence: true, final: true, working: false }] : [{ at: at + 100, shown: true, evidence: false, final: false, working: true }]
      }
      if (expr.includes('const f = window.__FIRST_PROGRESS__.attributed()')) return { n: 3, done: settles && !ambiguous, ambiguous }
      return true
    }
    p.send = async (method, params) => {
      if (method === 'Input.dispatchKeyEvent' && params.key === 'Enter' && params.type === 'keyDown') {
        p.enters += 1; p.working = true; p.polls = 0; p.submitAt = Date.now(); p.events.push('enter')
      }
      if (method === 'Input.dispatchKeyEvent' && params.key === 'Escape' && params.type === 'keyDown') {
        p.escapes += 1 // the app's Stop (haltRun): never used by cleanup, it parks the queue and is unfenced
      }
    }
    return p
  }
  const log = join(mkdtempSync(join(tmpdir(), 'perf-progress-')), 'requests.jsonl')
  writeFileSync(log, '')

  it('a turn whose identity became ambiguous is refused at once, handed back idle, nothing more submitted', async () => {
    const p = page({ settles: true, ambiguous: true, idleAfterPolls: 2 })
    let workingAtReject = null
    const started = Date.now()
    await expect(firstProgress.run(p, { fixtures: 'cold,warm', rounds: 1, timeoutMs: 20000, 'provider-log': log })
      .catch(e => { workingAtReject = p.working; throw e })).rejects.toThrow(/became ambiguous/)
    expect(Date.now() - started).toBeLessThan(15000) // not left to run out its deadline
    expect([p.enters, workingAtReject]).toEqual([1, false])
  })

  it('a turn that misses its deadline while live is rejected after idle, with no next prompt submitted', async () => {
    const p = page({ settles: false })
    let workingAtReject = null
    await expect(firstProgress.run(p, { fixtures: 'cold,warm', rounds: 1, timeoutMs: 400, 'provider-log': log })
      .catch(e => { workingAtReject = p.working; throw e })).rejects.toThrow(/did not settle within 400 ms/)

    expect(p.enters).toBe(1)
    expect(workingAtReject).toBe(false)
    expect(p.events.indexOf('recorder-stopped')).toBeGreaterThan(p.events.indexOf('enter'))
    expect(p.events.lastIndexOf('idle-check')).toBeGreaterThan(p.events.indexOf('recorder-stopped'))
  }, 20000)

  it('a settled turn whose log has no completion yet (a clean partial read) is also rejected only after idle', async () => {
    const p = page({ settles: true })
    let workingAtReject = null
    await expect(firstProgress.run(p, { fixtures: 'cold,warm', rounds: 1, timeoutMs: 5000, 'provider-log': log })
      .catch(e => { workingAtReject = p.working; throw e })).rejects.toThrow(/no model completion logged for turn/)

    expect(p.enters).toBe(1)
    expect(workingAtReject).toBe(false)
  }, 20000)

  // Astra r3 #1: the live turn outlives the deadline AND the cleanup allowance (a long stream).
  const never = Number.POSITIVE_INFINITY
  const longRun = { fixtures: 'cold,warm', rounds: 1, timeoutMs: 300, 'cleanup-ms': 300, 'stop-wait-ms': 1500, 'provider-log': log }

  it('a turn outliving the cleanup allowance is stopped once, as its own run, and rejected only once idle', async () => {
    const p = page({ settles: false, idleAfterPolls: never })
    let caught = null
    await expect(firstProgress.run(p, longRun).catch(e => { caught = { e, working: p.working }; throw e }))
      .rejects.toThrow(/did not settle within 300 ms/)

    expect(caught.working).toBe(false)
    expect(caught.e.cleanup).toMatchObject({ idle: true, stopped: true, session: 's1', generation: 1 })
    expect([p.enters, p.escapes, p.stops]).toEqual([1, 0, [{ session: 's1', generation: 1 }]])
    expect(p.events.indexOf('stop')).toBeGreaterThan(p.events.indexOf('recorder-stopped'))
  }, 20000)

  it('when the stop does not end it, the failure says explicitly that the app is not idle', async () => {
    const p = page({ settles: false, idleAfterPolls: never, stopWorks: false })
    const e = await firstProgress.run(p, longRun).catch(err => err)

    expect(e.message).toMatch(/^cleanup failed, the app is NOT idle: the owned turn was stopped but still reads mid-turn/)
    expect(e.message).toMatch(/Original failure: turn \S+ did not settle within 300 ms/)
    expect(e.cause.message).toMatch(/did not settle within 300 ms/)
    expect([p.enters, p.stops.length]).toEqual([1, 1])
  }, 20000)

  it('other work still live after the owned turn stops is left running and reported', async () => {
    const p = page({ settles: false, idleAfterPolls: never, foreignAfterStop: true })
    const e = await firstProgress.run(p, longRun).catch(err => err)

    expect(e.message).toMatch(/other work \(not this run's\) is still live/)
    expect([p.enters, p.stops.length]).toEqual([1, 1])
  }, 20000)

  // Astra r4 #1: the measured run ends during the grace and the user's follow-up runs on in the same chat.
  it('never stops the user\'s follow-up in the same chat: the measured run ended, so nothing is sent', async () => {
    const p = page({ settles: false, idleAfterPolls: never, successorAfterPolls: 1 })
    const e = await firstProgress.run(p, longRun).catch(err => err)

    expect(e.message).toMatch(/^cleanup failed, the app is NOT idle: this turn's run \(generation 1\) already ended/)
    expect(e.cleanup).toMatchObject({ idle: false, stopped: false })
    expect([p.stops, p.escapes, p.working, p.gen]).toEqual([[], 0, true, 2])
  }, 20000)

  it('a follow-up that starts between the decision and the stop is refused by the generation fence', async () => {
    const p = page({ settles: false, idleAfterPolls: never, raceSuccessor: true })
    const e = await firstProgress.run(p, longRun).catch(err => err)

    expect(e.message).toMatch(/gateway refused the stop \(stale_generation\): generation 1 was no longer the run/)
    expect(e.cleanup).toMatchObject({ idle: false, stopped: false, generation: 1 })
    expect([p.stops, p.working, p.gen]).toEqual([[{ session: 's1', generation: 1 }], true, 2])
  }, 20000)

  it.each([
    ['the prompt never reached prompt.submit', null, /no prompt.submit carrying this turn's tag/],
    ['the tag went to two sessions', record({ submits: 2, sessions: ['s1', 's2'] }), /ambiguous/],
    ['its run was never seen starting', record({ runs: [] }), /no run of this turn's admission was seen starting/],
    ['the chat got other input after the prompt (a redirect)', record({ laterInput: ['session.redirect'] }), /other input \(session.redirect\)/]
  ])('never stops anything when %s', async (_, owner, reason) => {
    const p = page({ settles: false, idleAfterPolls: never, owner })
    const e = await firstProgress.run(p, longRun).catch(err => err)

    expect(e.message).toMatch(/^cleanup failed, the app is NOT idle/)
    expect(e.message).toMatch(reason)
    expect([p.enters, p.stops, p.escapes]).toEqual([1, [], 0])
  }, 20000)

  it('a settled turn submitted twice is rejected (after idle), never measured', async () => {
    const p = page({ settles: true, owner: record({ submits: 2 }) })
    await expect(firstProgress.run(p, { fixtures: 'cold,warm', rounds: 1, timeoutMs: 5000 }))
      .rejects.toThrow(/reached prompt.submit 2 times/)
    expect([p.enters, p.stops]).toEqual([1, []])
  }, 20000)

  it('handBack names both failures when the app is not idle', () => {
    const original = new Error('boom')
    expect(handBack(original, { idle: true })).toBe(original)
    expect(handBack(original, { idle: false, reason: 'r' }).message).toBe('cleanup failed, the app is NOT idle: r. Original failure: boom')
  })

  it('turnGap names the missing piece', () => {
    expect(turnGap({ turn: 't', evidence_ms: 1, final_ms: 2, settled_ms: 3, generation_ms: null }, true)).toMatch(/no model completion/)
    expect(turnGap({ turn: 't', evidence_ms: 1, final_ms: null, settled_ms: 3, generation_ms: 1 }, true)).toMatch(/no evidence\/answer\/settled/)
    expect(turnGap({ turn: 't', evidence_ms: 1, final_ms: 2, settled_ms: 3, generation_ms: null }, false)).toBeNull()
  })
})
