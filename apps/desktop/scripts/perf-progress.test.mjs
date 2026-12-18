import { mkdtempSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { describe, expect, it } from 'vitest'

import { waitForComposerReady } from './perf/lib/composer-ready.mjs'
import { progressTimeline } from './perf/lib/progress.mjs'
import { brokenState, missingLoad } from './perf/scenarios/busy-workspace.mjs'
import { generationDoneAt } from './perf/scenarios/first-progress.mjs'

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
})

describe('busy workspace run validity', () => {
  const lines = { written: 40, lines: [40, 40] }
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
