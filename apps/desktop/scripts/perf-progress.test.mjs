import { describe, expect, it } from 'vitest'

import { progressTimeline } from './perf/lib/progress.mjs'

const SUBMIT = 1_000_000
const OPTS = { submitAt: SUBMIT, evidence: ['sleep 2', 'REPLAY-ANSWER'], answer: 'REPLAY-ANSWER all done.' }
const frame = (dt, text) => ({ at: SUBMIT + dt, text })

describe('first useful progress timeline', () => {
  it('counts the echo and a "Waiting for" placeholder as acknowledgement, never as evidence', () => {
    const t = progressTimeline(
      [
        frame(-40, ''),
        frame(120, 'probe 2:57 AM Waiting for Fake Model 0 s'),
        frame(1900, 'probe 2:57 AM Waiting for response 1 s'),
        frame(3300, 'probe 2:57 AM Running sleep 2 0 s'),
        frame(6050, 'probe Ran sleep 2 REPLAY-ANSWER'),
        frame(6400, 'probe Ran sleep 2 REPLAY-ANSWER all done.')
      ],
      OPTS
    )

    expect(t).toMatchObject({ ack_ms: 120, evidence_ms: 3300, final_ms: 6400, blank_frames: 0 })
  })

  it('reports a finished answer that reaches the screen late as paint lag, apart from generation', () => {
    const t = progressTimeline([frame(100, 'probe'), frame(4900, 'probe REPLAY-ANSWER all done.')], {
      ...OPTS,
      generationDoneAt: SUBMIT + 2500
    })

    expect(t).toMatchObject({ evidence_ms: 4900, generation_ms: 2500, final_ms: 4900, paint_lag_ms: 2400 })
  })

  it('counts the new turn vanishing after it was acknowledged', () => {
    const t = progressTimeline(
      [frame(100, 'probe Waiting'), frame(900, ''), frame(1000, 'probe Waiting'), frame(2000, 'REPLAY-ANSWER all done.')],
      OPTS
    )

    expect(t.blank_frames).toBe(1)
  })
})
