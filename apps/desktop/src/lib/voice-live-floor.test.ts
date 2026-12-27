import { describe, expect, it } from 'vitest'

import { ProgressCadence } from './voice-live-floor'

/** The times (s) a cadence says a line, polled every 200 ms with nobody speaking, for a status per second. */
function linesSaid(seconds: number, status: (s: number) => string): number[] {
  const cadence = new ProgressCadence()
  const said: number[] = []

  for (let ms = 0; ms <= seconds * 1000; ms += 200) {
    const note = status(ms / 1000)

    if (cadence.due(ms, ms, note)) {
      cadence.said(ms, note)
      said.push(ms / 1000)
    }
  }

  return said
}

describe('ProgressCadence', () => {
  it('backs off 20 → 40 → 80 s on an unchanged status, so a long task does not repeat itself', () => {
    expect(linesSaid(300, () => 'searching the web')).toEqual([12, 52, 132, 212, 292])
  })

  it('keeps the 20 s gap while the status changes, and a new status resets the back-off', () => {
    expect(linesSaid(100, s => `step ${Math.floor(s / 10)}`)).toEqual([12, 32, 52, 72, 92])
    expect(linesSaid(200, s => (s < 140 ? 'searching' : 'reading a page'))).toEqual([12, 52, 132, 152, 192])
  })
})
