import { describe, expect, it } from 'vitest'

import { formatApiRequestFailure, formatDesktopLogLine, formatLogStamp } from './desktop-log-line'

it('keeps the API failure stack while bounding the path and log entry', () => {
  const error = new Error('failed')
  error.stack = 'trace'.repeat(1500)
  const line = formatApiRequestFailure({ method: 'post', path: 'x'.repeat(600) }, error)
  expect(line).toHaveLength(6000)
  expect(line.startsWith(`[hermes:api POST ${'x'.repeat(500)}] trace`)).toBe(true)
  expect(formatApiRequestFailure(null, 'offline')).toBe('[hermes:api GET (no path)] offline')
})

describe('formatDesktopLogLine', () => {
  it('stamps lines with the local wall-clock time, in the shape Python logs use', () => {
    // Built from local components, so the assertion holds in every time zone:
    // the stamp must name the same local moment agent.log would print for it.
    const moment = new Date(2026, 8, 3, 7, 5, 9, 42)
    const line = formatDesktopLogLine('[boot] Resolving Hermes backend', formatLogStamp(moment))

    const match = /^(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2}),(\d{3}) \[hermes\] (.*)$/.exec(line)

    expect(match).not.toBeNull()
    const [, y, mo, d, h, mi, s, ms, text] = match!
    expect(new Date(+y, +mo - 1, +d, +h, +mi, +s, +ms).getTime()).toBe(moment.getTime())
    expect(text).toBe('[boot] Resolving Hermes backend')
  })
})
