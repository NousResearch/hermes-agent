import { describe, expect, it } from 'vitest'

import { buildStampLabel, sameVersionLine, shortVersion } from './version-label'

describe('shortVersion', () => {
  it('keeps the distance past the release and drops the commit', (): void => {
    expect(shortVersion('0.21.5+1913.gf83a9e9')).toBe('0.21.5+1913')
    expect(shortVersion('v0.21.5+1913.gf83a9e9.dirty')).toBe('0.21.5+1913')
    expect(shortVersion('0.21.5+1913')).toBe('0.21.5+1913')
    expect(shortVersion('0.21.5')).toBe('0.21.5')
  })
})

describe('sameVersionLine', () => {
  it('recognises build and channel metadata for the same release', (): void => {
    expect(sameVersionLine('0.22.0', '0.22.0+19.gabcdef12')).toBe(true)
    expect(sameVersionLine('0.22.0 (stable #4, abcdef12)', '0.22.0+19.gabcdef12')).toBe(true)
    expect(sameVersionLine('v0.22.0', '0.22.0')).toBe(true)
  })

  it('stamps a build with its clock, minute precision', (): void => {
    // Local time on purpose: the stamp answers "which installer is this?", and a
    // person compares it against the clock on the same machine.
    expect(buildStampLabel(new Date(2026, 11, 13, 15, 7).toISOString())).toBe('1213-1507')
    expect(buildStampLabel('2026-01-02T03:04:00.000Z')).toMatch(/^0102-\d{4}$/)
    expect(buildStampLabel(null)).toBeNull()
    expect(buildStampLabel('not a date')).toBeNull()
  })

  it('tells different releases and missing values apart', (): void => {
    expect(sameVersionLine('0.22.0', '0.25.0')).toBe(false)
    expect(sameVersionLine(undefined, '0.22.0')).toBe(false)
    expect(sameVersionLine('0.22.0', '')).toBe(false)
  })
})
