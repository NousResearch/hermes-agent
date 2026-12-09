import { describe, expect, it } from 'vitest'

import { sameVersionLine, shortVersion } from './version-label'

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

  it('tells different releases and missing values apart', (): void => {
    expect(sameVersionLine('0.22.0', '0.25.0')).toBe(false)
    expect(sameVersionLine(undefined, '0.22.0')).toBe(false)
    expect(sameVersionLine('0.22.0', '')).toBe(false)
  })
})
