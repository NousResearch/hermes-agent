import { describe, expect, it } from 'vitest'

import { formatFailure } from './fail-now-reporter'

describe('formatFailure', () => {
  it('names the test and its location, then every error with where it was raised', () => {
    const block = formatFailure({
      title: 'core › switch-back-race.spec.ts › switch back while away session completes',
      file: 'e2e/core/switch-back-race.spec.ts',
      line: 59,
      status: 'failed',
      durationMs: 38_200,
      errors: [
        {
          message: 'Error: locator.click: Timeout 30000ms exceeded.\nCall log:\n  - waiting for composer',
          location: { file: 'e2e/core/harness.ts', line: 669, column: 13 }
        },
        { value: 'thrown string' }
      ]
    })

    expect(block.split('\n')).toEqual([
      '✘ failed now: core › switch-back-race.spec.ts › switch back while away session completes (e2e/core/switch-back-race.spec.ts:59) failed after 38.2s',
      '    Error: locator.click: Timeout 30000ms exceeded.',
      '    Call log:',
      '      - waiting for composer',
      '    at e2e/core/harness.ts:669:13',
      '    thrown string'
    ])
  })

  it('cuts an oversized error so one failure cannot flood the job log', () => {
    const block = formatFailure({
      title: 't',
      file: 'f.spec.ts',
      line: 1,
      status: 'timedOut',
      durationMs: 180_000,
      errors: [{ message: 'x'.repeat(10_000) }]
    })

    expect(block.length).toBeLessThan(3_200)
    expect(block).toContain('timedOut after 180.0s')
    expect(block.endsWith('…')).toBe(true)
  })
})
