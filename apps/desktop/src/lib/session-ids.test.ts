import { describe, expect, it } from 'vitest'

import { isSessionIdCandidate, storedSessionIdForNotification } from './session-ids'

describe('storedSessionIdForNotification', () => {
  it('returns the id unchanged when no mapping is known', () => {
    // A notification for a session this window never opened may already carry a
    // stored id; let the resume/REST lookup handle it as-is.
    const map = new Map([['stored-abc', 'runtime-123']])

    expect(storedSessionIdForNotification('stored-xyz', map)).toBe('stored-xyz')
  })

  it('resolves the correct stored id among several sessions', () => {
    const map = new Map([
      ['stored-1', 'runtime-1'],
      ['stored-2', 'runtime-2'],
      ['stored-3', 'runtime-3']
    ])

    expect(storedSessionIdForNotification('runtime-2', map)).toBe('stored-2')
  })

  it('does not treat a stored id as a runtime id (keys are not matched)', () => {
    // The map is stored -> runtime. A value that only appears as a *key* must
    // not be rewritten, otherwise an already-stored id could be mangled.
    const map = new Map([['stored-1', 'runtime-1']])

    expect(storedSessionIdForNotification('stored-1', map)).toBe('stored-1')
  })
})

describe('isSessionIdCandidate', () => {
  it.each([
    ['a chat started in the app or the CLI', `local-${'0a'.repeat(32)}`],
    ['a dated chat', '20260101_120000_abc123'],
    ['a messaging chat', '20260101_120000_abc12345'],
    ['an imported chat', '20260101_120000_abc123456789'],
    ['a bare hex id', 'a'.repeat(32)]
  ])('accepts %s', (_case, id) => {
    expect(isSessionIdCandidate(id)).toBe(true)
    expect(isSessionIdCandidate(` ${id} `)).toBe(true)
  })

  it.each([
    'hello world',
    'abc',
    'local-models',
    `local-${'0a'.repeat(31)}`,
    `local-${'0A'.repeat(32)}`,
    '20260101_120000_abc1234'
  ])('rejects %s', text => {
    expect(isSessionIdCandidate(text)).toBe(false)
  })
})
