import { describe, expect, it } from 'vitest'

import type { SessionInfo } from '@/types/hermes'

import { sessionShouldHaveTranscript } from './utils'

const row = (fields: Partial<SessionInfo>) => ({ id: 'local-1', message_count: 2, ...fields }) as SessionInfo

describe('sessionShouldHaveTranscript', () => {
  it('does not vouch for history on a row a /new reset ended (its count is the closed segment)', () => {
    expect(sessionShouldHaveTranscript(row({ end_reason: 'session_reset' }))).toBe(false)
  })

  it('still vouches for a row with messages that a reset did not end', () => {
    for (const end_reason of [undefined, null, 'compression', 'ws_orphan_reap']) {
      expect(sessionShouldHaveTranscript(row({ end_reason }))).toBe(true)
    }
  })
})
