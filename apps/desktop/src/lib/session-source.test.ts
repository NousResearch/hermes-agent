import { describe, expect, it } from 'vitest'

import { filedSource, handoffOriginSource, isMessagingSource, sessionSourceSearchTerms } from './session-source'

// Regression guard for #46761 / PR #47395: Photon (iMessage) must keep its own
// sidebar section. refreshMessagingSessions() filters rows through
// isMessagingSource(), so this entry is the sole condition that keeps Photon
// sessions out of generic recents. A silent removal would regress the feature
// with no test failure — these asserts pin the contract.
describe('photon messaging source registration', () => {
  it('treats photon as a messaging source (own sidebar section)', () => {
    expect(isMessagingSource('photon')).toBe(true)
  })

  it('is case/space insensitive on the source id', () => {
    expect(isMessagingSource('PHOTON')).toBe(true)
    expect(isMessagingSource('  photon ')).toBe(true)
  })

  it('exposes the iMessage/messages search aliases so Photon sessions are findable', () => {
    const terms = sessionSourceSearchTerms('photon')
    expect(terms).toContain('imessage')
    expect(terms).toContain('messages')
  })

  it('does not flag local/CLI-ish sources as messaging (guard sanity)', () => {
    expect(isMessagingSource('cli')).toBe(false)
    expect(isMessagingSource(null)).toBe(false)
    expect(isMessagingSource(undefined)).toBe(false)
  })
})

describe('where a chat is filed (#173114)', () => {
  it('files a chat started here where it was started, and everything else by its source', () => {
    expect(filedSource({ created_source: 'desktop', source: 'signal' })).toBe('desktop')
    expect(filedSource({ created_source: 'cli', source: 'telegram' })).toBe('cli')
    expect(filedSource({ created_source: 'signal', source: 'signal' })).toBe('signal')
    // Nothing recorded (an older gateway, or a chat moved before origins were kept): never guessed.
    expect(filedSource({ created_source: null, source: 'signal' })).toBe('signal')
    expect(filedSource({ source: 'signal' })).toBe('signal')
    expect(handoffOriginSource('completed', 'signal', 'desktop')).toBeNull()
    expect(handoffOriginSource('completed', 'signal', 'signal')).toBe('signal')
    // Only a messaging app's claim is overridden.
    expect(filedSource({ created_source: 'desktop', source: 'cron' })).toBe('cron')
  })
})
