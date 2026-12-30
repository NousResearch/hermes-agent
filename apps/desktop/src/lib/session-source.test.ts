import { afterEach, describe, expect, it } from 'vitest'

import {
  isMessagingSource,
  registerMessagingPlatformSources,
  resetDiscoveredMessagingSourcesForTests,
  sessionSourceLabel,
  sessionSourceSearchTerms
} from './session-source'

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

// OneBot v11 adapters (NapCat and friends) are plugin-registered platforms. A
// connected adapter is admitted by runtime discovery, so the static registry
// entry is about what discovery has not seen yet: saved OneBot chats must
// already be classified as messaging — own sidebar section, kept out of recents
// — and must carry the QQ branding and search aliases.
describe('onebot messaging source registration', () => {
  afterEach(() => {
    resetDiscoveredMessagingSourcesForTests()
  })

  it('classifies saved onebot chats as messaging without runtime discovery', () => {
    expect(isMessagingSource('onebot')).toBe(true)
  })

  it('leaves plugin discovery to handle ids that have no static entry', () => {
    expect(isMessagingSource('somechatplugin')).toBe(false)

    registerMessagingPlatformSources(['somechatplugin'])

    expect(isMessagingSource('somechatplugin')).toBe(true)
  })

  it('exposes the QQ/napcat search aliases so OneBot sessions are findable', () => {
    const terms = sessionSourceSearchTerms('onebot')
    expect(terms).toContain('qq')
    expect(terms).toContain('napcat')
  })

  it('labels the plugin platform for the section header', () => {
    expect(sessionSourceLabel('onebot')).toBe('QQ (OneBot)')
  })
})
