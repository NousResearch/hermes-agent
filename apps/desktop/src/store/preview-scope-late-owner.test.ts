// Regression: the rail's scope was computed only when `$activeSessionId`
// changed. A chat whose owner was not known yet at that moment fell back to
// `$activeGatewayProfile`, and when the owner resolved a moment later (owner
// hint, session row, tile) nothing re-ran, so the rail kept showing the
// fallback bot's tabs.
import '@/store/session-states'

import { beforeEach, describe, expect, it } from 'vitest'

import { previewTabOwnerProfile } from '@/store/preview'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { $activeSessionId, $sessions, setSessionOwnerHint } from '@/store/session'
import type { SessionInfo } from '@/types/hermes'

const railScope = () => previewTabOwnerProfile(null)

describe('right rail re-homes when the owner of the chat in view resolves late', () => {
  beforeEach(() => {
    window.localStorage.clear()
    $sessions.set([])
    $activeGatewayProfile.set('default')
    $activeSessionId.set(null)
  })

  it('moves to the bot named by an owner hint that lands after focus', () => {
    $activeSessionId.set('late-hint-session')

    expect(railScope()).toBe(normalizeProfileKey('default'))

    setSessionOwnerHint('late-hint-session', { connectionId: 'r730', profile: 'agtech' })

    expect(railScope()).toBe(normalizeProfileKey('agtech'))
  })

  it('moves to the bot named by a session row that loads after focus', () => {
    $activeSessionId.set('late-row-session')

    expect(railScope()).toBe(normalizeProfileKey('default'))

    $sessions.set([{ id: 'late-row-session', profile: 'marketing', connection_id: 'r730' } as unknown as SessionInfo])

    expect(railScope()).toBe(normalizeProfileKey('marketing'))
  })

  it('follows the fallback profile while the owner is still unknown', () => {
    $activeSessionId.set('unknown-owner-session')
    $activeGatewayProfile.set('webstore')

    expect(railScope()).toBe(normalizeProfileKey('webstore'))
  })
})
