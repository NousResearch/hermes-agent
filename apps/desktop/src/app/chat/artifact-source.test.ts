// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { $sessionTiles } from '@/store/session-states'

import { artifactSourceForChat } from './artifact-source'

// A synthetic split: the window's route serves one agent while a tile shows another agent's chat.
describe('artifactSourceForChat', () => {
  beforeEach(() => {
    $apiRequestScope.set({ connectionId: null, profile: null })
    $sessionTiles.set([])
  })

  afterEach(() => {
    $apiRequestScope.set({ connectionId: null, profile: null })
    $sessionTiles.set([])
  })

  it("names the tile owner's source, not the ambient route, and keeps the local default for unowned chats", () => {
    $sessionTiles.set([
      { ownerRoute: { connectionId: 'cloud-b', profile: 'research' }, runtimeId: 'rt-b', storedSessionId: 'sess-b' }
    ])

    expect(artifactSourceForChat('rt-b', 'sess-b')).toBe('cloud-b/research')
    expect(artifactSourceForChat('rt-b', null)).toBe('cloud-b/research')
    // No verified owner: the ambient source, which for the primary's default profile is the bare default.
    expect(artifactSourceForChat('rt-a', 'sess-a')).toBe('local/default')
    expect(artifactSourceForChat(null, null)).toBe('local/default')
  })

  it('lets a verified owner override the ambient route even when the window sits on another agent', () => {
    $apiRequestScope.set({ connectionId: 'cloud-b', profile: 'research' })
    $sessionTiles.set([{ ownerRoute: { connectionId: 'local', profile: 'default' }, storedSessionId: 'sess-a' }])

    expect(artifactSourceForChat(null, 'sess-a')).toBe('local/default')
    expect(artifactSourceForChat(null, 'sess-unowned')).toBe('cloud-b/research')
  })
})
