// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import { defaultNewSessionTarget } from '@/app/session/new-session-route'
import { $defaultProfileRoute, beginProfilePick, clearProfilePick } from '@/store/default-profile'
import { $newChatProfile, $newChatRoute } from '@/store/profile'
import { $projectScope, ALL_PROJECTS } from '@/store/project-scope'
import { $selectedStoredSessionId, $sessions, setSelectedStoredSessionId, setSessions } from '@/store/session'
import { makeSessionInfo } from '@/test/session-info'

const SAVED = { connectionId: null, profile: 'default' }

function pick(profile: string): void {
  const commit = beginProfilePick()
  $newChatProfile.set(profile)
  $newChatRoute.set(null)
  commit()
}

afterEach(() => {
  clearProfilePick()
  $defaultProfileRoute.set(null)
  $newChatProfile.set(null)
  $newChatRoute.set(null)
  $projectScope.set(ALL_PROJECTS)
  $selectedStoredSessionId.set(null)
  $sessions.set([])
})

describe('defaultNewSessionTarget with a stale pick', () => {
  it('returns null (follow the pick) when no chat is selected', () => {
    $defaultProfileRoute.set(SAVED)
    pick('picked')

    expect(defaultNewSessionTarget()).toBeNull()
  })

  it('returns null when the selected chat belongs to the picked profile', () => {
    $defaultProfileRoute.set(SAVED)
    pick('picked')
    setSessions([makeSessionInfo({ id: 'chat', profile: 'picked' })])
    setSelectedStoredSessionId('chat')

    expect(defaultNewSessionTarget()).toBeNull()
  })

  it('falls back to the saved default when the selected chat belongs to another profile', () => {
    $defaultProfileRoute.set(SAVED)
    pick('picked')
    setSessions([makeSessionInfo({ id: 'chat', profile: 'default' })])
    setSelectedStoredSessionId('chat')

    expect(defaultNewSessionTarget()).toEqual({ profile: 'default', route: null })
  })

  it('keeps the pick when the selected chat owner is unknown', () => {
    $defaultProfileRoute.set(SAVED)
    pick('picked')
    setSelectedStoredSessionId('unloaded')

    expect(defaultNewSessionTarget()).toBeNull()
  })

  it('returns the saved default when there is no pick at all', () => {
    $defaultProfileRoute.set(SAVED)
    setSessions([makeSessionInfo({ id: 'chat', profile: 'picked' })])
    setSelectedStoredSessionId('chat')

    expect(defaultNewSessionTarget()).toEqual({ profile: 'default', route: null })
  })
})
