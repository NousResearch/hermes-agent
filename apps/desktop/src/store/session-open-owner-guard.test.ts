// @vitest-environment jsdom
import { afterEach, expect, it } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { makeSessionInfo } from '@/test/session-info'

import { setPrimaryGatewayConnection } from './gateway'
import { $notifications, clearNotifications } from './notifications'
import { $sessions, _resetSessionOwnerHintsForTests, setSelectedStoredSessionId, setSessionOwnerHint } from './session'
import { canOpenSessionOwner } from './session-owner-open'
import {
  $sessionTiles,
  focusOpenSession,
  openSessionTile,
  setSessionTileWorkspaceScope
} from './session-states'
import { $shellChoice } from './shell-variant'

const id = 'shared-session'

afterEach(() => {
  setSelectedStoredSessionId(null)
  $sessions.set([])
  setPrimaryGatewayConnection(null)
  $apiRequestScope.set({ connectionId: null, profile: null })
  _resetSessionOwnerHintsForTests({ storage: true })
  clearNotifications()
  $shellChoice.set(null)
})

function openSameIdFromAnotherGateway(): boolean {
  setSelectedStoredSessionId(id)
  setSessionOwnerHint(id, { connectionId: 'local', profile: 'default' })

  return canOpenSessionOwner(id, { connectionId: 'remote', profile: 'default' })
}

// The redesign lists every profile's chats in one sidebar, so a same-id row of another gateway must
// not retarget the open chat. Classic lists one profile and opens as main does: no refusal toast.
it('opens as main does in classic', () => {
  $shellChoice.set(false)

  expect(openSameIdFromAnotherGateway()).toBe(true)
  expect($notifications.get()).toEqual([])
})

it('refuses to retarget an open chat to another owner in the redesign', () => {
  $shellChoice.set(true)

  expect(openSameIdFromAnotherGateway()).toBe(false)
  expect($notifications.get().map(notification => notification.title)).toEqual(["Couldn't open this chat"])
  // Catalog copy, never the raw ids or gateway names.
  expect(JSON.stringify($notifications.get())).not.toMatch(/remote|shared-session/)
})

it('reopens a bare profile only on its remote primary, not the foreground gateway', () => {
  $shellChoice.set(true)
  setPrimaryGatewayConnection({ connectionId: 'tower', mode: 'remote' })
  $apiRequestScope.set({ connectionId: 'spark', profile: 'default' })
  setSelectedStoredSessionId(id)
  $sessions.set([makeSessionInfo({ id, profile: 'default' })])

  expect(canOpenSessionOwner(id, { connectionId: 'tower', profile: 'default' })).toBe(true)
  expect(canOpenSessionOwner(id, { connectionId: 'spark', profile: 'default' })).toBe(false)
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  expect(canOpenSessionOwner(id, { connectionId: 'local', profile: 'default' })).toBe(false)
  $sessions.set([makeSessionInfo({ id, profile: 'pooled' })])
  expect(canOpenSessionOwner(id, { connectionId: 'tower', profile: 'pooled' })).toBe(false)
  expect(canOpenSessionOwner(id, { connectionId: 'local', profile: 'pooled' })).toBe(true)
})

it('refuses quietly on the internal open paths: only the user’s open explains', () => {
  $shellChoice.set(true)
  setSelectedStoredSessionId(id)
  setSessionOwnerHint(id, { connectionId: 'local', profile: 'default' })
  const ownerRoute = { connectionId: 'remote', profile: 'default' }

  expect(focusOpenSession(id, { ownerRoute, workspaceMode: 'sessions' })).toBeNull()
  expect(setSessionTileWorkspaceScope(id, { ownerRoute, workspaceMode: 'sessions' })).toBe(false)
  openSessionTile(id, 'right', undefined, undefined, { ownerRoute, workspaceMode: 'sessions' })

  expect($sessionTiles.get()).toEqual([])
  expect($notifications.get()).toEqual([])
})
