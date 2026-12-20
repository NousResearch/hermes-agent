// @vitest-environment jsdom
import { beforeEach, expect, it } from 'vitest'

import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $defaultProfileRoute, clearProfilePick } from '@/store/default-profile'
import { $projectScope, ALL_PROJECTS } from '@/store/project-scope'

import { defaultNewSessionTarget } from './new-session-route'

function publishRegistry(toolOnly: boolean) {
  $connectionsRegistry.set({
    version: 2,
    primary: 'local',
    launchMode: 'primary',
    lastUsed: 'local',
    connections: [
      { id: 'local', kind: 'local', label: 'This device' },
      { id: 'box', kind: 'ssh', label: 'Box', host: 'box.test', agentToolsOnly: toolOnly }
    ]
  } as never)
}

beforeEach(() => {
  window.history.replaceState(null, '', '/')
  $projectScope.set(ALL_PROJECTS)
  clearProfilePick()
  $defaultProfileRoute.set({ connectionId: 'box', profile: 'research' })
  publishRegistry(false)
})

it('drops a saved default whose row became tool-only before use', () => {
  publishRegistry(true)
  expect(defaultNewSessionTarget()).toBeNull()
})

it('keeps the saved default while its row is a usable gateway', () => {
  expect(defaultNewSessionTarget()).toEqual({
    profile: 'research',
    route: { connectionId: 'box', profile: 'research' }
  })
})
