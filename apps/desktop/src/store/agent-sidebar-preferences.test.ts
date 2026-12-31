// @vitest-environment jsdom
import './session-states'

import { beforeEach, expect, it, vi } from 'vitest'

// Reload the module to exercise startup hydration, not just the live atom.
beforeEach(() => {
  window.localStorage.clear()
  vi.resetModules()
})

it('persists owner-scoped hide/show and layout through remounts and reloads', async () => {
  let prefs = await import('./agent-sidebar-preferences')
  const first = { connectionId: 'gateway-a', profile: 'research' }
  const second = { connectionId: 'gateway-b', profile: 'research' }
  prefs.setSidebarAgentHidden(first, true)
  prefs.setSidebarAgentHidden(first, true)
  prefs.$sidebarAgentExpanded.set({ [prefs.agentSidebarKey(first)]: false, [prefs.agentSidebarKey(second)]: true })
  prefs.$sidebarAgentScroll.set(427)
  prefs.$hiddenSidebarAgentsExpanded.set(true)
  const off = prefs.$hiddenSidebarAgents.subscribe(() => {})
  off()
  expect(prefs.$hiddenSidebarAgents.get()).toEqual([prefs.agentSidebarKey(first)])

  vi.resetModules()
  prefs = await import('./agent-sidebar-preferences')
  expect(prefs.$hiddenSidebarAgents.get()).toEqual([prefs.agentSidebarKey(first)])
  expect(prefs.$sidebarAgentExpanded.get()).toEqual({
    [prefs.agentSidebarKey(first)]: false,
    [prefs.agentSidebarKey(second)]: true
  })
  expect(prefs.$sidebarAgentScroll.get()).toBe(427)
  expect(prefs.$hiddenSidebarAgentsExpanded.get()).toBe(true)
  prefs.setSidebarAgentHidden(first, false)
  vi.resetModules()
  prefs = await import('./agent-sidebar-preferences')
  expect(prefs.$hiddenSidebarAgents.get()).toEqual([])
  expect(prefs.$sidebarAgentExpanded.get()[prefs.agentSidebarKey(first)]).toBe(false)
})

it('moves local preferences on profile rename and deletes only the exact target owner', async () => {
  const prefs = await import('./agent-sidebar-preferences')
  const local = { connectionId: null, profile: 'research' }
  const remote = { connectionId: 'remote', profile: 'research' }
  prefs.setSidebarAgentHidden(local, true)
  prefs.setSidebarAgentHidden(remote, true)
  prefs.$sidebarAgentExpanded.set({ [prefs.agentSidebarKey(local)]: false, [prefs.agentSidebarKey(remote)]: true })
  const { migrateTilesForProfile, dropTilesForProfile } = await import('./session-states')
  await migrateTilesForProfile('research', 'renamed')
  const renamed = prefs.agentSidebarKey({ connectionId: 'local', profile: 'renamed' })
  expect(prefs.$hiddenSidebarAgents.get()).toEqual([renamed, prefs.agentSidebarKey(remote)])
  expect(prefs.$sidebarAgentExpanded.get()).toEqual({ [renamed]: false, [prefs.agentSidebarKey(remote)]: true })

  dropTilesForProfile('display-name', { connectionId: 'remote', profile: 'display-name', targetProfile: 'research' })
  expect(prefs.$hiddenSidebarAgents.get()).toEqual([renamed])
  expect(prefs.$sidebarAgentExpanded.get()).toEqual({ [renamed]: false })
  prefs.migrateAgentSidebarPreferences({ connectionId: 'local', profile: 'renamed' }, 'final')
  expect(prefs.$hiddenSidebarAgents.get()).toEqual([prefs.agentSidebarKey({ connectionId: null, profile: 'final' })])
})

it("carries an agent's Show more position through a rename and drops it with the agent", async () => {
  const prefs = await import('./agent-sidebar-preferences')
  const owner = { connectionId: null, profile: 'research' }
  const renamed = prefs.agentSidebarKey({ connectionId: null, profile: 'renamed' })
  const remote = prefs.agentSidebarKey({ connectionId: 'remote', profile: 'research' })
  const position = { extra: 20, window: 100 }
  prefs.setAgentChatExpansion(prefs.agentSidebarKey(owner), 20, 100)
  prefs.setAgentChatExpansion(remote, 20, 100)
  prefs.$agentChatDepths.set({ [prefs.agentSidebarKey(owner)]: 105, [remote]: 55 })

  prefs.migrateAgentSidebarPreferences(owner, 'renamed')
  expect(prefs.$portalAgentChatExpansion.get()).toEqual({ [renamed]: position, [remote]: position })
  expect(prefs.$agentChatDepths.get()).toEqual({ [renamed]: 105, [remote]: 55 })

  prefs.dropAgentSidebarPreferences({ connectionId: null, profile: 'renamed' })
  expect(prefs.$portalAgentChatExpansion.get()).toEqual({ [remote]: position })
  expect(prefs.$agentChatDepths.get()).toEqual({ [remote]: 55 })
})

it('reopens an expanded list as deep as it was loaded after a relaunch or machine switch, until Show less', async () => {
  let prefs = await import('./agent-sidebar-preferences')
  const key = prefs.agentSidebarKey({ connectionId: 'remote', profile: 'research' })
  prefs.setAgentChatExpansion(key, 70, 150)

  vi.resetModules()
  prefs = await import('./agent-sidebar-preferences')
  const layout = await import('./layout')
  expect(prefs.$portalAgentChatExpansion.get()[key]?.extra).toBe(70)
  expect(layout.$sessionsLimit.get()).toBe(150)

  layout.bumpSessionsLimit()
  layout.resetSessionsLimit()
  expect(layout.$sessionsLimit.get()).toBe(150)

  prefs.setAgentChatExpansion(key, 0, 150)
  layout.resetSessionsLimit()
  expect(layout.$sessionsLimit.get()).toBe(layout.SIDEBAR_SESSIONS_PAGE_SIZE)
})

it("reopens an agent's own paged depth after a relaunch, until Show less", async () => {
  let prefs = await import('./agent-sidebar-preferences')
  const key = prefs.agentSidebarKey({ connectionId: null, profile: 'research' })
  prefs.setAgentChatExpansion(key, 70, 50, 150)

  vi.resetModules()
  prefs = await import('./agent-sidebar-preferences')
  const layout = await import('./layout')
  const pages = await import('./agent-chat-pages')
  expect(pages.$agentChatDepths.get()).toEqual({ [key]: 150 })
  expect(layout.$sessionsLimit.get()).toBe(50)

  prefs.setAgentChatExpansion(key, 0, 50, 150)
  pages.resetAgentChatPages()
  expect(pages.$agentChatDepths.get()).toEqual({})
})
