// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import * as sessionApi from '@/api/sessions'
import {
  $hiddenSidebarAgents,
  $portalAgentsSectionOpen,
  $portalMainChatOwner,
  $sidebarAgentExpanded,
  agentSidebarKey
} from '@/store/agent-sidebar-preferences'
import { $fleetRoster } from '@/store/fleet-roster'
import { $pinnedSessionIds, $sidebarShowArchived, $sidebarStatusFilter } from '@/store/layout'
import { $portalAgentProjects, $portalProjectSessions, portalProjectCacheKey } from '@/store/portal-projects'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $sessions } from '@/store/session'
import { $removedSessionIds } from '@/store/session-removal'
import { $archivedSessions } from '@/store/sidebar-archive'
import { stubMenuDomApis } from '@/test/jsdom'
import { cachedOnly, mainOwner, mainRows, seedMainChats, setMainPage } from '@/test/portal-main-chats-data'
import { MainChatsHarness } from '@/test/portal-main-chats-harness'

import { $simplifiedPinnedRows } from '../use-simplified-pin-writes'

beforeEach(() => {
  stubMenuDomApis()
  seedMainChats()
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  $simplifiedPinnedRows.set(new Map())
  $portalMainChatOwner.set(null)
  $sessions.set([])
  $sidebarStatusFilter.set([])
})

function enableMain() {
  fireEvent.pointerDown(screen.getByRole('button', { name: 'Filters' }), { button: 0, ctrlKey: false })
  fireEvent.click(screen.getByRole('menuitemcheckbox', { name: 'Use active agent as main' }))
}

it('opts in through the native menu, keeps pins, flattens project caches and pages past the old cap', async () => {
  let page = 1
  const load = vi.fn(async () => setMainPage(++page))
  const resume = vi.fn()
  const memberships = $portalAgentProjects.get()
  const pins = $pinnedSessionIds.get()
  const view = render(<MainChatsHarness onLoadMoreSessions={load} onResumeSession={resume} />)
  expect(screen.queryByRole('region', { name: 'Main chats' })).toBeNull()
  enableMain()
  expect($portalMainChatOwner.get()).toEqual(mainOwner)
  const main = screen.getByRole('region', { name: 'Main chats' })
  expect(within(main).getAllByRole('button', { name: /^Main chat \d/ })).toHaveLength(40)
  const keys = [...main.querySelectorAll('[data-session-key]')].map(row => row.getAttribute('data-session-key'))
  expect(new Set(keys).size).toBe(keys.length)
  expect(main.querySelector('.portal-session-title')?.textContent).toBe(cachedOnly.title)
  expect(within(main).queryByText(/Show (more|fewer)/)).toBeNull()
  fireEvent.click(within(main).getByRole('button', { name: mainRows[0].title! }))
  expect(resume).toHaveBeenCalledWith(mainRows[0].id, expect.objectContaining(mainOwnerToRow()))
  fireEvent.click(within(main).getByRole('button', { name: 'Load more' }))
  await waitFor(() => expect(load).toHaveBeenCalledTimes(1))
  await waitFor(() =>
    expect(within(main).getByRole('button', { name: 'Load more' }).hasAttribute('disabled')).toBe(false)
  )
  fireEvent.click(within(main).getByRole('button', { name: 'Load more' }))
  await waitFor(() => expect(load).toHaveBeenCalledTimes(2))
  await waitFor(() => expect(within(main).queryByRole('button', { name: 'Load more' })).toBeNull())
  expect(
    $sessions.get().filter(row => row.connection_id === mainOwner.connectionId && row.id.startsWith('main-'))
  ).toHaveLength(113)
  expect($pinnedSessionIds.get()).toEqual(pins)
  expect($portalAgentProjects.get()).toEqual(memberships)
  expect($portalAgentsSectionOpen.get()).toBe(false)
  expect($sidebarAgentExpanded.get()[agentSidebarKey(mainOwner)]).toBe(false)
  act(() => {
    $activeGatewayProfile.set('bot-1')
    $connection.set({ ...$connection.get()!, connectionId: 'other-remote', profile: 'bot-1' })
  })
  expect($portalMainChatOwner.get()).toEqual(mainOwner)
  view.unmount()
  render(<MainChatsHarness />)
  expect(screen.getByRole('region', { name: 'Main chats' })).toBeTruthy()
})

function mainOwnerToRow() {
  return { connection_id: mainOwner.connectionId, profile: mainOwner.profile }
}

it('applies removal, status and search to cached chats and restores the hierarchy when off', async () => {
  $portalMainChatOwner.set(mainOwner)
  render(<MainChatsHarness />)
  const main = screen.getByRole('region', { name: 'Main chats' })
  expect(within(main).getByText(cachedOnly.title!)).toBeTruthy()
  act(() => $removedSessionIds.set(new Set([cachedOnly.id])))
  expect(within(main).queryByText(cachedOnly.title!)).toBeNull()
  act(() => $sidebarStatusFilter.set(['working']))
  expect(within(main).queryByText(mainRows[0].title!)).toBeNull()
  act(() => {
    $sidebarStatusFilter.set([])
    $removedSessionIds.set(new Set())
  })
  fireEvent.click(screen.getByRole('button', { name: /Search chats/i }))
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Cached project-only' } })
  await waitFor(() => expect(within(main).getByText(cachedOnly.title!)).toBeTruthy())
  expect(within(main).queryByText(mainRows[0].title!)).toBeNull()
  act(() => $portalMainChatOwner.set(null))
  expect(screen.queryByRole('region', { name: 'Main chats' })).toBeNull()
  expect($portalAgentProjects.get()[agentSidebarKey(mainOwner)].projects).toHaveLength(2)
})

it('retains the other default owners and all five bots, in native section order', () => {
  $portalMainChatOwner.set(mainOwner)
  const { container } = render(<MainChatsHarness />)
  const sectionOrder = [...container.querySelectorAll('.portal-sidebar-sections > section')].map(section =>
    section.getAttribute('data-slot')
  )
  expect(sectionOrder.slice(0, 3)).toEqual(['pinned-section', 'main-chat-section', 'agent-section'])
  act(() => {
    $portalAgentsSectionOpen.set(true)
    $sidebarAgentExpanded.set({
      ...$sidebarAgentExpanded.get(),
      ...Object.fromEntries(
        ['local', mainOwner.connectionId, 'other-remote'].map(id => [JSON.stringify(['gateway', id]), true])
      )
    })
  })
  const agents = container.querySelector('[data-slot="agent-section"]')!
  const labels = [...agents.querySelectorAll('[data-slot="agent-group"]')].map(group =>
    group.getAttribute('aria-label')
  )
  expect(labels).not.toContain('Hermes · Main remote')
  expect(labels).toContain('Hermes · This device')
  expect(labels).toContain('Hermes · Other remote')
  for (let index = 1; index <= 5; index++) {
    expect(labels).toContain(`Bot ${index} · Main remote`)
  }
  expect(labels).toHaveLength(7)
  act(() => $portalMainChatOwner.set(null))
  expect(
    [...agents.querySelectorAll('[data-slot="agent-group"]')].map(group => group.getAttribute('aria-label'))
  ).toContain('Hermes · Main remote')
  act(() => $portalMainChatOwner.set(mainOwner))
  expect(screen.getByRole('region', { name: 'Main chats' })).toBeTruthy()
})

it('keeps owner-qualified native menu callbacks and cached visibility rules', async () => {
  $portalMainChatOwner.set(mainOwner)
  const archive = vi.fn()
  render(<MainChatsHarness onArchiveSession={archive} />)
  const main = screen.getByRole('region', { name: 'Main chats' })
  fireEvent.keyDown(within(main).getByRole('button', { name: `Chat actions: ${cachedOnly.title}` }), { key: 'Enter' })
  fireEvent.click(screen.getByRole('menuitem', { name: /^Archive/ }))
  expect(archive).toHaveBeenCalledWith(cachedOnly.id, expect.objectContaining(mainOwnerToRow()))
  const key = portalProjectCacheKey(mainOwner, 'project-b')
  const entry = $portalProjectSessions.get()[key]
  act(() => $portalProjectSessions.set({ [key]: { ...entry, sessions: [{ ...cachedOnly, hidden: true }] } }))
  expect(within(main).queryByText(cachedOnly.title!)).toBeNull()
  act(() => {
    $portalProjectSessions.set({ [key]: entry })
    $archivedSessions.set([{ ...cachedOnly, archived: true }])
  })
  expect(within(main).queryByText(cachedOnly.title!)).toBeNull()
  act(() => $sidebarShowArchived.set(true))
  await waitFor(() => expect(within(main).getByText(cachedOnly.title!)).toBeTruthy())
  expect(within(main).queryByText(mainRows[1].title!)).toBeNull()
  act(() => $hiddenSidebarAgents.set([agentSidebarKey(mainOwner)]))
  expect(screen.queryByRole('region', { name: 'Main chats' })).toBeNull()
})

it('pins a cached main chat through its native menu after switching the active owner', async () => {
  const mutate = vi.spyOn(sessionApi, 'mutateSessionHttp').mockResolvedValue({ ok: true })
  $portalMainChatOwner.set(mainOwner)
  const membership = $portalAgentProjects.get()
  render(<MainChatsHarness />)
  act(() => {
    $activeGatewayProfile.set('bot-1')
    $apiRequestScope.set({ connectionId: 'other-remote', profile: 'bot-1' })
    $connection.set({ ...$connection.get()!, connectionId: 'other-remote', profile: 'bot-1' })
  })
  const main = screen.getByRole('region', { name: 'Main chats' })
  fireEvent.keyDown(within(main).getByRole('button', { name: `Chat actions: ${cachedOnly.title}` }), { key: 'Enter' })
  fireEvent.click(screen.getByRole('menuitem', { name: /^Pin/ }))
  await waitFor(() => expect(mutate).toHaveBeenCalledWith(cachedOnly.id, 'PATCH', { pinned: true }, mainOwner))
  expect(within(main).queryByText(cachedOnly.title!)).toBeNull()
  expect($portalAgentProjects.get()).toEqual(membership)
  fireEvent.pointerDown(screen.getByRole('button', { name: 'Filters' }), { button: 0, ctrlKey: false })
  fireEvent.click(screen.getByRole('menuitem', { name: 'Turn off main chats' }))
  expect($portalMainChatOwner.get()).toBeNull()
})

it('uses the backend target of an active alias without matching its label', () => {
  const roster = $fleetRoster.get()!
  $fleetRoster.set({
    ...roster,
    agents: [
      ...roster.agents,
      {
        connectionId: mainOwner.connectionId,
        connectionKind: 'remote',
        connectionLabel: 'Main remote',
        handle: 'desktop-alias',
        profile: 'desktop-alias',
        targetProfile: 'default'
      }
    ]
  })
  $activeGatewayProfile.set('desktop-alias')
  render(<MainChatsHarness />)
  enableMain()
  expect($portalMainChatOwner.get()).toEqual(mainOwner)
  expect(screen.getByRole('region', { name: 'Main chats' })).toBeTruthy()
})

it('keeps its owner across a disconnected descriptor and roster refresh', () => {
  $portalMainChatOwner.set(mainOwner)
  const connection = $connection.get()
  const roster = $fleetRoster.get()
  render(<MainChatsHarness />)
  act(() => {
    $connection.set(null)
    $fleetRoster.set(null)
    $sessions.set([])
  })
  expect($portalMainChatOwner.get()).toEqual(mainOwner)
  expect(screen.getByRole('region', { name: 'Main chats' })).toBeTruthy()
  act(() => {
    $connection.set(connection)
    $fleetRoster.set(roster)
    setMainPage(1)
  })
  const main = screen.getByRole('region', { name: 'Main chats' })
  expect(within(main).getAllByRole('button', { name: /^Main chat \d/ })).toHaveLength(40)
  expect($portalMainChatOwner.get()).toEqual(mainOwner)
})

it('keeps all branches flat in recent-first order', () => {
  $portalMainChatOwner.set(mainOwner)
  const rows = mainRows.slice(0, 6).map((row, index) => ({ ...row, parent_session_id: index ? mainRows[0].id : null }))
  $sessions.set(rows.toReversed())
  render(<MainChatsHarness />)
  const main = screen.getByRole('region', { name: 'Main chats' })
  expect(
    within(main)
      .getAllByRole('button', { name: /^Main chat \d/ })
      .map(row => row.textContent)
  ).toEqual(rows.map(row => row.title))
  expect(main.querySelector('[data-slot="branch-arrow"]')).toBeNull()
  expect(within(main).queryByText(/more branches/)).toBeNull()
})

it('deduplicates an untagged live row against the same owner’s project cache', () => {
  $portalMainChatOwner.set(mainOwner)
  $sessions.set([{ ...cachedOnly, connection_id: undefined, title: 'Fresh live title' }, ...mainRows.slice(0, 3)])
  render(<MainChatsHarness />)
  const main = screen.getByRole('region', { name: 'Main chats' })
  expect(within(main).getAllByRole('button', { name: 'Fresh live title' })).toHaveLength(1)
  expect(within(main).queryByText(cachedOnly.title!)).toBeNull()
})
