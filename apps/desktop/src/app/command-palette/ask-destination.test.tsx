/** A question goes to the agent on screen, and the row says which one. */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { group, split } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import { $hermesQuestions } from '@/store/ask-hermes'
import { $fleetRoster } from '@/store/fleet-roster'
import * as profile from '@/store/profile'
import { $selectedStoredSessionId, $sessions } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import { requestSimplifiedNewSession } from '@/store/simplified-new-session'
import { $workspaceAgents, publishWorkspaceAgent } from '@/store/workspace-agent'
import { stubMenuDomApis } from '@/test/jsdom'
import { makeSessionInfo } from '@/test/session-info'

import { SimplifiedNewSession } from '../chat/sidebar/simplified-new-session'
import { $routeOverlayOpen } from '../routes'
import { SettingsPageSearchResults } from '../settings/settings-page-search'

const LOCAL = { connectionId: 'local', profile: 'default' }
const SCOUT = { connectionId: 'local', profile: 'scout' }
const REMOTE = { connectionId: 'studio', profile: 'default' }

const GROUP_PANE = 'plugin-workspace:hermes-bots:group:picnic'

const chats = [
  makeSessionInfo({ connection_id: 'studio', id: 'remote-chat', profile: 'default' }),
  makeSessionInfo({ connection_id: 'local', id: 'scout-chat', profile: 'scout' })
]

const listAgents = (...agents: { connectionId: string; profile: string }[]) =>
  $fleetRoster.set({
    agents: agents.map(agent => ({
      ...agent,
      connectionKind: agent.connectionId === 'local' ? 'local' : 'remote',
      connectionLabel: agent.connectionId === 'local' ? 'This device' : 'Studio',
      handle: `${agent.connectionId}::${agent.profile}`,
      profileMetadata: { display_name: agent.connectionId === 'local' ? agent.profile : 'Omar' }
    })),
    primaryConnectionId: 'local',
    sources: []
  } as unknown as NonNullable<typeof $fleetRoster.value>)

beforeEach(() => {
  stubMenuDomApis()
  $shellChoice.set(true)
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $sessions.set(chats)
  listAgents(LOCAL, SCOUT, REMOTE)
  vi.spyOn(profile, 'newSessionInAgent').mockImplementation(() => Promise.resolve())
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  noteActiveTreeGroup(null)
  $layoutTree.set(null)
  $workspaceAgents.set({})
  $routeOverlayOpen.set(false)
  $selectedStoredSessionId.set(null)
  $sessions.set([])
  $fleetRoster.set(null)
  $apiRequestScope.set({ connectionId: null, profile: null })
  $hermesQuestions.set([])
})

function show(path: string) {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter initialEntries={[path]}>
        <SimplifiedNewSession sessions={chats} />
        <SettingsPageSearchResults entries={[]} query="where is it" />
      </MemoryRouter>
    </QueryClientProvider>
  )
}

const row = () => screen.getByRole('button', { name: /^Ask Hermes/ })

function ask() {
  fireEvent.click(row())

  return $hermesQuestions.get().at(-1)?.owner
}

it.each([
  { chat: 'remote-chat', host: LOCAL },
  { chat: 'scout-chat', host: REMOTE }
])('goes to the machine of the group chat in front, where New chat goes, not to $chat', ({ chat, host }) => {
  $selectedStoredSessionId.set(chat)
  publishWorkspaceAgent(GROUP_PANE, host)
  const main = { ...group(['workspace', GROUP_PANE]), active: GROUP_PANE }
  $layoutTree.set(split('row', [group(['sessions']), main]))
  act(() => noteActiveTreeGroup(main.id))
  show('/')
  expect(ask()).toEqual(host)

  act(() => void requestSimplifiedNewSession())
  expect(profile.newSessionInAgent).toHaveBeenCalledExactlyOnceWith(host)
})

it.each([
  { chat: 'remote-chat', named: 'Omar · Studio', owner: REMOTE },
  { chat: 'scout-chat', named: 'scout', owner: SCOUT }
])('names the agent of $chat, and goes there', ({ chat, named, owner }) => {
  $selectedStoredSessionId.set(chat)
  show('/')

  expect(row().textContent).toBe(`Ask Hermes: “where is it”${named}`)
  expect(ask()).toEqual(owner)
})

it('goes where New chat goes from Settings', () => {
  $selectedStoredSessionId.set('remote-chat')
  show('/settings')
  expect(row().textContent).toContain('Omar · Studio')
  const owner = ask()

  act(() => void requestSimplifiedNewSession())
  expect(profile.newSessionInAgent).toHaveBeenCalledExactlyOnceWith(owner)
})

it('goes where New chat goes from Settings opened over a group chat', () => {
  $selectedStoredSessionId.set('remote-chat')
  publishWorkspaceAgent(GROUP_PANE, LOCAL)
  $routeOverlayOpen.set(true)
  const main = { ...group(['workspace', GROUP_PANE]), active: GROUP_PANE }
  $layoutTree.set(split('row', [group(['sessions']), main]))
  act(() => noteActiveTreeGroup(main.id))
  show('/settings')
  const owner = ask()

  act(() => void requestSimplifiedNewSession())
  expect(profile.newSessionInAgent).toHaveBeenCalledExactlyOnceWith(owner)
})

it('goes to the agent whose page is open, not to the chat behind it', () => {
  $selectedStoredSessionId.set('remote-chat')
  show('/settings?agentProfile=scout&connection=local')

  expect(row().textContent).toBe('Ask Hermes: “where is it”scout')
  expect(ask()).toEqual(SCOUT)
})

it('names no agent when there is only one', () => {
  listAgents(LOCAL)
  $sessions.set([])
  show('/')

  expect(row().textContent).toBe('Ask Hermes: “where is it”')
})
