import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, expect, it, onTestFinished, vi } from 'vitest'

import type { DesktopAgentRoster } from '@/global'
import { queryClient } from '@/lib/query-client'
import { $openBotChat, $pendingBotOpen } from '@/plugins/hermes-bots/bot-state'
import { openRosterBot } from '@/plugins/hermes-bots/roster-actions'
import { getBotOpenGeneration } from '@/plugins/hermes-bots/shared'
import { reportConnectionSocket, retireConnectionSocket } from '@/store/connection-sockets'
import { $fleetRoster } from '@/store/fleet-roster'
import type * as FleetRosterStore from '@/store/fleet-roster'
import { $frontedChat } from '@/store/fronted-chat'
import { $profiles } from '@/store/profile'
import { $selectedStoredSessionId } from '@/store/session'
import { noteUserSessionOpen } from '@/store/session-open-intent'

import { $routeOverlayOpen, noteChatAddress } from '../routes'

import { AgentDirectory } from './directory'

vi.mock('@/plugins/hermes-bots/roster-actions', () => ({ openRosterBot: vi.fn() }))
vi.mock('../chat/sidebar/use-fleet-roster', () => ({ useFleetRoster: () => {} }))
vi.mock('@/store/fleet-roster', async importOriginal => ({
  ...(await importOriginal<typeof FleetRosterStore>()),
  refreshFleetRoster: vi.fn(async () => undefined)
}))

const machine = (id: string, label: string, reachable: boolean) =>
  ({ connectionId: id, kind: 'remote', label, reachable }) as DesktopAgentRoster['sources'][number]

const research = (id: string, label: string, targetProfile: string) =>
  ({
    profile: 'research',
    targetProfile,
    connectionId: id,
    connectionKind: 'remote',
    connectionLabel: label,
    handle: `research-${id}`
  }) as DesktopAgentRoster['agents'][number]

function Route() {
  const { pathname, search } = useLocation()

  return <output aria-label="route">{pathname + search}</output>
}

const mount = (studioReachable = true) => {
  $fleetRoster.set({
    sources: [machine('alpha', 'Laptop', true), machine('beta', 'Studio', studioReachable)],
    agents: [research('alpha', 'Laptop', 'research'), research('beta', 'Studio', 'default')]
  })
  render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter>
        <AgentDirectory onClose={vi.fn()} />
        <Route />
      </MemoryRouter>
    </QueryClientProvider>
  )
}

beforeEach(() => $profiles.set([]))

afterEach(() => {
  cleanup()
  queryClient.clear()
  vi.clearAllMocks()
  $fleetRoster.set(null)
  $pendingBotOpen.set(null)
  $openBotChat.set(null)
  $frontedChat.set(null)
  $routeOverlayOpen.set(false)
  $selectedStoredSessionId.set(null)
})

it('opens the chat of the agent on its own machine once, and stays on the page until it is up', async () => {
  let opened = (_ok: boolean) => {}
  vi.mocked(openRosterBot).mockImplementation(bot => {
    $pendingBotOpen.set({ generation: 1, key: `${bot.connectionId}::${bot.name}` })

    return new Promise(resolve => (opened = resolve))
  })
  mount()
  const chat = screen.getByRole<HTMLButtonElement>('button', { name: 'Chat with research · Studio' })

  expect(chat.parentElement?.closest('button, a')).toBeNull()
  fireEvent.click(chat)
  fireEvent.click(chat)

  // Same name on the other machine: neither its chat nor its button is touched.
  expect(vi.mocked(openRosterBot).mock.calls.map(([bot]) => bot)).toEqual([
    expect.objectContaining({ connectionId: 'beta', name: 'research', sourceScoped: true, targetProfile: 'default' })
  ])
  expect(chat.getAttribute('aria-busy')).toBe('true')
  expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Chat with research · Laptop' }).disabled).toBe(false)
  expect(screen.getByLabelText('route').textContent).toBe('/')

  // That chat was already loaded behind the page, so opening it changed no route: the page gives way.
  $routeOverlayOpen.set(true)
  $selectedStoredSessionId.set('chat-1')
  $openBotChat.set({ key: 'beta::research', openedRegistryId: 'chat-1', openedSessionId: 'chat-1' })
  await act(async () => opened(true))
  await waitFor(() =>
    expect(screen.getByLabelText('route').textContent).toBe('/chat-1?connection=beta&profile=default')
  )
})

it('says an agent is offline instead of offering its chat, and still opens its page', () => {
  mount(false)

  expect(screen.queryByRole('button', { name: 'Chat with research · Studio' })).toBeNull()
  expect(screen.getByRole('button', { name: 'Chat with research · Laptop' })).toBeTruthy()
  expect(screen.getByText('Studio · Offline')).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'research · Studio · Offline' }))
  expect(screen.getByLabelText('route').textContent).toBe('/settings?agentProfile=research&connection=beta')
})

/** Press Chat with Studio's research, do *meanwhile*, then let the open finish with its chat `chat-1`. */
const openWhile = async (meanwhile: () => void) => {
  let opened = (_ok: boolean) => {}
  const asked = vi.fn()
  vi.mocked(openRosterBot).mockImplementation(() => new Promise(resolve => (opened = resolve)))
  window.addEventListener('hermes:composer-focus', asked)
  onTestFinished(() => window.removeEventListener('hermes:composer-focus', asked))
  $routeOverlayOpen.set(true)
  mount()
  fireEvent.click(screen.getByRole('button', { name: 'Chat with research · Studio' }))
  $openBotChat.set({ key: 'beta::research', openedRegistryId: 'chat-1', openedSessionId: 'chat-1' })
  meanwhile()
  await act(async () => {
    opened(true)
    await new Promise(resolve => setTimeout(resolve, 60))
  })

  return asked
}

it('leaves the user alone once they went to another chat, or closed the page, while it opened', async () => {
  const generation = getBotOpenGeneration()

  // An open that shows its chat counts itself, so the page going is not read as the user leaving.
  const otherTab = await openWhile(() => {
    noteUserSessionOpen()
    $routeOverlayOpen.set(false)
    $selectedStoredSessionId.set('chat-1')
    $frontedChat.set({ target: 'tile:other' })
  })

  expect(otherTab).not.toHaveBeenCalled()
  expect($frontedChat.get()).toEqual({ target: 'tile:other' })
  expect(getBotOpenGeneration()).toBe(generation)
  cleanup()

  const closed = await openWhile(() => {
    $routeOverlayOpen.set(false)
    $selectedStoredSessionId.set('main-chat')
  })

  expect(closed).not.toHaveBeenCalled()
  expect(getBotOpenGeneration()).toBe(generation + 1)
  cleanup()

  const stayed = await openWhile(() => {
    noteUserSessionOpen()
    $routeOverlayOpen.set(false)
    $selectedStoredSessionId.set('chat-1')
  })

  expect(stayed).toHaveBeenCalled()
})

it('goes back to the main chat with its machine and profile when the agent is in a split beside it', async () => {
  noteChatAddress('/main-chat', '?connection=gamma&profile=ops')
  noteChatAddress('/profiles', '')
  await openWhile(() => $selectedStoredSessionId.set('main-chat'))

  expect(screen.getByLabelText('route').textContent).toBe('/main-chat?connection=gamma&profile=ops')
})

it('offers the chat again as soon as the machine is connected, before the roster asks it', () => {
  const socket = {}
  mount(false)
  expect(screen.queryByRole('button', { name: 'Chat with research · Studio' })).toBeNull()
  act(() => reportConnectionSocket(socket, 'beta', 'open'))
  expect(screen.getByRole('button', { name: 'Chat with research · Studio' })).toBeTruthy()
  act(() => retireConnectionSocket(socket))
  expect(screen.queryByRole('button', { name: 'Chat with research · Studio' })).toBeNull()
})
