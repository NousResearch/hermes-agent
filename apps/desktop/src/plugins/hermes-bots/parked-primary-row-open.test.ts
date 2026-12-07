// @vitest-environment jsdom
/**
 * A Cloud machine as the window's primary, parked on its Sign in again prompt (a refused Nous
 * login): every automatic path leaves it parked, so after Sign in to Nous it is the user's click on
 * its agent row that must redial it, as Reconnect would, before the open asks it for the Bot Chat
 * (else "Could not open Hermes's chat … Hermes gateway is not connected").
 */

import { beforeEach, expect, it, vi } from 'vitest'

import type * as CanonicalChat from './canonical-chat'
import type { RosterRow } from './types'

const { openBotCanonicalChat, prepareBotSource, reconnectGateway } = vi.hoisted(() => ({
  openBotCanonicalChat: vi.fn(),
  prepareBotSource: vi.fn(),
  reconnectGateway: vi.fn()
}))

vi.mock('./canonical-chat', async () => ({
  CANONICAL_CHAT_TITLE: 'Bot Chat',
  ensureBotMetadata: vi.fn(async () => ({})),
  isStaleBotChatTile: (await vi.importActual<typeof CanonicalChat>('./canonical-chat')).isStaleBotChatTile,
  notifyBotOpenFailure: vi.fn(),
  openBotCanonicalChat,
  prepareBotSource,
  PROFILE_SESSION_LIST_LIMIT: 200
}))

vi.mock('@/store/gateway-reconnect', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  reconnectGateway
}))

const { $connectionsRegistry } = await import('@/store/connection-registry-state')
const { setGatewayState } = await import('@/store/session')
const { $openBotChat, $selectedBot } = await import('./bot-state')
const { openRosterBot } = await import('./roster-actions')

beforeEach(() => {
  vi.clearAllMocks()
  // The redial opens the window's socket (the open then finds it up).
  reconnectGateway.mockImplementation(async () => setGatewayState('open'))
  prepareBotSource.mockResolvedValue(undefined)
  openBotCanonicalChat.mockResolvedValue({ openedId: 'bot-chat', registryId: 'bot-chat' })
  $openBotChat.set(null)
  $selectedBot.set('')
  $connectionsRegistry.set({
    connections: [
      { cloudAccountId: 'acct', cloudMachineId: 'm1', id: 'night-owl', kind: 'remote', label: 'Night owl' },
      { id: 'local', kind: 'local', label: 'This device' }
    ],
    primary: 'night-owl'
  } as never)
  setGatewayState('idle')
})

it("the parked window machine's agent row redials it before opening the Bot Chat", async () => {
  await expect(openRosterBot({ connectionId: 'night-owl', name: 'default' } as RosterRow)).resolves.toBe(true)

  expect(reconnectGateway).toHaveBeenCalledOnce()
  expect(reconnectGateway.mock.invocationCallOrder[0]).toBeLessThan(prepareBotSource.mock.invocationCallOrder[0])
})

it('an agent on another machine, or a window machine already open, is not redialed', async () => {
  await openRosterBot({ connectionId: 'local', name: 'alpha' } as RosterRow)
  setGatewayState('open')
  await openRosterBot({ connectionId: 'night-owl', name: 'default' } as RosterRow)

  expect(reconnectGateway).not.toHaveBeenCalled()
})
