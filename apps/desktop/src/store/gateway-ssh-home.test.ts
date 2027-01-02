// @vitest-environment jsdom
import { JsonRpcGatewayError } from '@hermes/shared'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

// #171694: every agent of an SSH machine whose gateway is running is a separate attachment there
// (`gateway tickets --serve`, ~160 MB). Desktop's background reads and the bot relay dialed each agent
// at launch; one socket to the machine's default agent answers for all of them.

const sent = vi.hoisted(() => [] as { dialed: string; method: string; profile: unknown }[])
const refuse = vi.hoisted(() => ({ profile: '' }))

vi.mock('@/hermes', () => ({
  setApiRequestConnection: vi.fn(),
  HermesGateway: class {
    connectionState = 'closed'
    url = ''
    connect = async (url: string): Promise<void> => {
      this.url = url
      this.connectionState = 'open'
    }
    close = (): void => {
      this.connectionState = 'closed'
    }
    request = async (method: string, params: Record<string, unknown>): Promise<unknown> => {
      const dialed = this.url.split('/').pop() ?? ''
      sent.push({ dialed, method, profile: params.profile })

      if (dialed === 'default' && params.profile === refuse.profile) {
        throw new JsonRpcGatewayError('profile_mismatch', { code: 4001, data: { reason: 'profile_mismatch' } } as never)
      }

      return {}
    }
    onEvent = vi.fn(() => () => {})
    onState = vi.fn(() => () => {})
  }
}))
vi.mock('@/store/session', () => ({ setConnection: vi.fn(), setGatewayState: vi.fn() }))
vi.mock('@/store/notify-baseline', () => ({ markNativeNotifyBaseline: vi.fn() }))

const {
  closeSecondaryGateways,
  configureGatewayRegistry,
  reconnectSecondaryGateways,
  requestGatewayForAgent,
  retainGatewayForRelay,
  setPrimaryGateway,
  setPrimaryGatewayConnectionId
} = await import('./gateway')
const { $connectionsRegistry } = await import('./connection-registry-state')
const { resetSshHomeRefusals } = await import('./gateway-ssh-home')

const AGENTS = ['ada', 'bea', 'cyd', 'dov']
const dial = vi.fn(async ({ profile }: { profile: string }) => ({
  mode: 'remote',
  profile,
  token: 't',
  wsUrl: `ws://tower.invalid/${profile}`
}))
const attached = () => [...new Set(dial.mock.calls.map(([target]) => target.profile))].sort()

beforeEach(() => {
  sent.length = 0
  refuse.profile = ''
  resetSshHomeRefusals()
  configureGatewayRegistry({ onEvent: vi.fn() })
  setPrimaryGateway({ connectionState: 'open' } as never, 'default')
  $connectionsRegistry.set({ connections: [{ id: 'tower', kind: 'ssh', label: 'Tower' }], primary: 'local' } as never)
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = { getConnection: dial, getConnectionFor: dial }
})

afterEach(() => {
  closeSecondaryGateways()
  $connectionsRegistry.set(null)
  vi.clearAllMocks()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

it('reads and relays for every agent of an SSH machine over one attachment, wakes included', async () => {
  const releases = AGENTS.map(agent => retainGatewayForRelay('tower', agent))

  for (const agent of AGENTS) {
    await requestGatewayForAgent('tower', agent, 'projects.tree', { profile: agent })
    await requestGatewayForAgent('tower', agent, 'bot_relay.outbox.drain', {})
  }

  reconnectSecondaryGateways()
  await vi.waitFor(() => expect(sent).toHaveLength(8))

  expect(attached()).toEqual(['default'])
  expect(sent.map(frame => frame.profile)).toEqual(AGENTS.flatMap(agent => [agent, agent]))
  releases.forEach(release => release())
})

it('the Inbox backstop reads every agent over the machine-wide attachment', async () => {
  // #181538: `syncPoll` calls `inbox.list` for every visible agent every 60s; before this each call
  // dialed and closed a socket of its own (12 sockets a minute on the reporter's machine).
  const release = retainGatewayForRelay('tower', 'default')

  for (const agent of AGENTS) {
    await requestGatewayForAgent('tower', agent, 'inbox.list', { limit: 50 })
  }

  expect(attached()).toEqual(['default'])
  expect(dial).toHaveBeenCalledTimes(1)
  expect(sent.map(frame => [frame.dialed, frame.method, frame.profile])).toEqual(
    AGENTS.map(agent => ['default', 'inbox.list', agent])
  )

  release()
})

it('an agent with a gateway of its own, and an agent in use, keep their own attachment', async () => {
  refuse.profile = 'dov'

  await requestGatewayForAgent('tower', 'dov', 'bot_relay.outbox.drain', {})
  await requestGatewayForAgent('tower', 'dov', 'bot_relay.outbox.drain', {})
  await requestGatewayForAgent('tower', 'ada', 'session.create', {})

  expect(sent.map(frame => frame.dialed)).toEqual(['default', 'dov', 'dov', 'ada'])
})

it('with the SSH machine as the main connection, its own socket answers and no agent is attached', async () => {
  const request = vi.fn(async () => ({}))
  setPrimaryGateway({ connectionState: 'open', request } as never, 'default')
  setPrimaryGatewayConnectionId('tower', 'remote')

  for (const agent of AGENTS) {
    await requestGatewayForAgent('tower', agent, 'projects.list', { profile: agent })
  }

  expect(attached()).toEqual([])
  expect(request.mock.calls.map(call => (call as unknown[])[1])).toEqual(AGENTS.map(profile => ({ profile })))
})
