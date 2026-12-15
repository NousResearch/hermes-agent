// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry, HermesConnection } from '@/global'
import type * as Hermes from '@/hermes'

vi.mock('@/app/contrib/hooks/use-background-sync', () => ({ resetLiveRuntimeTracking: vi.fn() }))
vi.mock('@/hermes', async importOriginal => {
  const actual = await importOriginal<typeof Hermes>()

  return {
    ...actual,
    getProfiles: vi.fn(async () => ({ profiles: [{ name: 'default' }] })),
    hermesApi: vi.fn(async () => ({ current: 'default', profiles: [{ name: 'default' }] })),
    HermesGateway: class {
      connectionState = 'closed'
      wsUrl = ''
      connect = async (url: string) => {
        this.wsUrl = url
        this.connectionState = 'open'
      }
      close = () => {
        this.connectionState = 'closed'
      }
      onEvent = () => () => undefined
      onState = () => () => undefined
      request = async () => ({})
    }
  }
})

import {
  freshDraftScope,
  nextFreshDraftKey,
  resetParkedFreshDrafts,
  stashSessionDraft,
  takeSessionDraft
} from './composer'
import { _resetConnectionsForTests, selectConnection, setConnectionsRegistry } from './connections'
import {
  closeSecondaryGateways,
  configureGatewayRegistry,
  setPrimaryGateway,
  setPrimaryGatewayConnection
} from './gateway'
import {
  $activeGatewayProfile,
  $freshSessionRequest,
  $freshSessionRequestOptions,
  $newChatRoute,
  $showAllProfiles,
  ensureGatewayAgent,
  newSessionInAgent
} from './profile'
import { setConnection } from './session'

const registry: DesktopConnectionsRegistry = {
  version: 2,
  primary: 'homelab',
  secureTokenStorage: true,
  connections: [
    { id: 'homelab', kind: 'remote', label: 'Home', tokenSet: true, tokenPreview: null },
    { id: 'local', kind: 'local', label: 'This device', tokenSet: false, tokenPreview: null }
  ]
}

function descriptor(connectionId: string, profile = 'default'): HermesConnection {
  return {
    connectionId,
    profile,
    registryScoped: true,
    isFullscreen: false,
    nativeOverlayWidth: 0,
    logs: [],
    windowButtonPosition: null,
    mode: connectionId === 'local' ? 'local' : 'remote',
    authMode: 'token',
    token: 'test',
    wsUrl: `ws://${connectionId}.invalid/ws`,
    baseUrl: `http://${connectionId}.invalid`
  }
}

const getConnectionFor = vi.fn(async ({ connectionId, profile }: { connectionId: string; profile: string }) =>
  descriptor(connectionId, profile)
)

beforeEach(async () => {
  _resetConnectionsForTests()
  getConnectionFor.mockReset()
  getConnectionFor.mockImplementation(async ({ connectionId, profile }) => descriptor(connectionId, profile))
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: {
      getConnectionFor,
      getGatewayWsUrlFor: vi.fn(async ({ connectionId }) => ({ ok: true, wsUrl: `ws://${connectionId}.invalid/ws` })),
      api: vi.fn(async () => ({ current: 'default', profiles: [{ name: 'default' }] }))
    }
  })
  setConnectionsRegistry(registry)
  setPrimaryGateway({ connectionState: 'open', request: vi.fn(async () => ({})) } as never, 'default')
  setPrimaryGatewayConnection({ connectionId: 'homelab', mode: 'remote' })
  setConnection(descriptor('homelab'))
  configureGatewayRegistry({ onEvent: vi.fn(), onActiveRouteChanged: profile => $activeGatewayProfile.set(profile) })
  $showAllProfiles.set(false)
  newSessionInAgent({ connectionId: 'homelab', profile: 'default' })
  // Drain the real activation mutex used by the fire-and-forget agent action.
  await ensureGatewayAgent('homelab', 'default')
})

// The chat controller's answer to a fresh-session request (startFreshSessionDraft's key step).
let stopFresh: () => void = () => undefined
const dismissed = new Set<string>()

beforeEach(() => {
  resetParkedFreshDrafts()
  dismissed.clear()
  stopFresh = $freshSessionRequest.listen(() =>
    nextFreshDraftKey($freshSessionRequestOptions.get().resumeOwnerDraft, key => dismissed.has(key))
  )
})

afterEach(() => {
  stopFresh()
  closeSecondaryGateways()
  $newChatRoute.set(null)
})

const typeDraft = (text: string) => stashSessionDraft(null, text, [])
const shownDraft = () => takeSessionDraft(null).text

it('brings the new-chat draft back when the user switches machines and returns', async () => {
  await selectConnection('homelab')
  typeDraft('draft for Home')
  const homeKey = freshDraftScope()

  await selectConnection('local')
  expect(shownDraft()).toBe('')
  expect(freshDraftScope()).not.toBe(homeKey)
  typeDraft('draft for This device')

  await selectConnection('homelab')
  expect(freshDraftScope()).toBe(homeKey)
  expect(shownDraft()).toBe('draft for Home')

  await selectConnection('local')
  expect(shownDraft()).toBe('draft for This device')
})

it('never shows one machine its other machine draft', async () => {
  await selectConnection('homelab')
  typeDraft('only for Home')

  await selectConnection('local')
  expect(shownDraft()).toBe('')
  await selectConnection('local')
  expect(shownDraft()).toBe('')
})

it('does not revive a draft that was sent or emptied before the switch', async () => {
  await selectConnection('homelab')
  typeDraft('about to send')
  stashSessionDraft(null, '', [])

  await selectConnection('local')
  await selectConnection('homelab')
  expect(shownDraft()).toBe('')
})

it('does not revive a draft whose row the user deleted', async () => {
  await selectConnection('homelab')
  typeDraft('deleted row')
  dismissed.add(freshDraftScope())

  await selectConnection('local')
  await selectConnection('homelab')
  expect(shownDraft()).toBe('')
})

it('leaves the draft behind when the user started another new chat on purpose', async () => {
  await selectConnection('homelab')
  typeDraft('abandoned by New chat')
  nextFreshDraftKey()

  await selectConnection('local')
  await selectConnection('homelab')
  expect(shownDraft()).toBe('')
})
