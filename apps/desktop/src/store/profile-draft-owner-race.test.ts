// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry, HermesConnection } from '@/global'
import type * as Hermes from '@/hermes'

// Lets a test hold one profile's gateway dial open, so its pick stays in flight after its draft rendered.
const dialGate = vi.hoisted(() => ({ hold: null as null | ((url: string) => Promise<void> | undefined) }))

vi.mock('@/app/contrib/hooks/use-background-sync', () => ({ resetLiveRuntimeTracking: vi.fn() }))
vi.mock('@/hermes', async importOriginal => {
  const actual = await importOriginal<typeof Hermes>()

  return {
    ...actual,
    getProfiles: vi.fn(async () => ({ profiles: [{ name: 'default' }, { name: 'research' }] })),
    hermesApi: vi.fn(async () => ({ current: 'default', profiles: [{ name: 'default' }, { name: 'research' }] })),
    HermesGateway: class {
      state = 'closed'
      connect = async (url: string) => {
        await dialGate.hold?.(url)
        this.state = 'open'
      }
      get connectionState() {
        return this.state
      }
      close = () => {
        this.state = 'closed'
      }
      onEvent = () => () => undefined
      onState = () => () => undefined
      request = async () => ({})
    }
  }
})

import { $dismissedMainDraftKey } from '@/app/chat/sidebar/provisional-chats'
import {
  retireDismissedFreshDrafts,
  serveFreshDraftKey
} from '@/app/session/hooks/use-session-actions/fresh-draft-handoff'

import { type ComposerAttachment, stashSessionDraft, takeSessionDraft } from './composer'
import { _resetConnectionsForTests, selectConnection, setConnectionsRegistry } from './connections'
import { resetParkedFreshDrafts } from './fresh-draft-owners'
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
  newChatOwnerKey,
  newSessionInAgent,
  selectProfile
} from './profile'
import { $activeSessionId, setConnection } from './session'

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
    wsUrl: `ws://${connectionId}.invalid/${profile}/ws`,
    baseUrl: `http://${connectionId}.invalid`
  }
}

let stopFresh: () => void = () => undefined
let stopRetire: () => void = () => undefined

beforeEach(async () => {
  _resetConnectionsForTests()
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: {
      getConnectionFor: vi.fn(async ({ connectionId, profile }: { connectionId: string; profile: string }) =>
        descriptor(connectionId, profile)
      ),
      getConnectionConfig: vi.fn(async () => ({ mode: 'local' })),
      getGatewayWsUrlFor: vi.fn(async ({ connectionId, profile }: { connectionId: string; profile?: string }) => ({
        ok: true,
        wsUrl: `ws://${connectionId}.invalid/${profile ?? 'default'}/ws`
      })),
      api: vi.fn(async () => ({ current: 'default', profiles: [{ name: 'default' }, { name: 'research' }] }))
    }
  })
  setConnectionsRegistry(registry)
  setPrimaryGateway({ connectionState: 'open', request: vi.fn(async () => ({})) } as never, 'default')
  setPrimaryGatewayConnection({ connectionId: 'homelab', mode: 'remote' })
  setConnection(descriptor('homelab'))
  configureGatewayRegistry({ onEvent: vi.fn(), onActiveRouteChanged: profile => $activeGatewayProfile.set(profile) })
  $showAllProfiles.set(false)
  $activeSessionId.set(null)
  newSessionInAgent({ connectionId: 'homelab', profile: 'default' })
  await ensureGatewayAgent('homelab', 'default')
  // The chat controller's fresh-session step and dismissed-draft watcher (useSessionActions).
  resetParkedFreshDrafts()
  $dismissedMainDraftKey.set(null)
  stopRetire = retireDismissedFreshDrafts()
  stopFresh = $freshSessionRequest.listen(() => serveFreshDraftKey($freshSessionRequestOptions.get().resumeOwnerDraft))
})

afterEach(() => {
  dialGate.hold = null
  stopFresh()
  stopRetire()
  closeSecondaryGateways()
  $newChatRoute.set(null)
  $activeSessionId.set(null)
})

const file = (label: string): ComposerAttachment => ({ id: `file:${label}`, kind: 'file', label })
const typeDraft = (text: string, attachments: ComposerAttachment[] = []) => stashSessionDraft(null, text, attachments)
const shown = () => {
  const draft = takeSessionDraft(null)

  return { files: draft.attachments.map(attachment => attachment.label), text: draft.text }
}

it('pressing back on the active profile before a pick lands shows that profile draft, never the pick draft', async () => {
  await selectConnection('homelab')
  typeDraft('default text', [file('default.txt')])
  selectProfile('research')
  typeDraft('research text', [file('research.pdf')])
  await vi.waitFor(() => expect($activeGatewayProfile.get()).toBe('research'))
  selectProfile('default')
  await vi.waitFor(() => expect($activeGatewayProfile.get()).toBe('default'))
  expect(shown()).toEqual({ files: ['default.txt'], text: 'default text' })

  // default → research (research's parked draft comes back), then default again before it lands.
  let release!: () => void
  const held = new Promise<void>(resolve => (release = resolve))
  dialGate.hold = url => (url.includes('/research/') ? held : undefined)
  selectProfile('research')
  expect(shown()).toEqual({ files: ['research.pdf'], text: 'research text' })
  expect($activeGatewayProfile.get()).toBe('default')

  selectProfile('default')
  expect(newChatOwnerKey()).toBe('homelab::default')
  expect(shown()).toEqual({ files: ['default.txt'], text: 'default text' })
  release()
  await vi.waitFor(() => expect($activeGatewayProfile.get()).toBe('default'))
  expect(shown()).toEqual({ files: ['default.txt'], text: 'default text' })

  // The research draft is still research's.
  dialGate.hold = null
  selectProfile('research')
  expect(shown()).toEqual({ files: ['research.pdf'], text: 'research text' })
})

it('re-tapping the active profile leaves an open existing chat alone', async () => {
  await selectConnection('homelab')
  selectProfile('research')
  await vi.waitFor(() => expect($activeGatewayProfile.get()).toBe('research'))
  $activeSessionId.set('existing-research-chat')
  const requests = $freshSessionRequest.get()
  selectProfile('research')
  expect($freshSessionRequest.get()).toBe(requests)
  expect($activeSessionId.get()).toBe('existing-research-chat')
})

it('keeps a named This device profile draft across a round trip', async () => {
  await selectConnection('local')
  await vi.waitFor(() => expect($activeGatewayProfile.get()).toBe('default'))
  typeDraft('device default text')
  selectProfile('research')
  // A named profile on This device takes the profile door (no registry identity), yet owns its draft.
  expect(newChatOwnerKey()).not.toBeNull()
  expect(newChatOwnerKey()).not.toBe('local::research')
  typeDraft('device research text', [file('notes.md')])

  // The profile door's activation is not under test; the drafts move with the picks.
  selectProfile('default')
  expect(shown()).toEqual({ files: [], text: 'device default text' })

  selectProfile('research')
  expect(shown()).toEqual({ files: ['notes.md'], text: 'device research text' })
})
