// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry, HermesConnection } from '@/global'
import type * as Hermes from '@/hermes'

// Lets a test hold a gateway dial open, so a pick stays in flight after its draft rendered.
const dialGate = vi.hoisted(() => ({
  dropped: null as null | ((url: string) => boolean),
  hold: null as null | ((url: string) => Promise<void> | undefined)
}))

vi.mock('@/app/contrib/hooks/use-background-sync', () => ({ resetLiveRuntimeTracking: vi.fn() }))
vi.mock('@assistant-ui/react', () => ({
  useAui: () => ({ composer: () => ({ setText: () => undefined }) }),
  useAuiState: (selector: (state: { composer: { text: string } }) => unknown) => selector({ composer: { text: '' } }),
  useComposerRuntime: () => ({ getState: () => ({ text: '' }), subscribe: () => () => undefined })
}))
vi.mock('@/hermes', async importOriginal => {
  const actual = await importOriginal<typeof Hermes>()

  return {
    ...actual,
    getProfiles: vi.fn(async () => ({ profiles: [{ name: 'default' }] })),
    hermesApi: vi.fn(async () => ({ current: 'default', profiles: [{ name: 'default' }] })),
    HermesGateway: class {
      state = 'closed'
      wsUrl = ''
      get connectionState() {
        return dialGate.dropped?.(this.wsUrl) ? 'closed' : this.state
      }
      connect = async (url: string) => {
        this.wsUrl = url
        await dialGate.hold?.(url)
        this.wsUrl = url
        this.state = 'open'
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

import { useStore } from '@nanostores/react'
import { act, cleanup, render } from '@testing-library/react'
import { createElement } from 'react'

import { useComposerDraft } from '@/app/chat/composer/hooks/use-composer-draft'
import { composerPlainText } from '@/app/chat/composer/rich-editor'
import { $dismissedMainDraftKey } from '@/app/chat/sidebar/provisional-chats'
import {
  retireDismissedFreshDrafts,
  serveFreshDraftKey
} from '@/app/session/hooks/use-session-actions/fresh-draft-handoff'

import {
  $freshDraftKey,
  type ComposerAttachment,
  freshDraftScope,
  mainComposerScope,
  stashSessionDraft,
  takeSessionDraft
} from './composer'
import { $activeConnectionId, _resetConnectionsForTests, selectConnection, setConnectionsRegistry } from './connections'
import { forgetFreshDraftsForConnection, nextFreshDraftKey, resetParkedFreshDrafts } from './fresh-draft-owners'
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
  requestFreshSession,
  selectProfile
} from './profile'
import { refreshProfileRemoteOverrides } from './profile-remote-override'
import { setConnection } from './session'

const registry: DesktopConnectionsRegistry = {
  version: 2,
  primary: 'homelab',
  secureTokenStorage: true,
  connections: [
    { id: 'homelab', kind: 'remote', label: 'Home', tokenSet: true, tokenPreview: null },
    { id: 'local', kind: 'local', label: 'This device', tokenSet: false, tokenPreview: null },
    { id: 'work', kind: 'remote', label: 'Work', tokenSet: true, tokenPreview: null }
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

// The chat controller's key step for a fresh-session request (startFreshSessionDraft), and its
// dismissed-draft watcher: the same production functions useSessionActions runs.
let stopFresh: () => void = () => undefined
let stopRetire: () => void = () => undefined

beforeEach(() => {
  resetParkedFreshDrafts()
  $dismissedMainDraftKey.set(null)
  stopRetire = retireDismissedFreshDrafts()
  stopFresh = $freshSessionRequest.listen(() => serveFreshDraftKey($freshSessionRequestOptions.get().resumeOwnerDraft))
})

afterEach(() => {
  dialGate.hold = null
  dialGate.dropped = null
  stopFresh()
  stopRetire()
  closeSecondaryGateways()
  $newChatRoute.set(null)
})

const file = (label: string): ComposerAttachment => ({ id: `file:${label}`, kind: 'file', label })
const typeDraft = (text: string, attachments: ComposerAttachment[] = []) => stashSessionDraft(null, text, attachments)
const shownDraft = () => takeSessionDraft(null).text
const shownFiles = () => takeSessionDraft(null).attachments.map(attachment => attachment.label)
// The sidebar's Delete on the main draft row: production keeps only the last dismissed key.
const dismissShownDraft = () => $dismissedMainDraftKey.set(freshDraftScope())

function deferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>(done => (resolve = done))

  return { promise, resolve }
}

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
  dismissShownDraft()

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

it('keeps text and files with their own machine across sequential switches', async () => {
  await selectConnection('homelab')
  typeDraft('home text', [file('home.png')])

  await selectConnection('local')
  expect(shownFiles()).toEqual([])
  typeDraft('device text', [file('device.pdf')])

  await selectConnection('work')
  expect(shownDraft()).toBe('')
  expect(shownFiles()).toEqual([])

  await selectConnection('homelab')
  expect(shownDraft()).toBe('home text')
  expect(shownFiles()).toEqual(['home.png'])

  await selectConnection('local')
  expect(shownDraft()).toBe('device text')
  expect(shownFiles()).toEqual(['device.pdf'])
})

it('keeps the restored draft available when activation fails and is retried', async () => {
  await selectConnection('homelab')
  typeDraft('home note')
  await selectConnection('local')
  typeDraft('device note', [file('device.pdf')])
  await selectConnection('homelab')
  let refused = false
  dialGate.dropped = url => url.includes('local') && newChatOwnerKey() === 'local::default'
  dialGate.hold = url => {
    if (url.includes('local') && newChatOwnerKey() === 'local::default') {
      refused = true
      return Promise.reject(new Error('offline during activation'))
    }
  }
  await expect(selectConnection('local')).rejects.toThrow()
  expect(refused).toBe(true)
  expect(shownDraft()).toBe('home note')
  dialGate.dropped = null
  dialGate.hold = null
  await selectConnection('local')
  expect(shownDraft()).toBe('device note')
  expect(shownFiles()).toEqual(['device.pdf'])
})

it('never parks the draft shown for a pick in flight under the machine left before it', async () => {
  await selectConnection('homelab')
  typeDraft('home text', [file('home.png')])

  // A → B: B's draft renders while B's gateway is still resolving; C is clicked meanwhile and queues.
  const localDial = deferred<void>()
  let held = 0
  // B's socket drops once its draft is up, so its activation re-dials and stays in flight.
  dialGate.dropped = url => url.includes('local') && newChatOwnerKey() === 'local::default' && held === 0
  dialGate.hold = url => {
    if (url.includes('local') && newChatOwnerKey() === 'local::default') {
      held++

      return localDial.promise
    }
  }
  const toLocal = selectConnection('local')
  await vi.waitFor(() => expect(held).toBeGreaterThan(0))
  expect($activeConnectionId.get()).toBe('homelab')
  typeDraft('device text', [file('device.pdf')])
  const toWork = selectConnection('work')
  localDial.resolve()
  await Promise.allSettled([toLocal, toWork])
  dialGate.hold = null
  dialGate.dropped = null
  expect(shownDraft()).toBe('')

  await selectConnection('homelab')
  expect(shownDraft()).toBe('home text')
  expect(shownFiles()).toEqual(['home.png'])

  await selectConnection('local')
  expect(shownDraft()).toBe('device text')
  expect(shownFiles()).toEqual(['device.pdf'])
})

it('brings a profile draft back on profile A → B → A, and an explicit New chat still starts blank', async () => {
  await selectConnection('homelab')
  typeDraft('default profile text', [file('default.txt')])

  selectProfile('research')
  expect(shownDraft()).toBe('')
  typeDraft('research text')
  await vi.waitFor(() => expect($activeGatewayProfile.get()).toBe('research'))

  selectProfile('default')
  expect(shownDraft()).toBe('default profile text')
  expect(shownFiles()).toEqual(['default.txt'])
  await vi.waitFor(() => expect($activeGatewayProfile.get()).toBe('default'))

  selectProfile('research')
  expect(shownDraft()).toBe('research text')
  await vi.waitFor(() => expect($activeGatewayProfile.get()).toBe('research'))

  // New chat on purpose abandons the research draft: a round trip does not bring it back.
  requestFreshSession()
  expect(shownDraft()).toBe('')
  selectProfile('default')
  await vi.waitFor(() => expect($activeGatewayProfile.get()).toBe('default'))
  selectProfile('research')
  expect(shownDraft()).toBe('')
})

it('never brings back an earlier dismissed draft after a later one is dismissed', async () => {
  await selectConnection('homelab')
  typeDraft('dismissed on Home')
  dismissShownDraft()

  await selectConnection('local')
  typeDraft('dismissed on This device')
  dismissShownDraft()

  await selectConnection('homelab')
  expect(shownDraft()).toBe('')
  await selectConnection('local')
  expect(shownDraft()).toBe('')
})

it('drops drafts kept for a machine whose connection was edited or removed', async () => {
  await selectConnection('homelab')
  typeDraft('home before edit')
  await selectConnection('local')
  typeDraft('device before removal')

  // Home re-pointed while parked; This device removed while its draft is on screen.
  forgetFreshDraftsForConnection('homelab', newChatOwnerKey())
  forgetFreshDraftsForConnection('local', newChatOwnerKey())

  await selectConnection('homelab')
  expect(shownDraft()).toBe('')
  await selectConnection('local')
  expect(shownDraft()).toBe('')
})

// Synthetic per-profile overrides behind the profile-only door: the main process resolves a named
// profile to its connection.json override when it has one, else to this device. `dialed` records
// where each door dial landed, so a test can see which endpoint the draft's owner reaches.
function useProfileDoor(overrides: Record<string, string>): string[] {
  const dialed: string[] = []
  // A This-device desktop: the window primary is this computer, so the door's fallback is local.
  setPrimaryGatewayConnection({ connectionId: 'local', mode: 'local' })
  setConnection(descriptor('local'))
  const doorBase = (profile: string) => overrides[profile] ?? `http://this-device.invalid/${profile}`
  Object.assign(window.hermesDesktop, {
    getConnectionConfig: vi.fn(async (profile: string) =>
      overrides[profile] ? { mode: 'remote', remoteUrl: overrides[profile] } : { mode: 'local' }
    ),
    getConnection: vi.fn(async (profile: string) => {
      dialed.push(doorBase(profile))

      return {
        ...descriptor('', profile),
        connectionId: undefined,
        registryScoped: false,
        baseUrl: doorBase(profile),
        wsUrl: `${doorBase(profile).replace('http', 'ws')}/ws`
      }
    }),
    getGatewayWsUrl: vi.fn(async (profile: string) => `${doorBase(profile).replace('http', 'ws')}/ws`)
  })

  return dialed
}

it("drops a named This-device draft once that profile's own remote override moves or is removed", async () => {
  // Synthetic per-profile overrides, read through the same bridge the rail refreshes from.
  const overrides: Record<string, string> = { research: 'http://door-a.invalid:9119' }
  const dialed = useProfileDoor(overrides)
  const refreshOverrides = () => refreshProfileRemoteOverrides(['default', 'research', 'notes'])
  await refreshOverrides()

  await selectConnection('local')
  const pick = async (profile: string) => {
    selectProfile(profile)
    await vi.waitFor(() => expect($activeGatewayProfile.get()).toBe(profile))
  }

  // Stable named This-device restoration: research's door draft returns after a round trip.
  await pick('research')
  expect(newChatOwnerKey()).toBe('@profile-door::research')
  typeDraft('typed for door A', [file('door-a.png')])
  await pick('default')
  expect(shownDraft()).toBe('')
  await pick('research')
  expect(shownDraft()).toBe('typed for door A')

  // Same destination re-read (token rotation, another profile's edit): the draft stays.
  overrides.notes = 'http://notes.invalid'
  await refreshOverrides()
  expect(shownDraft()).toBe('typed for door A')
  await pick('default')

  // research's override re-pointed while its draft is parked: it never returns to door B.
  overrides.research = 'http://door-b.invalid:9119'
  await refreshOverrides()
  await pick('research')
  expect(dialed).toContain('http://door-b.invalid:9119')
  expect(shownDraft()).toBe('')
  expect(shownFiles()).toEqual([])

  // Override removed while research's new chat is on screen: nothing of door B's draft stays.
  typeDraft('typed for door B')
  delete overrides.research
  await refreshOverrides()
  expect(shownDraft()).toBe('')

  // What is typed next belongs to the profile as it routes now, and round-trips.
  typeDraft('typed for this device')
  await pick('default')
  await pick('research')
  expect(shownDraft()).toBe('typed for this device')
})

it('does not resurrect a deleted profile’s draft when the name is reused', async () => {
  const { dropTilesForProfile } = await import('./session-states')
  useProfileDoor({})
  await selectConnection('local')
  selectProfile('research')
  await vi.waitFor(() => expect($activeGatewayProfile.get()).toBe('research'))
  typeDraft('Previous owner', [file('previous.png')])
  selectProfile('default')
  await vi.waitFor(() => expect($activeGatewayProfile.get()).toBe('default'))
  dropTilesForProfile('research', { connectionId: 'local', profile: 'research' })
  selectProfile('research')
  await vi.waitFor(() => expect($activeGatewayProfile.get()).toBe('research'))
  expect(shownDraft()).toBe('')
  expect(shownFiles()).toEqual([])
})

it('keeps a named door draft through a failed override read or an empty rail, and still drops it on a real move', async () => {
  const overrides: Record<string, string> = { research: 'http://door-a.invalid:9119' }
  useProfileDoor(overrides)
  const refreshOverrides = () => refreshProfileRemoteOverrides(['default', 'research'])
  await refreshOverrides()

  await selectConnection('local')
  selectProfile('research')
  await vi.waitFor(() => expect($activeGatewayProfile.get()).toBe('research'))
  typeDraft('typed for door A', [file('door-a.png')])

  // Unknown, not a removal: the bridge read fails, then the rail reloads with no profiles yet.
  const read = window.hermesDesktop.getConnectionConfig!
  window.hermesDesktop.getConnectionConfig = vi.fn(async () => {
    throw new Error('bridge unavailable')
  })
  await refreshOverrides()
  await refreshProfileRemoteOverrides([])
  window.hermesDesktop.getConnectionConfig = read
  expect(shownDraft()).toBe('typed for door A')
  expect(shownFiles()).toEqual(['door-a.png'])

  // The same endpoint read again keeps it; an authoritative re-point still drops it.
  await refreshOverrides()
  expect(shownDraft()).toBe('typed for door A')
  overrides.research = 'http://door-b.invalid:9119'
  await refreshOverrides()
  expect(shownDraft()).toBe('')
  expect(shownFiles()).toEqual([])
})

it("keeps the explicit This-device route's draft apart from a named profile's override", async () => {
  const overrides: Record<string, string> = { research: 'http://door-a.invalid:9119' }
  useProfileDoor(overrides)
  await refreshProfileRemoteOverrides(['default', 'research'])

  await selectConnection('local')
  newSessionInAgent({ connectionId: 'local', profile: 'research' })
  await ensureGatewayAgent('local', 'research')
  expect(newChatOwnerKey()).toBe('local::research')
  typeDraft('explicit local research')

  overrides.research = 'http://door-b.invalid:9119'
  await refreshProfileRemoteOverrides(['default', 'research'])
  expect(shownDraft()).toBe('explicit local research')
})

// The new-chat composer the user sees: the real draft hook, scoped to the live fresh-draft key.
function mountNewChatComposer() {
  let draft!: ReturnType<typeof useComposerDraft>

  function NewChatComposer() {
    const key = useStore($freshDraftKey)

    draft = useComposerDraft({
      activeQueueSessionKey: key,
      focusKey: null,
      inputDisabled: false,
      queueEditRef: { current: null },
      sessionId: null
    })

    return createElement('div', { contentEditable: true, 'data-slot': 'composer-rich-input', ref: draft.editorRef })
  }

  const editor = () => draft.editorRef.current!

  const view = render(createElement(NewChatComposer))

  return {
    files: () => mainComposerScope.$attachments.get().map(attachment => attachment.label),
    text: () => composerPlainText(editor()),
    type: (text: string, attachments: ComposerAttachment[] = []) => {
      editor().textContent = text
      attachments.forEach(attachment => mainComposerScope.add(attachment))
    },
    unmount: () => {
      view.unmount()
      cleanup()
      mainComposerScope.clear()
    }
  }
}

it('moves the composer off a new chat whose endpoint was edited or removed, and keeps what is typed next', async () => {
  await selectConnection('homelab')
  const composer = mountNewChatComposer()

  try {
    composer.type('typed for the old Home endpoint', [file('old-home.png')])
    const staleKey = freshDraftScope()

    // Home is re-pointed while its new chat is on screen (owner read before disposal).
    act(() => forgetFreshDraftsForConnection('homelab', newChatOwnerKey()))
    expect(composer.text()).toBe('')
    expect(composer.files()).toEqual([])
    expect(freshDraftScope()).not.toBe(staleKey)

    // What the user types next belongs to the edited Home and survives a round trip.
    composer.type('typed for the new Home endpoint', [file('new-home.png')])
    await act(() => selectConnection('local'))
    expect(composer.text()).toBe('')
    await act(() => selectConnection('homelab'))
    expect(composer.text()).toBe('typed for the new Home endpoint')
    expect(composer.files()).toEqual(['new-home.png'])

    // Another machine's edit leaves this draft alone.
    const homeKey = freshDraftScope()
    act(() => forgetFreshDraftsForConnection('work', newChatOwnerKey()))
    expect(freshDraftScope()).toBe(homeKey)
    expect(composer.text()).toBe('typed for the new Home endpoint')

    // Home removed while its new chat is on screen: nothing of it stays to be sent.
    act(() => forgetFreshDraftsForConnection('homelab', newChatOwnerKey()))
    expect(composer.text()).toBe('')
    expect(composer.files()).toEqual([])
    expect(takeSessionDraft(null).text).toBe('')
  } finally {
    composer.unmount()
  }
})
