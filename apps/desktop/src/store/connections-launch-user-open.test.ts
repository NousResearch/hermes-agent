// @vitest-environment jsdom
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopAgentRoster, DesktopConnectionsRegistry } from '@/global'
import type * as ProfileStore from '@/store/profile'

import { deferred } from '../test/deferred'

// The launch restore onto the last-used gateway dials while the window already
// shows the source main opened first, so the person can open a chat before it
// lands. A chat they opened is theirs: the restore gives way. A chat selected
// on its own (the cold-start route resume) is not, and the restore still lands.

const $activeGatewayProfile = atom('default')
const $freshSessionRequest = atom(0)
const $activeSessionId = atom<null | string>(null)
const $selectedStoredSessionId = atom<null | string>(null)

const $connection = atom<null | {
  connectionId?: string
  mode?: 'local' | 'remote'
  profile?: string
  registryScoped?: boolean
}>(null)

const ensureGatewayAgent = vi.fn(
  async (connectionId: null | string, profile: string, options?: { beforeActivate?: () => boolean }) => {
    if (options?.beforeActivate && !options.beforeActivate()) {
      return
    }

    $connection.set({ connectionId: connectionId ?? undefined, mode: 'remote', profile, registryScoped: true })
  }
)

const requestFreshSession = vi.fn()
const openGatewayAgent = vi.fn(async (_connectionId: string, _profile: string): Promise<void> => undefined)

vi.mock('@/store/session', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  $connection,
  $activeSessionId,
  $selectedStoredSessionId,
  setActiveSessionId: (id: null | string) => $activeSessionId.set(id),
  setSelectedStoredSessionId: (id: null | string) => $selectedStoredSessionId.set(id)
}))
vi.mock('@/store/project-scope', () => ({ exitProjectScope: vi.fn() }))
vi.mock('@/store/gateway-switch', () => ({ supersedeGatewaySwitch: vi.fn() }))
vi.mock('@/store/profile', async importOriginal => {
  // Keep the real selection listener and draft clock: automatic resumes are not draft intent.
  const { captureNewChatSource, currentNewChatIntent } = await importOriginal<typeof ProfileStore>()

  return {
    $activeGatewayProfile,
    $freshSessionRequest,
    $newChatConnectionId: atom(null),
    $newChatProfile: atom(null),
    $newChatRoute: atom(null),
    $showAllProfiles: atom(false),
    captureNewChatSource,
    currentNewChatIntent,
    ensureGatewayAgent,
    isLegacyNewChatProfile: () => false,
    normalizeProfileKey: (name: null | string | undefined) => (name ?? '').trim() || 'default',
    openGatewayAgent,
    pinLegacyNewChatProfile: vi.fn(),
    refreshActiveProfile: vi.fn(async () => undefined),
    requestFreshSession
  }
})

// The mocked modules close over initialized atoms above; static imports run before those exist.
const { _resetConnectionsForTests, initializeConnectionsRegistry } = await import('./connections')
const { clearSessionDraft, stashSessionDraft } = await import('./composer')
const { _resetFleetRosterForTests } = await import('./fleet-roster')
const { _resetUserSessionOpenForTests, noteUserSessionOpen } = await import('./session-open-intent')

const registry: DesktopConnectionsRegistry = {
  connections: [
    { id: 'local', kind: 'local', label: 'This device', tokenPreview: null, tokenSet: false },
    { id: 'box', kind: 'ssh', label: 'Box', tokenPreview: null, tokenSet: false }
  ],
  lastUsed: 'box',
  launchMode: 'last-used',
  primary: 'local',
  secureTokenStorage: true,
  version: 2
}

const reachable: DesktopAgentRoster = {
  agents: [],
  sources: [
    { connectionId: 'local', kind: 'local', label: 'This device', reachable: true },
    { connectionId: 'box', kind: 'ssh', label: 'Box', reachable: true, error: 'connect-on-demand' }
  ]
}

const setLastUsed = vi.fn(async (id: string) => ({ ok: true, registry: { ...registry, lastUsed: id } }))

beforeEach(() => {
  localStorage.clear()
  _resetConnectionsForTests()
  _resetFleetRosterForTests()
  _resetUserSessionOpenForTests()
  $connection.set({ connectionId: 'local', mode: 'local', registryScoped: true })
  $activeGatewayProfile.set('default')
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  ensureGatewayAgent.mockClear()
  openGatewayAgent.mockReset()
  requestFreshSession.mockClear()
  setLastUsed.mockClear()
  vi.stubGlobal('window', {
    hermesDesktop: {
      api: vi.fn(async () => ({ profiles: [] })),
      connections: { list: vi.fn(async () => registry), setLastUsed },
      getAgentRoster: async () => reachable
    },
    localStorage,
    location: window.location
  })
})

afterEach(() => {
  clearSessionDraft(null)
  vi.unstubAllGlobals()
})

function leftUnsentNewChat(owner: null | { connectionId: null | string; profile: string }): void {
  localStorage.setItem('hermes.desktop.leftOnNewChat', JSON.stringify({ owner, shown: true }))
  stashSessionDraft(null, 'not sent yet', [])
}

async function bootWhile(select: () => void): Promise<void> {
  const dial = deferred<void>()
  openGatewayAgent.mockReturnValueOnce(dial.promise)

  const boot = initializeConnectionsRegistry()
  await vi.waitFor(() => expect(openGatewayAgent).toHaveBeenCalledWith('box', 'default'))
  select()
  dial.resolve()
  await boot
}

describe('launch restore onto the last-used gateway', () => {
  it('never closes a chat the person opened while it dialed', async () => {
    await bootWhile(() => {
      // openSession marks the intent at the click; the resume binds later.
      noteUserSessionOpen()
      $selectedStoredSessionId.set('opened-by-user')
    })

    expect($selectedStoredSessionId.get()).toBe('opened-by-user')
    expect($connection.get()?.connectionId).toBe('local')
    expect(setLastUsed).not.toHaveBeenCalled()
  })

  it('still lands over a chat selected automatically, as the cold-start route resume does', async () => {
    await bootWhile(() => $selectedStoredSessionId.set('resumed-from-route'))

    expect($connection.get()?.connectionId).toBe('box')
    expect($selectedStoredSessionId.get()).toBeNull()
    expect(setLastUsed).toHaveBeenCalledWith('box')
  })
  it('never closes a chat the person opened before the registry began initializing', async () => {
    // The connecting overlay lifts at the socket open while config still
    // loads, so a populated sidebar row can be clicked before boot reaches
    // initializeConnectionsRegistry.
    const dial = deferred<void>()
    openGatewayAgent.mockReturnValueOnce(dial.promise)
    noteUserSessionOpen()
    $selectedStoredSessionId.set('early-click')

    const boot = initializeConnectionsRegistry()
    dial.resolve()
    await boot

    expect($selectedStoredSessionId.get()).toBe('early-click')
    expect($connection.get()?.connectionId).toBe('local')
    expect(setLastUsed).not.toHaveBeenCalled()
  })

  it('never takes over a new chat the person started before the registry began initializing', async () => {
    // Same gap, other door: an agent's "+" (or any New chat) starts a draft and
    // the first send binds it, all before boot reaches the registry. Reading the
    // fresh-draft count as the baseline there made that chat the baseline, and
    // the restore replaced it with a blank draft on the launch source.
    $freshSessionRequest.set($freshSessionRequest.get() + 1)
    $activeSessionId.set('started-by-user')

    await initializeConnectionsRegistry()

    expect($activeSessionId.get()).toBe('started-by-user')
    expect($connection.get()?.connectionId).toBe('local')
    expect(openGatewayAgent).not.toHaveBeenCalled()
    expect(setLastUsed).not.toHaveBeenCalled()
  })

  it.each([{ connectionId: 'local', profile: 'work' }, { connectionId: null, profile: 'work' }])(
    'steps aside for an unsent new chat that names its agent: $connectionId',
    async owner => {
      leftUnsentNewChat(owner)
      await initializeConnectionsRegistry()

      expect(requestFreshSession).not.toHaveBeenCalled()
      expect($connection.get()?.connectionId).toBe('local')
    }
  )

  it('steps aside for a message typed while it dialed', async () => {
    await bootWhile(() => leftUnsentNewChat({ connectionId: 'local', profile: 'default' }))

    expect(requestFreshSession).not.toHaveBeenCalled()
    expect($connection.get()?.connectionId).toBe('local')
  })

  it.each([null, { connectionId: 'removed-since', profile: 'work' }])(
    'takes along an unsent new chat no saved agent claims: %o',
    async owner => {
      leftUnsentNewChat(owner)
      await initializeConnectionsRegistry()

      expect($connection.get()?.connectionId).toBe('box')
      expect(requestFreshSession.mock.calls).toEqual([[{ preserveRoute: false, rotateFreshDraftKey: false }]])
    }
  )
})
