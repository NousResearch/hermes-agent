// @vitest-environment jsdom
import { afterEach, describe, expect, it, onTestFinished, vi } from 'vitest'

import { $terminals } from '@/app/right-sidebar/terminal/terminals'
import { registerBootRetry } from '@/store/boot'
import {
  $freshSessionRequest,
  $newChatConnectionId,
  $newChatProfile,
  $newChatRoute,
  captureNewChatSource
} from '@/store/profile'
import { $projectScope, ALL_PROJECTS } from '@/store/project-scope'
import {
  $activeSessionId,
  $selectedStoredSessionId,
  setActiveSessionId,
  setSelectedStoredSessionId
} from '@/store/session'

import { disconnectSavedConnection, leaveRemovedConnection } from './disconnect-connection'

// A window's kind is read once and cached, so a chat pop-out is stated here, not in the URL.
const kind = vi.hoisted(() => ({ popOut: false }))
const { active, pending, refreshConnectionsRegistry, selectConnection, setConnectionsRegistry } = await vi.hoisted(
  async () => {
    const { atom } = await import('nanostores')
    return {
      active: atom<null | string>(null),
      pending: atom<null | string>(null),
      refreshConnectionsRegistry: vi.fn(),
      selectConnection: vi.fn().mockResolvedValue(undefined),
      setConnectionsRegistry: vi.fn()
    }
  }
)

const { remoteCloseSaved } = vi.hoisted(() => ({ remoteCloseSaved: vi.fn() }))
const { reloadWithoutLaunchRoute, restartOnConnection } = vi.hoisted(() => ({
  reloadWithoutLaunchRoute: vi.fn(),
  restartOnConnection: vi.fn()
}))

vi.mock('@/store/windows', async importOriginal => {
  const real = await importOriginal<{ isMainWindow: () => boolean }>()
  const isMainWindow = () => !kind.popOut && real.isMainWindow()
  return { ...real, isMainWindow, reloadWithoutLaunchRoute, restartOnConnection }
})

vi.mock('@/app/right-sidebar/terminal/remote-terminal-api', () => ({
  forgetRemoteTerminalApi: vi.fn(),
  terminalApiFor: (gateway?: { connectionId: string }) =>
    gateway?.connectionId === 'conn-b' ? { closeSaved: remoteCloseSaved } : undefined
}))

vi.mock('@/store/connections', () => ({
  $activeConnectionId: active,
  $pendingConnectionId: pending,
  refreshConnectionsRegistry,
  selectConnection,
  setConnectionsRegistry
}))

describe('disconnectSavedConnection', () => {
  afterEach(() => {
    selectConnection.mockClear()
    setConnectionsRegistry.mockClear()
    reloadWithoutLaunchRoute.mockClear()
    restartOnConnection.mockClear()
    active.set(null)
    setActiveSessionId(null)
    setSelectedStoredSessionId(null)
    $projectScope.set(ALL_PROJECTS)
    $newChatRoute.set(null)
    $newChatProfile.set(null)
    captureNewChatSource(null)
  })

  it('clears only the removed inactive connection draft binding without disturbing another active connection chat or project', async () => {
    const nextRegistry = {
      connections: [
        { id: 'local', kind: 'local', label: 'This device', tokenPreview: null, tokenSet: false },
        { id: 'conn-b', kind: 'cloud', label: 'Beta', tokenPreview: null, tokenSet: false, url: 'https://b.example' }
      ],
      primary: 'local',
      secureTokenStorage: true,
      version: 2 as const
    }
    const remove = vi.fn().mockResolvedValue({ ok: true, registry: nextRegistry })

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { connections: { remove } }
    })

    // User has an open conversation and active project on conn-b, while an older draft pin still points at conn-a.
    setActiveSessionId('sess-b')
    setSelectedStoredSessionId('stored-b')
    $projectScope.set('proj-b')
    $newChatRoute.set({ connectionId: 'conn-a', profile: 'work' })
    $newChatProfile.set('work')
    captureNewChatSource('conn-a')
    const freshBefore = $freshSessionRequest.get()

    await disconnectSavedConnection('conn-a', { activeConnectionId: 'conn-b' })

    expect(remove).toHaveBeenCalledExactlyOnceWith('conn-a')
    expect(selectConnection).not.toHaveBeenCalled()
    expect($newChatRoute.get()).toBeNull()
    expect($newChatConnectionId.get()).toBeNull()
    expect($newChatProfile.get()).toBeNull()
    expect($activeSessionId.get()).toBe('sess-b')
    expect($selectedStoredSessionId.get()).toBe('stored-b')
    expect($projectScope.get()).toBe('proj-b')
    expect($freshSessionRequest.get()).toBe(freshBefore)
  })

  it('switches to the remaining Cloud agent on Light without restarting setup', async () => {
    active.set('conn-a')
    selectConnection.mockImplementationOnce(async (id: string) => active.set(id))
    const registry = { version: 2, connections: [{ id: 'conn-b', kind: 'cloud', label: 'Beta' }], primary: 'conn-b' }
    const remove = vi.fn().mockResolvedValue({ ok: true, registry })
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { connections: { remove }, remoteOnlyBackend: true }
    })

    await disconnectSavedConnection('conn-a', { activeConnectionId: 'conn-a' })

    expect(selectConnection).toHaveBeenCalledExactlyOnceWith('conn-b', { preserveRoute: true })
  })

  it('returns to setup on Light when the last agent goes away, never selecting This device', async () => {
    active.set('conn-a')
    const registry = { version: 2, connections: [], primary: '' }
    const remove = vi.fn().mockResolvedValue({ ok: true, registry })
    const retry = vi.fn()
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { connections: { remove }, remoteOnlyBackend: true }
    })
    const unregister = registerBootRetry(retry)
    try {
      await disconnectSavedConnection('conn-a', { activeConnectionId: 'conn-a' })
      expect(selectConnection).not.toHaveBeenCalled()
      expect(retry).toHaveBeenCalledOnce()
    } finally {
      unregister()
    }
  })

  it('drops the removed gateway from a second window opened on it instead of dialing it again', async () => {
    active.set('conn-a')
    const registry = { version: 2, connections: [], primary: '' }
    const remove = vi.fn().mockResolvedValue({ ok: true, registry })
    const retry = vi.fn()
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { connections: { remove }, remoteOnlyBackend: true }
    })
    const unregister = registerBootRetry(retry)
    window.history.replaceState(null, '', '/?peer=1&profile=default&connectionId=conn-a')
    try {
      await disconnectSavedConnection('conn-a', { activeConnectionId: 'conn-a' })
      expect(reloadWithoutLaunchRoute).toHaveBeenCalledOnce()
      expect(retry).not.toHaveBeenCalled()
    } finally {
      unregister()
      window.history.replaceState(null, '', '/')
    }
  })

  describe('a Light window whose gateway was removed somewhere else', () => {
    const left = { version: 2, connections: [{ id: 'conn-b', kind: 'cloud', label: 'Beta' }], primary: 'conn-b' }
    const none = { version: 2, connections: [], primary: '' }
    const retry = vi.fn()
    const resetBootstrap = vi.fn(async () => ({ ok: true }))
    interface Case {
      light?: boolean
      on?: string
      popOut?: boolean
    }

    const open = (search: string, registry: object, remoteOnlyBackend = true) => {
      const remove = vi.fn(async () => {
        // Electron tells every window before it answers the one that asked.
        await leaveRemovedConnection('conn-a')
        return { ok: true, registry }
      })
      Object.defineProperty(window, 'hermesDesktop', {
        configurable: true,
        value: { connections: { remove }, remoteOnlyBackend, resetBootstrap }
      })
      window.history.replaceState(null, '', search)
      active.set('conn-a')
      refreshConnectionsRegistry.mockResolvedValue(registry)
      selectConnection.mockImplementation(async (id: string) => active.set(id))
      onTestFinished(registerBootRetry(retry))
      onTestFinished(() => {
        active.set(null)
        pending.set(null)
        selectConnection.mockReset().mockResolvedValue(undefined)
        kind.popOut = false
        window.history.replaceState(null, '', '/')
        refreshConnectionsRegistry.mockReset()
        retry.mockReset()
      })
    }

    it.each([
      ['the main window', '/', { retry: 1, reload: 0 }],
      ['a second window', '/?peer=1&profile=default&connectionId=conn-a', { retry: 0, reload: 1 }],
      ['a second window that has left its launch gateway', '/?peer=1', { retry: 0, reload: 1 }]
    ])('returns %s to setup when no gateway is left', async (_name, search, calls) => {
      open(search, none)
      await leaveRemovedConnection('conn-a')
      expect(retry).toHaveBeenCalledTimes(calls.retry)
      expect(reloadWithoutLaunchRoute).toHaveBeenCalledTimes(calls.reload)
      expect(selectConnection).not.toHaveBeenCalled()
    })

    it.each([
      ['the primary one', left],
      ['any one, when full Desktop made its own agent primary', { ...left, primary: '' }]
    ])('moves to a gateway that is still saved: %s', async (_name, registry) => {
      open('/?peer=1&profile=default&connectionId=conn-a', registry)
      await leaveRemovedConnection('conn-a')
      // Not the route it was on: that chat lives on the removed gateway.
      expect(selectConnection).toHaveBeenCalledExactlyOnceWith('conn-b', { preserveRoute: false })
      expect(reloadWithoutLaunchRoute).not.toHaveBeenCalled()
    })

    it.each([
      ['told by another window', () => leaveRemovedConnection('conn-a')],
      ['removing it itself', () => disconnectSavedConnection('conn-a', { activeConnectionId: 'conn-a' })]
    ])('starts over on the other gateway when that does not answer: %s', async (_name, leave) => {
      open('/', left)
      resetBootstrap.mockReset().mockRejectedValue(new Error('main is busy'))
      selectConnection.mockReset().mockRejectedValue(new Error('offline'))
      await leave()
      expect(resetBootstrap).toHaveBeenCalledOnce()
      expect(reloadWithoutLaunchRoute).toHaveBeenCalledOnce()
    })

    describe('while the user is switching to another gateway', () => {
      const both = { ...left, connections: [...left.connections, { id: 'conn-c', kind: 'remote', label: 'Gamma' }] }
      const pick = () => pending.set('conn-c')
      const land = (id: string) => {
        active.set(id)
        pending.set(null)
      }
      const flush = () => new Promise(resolve => setTimeout(resolve, 0))

      it.each([
        ['told by another window', () => leaveRemovedConnection('conn-a')],
        ['removing it itself', () => disconnectSavedConnection('conn-a', { activeConnectionId: 'conn-a' })]
      ])('goes where they picked: %s', async (_name, leave) => {
        open('/', both)
        pick()
        const leaving = leave()
        await flush()
        expect(selectConnection).not.toHaveBeenCalled()

        land('conn-c')
        await leaving
        expect(selectConnection).not.toHaveBeenCalled()
        expect(restartOnConnection).not.toHaveBeenCalled()
      })

      it('stays where they went before the removal was done', async () => {
        open('/', both)
        window.hermesDesktop.connections!.remove = vi.fn(async () => (active.set('conn-c'), { ok: true, registry: both }) as never)
        await disconnectSavedConnection('conn-a', { activeConnectionId: 'conn-a' })
        expect(selectConnection).not.toHaveBeenCalled()
      })

      it('moves to a saved gateway when their pick fails', async () => {
        open('/', both)
        pick()
        const leaving = leaveRemovedConnection('conn-a')
        await flush()
        land('conn-a')
        await leaving
        expect(selectConnection).toHaveBeenCalledExactlyOnceWith('conn-b', { preserveRoute: false })
      })

      it('goes where they pick during the move', async () => {
        open('/', both)
        // The newer pick supersedes the move, which then ends without an error.
        selectConnection.mockReset().mockImplementation(async () => pick())
        const leaving = leaveRemovedConnection('conn-a')
        await flush()
        expect(restartOnConnection).not.toHaveBeenCalled()
        land('conn-c')
        await leaving
        expect(restartOnConnection).not.toHaveBeenCalled()
      })

      // Startup dials the primary by itself; any other gateway has to be named.
      const primary = () => reloadWithoutLaunchRoute.mock.calls.length === 1
      const named = (id: string) => () => restartOnConnection.mock.calls.join() === id

      it.each([
        ['their pick', pick, both, named('conn-c')],
        ['a pick that is not saved any more', () => pending.set('conn-gone'), both, primary],
        ['the move itself', () => undefined, both, primary],
        ['a move with no primary', () => undefined, { ...both, primary: '' }, named('conn-b')]
      ])('leaves within five seconds however long %s takes', async (_name, begin, registry, landed) => {
        vi.useFakeTimers()
        onTestFinished(() => void vi.useRealTimers())
        open('/?peer=1', registry)
        selectConnection.mockReset().mockImplementation((id: string) => (pending.set(id), new Promise(() => undefined)))
        begin()
        void leaveRemovedConnection('conn-a')
        await vi.advanceTimersByTimeAsync(4_900)
        expect(landed()).toBe(false)
        await vi.advanceTimersByTimeAsync(200)
        expect(landed()).toBe(true)
        expect(reloadWithoutLaunchRoute.mock.calls.length + restartOnConnection.mock.calls.length).toBe(1)
      })
    })

    it.each([
      ['it is on another gateway', { on: 'conn-b' }],
      ['it is full Desktop, which keeps its own behavior', { light: false }],
      ['it is a chat popped out of another window', { popOut: true }]
    ])('stays put when %s', async (_name, { light = true, on = 'conn-a', popOut = false }: Case) => {
      open('/', none, light)
      active.set(on)
      kind.popOut = popOut
      await leaveRemovedConnection('conn-a')
      expect(retry).not.toHaveBeenCalled()
      expect(reloadWithoutLaunchRoute).not.toHaveBeenCalled()
      expect(selectConnection).not.toHaveBeenCalled()
    })

    it('does not move twice in the window that removed it', async () => {
      open('/', none)
      await disconnectSavedConnection('conn-a', { activeConnectionId: 'conn-a' })
      expect(retry).toHaveBeenCalledOnce()

      // A gateway added back under the same name can be removed elsewhere later.
      await leaveRemovedConnection('conn-a')
      expect(retry).toHaveBeenCalledTimes(2)
    })
  })

  it('soft re-homes an active disconnected connection back to local with preserveRoute', async () => {
    const nextRegistry = {
      connections: [{ id: 'local', kind: 'local', label: 'This device', tokenPreview: null, tokenSet: false }],
      primary: 'local',
      secureTokenStorage: true,
      version: 2 as const
    }
    const remove = vi.fn().mockResolvedValue({ ok: true, registry: nextRegistry })

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { connections: { remove } }
    })

    $newChatRoute.set({ connectionId: 'conn-a', profile: 'default' })
    captureNewChatSource('conn-a')

    await disconnectSavedConnection('conn-a', { activeConnectionId: 'conn-a' })

    expect(remove).toHaveBeenCalledExactlyOnceWith('conn-a')
    expect(selectConnection).toHaveBeenCalledExactlyOnceWith('local', { preserveRoute: true })
    expect($newChatRoute.get()).toBeNull()
    expect($newChatConnectionId.get()).toBeNull()
  })

  it("removing a machine ends its terminals' shells there before its credential goes", async () => {
    const order: string[] = []
    remoteCloseSaved.mockImplementation(async (id: string) => (order.push(`close ${id}`), true))

    const remove = vi.fn(async () => {
      order.push('remove')

      return {
        ok: true,
        registry: { connections: [], primary: 'local', secureTokenStorage: true, version: 2 as const }
      }
    })

    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { connections: { remove } } })
    $terminals.set([
      { auto: true, connectionId: 'conn-b', cwd: '', id: 'beta-shell', kind: 'user', title: 'bash' },
      { auto: true, connectionId: 'local', cwd: '', id: 'local-shell', kind: 'user', title: 'bash' }
    ])

    await disconnectSavedConnection('conn-b', { activeConnectionId: 'local' })

    expect(order).toEqual(['close beta-shell', 'remove'])
    expect($terminals.get().map(term => term.id)).toEqual(['local-shell'])
    $terminals.set([])
  })
})
