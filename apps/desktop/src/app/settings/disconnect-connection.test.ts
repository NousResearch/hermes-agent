// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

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

import { disconnectSavedConnection } from './disconnect-connection'

const { selectConnection, setConnectionsRegistry } = vi.hoisted(() => ({
  selectConnection: vi.fn().mockResolvedValue(undefined),
  setConnectionsRegistry: vi.fn()
}))

const { remoteCloseSaved } = vi.hoisted(() => ({ remoteCloseSaved: vi.fn() }))
const { reloadWithoutLaunchRoute } = vi.hoisted(() => ({ reloadWithoutLaunchRoute: vi.fn() }))

vi.mock('@/store/windows', async importOriginal => ({
  ...(await importOriginal<object>()),
  reloadWithoutLaunchRoute
}))

vi.mock('@/app/right-sidebar/terminal/remote-terminal-api', () => ({
  forgetRemoteTerminalApi: vi.fn(),
  terminalApiFor: (gateway?: { connectionId: string }) =>
    gateway?.connectionId === 'conn-b' ? { closeSaved: remoteCloseSaved } : undefined
}))

vi.mock('@/store/connections', () => ({
  selectConnection,
  setConnectionsRegistry
}))

describe('disconnectSavedConnection', () => {
  afterEach(() => {
    selectConnection.mockClear()
    setConnectionsRegistry.mockClear()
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
    const registry = { version: 2, connections: [{ id: 'conn-b', kind: 'cloud', label: 'Beta' }], primary: 'conn-b' }
    const remove = vi.fn().mockResolvedValue({ ok: true, registry })
    const resetBootstrap = vi.fn()
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { connections: { remove }, remoteOnlyBackend: true, resetBootstrap }
    })

    await disconnectSavedConnection('conn-a', { activeConnectionId: 'conn-a' })

    expect(selectConnection).toHaveBeenCalledExactlyOnceWith('conn-b', { preserveRoute: true })
    expect(resetBootstrap).not.toHaveBeenCalled()
  })

  it('returns to setup on Light when the last agent goes away, never selecting This device', async () => {
    const registry = { version: 2, connections: [], primary: '' }
    const remove = vi.fn().mockResolvedValue({ ok: true, registry })
    const resetBootstrap = vi.fn().mockResolvedValue({ ok: true })
    const retry = vi.fn()
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { connections: { remove }, remoteOnlyBackend: true, resetBootstrap }
    })
    const unregister = registerBootRetry(retry)
    try {
      await disconnectSavedConnection('conn-a', { activeConnectionId: 'conn-a' })
      expect(selectConnection).not.toHaveBeenCalled()
      expect(resetBootstrap).toHaveBeenCalledOnce()
      expect(retry).toHaveBeenCalledOnce()
    } finally {
      unregister()
    }
  })

  it('drops the removed gateway from a second window opened on it instead of dialing it again', async () => {
    const registry = { version: 2, connections: [], primary: '' }
    const remove = vi.fn().mockResolvedValue({ ok: true, registry })
    const resetBootstrap = vi.fn().mockResolvedValue({ ok: true })
    const retry = vi.fn()
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { connections: { remove }, remoteOnlyBackend: true, resetBootstrap }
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
