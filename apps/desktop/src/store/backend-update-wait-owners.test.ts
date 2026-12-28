// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $backendUpdateWait, refreshBackendUpdatePreflight, resetBackendUpdateWait } from '@/store/backend-update-wait'
import { cloudOwnsUpdates } from '@/store/cloud-updates'
import { $connectionsRegistry } from '@/store/connections'
import { $connection } from '@/store/session'
import {
  $backendUpdateApply,
  $backendUpdateStatus,
  $updateApply,
  $updateOverlayOpen,
  applyBackendUpdate,
  applyEverythingUpdate,
  checkBackendUpdates,
  forceBackendUpdate,
  resetUpdateApplyState,
  startActiveUpdate
} from '@/store/updates'

const updateHermesMock = vi.fn()
const getActionStatusMock = vi.fn()
const getUpdateActiveWorkMock = vi.fn()
const checkHermesUpdateMock = vi.fn()

vi.mock('@/hermes', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()

  return {
    ...actual,
    checkHermesUpdate: (...args: unknown[]) => checkHermesUpdateMock(...args),
    getActionStatus: (...args: unknown[]) => getActionStatusMock(...args),
    getUpdateActiveWork: (...args: unknown[]) => getUpdateActiveWorkMock(...args),
    updateHermes: (...args: unknown[]) => updateHermesMock(...args)
  }
})

// The everything-flow asks each other machine for its own version (`@/api/system`) and updates
// only the ones behind; here every machine answers that an update is waiting.
vi.mock('@/api/system', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  checkHermesUpdate: () =>
    Promise.resolve({
      behind: 2,
      can_apply: true,
      current_version: '1.0.2',
      install_method: 'git',
      update_available: true
    })
}))

vi.mock('@/store/gateway-reconnect', () => ({
  reconnectGateway: vi.fn().mockResolvedValue(undefined)
}))

describe('backend update wait multi-owner & dialog scoping (HADESK-425)', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.clearAllMocks()
    $connection.set({
      baseUrl: 'http://remote:8443',
      connectionId: 'remote-1',
      isFullscreen: false,
      logs: [],
      mode: 'remote',
      nativeOverlayWidth: 0,
      profile: 'default',
      token: 'tok',
      windowButtonPosition: { x: 0, y: 0 },
      wsUrl: 'ws://remote:8443/api/ws'
    })
    $updateOverlayOpen.set(true)
    resetUpdateApplyState()
    resetBackendUpdateWait()
    checkHermesUpdateMock.mockResolvedValue({
      behind: 0,
      can_apply: true,
      commits: [],
      current_version: '0.24.0',
      install_method: 'git',
      latest_version: '0.24.0',
      supported: true,
      update_available: false
    })
  })

  afterEach(() => {
    vi.useRealTimers()
    resetUpdateApplyState()
    resetBackendUpdateWait()
  })

  it('clears previous owner preflight tasks while rechecking a new owner and blocks Force while loading', async () => {
    const ownerA = { baseUrl: 'http://machine-a:8443', connectionId: 'conn-a', profile: 'default', token: 'tok-a' }
    const ownerB = { baseUrl: 'http://machine-b:8443', connectionId: 'conn-b', profile: 'default', token: 'tok-b' }

    getUpdateActiveWorkMock.mockResolvedValueOnce({
      active_work: [{ kind: 'chat', profile: 'default', session_id: 's-a', title: 'Machine A work' }],
      count: 1
    })
    await refreshBackendUpdatePreflight(ownerA, 'remote')
    expect($backendUpdateWait.get().preflightWork).toHaveLength(1)
    expect($backendUpdateWait.get().preflightOwner?.connectionId).toBe('conn-a')

    let resolveB!: (value: { active_work: never[]; count: number }) => void
    getUpdateActiveWorkMock.mockReturnValueOnce(
      new Promise(resolve => {
        resolveB = resolve
      })
    )

    const pendingB = refreshBackendUpdatePreflight(ownerB, 'remote')
    expect($backendUpdateWait.get().preflightLoading).toBe(true)
    expect($backendUpdateWait.get().preflightWork).toEqual([])

    await forceBackendUpdate()
    expect(updateHermesMock).not.toHaveBeenCalled()

    resolveB({ active_work: [], count: 0 })
    await pendingB
    expect($backendUpdateWait.get().preflightLoading).toBe(false)
    expect($backendUpdateWait.get().preflightOwner?.connectionId).toBe('conn-b')
  })

  it('preserves a running background backend update wait when closing a client error or manual view', async () => {
    updateHermesMock.mockResolvedValueOnce({ action_id: 'act-bg-keep', name: 'hermes-update', ok: true, pid: 505 })
    getActionStatusMock.mockResolvedValue({
      action_id: 'act-bg-keep',
      active_work: [{ kind: 'chat', profile: 'default', session_id: 's-bg', title: 'Long task' }],
      can_cancel: true,
      exit_code: null,
      lines: ['  ⏳ still waiting for idle — 800s left'],
      name: 'hermes-update',
      pid: 505,
      running: true,
      wait_remaining_s: 800,
      waiting_for_idle: true
    })

    const run = applyBackendUpdate()
    await vi.advanceTimersByTimeAsync(1500)
    expect($backendUpdateApply.get().applying).toBe(true)
    expect($backendUpdateWait.get().waitingForIdle).toBe(true)
    expect($backendUpdateWait.get().actionId).toBe('act-bg-keep')

    $updateApply.set({
      applying: false,
      command: null,
      error: 'apply-failed',
      log: [],
      message: 'client fail',
      percent: null,
      stage: 'error'
    })
    resetUpdateApplyState('client')

    expect($updateApply.get().stage).toBe('idle')
    expect($backendUpdateApply.get().applying).toBe(true)
    expect($backendUpdateWait.get().waitingForIdle).toBe(true)
    expect($backendUpdateWait.get().actionId).toBe('act-bg-keep')

    getActionStatusMock.mockResolvedValueOnce({
      action_id: 'act-bg-keep',
      exit_code: 0,
      lines: ['=== hermes-update completed act-bg-keep ==='],
      name: 'hermes-update',
      pid: null,
      running: false
    })
    await vi.advanceTimersByTimeAsync(1500)
    await run
  })

  it('Update Everything excludes the completed backend leg machine instead of the newly focused machine after switching', async () => {
    const updateAll = vi.fn().mockResolvedValue({ results: [] })
    const prevDesktop = window.hermesDesktop
    const prevRegistry = $connectionsRegistry.get()
    window.hermesDesktop = {
      ...prevDesktop,
      connections: {
        ...prevDesktop?.connections,
        updateAll
      }
    } as typeof window.hermesDesktop

    try {
      $connectionsRegistry.set({
        activeId: 'conn-a',
        connections: [
          { id: 'local', label: 'Local', mode: 'local', url: '' },
          { id: 'conn-a', label: 'Machine A', mode: 'remote', url: 'http://machine-a:8443' },
          { id: 'conn-b', label: 'Machine B', mode: 'remote', url: 'http://machine-b:8443' }
        ]
      } as unknown as ReturnType<typeof $connectionsRegistry.get>)
      $connection.set({
        baseUrl: 'http://machine-a:8443',
        connectionId: 'conn-a',
        isFullscreen: false,
        logs: [],
        mode: 'remote',
        nativeOverlayWidth: 0,
        profile: 'default',
        token: 'tok-a',
        windowButtonPosition: { x: 0, y: 0 },
        wsUrl: 'ws://machine-a:8443/api/ws'
      })
      $backendUpdateStatus.set({
        behind: 1,
        commits: [],
        fetchedAt: Date.now(),
        supported: true,
        updateAvailable: true
      })

      getUpdateActiveWorkMock.mockResolvedValueOnce({
        active_work: [{ kind: 'chat', profile: 'default', session_id: 's-a', title: 'Task on A' }],
        count: 1
      })
      startActiveUpdate()
      await vi.waitFor(() => expect($backendUpdateWait.get().preflightWork).toHaveLength(1))

      updateHermesMock.mockResolvedValueOnce({ action_id: 'act-a', name: 'hermes-update', ok: true, pid: 601 })
      getActionStatusMock
        .mockResolvedValueOnce({
          action_id: 'act-a',
          active_work: [{ kind: 'chat', profile: 'default', session_id: 's-a', title: 'Task on A' }],
          can_cancel: true,
          exit_code: null,
          lines: ['  ⏳ still waiting for idle — 800s left'],
          name: 'hermes-update',
          pid: 601,
          running: true,
          wait_remaining_s: 800,
          waiting_for_idle: true
        })
        .mockResolvedValueOnce({
          action_id: 'act-a',
          exit_code: 0,
          lines: ['=== hermes-update completed act-a ==='],
          name: 'hermes-update',
          pid: null,
          running: false
        })

      const runA = applyBackendUpdate({
        owner: $backendUpdateWait.get().preflightOwner ?? undefined,
        ownerMode: $backendUpdateWait.get().preflightOwnerMode
      })
      await vi.advanceTimersByTimeAsync(1500)

      $connection.set({
        baseUrl: 'http://machine-b:8443',
        connectionId: 'conn-b',
        isFullscreen: false,
        logs: [],
        mode: 'remote',
        nativeOverlayWidth: 0,
        profile: 'default',
        token: 'tok-b',
        windowButtonPosition: { x: 0, y: 0 },
        wsUrl: 'ws://machine-b:8443/api/ws'
      })

      await vi.advanceTimersByTimeAsync(1500)
      await runA
      await vi.waitFor(() => expect(updateAll).toHaveBeenCalledTimes(1))

      expect(updateAll).toHaveBeenCalledWith(expect.objectContaining({ excludeIds: ['local', 'conn-a'] }))
    } finally {
      $connectionsRegistry.set(prevRegistry)
      window.hermesDesktop = prevDesktop
    }
  })

  it('Update Everything joining an already in-flight backend update excludes the in-flight machine after switching focus', async () => {
    const updateAll = vi.fn().mockResolvedValue({ results: [] })
    const prevDesktop = window.hermesDesktop
    const prevRegistry = $connectionsRegistry.get()
    window.hermesDesktop = {
      ...prevDesktop,
      connections: {
        ...prevDesktop?.connections,
        updateAll
      }
    } as typeof window.hermesDesktop

    try {
      $connectionsRegistry.set({
        activeId: 'conn-a',
        connections: [
          { id: 'local', label: 'Local', mode: 'local', url: '' },
          { id: 'conn-a', label: 'Machine A', mode: 'remote', url: 'http://machine-a:8443' },
          { id: 'conn-b', label: 'Machine B', mode: 'remote', url: 'http://machine-b:8443' }
        ]
      } as unknown as ReturnType<typeof $connectionsRegistry.get>)
      $connection.set({
        baseUrl: 'http://machine-a:8443',
        connectionId: 'conn-a',
        isFullscreen: false,
        logs: [],
        mode: 'remote',
        nativeOverlayWidth: 0,
        profile: 'default',
        token: 'tok-a',
        windowButtonPosition: { x: 0, y: 0 },
        wsUrl: 'ws://machine-a:8443/api/ws'
      })

      // 1. Machine A starts a standalone backend update and enters wait state.
      updateHermesMock.mockResolvedValueOnce({
        action_id: 'act-in-flight-a',
        name: 'hermes-update',
        ok: true,
        pid: 701
      })
      getActionStatusMock
        .mockResolvedValueOnce({
          action_id: 'act-in-flight-a',
          active_work: [{ kind: 'chat', profile: 'default', session_id: 's-a', title: 'Task on A' }],
          can_cancel: true,
          exit_code: null,
          lines: ['  ⏳ still waiting for idle — 800s left'],
          name: 'hermes-update',
          pid: 701,
          running: true,
          wait_remaining_s: 800,
          waiting_for_idle: true
        })
        .mockResolvedValueOnce({
          action_id: 'act-in-flight-a',
          exit_code: 0,
          lines: ['=== hermes-update completed act-in-flight-a ==='],
          name: 'hermes-update',
          pid: null,
          running: false
        })

      const runA = applyBackendUpdate()
      await vi.advanceTimersByTimeAsync(1500)

      // 2. User focuses Machine B, whose backend status reports already current,
      //    then starts Update Everything via startActiveUpdate().
      $connection.set({
        baseUrl: 'http://machine-b:8443',
        connectionId: 'conn-b',
        isFullscreen: false,
        logs: [],
        mode: 'remote',
        nativeOverlayWidth: 0,
        profile: 'default',
        token: 'tok-b',
        windowButtonPosition: { x: 0, y: 0 },
        wsUrl: 'ws://machine-b:8443/api/ws'
      })
      await checkBackendUpdates({ force: true })
      expect($backendUpdateStatus.get()?.updateAvailable).toBe(false)

      startActiveUpdate()
      // Must wait for Machine A's in-flight backend update rather than skipping straight to fan-out.
      await Promise.resolve()
      expect(updateAll).not.toHaveBeenCalled()

      await vi.advanceTimersByTimeAsync(1500)
      await runA
      await vi.waitFor(() => expect(updateAll).toHaveBeenCalledTimes(1))

      // Joined Machine A's in-flight update -> exclude conn-a, NOT newly focused conn-b!
      expect(updateAll).toHaveBeenCalledWith(expect.objectContaining({ excludeIds: ['local', 'conn-a'] }))
    } finally {
      $connectionsRegistry.set(prevRegistry)
      window.hermesDesktop = prevDesktop
    }
  })

  it('Update Everything awaits an in-flight remote backend update even after focusing a Hermes Cloud connection', async () => {
    const updateAll = vi.fn().mockResolvedValue({ results: [] })
    const prevDesktop = window.hermesDesktop
    const prevRegistry = $connectionsRegistry.get()
    window.hermesDesktop = {
      ...prevDesktop,
      connections: {
        ...prevDesktop?.connections,
        updateAll
      }
    } as typeof window.hermesDesktop

    try {
      $connectionsRegistry.set({
        activeId: 'conn-a',
        connections: [
          { id: 'local', label: 'Local', mode: 'local', url: '' },
          { id: 'conn-a', label: 'Machine A', mode: 'remote', url: 'http://machine-a:8443' },
          { id: 'conn-cloud', kind: 'hermes-cloud', label: 'Cloud', mode: 'remote', url: 'https://cloud.hermes.test' }
        ]
      } as unknown as ReturnType<typeof $connectionsRegistry.get>)
      $connection.set({
        baseUrl: 'http://machine-a:8443',
        connectionId: 'conn-a',
        isFullscreen: false,
        logs: [],
        mode: 'remote',
        nativeOverlayWidth: 0,
        profile: 'default',
        token: 'tok-a',
        windowButtonPosition: { x: 0, y: 0 },
        wsUrl: 'ws://machine-a:8443/api/ws'
      })

      updateHermesMock.mockResolvedValueOnce({
        action_id: 'act-cloud-switch',
        name: 'hermes-update',
        ok: true,
        pid: 702
      })
      getActionStatusMock
        .mockResolvedValueOnce({
          action_id: 'act-cloud-switch',
          active_work: [{ kind: 'chat', profile: 'default', session_id: 's-a', title: 'Task on A' }],
          can_cancel: true,
          exit_code: null,
          lines: ['  ⏳ still waiting for idle — 800s left'],
          name: 'hermes-update',
          pid: 702,
          running: true,
          wait_remaining_s: 800,
          waiting_for_idle: true
        })
        .mockResolvedValueOnce({
          action_id: 'act-cloud-switch',
          exit_code: 0,
          lines: ['=== hermes-update completed act-cloud-switch ==='],
          name: 'hermes-update',
          pid: null,
          running: false
        })

      const runA = applyBackendUpdate()
      await vi.advanceTimersByTimeAsync(1500)

      // Switch foreground to the Hermes Cloud connection while Machine A is still waiting.
      $connectionsRegistry.set({
        activeId: 'conn-cloud',
        connections: [
          { id: 'local', label: 'Local', mode: 'local', url: '' },
          { id: 'conn-a', label: 'Machine A', mode: 'remote', url: 'http://machine-a:8443' },
          { id: 'conn-cloud', kind: 'hermes-cloud', label: 'Cloud', mode: 'remote', url: 'https://cloud.hermes.test' }
        ]
      } as unknown as ReturnType<typeof $connectionsRegistry.get>)
      $connection.set({
        baseUrl: 'https://cloud.hermes.test',
        connectionId: 'conn-cloud',
        isFullscreen: false,
        logs: [],
        mode: 'remote',
        nativeOverlayWidth: 0,
        profile: 'default',
        remoteKind: 'cloud',
        token: 'tok-cloud',
        windowButtonPosition: { x: 0, y: 0 },
        wsUrl: 'wss://cloud.hermes.test/api/ws'
      })
      expect(cloudOwnsUpdates('backend')).toBe(true)

      const everythingRun = applyEverythingUpdate()
      // Must wait for Machine A rather than returning CLOUD_OWNED and fanning out immediately.
      await vi.advanceTimersByTimeAsync(0)
      expect(updateAll).not.toHaveBeenCalled()

      await vi.advanceTimersByTimeAsync(1500)
      await Promise.all([runA, everythingRun])
      expect(updateAll).toHaveBeenCalledWith(expect.objectContaining({ excludeIds: ['local', 'conn-a'] }))
    } finally {
      $connectionsRegistry.set(prevRegistry)
      window.hermesDesktop = prevDesktop
    }
  })
})
