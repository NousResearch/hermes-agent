// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  $backendUpdateWait,
  refreshBackendUpdatePreflight,
  resetBackendUpdateWait
} from '@/store/backend-update-wait'
import { $connectionsRegistry } from '@/store/connections'
import { $connection } from '@/store/session'
import {
  $backendUpdateApply,
  $backendUpdateStatus,
  $updateApply,
  $updateOverlayOpen,
  applyBackendUpdate,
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

})
