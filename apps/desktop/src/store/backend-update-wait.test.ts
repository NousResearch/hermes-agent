// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { resolveVersionStatus } from '@/lib/version-status'
import {
  $backendUpdateWait,
  formatWaitDuration,
  refreshBackendUpdatePreflight,
  resetBackendUpdateWait
} from '@/store/backend-update-wait'
import { $connection } from '@/store/session'
import {
  $backendUpdateApply,
  $updateOverlayOpen,
  applyBackendUpdate,
  cancelBackendUpdate,
  forceBackendUpdate,
  reattachRunningBackendUpdate,
  resetUpdateApplyState
} from '@/store/updates'
import type { ActionStatusResponse } from '@/types/hermes'

const updateHermesMock = vi.fn()
const getActionStatusMock = vi.fn()
const getUpdateActiveWorkMock = vi.fn()
const cancelHermesUpdateMock = vi.fn()
const checkHermesUpdateMock = vi.fn()

vi.mock('@/hermes', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()

  return {
    ...actual,
    cancelHermesUpdate: (...args: unknown[]) => cancelHermesUpdateMock(...args),
    checkHermesUpdate: (...args: unknown[]) => checkHermesUpdateMock(...args),
    getActionStatus: (...args: unknown[]) => getActionStatusMock(...args),
    getUpdateActiveWork: (...args: unknown[]) => getUpdateActiveWorkMock(...args),
    updateHermes: (...args: unknown[]) => updateHermesMock(...args)
  }
})

vi.mock('@/store/gateway-reconnect', () => ({
  reconnectGateway: vi.fn().mockResolvedValue(undefined)
}))

describe('backend update wait store (HADESK-425)', () => {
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
      update_available: false
    })
  })

  afterEach(() => {
    vi.useRealTimers()
    resetUpdateApplyState()
    resetBackendUpdateWait()
  })

  it('keeps polling past 6 minutes while waiting_for_idle is true and finishes cleanly', async () => {
    updateHermesMock.mockResolvedValue({
      action_id: 'act-1',
      name: 'hermes-update',
      ok: true,
      pid: 100
    })

    let polls = 0

    getActionStatusMock.mockImplementation(async (): Promise<ActionStatusResponse> => {
      polls += 1

      if (polls <= 260) {
        return {
          action_id: 'act-1',
          active_work: [{ elapsed_s: 900, kind: 'chat', profile: 'dev', session_id: 'local-1', title: 'Long task' }],
          can_cancel: true,
          exit_code: null,
          lines: ['  ⏳ still waiting for idle — 1200s left of this wait'],
          name: 'hermes-update',
          pid: 100,
          running: true,
          wait_remaining_s: 1200,
          waiting_for_idle: true
        }
      }

      return {
        action_id: 'act-1',
        can_cancel: false,
        exit_code: 0,
        lines: ['✓ Update complete!'],
        name: 'hermes-update',
        pid: 100,
        running: false,
        waiting_for_idle: false
      }
    })

    const promise = applyBackendUpdate()

    // Advance 6.5 minutes (260 polls * 1.5s = 390s > 360s BACKEND_ACTION_MAX_MS).
    for (let i = 0; i < 262; i += 1) {
      await vi.advanceTimersByTimeAsync(1500)
    }

    const result = await promise

    expect(result.ok).toBe(true)
    expect(polls).toBeGreaterThan(260)
    expect($backendUpdateApply.get().stage).toBe('idle')
    expect($backendUpdateWait.get().waitingForIdle).toBe(false)
  })

  it('cancels a waiting update cleanly without triggering an error state', async () => {
    updateHermesMock.mockResolvedValue({
      action_id: 'act-cancel',
      name: 'hermes-update',
      ok: true,
      pid: 200
    })
    getActionStatusMock.mockResolvedValue({
      action_id: 'act-cancel',
      active_work: [{ kind: 'chat', session_id: 'local-2', title: 'Waiting chat', waiting_for_user: true }],
      can_cancel: true,
      exit_code: null,
      lines: ['  ⏳ still waiting for idle — 900s left of this wait'],
      name: 'hermes-update',
      pid: 200,
      running: true,
      wait_remaining_s: 900,
      waiting_for_idle: true
    })
    cancelHermesUpdateMock.mockResolvedValue({ cancelled: true, gateway_cancelled: true, ok: true })

    const promise = applyBackendUpdate()

    await vi.advanceTimersByTimeAsync(1500)
    expect($backendUpdateWait.get().waitingForIdle).toBe(true)
    expect($backendUpdateWait.get().canCancel).toBe(true)

    const cancelRes = await cancelBackendUpdate()

    expect(cancelRes.ok).toBe(true)
    expect(cancelHermesUpdateMock).toHaveBeenCalledTimes(1)

    // Starting a new update immediately after cancel must not return the cancelled in-flight promise.
    const outcome = await promise

    expect(outcome.error).toBe('cancelled')
    expect($backendUpdateApply.get().stage).toBe('idle')
    expect($backendUpdateApply.get().applying).toBe(false)
    expect($updateOverlayOpen.get()).toBe(false)

    getActionStatusMock.mockResolvedValueOnce({
      action_id: 'act-retry',
      can_cancel: false,
      exit_code: 0,
      lines: ['✓ Update complete!'],
      name: 'hermes-update',
      pid: 201,
      running: false,
      waiting_for_idle: false
    })
    updateHermesMock.mockResolvedValueOnce({
      action_id: 'act-retry',
      name: 'hermes-update',
      ok: true,
      pid: 201
    })
    const restartPromise = applyBackendUpdate()

    await vi.advanceTimersByTimeAsync(1500)
    const restartOutcome = await restartPromise

    expect(restartOutcome.ok).toBe(true)
    expect(updateHermesMock).toHaveBeenCalledTimes(2)
  })

  it('escalates an already-waiting update when forceBackendUpdate is called', async () => {
    updateHermesMock.mockResolvedValue({
      action_id: 'act-force',
      name: 'hermes-update',
      ok: true,
      pid: 300
    })

    let forced = false

    getActionStatusMock.mockImplementation(async (): Promise<ActionStatusResponse> => {
      if (!forced) {
        return {
          action_id: 'act-force',
          active_work: [{ kind: 'chat', session_id: 'local-3', title: 'Busy task' }],
          can_cancel: true,
          exit_code: null,
          lines: ['  ⏳ still waiting for idle — 900s left'],
          name: 'hermes-update',
          pid: 300,
          running: true,
          wait_remaining_s: 900,
          waiting_for_idle: true
        }
      }

      return {
        action_id: 'act-force',
        can_cancel: false,
        exit_code: 0,
        lines: ['✓ Update complete!'],
        name: 'hermes-update',
        pid: 300,
        running: false,
        waiting_for_idle: false
      }
    })

    const promise = applyBackendUpdate()

    await vi.advanceTimersByTimeAsync(1500)
    expect($backendUpdateWait.get().waitingForIdle).toBe(true)

    forced = true
    const forcePromise = forceBackendUpdate()

    expect(updateHermesMock).toHaveBeenLastCalledWith({ force: true })
    await vi.advanceTimersByTimeAsync(1500)

    const [applyRes, forceRes] = await Promise.all([promise, forcePromise])

    expect(applyRes.ok).toBe(true)
    expect(forceRes.ok).toBe(true)
  })

  it('reattaches silently to a running backend update after reload', async () => {
    $updateOverlayOpen.set(false)

    let polls = 0

    getActionStatusMock.mockImplementation(async (): Promise<ActionStatusResponse> => {
      polls += 1

      if (polls === 1) {
        return {
          action_id: 'act-rejoin',
          active_work: [{ kind: 'chat', session_id: 'local-9', title: 'In flight' }],
          can_cancel: true,
          exit_code: null,
          lines: ['  ⏳ still waiting for idle — 600s left'],
          name: 'hermes-update',
          pid: 400,
          running: true,
          wait_remaining_s: 600,
          waiting_for_idle: true
        }
      }

      return {
        action_id: 'act-rejoin',
        can_cancel: false,
        exit_code: 0,
        lines: ['✓ Update complete!'],
        name: 'hermes-update',
        pid: 400,
        running: false,
        waiting_for_idle: false
      }
    })

    const joined = await reattachRunningBackendUpdate()

    expect(joined).toBe(true)
    expect($updateOverlayOpen.get()).toBe(false)
    expect($backendUpdateApply.get().applying).toBe(true)
    expect($backendUpdateWait.get().waitingForIdle).toBe(true)

    await vi.advanceTimersByTimeAsync(1500)
    expect($backendUpdateApply.get().applying).toBe(false)
    expect($backendUpdateWait.get().waitingForIdle).toBe(false)
  })

  it('populates preflight work and formats statusbar waiting hints', async () => {
    getUpdateActiveWorkMock.mockResolvedValue({
      active_work: [{ elapsed_s: 1500, kind: 'chat', profile: 'dev', session_id: 'local-7', title: 'Review PR' }],
      count: 1
    })

    const items = await refreshBackendUpdatePreflight()

    expect(items).toHaveLength(1)
    expect($backendUpdateWait.get().preflightWork[0]?.title).toBe('Review PR')
    expect(formatWaitDuration(45)).toBe('45s')
    expect(formatWaitDuration(1500)).toBe('25m')
    expect(formatWaitDuration(4500)).toBe('1h 15m')

    const pill = resolveVersionStatus({
      applying: true,
      copy: {
        backendLabel: v => `backend ${v}`,
        backendVersion: v => `Backend ${v}`,
        branch: b => `Branch ${b}`,
        clientLabel: v => `desktop ${v}`,
        commit: s => `Commit ${s}`,
        commitsBehind: (n, b) => `${n} behind ${b}`,
        desktopVersion: v => `Desktop ${v}`,
        releaseAvailable: t => `${t} available`,
        restart: 'restart',
        unknown: 'unknown',
        update: 'update',
        updateInProgress: 'Updating…'
      },
      remote: true,
      restarting: false,
      target: 'backend',
      version: '0.23.6',
      waitingHint: 'waiting · 2',
      waitingTooltip: 'Backend update waiting on 2 active tasks — click to view'
    })

    expect(pill.label).toBe('backend 0.23.6 · waiting · 2')
    expect(pill.tooltip).toContain('Backend update waiting on 2 active tasks')
  })
})
