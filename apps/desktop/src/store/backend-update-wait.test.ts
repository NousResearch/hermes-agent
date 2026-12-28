// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { resolveVersionStatus } from '@/lib/version-status'
import {
  $backendUpdateWait,
  formatWaitDuration,
  ingestBackendWaitStatus,
  refreshBackendUpdatePreflight,
  resetBackendUpdateWait
} from '@/store/backend-update-wait'
import { $connection } from '@/store/session'
import {
  $backendUpdateApply,
  $backendUpdateStatus,
  $updateOverlayOpen,
  applyBackendUpdate,
  cancelBackendUpdate,
  forceBackendUpdate,
  reattachRunningBackendUpdate,
  resetUpdateApplyState,
  setUpdateOverlayOpen,
  startActiveUpdate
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
    getUpdateActiveWorkMock.mockReset()
    $backendUpdateStatus.set({
      behind: 2,
      branch: 'main',
      commits: [{ at: 1, author: 'alice', sha: 'abcd123', summary: 'fix: sample' }],
      fetchedAt: Date.now(),
      supported: true,
      updateAvailable: true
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

  it('stays "updating" through a 15 minute update whose marker a live process holds', async () => {
    updateHermesMock.mockResolvedValue({ action_id: 'act-long', name: 'hermes-update', ok: true, pid: 100 })

    const status = {
      action_id: 'act-long',
      exit_code: null as null | number,
      lines: ['→ Building the Webapp renderer…'],
      name: 'hermes-update',
      pid: null,
      running: true,
      update_marker_held: true
    }

    getActionStatusMock.mockImplementation(async () => status)

    const run = applyBackendUpdate()
    await vi.advanceTimersByTimeAsync(15 * 60_000)

    expect($backendUpdateApply.get()).toMatchObject({ applying: true, message: '→ Building the Webapp renderer…' })

    Object.assign(status, { exit_code: 0, running: false })
    await vi.advanceTimersByTimeAsync(5_000)

    expect((await run).ok).toBe(true)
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
    cancelHermesUpdateMock.mockResolvedValue({ cancelled: true, ok: true, pending_exit: false })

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

    expect(updateHermesMock).toHaveBeenLastCalledWith(expect.objectContaining({ force: true }))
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

    const preflight = await refreshBackendUpdatePreflight()

    expect(preflight.status).toBe('ok')
    expect(preflight.items).toHaveLength(1)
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

  it('pins polling, force, and cancel to the starting backend after switching connections', async () => {
    $apiRequestScope.set({ connectionId: 'conn-A', profile: 'alpha' })
    updateHermesMock.mockResolvedValue({
      action_id: 'act-owner',
      name: 'hermes-update',
      ok: true,
      pid: 500
    })
    getActionStatusMock.mockResolvedValue({
      action_id: 'act-owner',
      active_work: [{ kind: 'chat', profile: 'alpha', session_id: 's-a', title: 'Task A' }],
      can_cancel: true,
      exit_code: null,
      lines: ['  ⏳ still waiting for idle — 900s left'],
      name: 'hermes-update',
      pid: 500,
      running: true,
      wait_remaining_s: 900,
      waiting_for_idle: true
    })
    cancelHermesUpdateMock.mockResolvedValue({ cancelled: true, ok: true, pending_exit: false })

    const run = applyBackendUpdate()

    await vi.advanceTimersByTimeAsync(1500)
    expect($backendUpdateWait.get().owner).toEqual({ connectionId: 'conn-A', profile: 'alpha' })

    // Switch ambient scope to backend B while A continues waiting in the background.
    $apiRequestScope.set({ connectionId: 'conn-B', profile: 'beta' })

    await vi.advanceTimersByTimeAsync(1500)
    expect(getActionStatusMock).toHaveBeenLastCalledWith(
      'hermes-update',
      2000,
      undefined,
      {
        connectionId: 'conn-A',
        profile: 'alpha'
      },
      'act-owner'
    )

    // Confirming force or cancel while viewing B must still target A and carry actionId.
    void forceBackendUpdate()
    expect(updateHermesMock).toHaveBeenLastCalledWith({
      actionId: 'act-owner',
      escalate: true,
      force: true,
      owner: { connectionId: 'conn-A', profile: 'alpha' }
    })

    const cancelled = await cancelBackendUpdate()

    expect(cancelled.ok).toBe(true)
    expect(cancelHermesUpdateMock).toHaveBeenLastCalledWith({
      actionId: 'act-owner',
      owner: { connectionId: 'conn-A', profile: 'alpha' }
    })
    await run
    $apiRequestScope.set({ connectionId: null, profile: null })
  })

  it('ignores late status resolve and reject replies arriving after cancelBackendUpdate', async () => {
    updateHermesMock.mockResolvedValue({
      action_id: 'act-race',
      name: 'hermes-update',
      ok: true,
      pid: 600
    })
    cancelHermesUpdateMock.mockResolvedValue({ cancelled: true, ok: true, pending_exit: false })

    // 1) Late resolving getActionStatus must not re-dirty either store after cancel.
    let resolveLate!: (v: ActionStatusResponse) => void
    const latePromise = new Promise<ActionStatusResponse>(resolve => {
      resolveLate = resolve
    })

    getActionStatusMock.mockReturnValueOnce(latePromise)
    const run1 = applyBackendUpdate()

    await vi.advanceTimersByTimeAsync(1500)
    await cancelBackendUpdate()

    resolveLate({
      action_id: 'act-race',
      active_work: [{ kind: 'chat', session_id: 's-late', title: 'Stale' }],
      can_cancel: true,
      exit_code: null,
      lines: ['  ⏳ still waiting for idle — 900s left'],
      name: 'hermes-update',
      pid: 600,
      running: true,
      wait_remaining_s: 900,
      waiting_for_idle: true
    })
    const res1 = await run1

    expect(res1.error).toBe('cancelled')
    expect($backendUpdateApply.get().applying).toBe(false)
    expect($backendUpdateApply.get().stage).toBe('idle')
    expect($backendUpdateWait.get().waitingForIdle).toBe(false)

    // 2) Late rejecting getActionStatus must not flip the cancelled update into `stage: 'restart'`.
    let rejectLate!: (e: Error) => void
    const lateErrPromise = new Promise<ActionStatusResponse>((_resolve, reject) => {
      rejectLate = reject
    })

    getActionStatusMock.mockReturnValueOnce(lateErrPromise)
    const run2 = applyBackendUpdate()

    await vi.advanceTimersByTimeAsync(1500)
    await cancelBackendUpdate()

    rejectLate(new Error('network blip'))
    const res2 = await run2

    expect(res2.error).toBe('cancelled')
    expect($backendUpdateApply.get().applying).toBe(false)
    expect($backendUpdateApply.get().stage).toBe('idle')
  })

  it('pauses on pre-flight warning when startActiveUpdate("backend") sees active work and starts immediately when idle', async () => {
    getUpdateActiveWorkMock.mockResolvedValueOnce({
      active_work: [{ kind: 'chat', profile: 'default', session_id: 's-busy', title: 'Busy run' }],
      count: 1
    })

    startActiveUpdate('backend')
    await vi.waitFor(() => expect(getUpdateActiveWorkMock).toHaveBeenCalledTimes(1))
    await Promise.resolve()

    expect($updateOverlayOpen.get()).toBe(true)
    expect($backendUpdateApply.get().applying).toBe(false)
    expect($backendUpdateWait.get().preflightWork).toHaveLength(1)
    expect(updateHermesMock).not.toHaveBeenCalled()

    // When idle, startActiveUpdate('backend') proceeds directly to applyBackendUpdate.
    getUpdateActiveWorkMock.mockResolvedValueOnce({ active_work: [], count: 0 })
    updateHermesMock.mockResolvedValueOnce({
      action_id: 'act-idle',
      name: 'hermes-update',
      ok: true,
      pid: 700
    })
    getActionStatusMock.mockResolvedValueOnce({
      action_id: 'act-idle',
      can_cancel: false,
      exit_code: 0,
      lines: ['✓ Update complete!'],
      name: 'hermes-update',
      pid: 700,
      running: false,
      waiting_for_idle: false
    })

    startActiveUpdate('backend')
    await vi.waitFor(() => expect(updateHermesMock).toHaveBeenCalledTimes(1))
    await vi.advanceTimersByTimeAsync(1500)
  })

  it('recovers forcing state and surfaces an error when live force escalation returns forced: false', async () => {
    updateHermesMock
      .mockResolvedValueOnce({
        action_id: 'act-refuse-force',
        name: 'hermes-update',
        ok: true,
        pid: 800
      })
      .mockResolvedValueOnce({
        action_id: 'act-refuse-force',
        already_running: true,
        forced: false,
        name: 'hermes-update',
        ok: true,
        pid: 800
      })

    let polls = 0

    getActionStatusMock.mockImplementation(async (): Promise<ActionStatusResponse> => {
      polls += 1

      if (polls <= 2) {
        return {
          action_id: 'act-refuse-force',
          active_work: [{ kind: 'chat', profile: 'default', session_id: 's-1', title: 'Task 1' }],
          can_cancel: true,
          exit_code: null,
          lines: ['  ⏳ still waiting for idle — 900s left'],
          name: 'hermes-update',
          pid: 800,
          running: true,
          wait_remaining_s: 900,
          waiting_for_idle: true
        }
      }

      return {
        action_id: 'act-refuse-force',
        can_cancel: false,
        exit_code: 0,
        lines: ['✓ Update complete!'],
        name: 'hermes-update',
        pid: 800,
        running: false,
        waiting_for_idle: false
      }
    })

    const run = applyBackendUpdate()

    await vi.advanceTimersByTimeAsync(1500)
    expect($backendUpdateWait.get().waitingForIdle).toBe(true)

    void forceBackendUpdate()
    await Promise.resolve()
    await Promise.resolve()

    expect($backendUpdateWait.get().forcing).toBe(false)
    expect($backendUpdateWait.get().cancelError).toBeTruthy()

    await vi.advanceTimersByTimeAsync(1500)
    await vi.advanceTimersByTimeAsync(1500)
    const res = await run

    expect(res.ok).toBe(true)
  })

  it('checks active-work pre-flight before multi-target startActiveUpdate() and continues remaining legs after confirmation', async () => {
    getUpdateActiveWorkMock.mockResolvedValueOnce({
      active_work: [{ kind: 'chat', profile: 'default', session_id: 's-remote', title: 'Remote build' }],
      count: 1
    })

    // No-target startActiveUpdate() in remote mode (Command Palette path) must pause on pre-flight first.
    startActiveUpdate()
    await vi.waitFor(() => expect(getUpdateActiveWorkMock).toHaveBeenCalledTimes(1))
    await Promise.resolve()

    expect($updateOverlayOpen.get()).toBe(true)
    expect($backendUpdateWait.get().preflightWork).toHaveLength(1)
    expect(updateHermesMock).not.toHaveBeenCalled()

    // Confirming "Update when idle" runs the backend leg and then finishes the remaining everything-flow legs.
    const updateAll = vi.fn().mockResolvedValue({ results: [] })
    const prevDesktop = window.hermesDesktop
    window.hermesDesktop = {
      ...prevDesktop,
      connections: {
        ...prevDesktop?.connections,
        list: vi.fn().mockResolvedValue({
          connections: [
            { id: 'local', label: 'Local' },
            { id: 'peer-2', label: 'Peer 2' }
          ]
        }),
        updateAll
      }
    } as typeof window.hermesDesktop

    updateHermesMock.mockResolvedValueOnce({
      action_id: 'act-everything',
      name: 'hermes-update',
      ok: true,
      pid: 900
    })
    getActionStatusMock.mockResolvedValueOnce({
      action_id: 'act-everything',
      can_cancel: false,
      exit_code: 0,
      lines: ['✓ Update complete!'],
      name: 'hermes-update',
      pid: 900,
      running: false,
      waiting_for_idle: false
    })

    try {
      const run = applyBackendUpdate()

      await vi.advanceTimersByTimeAsync(1500)
      const res = await run

      expect(res.ok).toBe(true)
      expect(updateHermesMock).toHaveBeenCalledTimes(1)
      await vi.waitFor(() =>
        expect(updateAll).toHaveBeenCalledWith(expect.objectContaining({ excludeIds: ['local', 'remote-1'] }))
      )
    } finally {
      window.hermesDesktop = prevDesktop
    }
  })

  it('retires wait controls instead of transferring confirmation when another tab replaces action_id', async () => {
    updateHermesMock.mockResolvedValueOnce({
      action_id: 'act-A',
      name: 'hermes-update',
      ok: true,
      pid: 901
    })

    let polls = 0

    getActionStatusMock.mockImplementation(async (): Promise<ActionStatusResponse> => {
      polls += 1

      if (polls === 1) {
        return {
          action_id: 'act-A',
          active_work: [{ kind: 'chat', profile: 'default', session_id: 's-a', title: 'Task A' }],
          can_cancel: true,
          exit_code: null,
          lines: ['  ⏳ still waiting for idle — 900s left'],
          name: 'hermes-update',
          pid: 901,
          running: true,
          wait_remaining_s: 900,
          waiting_for_idle: true
        }
      }

      // Another tab started act-B.
      return {
        action_id: 'act-B',
        active_work: [{ kind: 'chat', profile: 'default', session_id: 's-b', title: 'Task B' }],
        can_cancel: true,
        exit_code: null,
        lines: ['  ⏳ still waiting for idle — 900s left'],
        name: 'hermes-update',
        pid: 902,
        running: true,
        wait_remaining_s: 900,
        waiting_for_idle: true
      }
    })

    const run = applyBackendUpdate()

    await vi.advanceTimersByTimeAsync(1500)
    expect($backendUpdateWait.get().actionId).toBe('act-A')
    expect($backendUpdateWait.get().waitingForIdle).toBe(true)

    await vi.advanceTimersByTimeAsync(1500)
    await run

    // Controls for A retired — never adopted B's actionId.
    expect($backendUpdateWait.get().actionId).not.toBe('act-B')
    expect($backendUpdateWait.get().waitingForIdle).toBe(false)
    expect($backendUpdateWait.get().canCancel).toBe(false)
  })

  it('awaits pending Cancel before fanning out Update Everything when updater exits before Cancel HTTP reply', async () => {
    getUpdateActiveWorkMock.mockResolvedValueOnce({
      active_work: [{ kind: 'chat', profile: 'default', session_id: 's-cancel-race', title: 'Busy' }],
      count: 1
    })

    const updateAll = vi.fn().mockResolvedValue({ results: [] })
    const prevDesktop = window.hermesDesktop
    window.hermesDesktop = {
      ...prevDesktop,
      connections: {
        ...prevDesktop?.connections,
        list: vi.fn().mockResolvedValue({
          connections: [
            { id: 'local', label: 'Local' },
            { id: 'peer-2', label: 'Peer 2' }
          ]
        }),
        updateAll
      }
    } as typeof window.hermesDesktop

    try {
      startActiveUpdate()
      await vi.waitFor(() => expect(getUpdateActiveWorkMock).toHaveBeenCalledTimes(1))
      await Promise.resolve()

      let resolveCancel!: (v: { ok: boolean; cancelled: boolean; pending_exit?: boolean }) => void
      cancelHermesUpdateMock.mockReturnValueOnce(
        new Promise(resolve => {
          resolveCancel = resolve
        })
      )
      updateHermesMock.mockResolvedValueOnce({
        action_id: 'act-cancel-race',
        name: 'hermes-update',
        ok: true,
        pid: 905
      })

      let polls = 0
      getActionStatusMock.mockImplementation(async (): Promise<ActionStatusResponse> => {
        polls += 1

        if (polls === 1) {
          return {
            action_id: 'act-cancel-race',
            active_work: [{ kind: 'chat', profile: 'default', session_id: 's-cancel-race', title: 'Busy' }],
            can_cancel: true,
            exit_code: null,
            lines: ['  ⏳ still waiting for idle — 900s left'],
            name: 'hermes-update',
            pid: 905,
            running: true,
            wait_remaining_s: 900,
            waiting_for_idle: true
          }
        }

        // Updater exited cleanly BEFORE the cancel HTTP response arrived.
        return {
          action_id: 'act-cancel-race',
          can_cancel: false,
          exit_code: 0,
          lines: ['=== hermes-update cancelled ==='],
          name: 'hermes-update',
          pid: 905,
          running: false,
          waiting_for_idle: false
        }
      })

      const backendRun = applyBackendUpdate()

      await vi.advanceTimersByTimeAsync(1500)
      const cancelPromise = cancelBackendUpdate()

      // Advance poll so the updater's exit is observed BEFORE cancel HTTP resolves.
      await vi.advanceTimersByTimeAsync(1500)
      await backendRun

      resolveCancel({ cancelled: true, ok: true, pending_exit: false })
      await cancelPromise
      await Promise.resolve()
      await Promise.resolve()

      expect(updateAll).not.toHaveBeenCalled()
    } finally {
      window.hermesDesktop = prevDesktop
    }
  })

  it('handles accepted pending_exit cancellation by suppressing fanout and polling until rollback exits', async () => {
    getUpdateActiveWorkMock.mockResolvedValueOnce({
      active_work: [{ kind: 'chat', profile: 'default', session_id: 's-pending', title: 'Slow rollback' }],
      count: 1
    })

    const updateAll = vi.fn().mockResolvedValue({ results: [] })
    const prevDesktop = window.hermesDesktop
    window.hermesDesktop = {
      ...prevDesktop,
      connections: {
        ...prevDesktop?.connections,
        list: vi.fn().mockResolvedValue({
          connections: [
            { id: 'local', label: 'Local' },
            { id: 'peer-2', label: 'Peer 2' }
          ]
        }),
        updateAll
      }
    } as typeof window.hermesDesktop

    try {
      startActiveUpdate()
      await vi.waitFor(() => expect(getUpdateActiveWorkMock).toHaveBeenCalledTimes(1))
      await Promise.resolve()

      updateHermesMock.mockResolvedValueOnce({
        action_id: 'act-pending-exit',
        name: 'hermes-update',
        ok: true,
        pid: 910
      })
      cancelHermesUpdateMock.mockResolvedValueOnce({
        cancelled: true,
        ok: true,
        pending_exit: true
      })

      let polls = 0
      getActionStatusMock.mockImplementation(async (): Promise<ActionStatusResponse> => {
        polls += 1

        if (polls <= 2) {
          return {
            action_id: 'act-pending-exit',
            active_work: [{ kind: 'chat', profile: 'default', session_id: 's-pending', title: 'Slow rollback' }],
            can_cancel: true,
            exit_code: null,
            lines: ['  ⏳ still waiting for idle — 900s left'],
            name: 'hermes-update',
            pid: 910,
            running: true,
            wait_remaining_s: 900,
            waiting_for_idle: true
          }
        }

        return {
          action_id: 'act-pending-exit',
          can_cancel: false,
          exit_code: 1,
          lines: ['Update cancelled before modifying files'],
          name: 'hermes-update',
          pid: 910,
          running: false,
          waiting_for_idle: false
        }
      })

      const backendRun = applyBackendUpdate()

      await vi.advanceTimersByTimeAsync(1500)
      const cancelRes = await cancelBackendUpdate()

      expect(cancelRes).toEqual({ ok: true, pendingExit: true })
      // Still polling while updater finishes rollback!
      expect($backendUpdateApply.get().applying).toBe(true)
      expect($backendUpdateWait.get().cancelling).toBe(true)

      await vi.advanceTimersByTimeAsync(1500)
      expect($backendUpdateApply.get().applying).toBe(true)

      await vi.advanceTimersByTimeAsync(1500)
      const outcome = await backendRun

      expect(outcome.error).toBe('cancelled')
      expect($backendUpdateApply.get().applying).toBe(false)
      expect(updateAll).not.toHaveBeenCalled()
    } finally {
      window.hermesDesktop = prevDesktop
    }
  })

  it('does not auto-start an update when preflight overlay is closed and reopened as status view', async () => {
    let resolvePreflight!: (v: { active_work: never[]; count: number }) => void
    getUpdateActiveWorkMock.mockReturnValueOnce(
      new Promise(resolve => {
        resolvePreflight = resolve
      })
    )

    startActiveUpdate('backend')
    // User closes the overlay before preflight returns, then reopens the status view without clicking install.
    setUpdateOverlayOpen(false)
    setUpdateOverlayOpen(true)

    resolvePreflight({ active_work: [], count: 0 })
    await Promise.resolve()
    await Promise.resolve()

    expect(updateHermesMock).not.toHaveBeenCalled()
  })

  it('does not skip outdated backend B after switching from an up-to-date backend A', async () => {
    const updateAll = vi.fn().mockResolvedValue({ results: [] })
    const prevDesktop = window.hermesDesktop
    window.hermesDesktop = {
      ...prevDesktop,
      connections: {
        ...prevDesktop?.connections,
        list: vi.fn().mockResolvedValue({
          connections: [
            { id: 'conn-A', label: 'A' },
            { id: 'conn-B', label: 'B' }
          ]
        }),
        updateAll
      }
    } as typeof window.hermesDesktop

    try {
      // Backend A was checked and is up-to-date (behind: 0).
      $connection.set({ connectionId: 'conn-A', mode: 'remote' } as never)
      $backendUpdateStatus.set({
        behind: 0,
        branch: 'main',
        commits: [],
        fetchedAt: Date.now(),
        supported: true,
        updateAvailable: false
      })
      // User switches to backend B while B's check hasn't updated $backendUpdateStatus yet.
      $connection.set({ connectionId: 'conn-B', mode: 'remote' } as never)

      getUpdateActiveWorkMock.mockResolvedValueOnce({
        active_work: [{ kind: 'chat', profile: 'default', session_id: 's-b', title: 'Live work on B' }],
        count: 1
      })

      startActiveUpdate()
      await vi.waitFor(() => expect(getUpdateActiveWorkMock).toHaveBeenCalledTimes(1))
      // Must pre-flight backend B (NOT skip it using backend A's cached behind === 0)!
      expect($backendUpdateWait.get().preflightWork).toHaveLength(1)
      expect(updateAll).not.toHaveBeenCalled()
    } finally {
      window.hermesDesktop = prevDesktop
    }
  })

  it('clears waiting/cancel controls when a status poll reports cancelling: true', () => {
    ingestBackendWaitStatus({
      action_id: 'act-c',
      active_work: [{ kind: 'chat', title: 'Task' }],
      can_cancel: true,
      exit_code: null,
      lines: [],
      name: 'hermes-update',
      pid: 1,
      running: true,
      wait_remaining_s: 300,
      waiting_for_idle: true
    })
    expect($backendUpdateWait.get().waitingForIdle).toBe(true)

    ingestBackendWaitStatus({
      action_id: 'act-c',
      active_work: [{ kind: 'chat', title: 'Task' }],
      can_cancel: false,
      cancelling: true,
      exit_code: null,
      lines: [],
      name: 'hermes-update',
      pid: 1,
      running: true,
      wait_remaining_s: null,
      waiting_for_idle: false
    })
    expect($backendUpdateWait.get().waitingForIdle).toBe(false)
    expect($backendUpdateWait.get().canCancel).toBe(false)
    expect($backendUpdateWait.get().cancelling).toBe(true)
  })

  it('rejects a late checkBackendUpdates response when switching between shared-URL connections with different connectionIds', async () => {
    const { checkBackendUpdates } = await import('@/store/updates')
    $backendUpdateStatus.set(null)
    let resolveCheckA!: (v: unknown) => void
    checkHermesUpdateMock.mockReturnValueOnce(
      new Promise(resolve => {
        resolveCheckA = resolve
      })
    )

    // A and B share baseUrl + profile but have distinct connectionIds.
    $connection.set({
      baseUrl: 'http://shared-tunnel:8443',
      connectionId: 'conn-A',
      mode: 'remote',
      profile: 'default'
    } as never)
    const checkPromise = checkBackendUpdates()

    // Switch to B while A's check is in flight.
    $connection.set({
      baseUrl: 'http://shared-tunnel:8443',
      connectionId: 'conn-B',
      mode: 'remote',
      profile: 'default'
    } as never)

    resolveCheckA({
      behind: 0,
      commits: [],
      current_version: '1.0.0',
      install_method: 'git',
      update_available: false
    })
    await checkPromise

    // A's late response must NOT be stored/owned as B's current status.
    expect($backendUpdateStatus.get()).toBeNull()
  })

  it('aborts Update Everything fanout when an observing tab sees another tab cancel via cancelling: true', async () => {
    const { applyEverythingUpdate } = await import('@/store/updates')
    const updateAll = vi.fn().mockResolvedValue({ results: [] })
    const prevDesktop = window.hermesDesktop
    window.hermesDesktop = {
      ...prevDesktop,
      connections: {
        ...prevDesktop?.connections,
        list: vi.fn().mockResolvedValue({
          connections: [
            { id: 'remote-1', label: 'Primary' },
            { id: 'peer-2', label: 'Peer 2' }
          ]
        }),
        updateAll
      }
    } as typeof window.hermesDesktop

    try {
      updateHermesMock.mockResolvedValueOnce({
        action_id: 'act-cross-tab',
        name: 'hermes-update',
        ok: true,
        pid: 777
      })
      let polls = 0
      getActionStatusMock.mockImplementation(async (): Promise<ActionStatusResponse> => {
        polls += 1

        if (polls === 1) {
          return {
            action_id: 'act-cross-tab',
            active_work: [{ kind: 'chat', title: 'Live turn' }],
            can_cancel: false,
            cancelling: true,
            exit_code: null,
            lines: ['  ⏳ still waiting for idle — 900s left'],
            name: 'hermes-update',
            pid: 777,
            running: true,
            wait_remaining_s: null,
            waiting_for_idle: false
          }
        }

        return {
          action_id: 'act-cross-tab',
          can_cancel: false,
          exit_code: 1,
          lines: ['Update cancelled before modifying files'],
          name: 'hermes-update',
          pid: 777,
          running: false,
          waiting_for_idle: false
        }
      })

      const run = applyEverythingUpdate()

      await vi.advanceTimersByTimeAsync(1500)
      await vi.advanceTimersByTimeAsync(1500)
      await run

      // Observed cross-tab cancel must suppress fanning out to remaining machines!
      expect(updateAll).not.toHaveBeenCalled()
    } finally {
      window.hermesDesktop = prevDesktop
    }
  })

  it('retires action-scoped observed cancellation on replacement action so a later update succeeds', async () => {
    const { isBackendCancelPendingExit } = await import('@/store/backend-update-wait')

    ingestBackendWaitStatus({
      action_id: 'act-old',
      can_cancel: false,
      cancelling: true,
      exit_code: null,
      lines: [],
      name: 'hermes-update',
      pid: 1,
      running: true,
      wait_remaining_s: null,
      waiting_for_idle: false
    })
    expect(isBackendCancelPendingExit('act-old')).toBe(true)
    expect(isBackendCancelPendingExit('act-new')).toBe(false)

    // Replacement action ID retires the observed cancel state immediately.
    ingestBackendWaitStatus({
      action_id: 'act-new',
      can_cancel: true,
      cancelling: false,
      exit_code: null,
      lines: [],
      name: 'hermes-update',
      pid: 2,
      running: true,
      wait_remaining_s: 300,
      waiting_for_idle: true
    })
    expect(isBackendCancelPendingExit('act-old')).toBe(false)
    expect(isBackendCancelPendingExit('act-new')).toBe(false)
  })

  it('triggers backend update check and rejoin when switching between shared-URL connections with different connectionIds', async () => {
    const { startUpdatePoller, stopUpdatePoller } = await import('@/store/updates')
    const prevDesktop = window.hermesDesktop
    window.hermesDesktop = {
      ...prevDesktop,
      updates: {
        apply: vi.fn(),
        check: vi.fn().mockResolvedValue({ behind: 0, commits: [], supported: true, updateAvailable: false }),
        getPrestage: vi.fn().mockResolvedValue(null),
        getVersion: vi.fn().mockResolvedValue({ version: '1.0.0' }),
        onProgress: vi.fn(),
        onStatus: vi.fn().mockReturnValue(() => undefined),
        setPrestage: vi.fn()
      }
    } as unknown as typeof window.hermesDesktop

    checkHermesUpdateMock.mockResolvedValue({
      behind: 1,
      commits: [],
      current_version: '1.0.0',
      install_method: 'git',
      update_available: true
    })
    getActionStatusMock.mockResolvedValue({
      exit_code: 0,
      lines: [],
      name: 'hermes-update',
      pid: null,
      running: false
    })

    try {
      $connection.set({
        baseUrl: 'http://shared-tunnel:8443',
        connectionId: 'conn-A',
        mode: 'remote',
        profile: 'default'
      } as never)
      startUpdatePoller()
      await vi.waitFor(() => expect(checkHermesUpdateMock).toHaveBeenCalledTimes(1))
      await vi.waitFor(() => expect(getActionStatusMock).toHaveBeenCalledTimes(1))

      // Switch to conn-B sharing the exact same baseUrl and profile.
      $connection.set({
        baseUrl: 'http://shared-tunnel:8443',
        connectionId: 'conn-B',
        mode: 'remote',
        profile: 'default'
      } as never)

      await vi.waitFor(() => expect(checkHermesUpdateMock).toHaveBeenCalledTimes(2))
      await vi.waitFor(() => expect(getActionStatusMock).toHaveBeenCalledTimes(2))
    } finally {
      stopUpdatePoller()
      window.hermesDesktop = prevDesktop
    }
  })

  it('returns cancelled and aborts Update Everything when an observed-cancelling action is replaced on the next poll', async () => {
    const { applyEverythingUpdate } = await import('@/store/updates')
    const updateAll = vi.fn().mockResolvedValue({ results: [] })
    const prevDesktop = window.hermesDesktop
    window.hermesDesktop = {
      ...prevDesktop,
      connections: {
        ...prevDesktop?.connections,
        list: vi.fn().mockResolvedValue({
          connections: [
            { id: 'remote-1', label: 'Primary' },
            { id: 'peer-2', label: 'Peer 2' }
          ]
        }),
        updateAll
      }
    } as typeof window.hermesDesktop

    try {
      updateHermesMock.mockResolvedValueOnce({
        action_id: 'act-A',
        name: 'hermes-update',
        ok: true,
        pid: 801
      })
      let polls = 0
      getActionStatusMock.mockImplementation(async (): Promise<ActionStatusResponse> => {
        polls += 1

        if (polls === 1) {
          return {
            action_id: 'act-A',
            active_work: [{ kind: 'chat', title: 'Live turn' }],
            can_cancel: false,
            cancelling: true,
            exit_code: null,
            lines: ['  ⏳ still waiting for idle — 900s left'],
            name: 'hermes-update',
            pid: 801,
            running: true,
            wait_remaining_s: null,
            waiting_for_idle: false
          }
        }

        // Next poll sees replacement action B: A's follower must still report CANCELLED and NOT fan out!
        return {
          action_id: 'act-B',
          can_cancel: true,
          cancelling: false,
          exit_code: null,
          lines: [],
          name: 'hermes-update',
          pid: 802,
          running: true,
          wait_remaining_s: 900,
          waiting_for_idle: true
        }
      })

      const run = applyEverythingUpdate()

      await vi.advanceTimersByTimeAsync(1500)
      await vi.advanceTimersByTimeAsync(1500)
      await run

      expect(updateAll).not.toHaveBeenCalled()
    } finally {
      window.hermesDesktop = prevDesktop
    }
  })

  it('discards a late reattachRunningBackendUpdate response from connection A after switching to B', async () => {
    let resolveA!: (v: ActionStatusResponse) => void
    getActionStatusMock.mockReturnValueOnce(
      new Promise<ActionStatusResponse>(resolve => {
        resolveA = resolve
      })
    )

    $connection.set({
      baseUrl: 'http://shared-tunnel:8443',
      connectionId: 'conn-A',
      mode: 'remote',
      profile: 'default'
    } as never)
    const reattachA = reattachRunningBackendUpdate()

    // User switches to conn-B before A's rejoin response arrives.
    $connection.set({
      baseUrl: 'http://shared-tunnel:8443',
      connectionId: 'conn-B',
      mode: 'remote',
      profile: 'default'
    } as never)

    resolveA({
      action_id: 'act-on-A',
      can_cancel: true,
      exit_code: null,
      lines: ['  ⏳ still waiting for idle — 900s left'],
      name: 'hermes-update',
      pid: 900,
      running: true,
      wait_remaining_s: 900,
      waiting_for_idle: true
    })

    const attached = await reattachA
    expect(attached).toBe(false)
    expect($backendUpdateApply.get().applying).toBe(false)
    expect($backendUpdateWait.get().owner).toBeNull()
  })

  it('aborts Update Everything when another tab cancels quickly and the updater exits before the observing tab polls', async () => {
    const { applyEverythingUpdate } = await import('@/store/updates')
    const updateAll = vi.fn().mockResolvedValue({ results: [] })
    const prevDesktop = window.hermesDesktop
    window.hermesDesktop = {
      ...prevDesktop,
      connections: {
        ...prevDesktop?.connections,
        list: vi.fn().mockResolvedValue({
          connections: [
            { id: 'remote-1', label: 'Primary' },
            { id: 'peer-2', label: 'Peer 2' }
          ]
        }),
        updateAll
      }
    } as typeof window.hermesDesktop

    try {
      updateHermesMock.mockResolvedValueOnce({
        action_id: 'act-quick-cancel',
        name: 'hermes-update',
        ok: true,
        pid: 810
      })
      // Updater already exited and gate was cleared before this observing tab's very first poll!
      getActionStatusMock.mockResolvedValueOnce({
        action_id: 'act-quick-cancel',
        can_cancel: false,
        cancelled: true,
        cancelling: false,
        exit_code: 1,
        lines: ['=== hermes-update cancelled 2026-12-06 03:30:00 act-quick-cancel ==='],
        name: 'hermes-update',
        pid: 810,
        running: false,
        waiting_for_idle: false
      } as ActionStatusResponse)

      const run = applyEverythingUpdate()

      await vi.advanceTimersByTimeAsync(1500)
      await run

      // Observing tab must treat the quick cancel as cancelled and NOT fan out to remaining machines!
      expect(updateAll).not.toHaveBeenCalled()
    } finally {
      window.hermesDesktop = prevDesktop
    }
  })

  it('aborts Update Everything when another tab cancels quickly and a replacement action starts before the observing tab polls', async () => {
    const { applyEverythingUpdate } = await import('@/store/updates')
    const updateAll = vi.fn().mockResolvedValue({ results: [] })
    const prevDesktop = window.hermesDesktop
    window.hermesDesktop = {
      ...prevDesktop,
      connections: {
        ...prevDesktop?.connections,
        list: vi.fn().mockResolvedValue({
          connections: [
            { id: 'remote-1', label: 'Primary' },
            { id: 'peer-2', label: 'Peer 2' }
          ]
        }),
        updateAll
      }
    } as typeof window.hermesDesktop

    try {
      updateHermesMock.mockResolvedValueOnce({
        action_id: 'act-quick-replaced',
        name: 'hermes-update',
        ok: true,
        pid: 811
      })
      getActionStatusMock.mockResolvedValueOnce({
        action_id: 'act-next-run',
        can_cancel: true,
        cancelled: false,
        cancelling: false,
        exit_code: null,
        lines: [
          '=== hermes-update started 2026-12-06 03:30:00 act-quick-replaced ===',
          '=== hermes-update cancelled 2026-12-06 03:30:01 act-quick-replaced ===',
          '=== hermes-update started 2026-12-06 03:30:02 act-next-run ==='
        ],
        name: 'hermes-update',
        pid: 812,
        running: true,
        wait_remaining_s: 900,
        waiting_for_idle: true
      })

      const run = applyEverythingUpdate()

      await vi.advanceTimersByTimeAsync(1500)
      await run

      expect(updateAll).not.toHaveBeenCalled()
    } finally {
      window.hermesDesktop = prevDesktop
    }
  })

  it('aborts Update Everything when a replacement run already failed omitting action_id and polls pass followed actionId', async () => {
    const { applyEverythingUpdate } = await import('@/store/updates')
    const updateAll = vi.fn().mockResolvedValue({ results: [] })
    const prevDesktop = window.hermesDesktop
    window.hermesDesktop = {
      ...prevDesktop,
      connections: {
        ...prevDesktop?.connections,
        list: vi.fn().mockResolvedValue({
          connections: [
            { id: 'remote-1', label: 'Primary' },
            { id: 'peer-2', label: 'Peer 2' }
          ]
        }),
        updateAll
      }
    } as typeof window.hermesDesktop

    try {
      updateHermesMock.mockResolvedValueOnce({
        action_id: 'act-cancelled-first',
        name: 'hermes-update',
        ok: true,
        pid: 820
      })
      // A2: replacement already failed omitting action_id AND with cancelled: false,
      // while the old run's cancel marker is present in lines.
      getActionStatusMock.mockResolvedValueOnce({
        can_cancel: false,
        cancelled: false,
        cancelling: false,
        exit_code: 1,
        lines: [
          '=== hermes-update started 2026-12-06 03:30:00 act-cancelled-first ===',
          '=== hermes-update cancelled 2026-12-06 03:30:01 act-cancelled-first ===',
          '=== hermes-update started 2026-12-06 03:30:02 act-replacement-failed ===',
          'fatal: network error'
        ],
        name: 'hermes-update',
        pid: 821,
        running: false,
        waiting_for_idle: false
      })

      const run = applyEverythingUpdate()

      await vi.advanceTimersByTimeAsync(1500)
      await run

      // Poll passed the followed actionId so backend can also look it up by ID!
      expect(getActionStatusMock).toHaveBeenCalledTimes(1)
      expect(getActionStatusMock.mock.calls[0]?.[0]).toBe('hermes-update')
      expect(getActionStatusMock.mock.calls[0]?.[1]).toBe(2000)
      expect(getActionStatusMock.mock.calls[0]?.[4]).toBe('act-cancelled-first')
      expect(updateAll).not.toHaveBeenCalled()
    } finally {
      window.hermesDesktop = prevDesktop
    }
  })

  it('keeps polling across dashboard restart while cancelling=true and cancelled=false until terminal exit', async () => {
    const { applyEverythingUpdate } = await import('@/store/updates')
    const updateAll = vi.fn().mockResolvedValue({ results: [] })
    const prevDesktop = window.hermesDesktop
    window.hermesDesktop = {
      ...prevDesktop,
      connections: {
        ...prevDesktop?.connections,
        list: vi.fn().mockResolvedValue({
          connections: [
            { id: 'remote-1', label: 'Primary' },
            { id: 'peer-2', label: 'Peer 2' }
          ]
        }),
        updateAll
      }
    } as typeof window.hermesDesktop

    try {
      updateHermesMock.mockResolvedValueOnce({
        action_id: 'act-restart-cancel',
        name: 'hermes-update',
        ok: true,
        pid: 830
      })
      let polls = 0
      getActionStatusMock.mockImplementation(async (): Promise<ActionStatusResponse> => {
        polls += 1

        if (polls === 1) {
          // Dashboard restarted mid-rollback: running=false, cancelling=true, cancelled=false.
          return {
            action_id: 'act-restart-cancel',
            can_cancel: false,
            cancelled: false,
            cancelling: true,
            exit_code: null,
            lines: [],
            name: 'hermes-update',
            pid: null,
            running: false,
            waiting_for_idle: false
          }
        }

        return {
          action_id: 'act-restart-cancel',
          can_cancel: false,
          cancelled: true,
          cancelling: false,
          exit_code: 1,
          lines: ['=== hermes-update cancelled 2026-12-06 03:32:00 act-restart-cancel ==='],
          name: 'hermes-update',
          pid: null,
          running: false,
          waiting_for_idle: false
        }
      })

      const run = applyEverythingUpdate()

      await vi.advanceTimersByTimeAsync(1500)
      // Must still be polling on poll 1 (did not terminate early while cancelling=true)!
      expect($backendUpdateApply.get().applying).toBe(true)
      expect($backendUpdateWait.get().cancelling).toBe(true)

      await vi.advanceTimersByTimeAsync(1500)
      await run

      expect(polls).toBe(2)
      expect($backendUpdateApply.get().applying).toBe(false)
      expect(updateAll).not.toHaveBeenCalled()
    } finally {
      window.hermesDesktop = prevDesktop
    }
  })

  it('ignores a late Cancel reply from a retired run after the user retries', async () => {
    const { applyBackendUpdate, cancelBackendUpdate } = await import('@/store/updates')
    let resolveLateCancel!: (value: { ok: boolean; cancelled: boolean; pending_exit?: boolean }) => void
    cancelHermesUpdateMock.mockImplementationOnce(
      () =>
        new Promise(resolve => {
          resolveLateCancel = resolve
        })
    )

    updateHermesMock
      .mockResolvedValueOnce({ action_id: 'act-old-1', name: 'hermes-update', ok: true, pid: 901 })
      .mockResolvedValueOnce({ action_id: 'act-retry-2', name: 'hermes-update', ok: true, pid: 902 })

    let phase: 'old-waiting' | 'old-cancelled' | 'retry-waiting' | 'retry-done' = 'old-waiting'
    getActionStatusMock.mockImplementation(async (): Promise<ActionStatusResponse> => {
      if (phase === 'old-waiting') {
        return {
          action_id: 'act-old-1',
          can_cancel: true,
          cancelled: false,
          cancelling: false,
          exit_code: null,
          lines: ['waiting...'],
          name: 'hermes-update',
          pid: 901,
          running: true,
          waiting_for_idle: true
        }
      }

      if (phase === 'old-cancelled') {
        return {
          action_id: 'act-old-1',
          can_cancel: false,
          cancelled: true,
          cancelling: false,
          exit_code: 1,
          lines: ['=== hermes-update cancelled 2026-12-06 04:30:00 act-old-1 ==='],
          name: 'hermes-update',
          pid: null,
          running: false,
          waiting_for_idle: false
        }
      }

      if (phase === 'retry-waiting') {
        return {
          action_id: 'act-retry-2',
          can_cancel: true,
          cancelled: false,
          cancelling: false,
          exit_code: null,
          lines: ['waiting on retry...'],
          name: 'hermes-update',
          pid: 902,
          running: true,
          waiting_for_idle: true
        }
      }

      return {
        action_id: 'act-retry-2',
        can_cancel: false,
        cancelled: false,
        cancelling: false,
        exit_code: 0,
        lines: ['=== hermes-update completed act-retry-2 ==='],
        name: 'hermes-update',
        pid: null,
        running: false,
        waiting_for_idle: false
      }
    })

    // 1. Start Run 1 and click Cancel (POST /cancel stays in flight).
    const run1 = applyBackendUpdate()
    await vi.advanceTimersByTimeAsync(1500)
    expect($backendUpdateWait.get().actionId).toBe('act-old-1')

    const lateCancelPromise = cancelBackendUpdate()
    expect($backendUpdateWait.get().cancelling).toBe(true)

    // 2. Status poll observes Run 1 finished cancelled and releases Run 1 before POST /cancel returns.
    phase = 'old-cancelled'
    await vi.advanceTimersByTimeAsync(1500)
    await run1
    expect($backendUpdateApply.get().applying).toBe(false)

    // 3. User retries -> Run 2 starts and is actively waiting.
    phase = 'retry-waiting'
    setUpdateOverlayOpen(true)
    const run2 = applyBackendUpdate()
    await vi.advanceTimersByTimeAsync(1500)
    expect($backendUpdateApply.get().applying).toBe(true)
    expect($backendUpdateWait.get().actionId).toBe('act-retry-2')
    expect($backendUpdateWait.get().waitingForIdle).toBe(true)

    // 4. Late Cancel reply for Run 1 finally resolves — MUST NOT touch Run 2's state or cancel Run 2!
    resolveLateCancel({ cancelled: true, ok: true, pending_exit: false })
    await lateCancelPromise

    expect($backendUpdateApply.get().applying).toBe(true)
    expect($backendUpdateWait.get().actionId).toBe('act-retry-2')
    expect($backendUpdateWait.get().waitingForIdle).toBe(true)
    expect($updateOverlayOpen.get()).toBe(true)

    // 5. Run 2 must still finish normally on the next poll (not aborted by a bumped cancel generation!).
    phase = 'retry-done'
    await vi.advanceTimersByTimeAsync(1500)
    const res2 = await run2
    expect(res2.ok).toBe(true)
    expect(res2.message ?? '').not.toMatch(/cancel/i)
  })

  it('retains pending Cancel promise for awaitPendingBackendCancel when replacement arrives before Cancel reply with no marker', async () => {
    const { applyEverythingUpdate, cancelBackendUpdate } = await import('@/store/updates')
    const updateAll = vi.fn().mockResolvedValue({ results: [] })
    const prevDesktop = window.hermesDesktop
    window.hermesDesktop = {
      ...prevDesktop,
      connections: {
        ...prevDesktop?.connections,
        list: vi.fn().mockResolvedValue({
          connections: [
            { id: 'remote-1', label: 'Primary' },
            { id: 'peer-2', label: 'Peer 2' }
          ]
        }),
        updateAll
      }
    } as typeof window.hermesDesktop

    try {
      let resolveCancel!: (value: { ok: boolean; cancelled: boolean; pending_exit?: boolean }) => void
      cancelHermesUpdateMock.mockImplementationOnce(
        () =>
          new Promise(resolve => {
            resolveCancel = resolve
          })
      )
      updateHermesMock.mockResolvedValueOnce({ action_id: 'act-a1-old', name: 'hermes-update', ok: true, pid: 951 })

      let replaced = false
      getActionStatusMock.mockImplementation(async (): Promise<ActionStatusResponse> => {
        if (!replaced) {
          return {
            action_id: 'act-a1-old',
            can_cancel: true,
            cancelled: false,
            cancelling: false,
            exit_code: null,
            lines: ['waiting...'],
            name: 'hermes-update',
            pid: 951,
            running: true,
            waiting_for_idle: true
          }
        }

        // Replacement action already started with NO cancel marker and cancelled: false.
        return {
          action_id: 'act-a1-replacement',
          can_cancel: false,
          cancelled: false,
          cancelling: false,
          exit_code: null,
          lines: ['=== hermes-update started 2026-12-06 04:40:00 act-a1-replacement ==='],
          name: 'hermes-update',
          pid: 952,
          running: true,
          waiting_for_idle: false
        }
      })

      const run = applyEverythingUpdate()
      await vi.advanceTimersByTimeAsync(1500)
      const cancelPromise = cancelBackendUpdate()

      // Replacement arrives while Cancel HTTP reply is still in flight.
      replaced = true
      await vi.advanceTimersByTimeAsync(1500)

      resolveCancel({ cancelled: true, ok: true, pending_exit: false })
      await cancelPromise
      await run

      expect(updateAll).not.toHaveBeenCalled()
    } finally {
      window.hermesDesktop = prevDesktop
    }
  })

  it('settles an earlier forceBackendUpdate call with the escalated run instead of a subsequent retry', async () => {
    const { applyBackendUpdate, forceBackendUpdate } = await import('@/store/updates')
    let resolveLateForce!: (value: { ok: boolean; forced: boolean; already_running?: boolean }) => void
    let phase: 'old-waiting' | 'old-failed' | 'retry-waiting' | 'retry-done' = 'old-waiting'

    updateHermesMock
      .mockResolvedValueOnce({ action_id: 'act-force-1', name: 'hermes-update', ok: true, pid: 961 })
      .mockImplementationOnce(
        () =>
          new Promise(resolve => {
            resolveLateForce = resolve
          })
      )
      .mockResolvedValueOnce({ action_id: 'act-force-2', name: 'hermes-update', ok: true, pid: 962 })

    getActionStatusMock.mockImplementation(async (): Promise<ActionStatusResponse> => {
      if (phase === 'old-waiting') {
        return {
          action_id: 'act-force-1',
          can_cancel: true,
          cancelled: false,
          cancelling: false,
          exit_code: null,
          lines: ['waiting...'],
          name: 'hermes-update',
          pid: 961,
          running: true,
          waiting_for_idle: true
        }
      }

      if (phase === 'old-failed') {
        return {
          action_id: 'act-force-1',
          can_cancel: false,
          cancelled: false,
          cancelling: false,
          exit_code: 1,
          lines: ['fatal: old run failed'],
          name: 'hermes-update',
          pid: null,
          running: false,
          waiting_for_idle: false
        }
      }

      if (phase === 'retry-waiting') {
        return {
          action_id: 'act-force-2',
          can_cancel: true,
          cancelled: false,
          cancelling: false,
          exit_code: null,
          lines: ['retry still waiting...'],
          name: 'hermes-update',
          pid: 962,
          running: true,
          waiting_for_idle: true
        }
      }

      return {
        action_id: 'act-force-2',
        can_cancel: false,
        cancelled: false,
        cancelling: false,
        exit_code: 0,
        lines: ['=== hermes-update completed act-force-2 ==='],
        name: 'hermes-update',
        pid: null,
        running: false,
        waiting_for_idle: false
      }
    })

    const run1 = applyBackendUpdate()
    await vi.advanceTimersByTimeAsync(1500)

    const lateForcePromise = forceBackendUpdate()
    expect($backendUpdateWait.get().forcing).toBe(true)

    // Run 1 fails before the escalate Force reply resolves.
    phase = 'old-failed'
    await vi.advanceTimersByTimeAsync(1500)
    const res1 = await run1
    expect(res1.ok).toBe(false)

    // User retries -> Run 2 starts and stays pending.
    phase = 'retry-waiting'
    const run2 = applyBackendUpdate()
    await vi.advanceTimersByTimeAsync(1500)
    expect($backendUpdateWait.get().actionId).toBe('act-force-2')

    // Late Force reply returns: lateForcePromise MUST settle immediately with Run 1's result
    // while Run 2 is still running, and must not paint an error onto Run 2!
    resolveLateForce({ already_running: true, forced: false, ok: true })
    const forcedResult = await lateForcePromise
    expect(forcedResult).toEqual(res1)
    expect($backendUpdateApply.get().applying).toBe(true)
    expect($backendUpdateWait.get().cancelError).toBeNull()

    phase = 'retry-done'
    await vi.advanceTimersByTimeAsync(1500)
    const res2 = await run2
    expect(res2.ok).toBe(true)
  })

  it('keeps failed pre-flight checks distinct from idle and falls back only on unsupported route', async () => {
    const { retryBackendUpdatePreflight, startActiveUpdate } = await import('@/store/updates')
    $backendUpdateStatus.set({
      behind: 1,
      commits: [],
      fetchedAt: Date.now(),
      supported: true,
      updateAvailable: true
    })

    // 1. Server error (500) must NOT look idle or auto-start the update.
    getUpdateActiveWorkMock.mockRejectedValueOnce(new Error('500: Internal Server Error'))
    startActiveUpdate('backend')
    await vi.waitFor(() => expect(getUpdateActiveWorkMock).toHaveBeenCalledTimes(1))
    await Promise.resolve()

    expect(updateHermesMock).not.toHaveBeenCalled()
    expect($backendUpdateWait.get().preflightError).toContain('500')

    // 2. Retrying after recovery clears preflightError and starts cleanly when idle.
    getUpdateActiveWorkMock.mockResolvedValueOnce({ active_work: [], count: 0 })
    updateHermesMock.mockResolvedValueOnce({ action_id: 'act-after-retry', name: 'hermes-update', ok: true, pid: 990 })
    getActionStatusMock.mockResolvedValueOnce({
      action_id: 'act-after-retry',
      exit_code: 0,
      lines: ['=== hermes-update completed act-after-retry ==='],
      name: 'hermes-update',
      pid: null,
      running: false
    })

    retryBackendUpdatePreflight()
    await vi.waitFor(() => expect(updateHermesMock).toHaveBeenCalledTimes(1))
    expect($backendUpdateWait.get().preflightError).toBeNull()
    await vi.advanceTimersByTimeAsync(1500)

    // 3. Missing endpoint (404 / older backend) falls back cleanly and starts the update.
    getUpdateActiveWorkMock.mockRejectedValueOnce(new Error('404: {"detail":"No such API endpoint"}'))
    updateHermesMock.mockResolvedValueOnce({ action_id: 'act-legacy', name: 'hermes-update', ok: true, pid: 991 })
    getActionStatusMock.mockResolvedValueOnce({
      action_id: 'act-legacy',
      exit_code: 0,
      lines: ['=== hermes-update completed act-legacy ==='],
      name: 'hermes-update',
      pid: null,
      running: false
    })

    startActiveUpdate('backend')
    await vi.waitFor(() => expect(updateHermesMock).toHaveBeenCalledTimes(2))
    expect($backendUpdateWait.get().preflightError).toBeNull()
    await vi.advanceTimersByTimeAsync(1500)
  })
})
