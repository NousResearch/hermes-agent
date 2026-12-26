// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'

import {
  bindDesktopMetrics,
  cancelPendingBackendDrop,
  captureDesktopMetricsGate,
  noteBackendDrop,
  noteBackendReady,
  resetDesktopMetricsForTests
} from './desktop-metrics'
import { immediateMetricsLocks, setMetricsGate } from './desktop-metrics-test-locks'

const DAY1 = Date.UTC(2026, 8, 27, 12, 0, 0)

async function boundRecorder() {
  const calls: Record<string, unknown>[] = []

  await setMetricsGate(captureDesktopMetricsGate, 'on')
  bindDesktopMetrics(
    vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === 'shared_metrics.desktop_friction') {
        calls.push(params ?? {})
      }

      return { ok: true } as never
    })
  )

  return () => calls.filter(p => p.kind === 'backend_disconnect').map(p => p.detail)
}

beforeEach(() => {
  immediateMetricsLocks()
  vi.useFakeTimers({ now: DAY1 })
  window.localStorage.clear()
  $apiRequestScope.set({ connectionId: null, profile: 'default' })
  resetDesktopMetricsForTests()
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
    desktopMetrics: {
      ackRendererCrashes: vi.fn(async () => undefined),
      setEnabled: vi.fn(async () => undefined),
      takeRendererCrashes: vi.fn(async () => null)
    }
  }
})

afterEach(() => {
  resetDesktopMetricsForTests()
  vi.useRealTimers()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('backend_disconnect attribution by the redial gateway.ready', () => {
  it('a redial reaching a new backend process (new replay_epoch) records backend_exit', async () => {
    const details = await boundRecorder()

    noteBackendDrop(null, 'epoch-a')
    await vi.advanceTimersByTimeAsync(1_000)
    noteBackendReady('epoch-b')
    await vi.advanceTimersByTimeAsync(5_000)

    expect(details()).toEqual(['backend_exit'])
  })

  it('a redial reaching the same backend process records network', async () => {
    const details = await boundRecorder()

    noteBackendDrop(null, 'epoch-a')
    await vi.advanceTimersByTimeAsync(10_000)
    noteBackendReady('epoch-a')
    await vi.advanceTimersByTimeAsync(0)

    expect(details()).toEqual(['network'])
  })

  it("Desktop's own liveness close stays timeout on the same process", async () => {
    const details = await boundRecorder()

    noteBackendDrop('timeout', 'epoch-a')
    noteBackendReady('epoch-a')
    await vi.advanceTimersByTimeAsync(5_000)

    expect(details()).toEqual(['timeout'])
  })

  it('an unadvertised epoch on either side is not evidence of a new process', async () => {
    const details = await boundRecorder()

    noteBackendDrop(null, null)
    noteBackendReady('epoch-b')
    await vi.advanceTimersByTimeAsync(5_000)
    noteBackendDrop(null, 'epoch-b')
    noteBackendReady(null)
    await vi.advanceTimersByTimeAsync(5_000)

    expect(details()).toEqual(['network', 'network'])
  })

  it('waits for the redial ready past the old settle window, and records network at the cap without one', async () => {
    const details = await boundRecorder()

    noteBackendDrop(null, 'epoch-a')
    await vi.advanceTimersByTimeAsync(30_000)
    expect(details()).toEqual([])
    noteBackendReady('epoch-b')
    await vi.advanceTimersByTimeAsync(0)
    expect(details()).toEqual(['backend_exit'])

    noteBackendDrop(null, 'epoch-b')
    await vi.advanceTimersByTimeAsync(59_000)
    expect(details()).toEqual(['backend_exit'])
    await vi.advanceTimersByTimeAsync(1_500)
    expect(details()).toEqual(['backend_exit', 'network'])
  })

  it('records one drop across a redial storm: later drops and readies before it settles add nothing', async () => {
    const details = await boundRecorder()

    noteBackendDrop(null, 'epoch-a')
    noteBackendDrop(null, 'epoch-a')
    noteBackendDrop('timeout', 'epoch-a')
    noteBackendReady('epoch-a')
    // A later ready (another socket in the storm) does not reclassify the settled answer.
    noteBackendReady('epoch-b')
    noteBackendDrop(null, 'epoch-a')
    await vi.advanceTimersByTimeAsync(120_000)

    expect(details()).toEqual(['network'])
  })

  it('a switch inside the settle window cancels the drop; a later switch records it as it stands', async () => {
    const details = await boundRecorder()

    noteBackendDrop(null, 'epoch-a')
    await vi.advanceTimersByTimeAsync(1_000)
    cancelPendingBackendDrop()
    await vi.advanceTimersByTimeAsync(120_000)
    expect(details()).toEqual([])

    // Restart Hermes: the redial can answer before the switch flag rises; still part of the switch.
    noteBackendDrop(null, 'epoch-a')
    noteBackendReady('epoch-b')
    await vi.advanceTimersByTimeAsync(1_000)
    cancelPendingBackendDrop()
    await vi.advanceTimersByTimeAsync(120_000)
    expect(details()).toEqual([])

    noteBackendDrop(null, 'epoch-a')
    await vi.advanceTimersByTimeAsync(10_000)
    cancelPendingBackendDrop()
    await vi.advanceTimersByTimeAsync(120_000)
    expect(details()).toEqual(['network'])
  })
})
