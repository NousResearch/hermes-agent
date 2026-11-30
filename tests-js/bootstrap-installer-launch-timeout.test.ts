/// <reference types="vite/client" />
import { beforeEach, describe, expect, it, vi } from 'vitest'

const { invoke } = vi.hoisted(() => ({ invoke: vi.fn() }))

// tests-js has no @tauri-apps/api of its own: mock the copy the store resolves.
vi.mock('../apps/bootstrap-installer/node_modules/@tauri-apps/api/core.js', () => ({ invoke }))
vi.mock('../apps/bootstrap-installer/node_modules/@tauri-apps/api/event.js', () => ({ listen: vi.fn() }))

import { $bootstrap, launchHermesDesktop } from '../apps/bootstrap-installer/src/store'

const LAUNCH_BACKSTOP_MS = 35_000

describe('launchHermesDesktop', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    invoke.mockReset()
    $bootstrap.set({
      status: 'completed',
      protocolVersion: null,
      stages: {},
      stageOrder: [],
      currentStage: null,
      installRoot: '/opt/hermes',
      error: null,
      logs: []
    })
  })

  it('a stalled launch settles with a retryable error, after the backend deadline', async () => {
    // The never-settling invoke from issue #128804 held the Launch spinner
    // forever. The backend bounds its own exe probe at 30s and returns a
    // SPECIFIC error, so the renderer backstop sits above that deadline and
    // the specific message wins the race whenever the backend answers.
    invoke.mockReturnValue(new Promise(() => {}))

    const launch = launchHermesDesktop()

    const assertion = expect(launch).rejects.toThrow(
      'The desktop launch request timed out. Please try Launch again.'
    )

    await vi.advanceTimersByTimeAsync(30_000)

    expect(vi.getTimerCount()).toBe(1)
    await vi.advanceTimersByTimeAsync(LAUNCH_BACKSTOP_MS - 30_000)

    await assertion
  })

  it('resolves when the backend launch completes before the timeout', async () => {
    invoke.mockResolvedValue(undefined)

    await expect(launchHermesDesktop()).resolves.toBeUndefined()
    expect(invoke).toHaveBeenCalledWith('launch_hermes_desktop', { installRoot: '/opt/hermes' })
  })
})
