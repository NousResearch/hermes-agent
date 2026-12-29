import { beforeEach, describe, expect, it, vi } from 'vitest'

// lib/launch takes the invoke as an argument: no Tauri API or nanostores to
// resolve, so this runs in lanes that install only some workspaces (Termux).
import {
  LAUNCH_EXIT_GRACE_MS,
  LAUNCH_INVOKE_BACKSTOP_MS,
  LaunchStillOpenError,
  settleLaunch
} from '../apps/bootstrap-installer/src/lib/launch'

describe('settleLaunch', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })

  it('a stalled launch settles with a retryable error, after the backend deadline', async () => {
    // The never-settling invoke from issue #128804 held the Launch spinner
    // forever. The backend bounds its own exe probe at 30s and returns a
    // SPECIFIC error, so the renderer backstop sits above that deadline and
    // the specific message wins the race whenever the backend answers.
    const launch = settleLaunch(() => new Promise(() => {}))

    const assertion = expect(launch).rejects.toThrow(
      'The desktop launch request timed out. Please try Launch again.'
    )

    await vi.advanceTimersByTimeAsync(30_000)

    expect(vi.getTimerCount()).toBe(1)
    await vi.advanceTimersByTimeAsync(LAUNCH_INVOKE_BACKSTOP_MS - 30_000)

    await assertion
  })

  it('a launch that succeeded but left Setup open re-enables Launch after the exit grace', async () => {
    // The backend exits the installer right after spawning the desktop. When
    // that exit never happens the invoke has already resolved, so without
    // this the button stayed disabled on "Launching" forever.
    let settled = false

    const launch = settleLaunch(() => Promise.resolve()).finally(() => {
      settled = true
    })

    const assertion = expect(launch).rejects.toBeInstanceOf(LaunchStillOpenError)

    await vi.advanceTimersByTimeAsync(LAUNCH_EXIT_GRACE_MS - 1)
    expect(settled).toBe(false)
    await vi.advanceTimersByTimeAsync(1)

    await assertion
  })
})
