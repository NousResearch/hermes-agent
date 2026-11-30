import { beforeEach, describe, expect, it, vi } from 'vitest'

// lib/launch takes the invoke as an argument: no Tauri API or nanostores to
// resolve, so this runs in lanes that install only some workspaces (Termux).
import { LAUNCH_INVOKE_BACKSTOP_MS, settleLaunch } from '../apps/bootstrap-installer/src/lib/launch'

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

  it('resolves when the backend launch completes before the timeout', async () => {
    await expect(settleLaunch(() => Promise.resolve())).resolves.toBeUndefined()
  })
})
