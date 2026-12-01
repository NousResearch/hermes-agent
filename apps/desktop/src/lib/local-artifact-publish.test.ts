import { afterEach, describe, expect, it, vi } from 'vitest'

import { hostedArtifactsAvailable, resetHostedArtifactsStatus } from './local-artifact-publish'

function desktop(...answers: boolean[]) {
  const api = vi.fn()

  for (const available of answers) {
    api.mockResolvedValueOnce({ available, reason: available ? 'attached' : 'not_logged_in' })
  }

  window.hermesDesktop = { api } as never

  return api
}

afterEach(() => {
  vi.useRealTimers()
  resetHostedArtifactsStatus()
  Reflect.deleteProperty(window, 'hermesDesktop')
})

describe('hostedArtifactsAvailable', () => {
  it('asks again soon after a no, so signing in shows Share without a long wait', async () => {
    vi.useFakeTimers()
    const api = desktop(false, true)

    expect(await hostedArtifactsAvailable()).toBe(false)
    expect(await hostedArtifactsAvailable()).toBe(false)
    expect(api).toHaveBeenCalledTimes(1)

    vi.advanceTimersByTime(31_000)

    expect(await hostedArtifactsAvailable()).toBe(true)
    expect(api).toHaveBeenCalledTimes(2)
  })

  it('keeps a yes for a few minutes', async () => {
    vi.useFakeTimers()
    const api = desktop(true)

    expect(await hostedArtifactsAvailable()).toBe(true)
    vi.advanceTimersByTime(4 * 60_000)
    expect(await hostedArtifactsAvailable()).toBe(true)
    expect(api).toHaveBeenCalledTimes(1)
  })
})
