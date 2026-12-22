// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { deactivateFsss, getFsssStatus, saveFsssConfig } from './fsss'

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('FSSS API helpers', () => {
  it('reads the sticky-session status', async () => {
    const api = vi.fn(async () => ({}))
    vi.stubGlobal('hermesDesktop', { api })

    await getFsssStatus()

    expect(api).toHaveBeenCalledWith(expect.objectContaining({ path: '/api/fallback/sticky' }))
  })

  it('writes partial config with PUT', async () => {
    const api = vi.fn(async () => ({}))
    vi.stubGlobal('hermesDesktop', { api })

    await saveFsssConfig({ enabled: true, trigger_failures: 4 })

    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({
        body: { enabled: true, trigger_failures: 4 },
        method: 'PUT',
        path: '/api/fallback/sticky'
      })
    )
  })

  it('deactivates the armed window with POST', async () => {
    const api = vi.fn(async () => ({}))
    vi.stubGlobal('hermesDesktop', { api })

    await deactivateFsss()

    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({ method: 'POST', path: '/api/fallback/sticky/deactivate' })
    )
  })

  it('carries an explicit profile scope on the request', async () => {
    const api = vi.fn(async () => ({}))
    vi.stubGlobal('hermesDesktop', { api })

    await getFsssStatus('bot1')

    expect(api).toHaveBeenCalledWith(expect.objectContaining({ path: '/api/fallback/sticky', profile: 'bot1' }))
  })
})