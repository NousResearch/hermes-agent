import { describe, expect, it } from 'vitest'

import { installMockApiClient, MockApiClient } from './mock-api-client'
import { resetDesktopTestState } from './reset-desktop-state'

describe('MockApiClient', () => {
  it('matches registered routes by method, path, and scope while recording requests', async () => {
    installMockApiClient()

    const profilesSpy = MockApiClient.addMockResponse({
      body: { profiles: ['default', 'work'] },
      method: 'GET',
      path: '/api/profiles',
      profile: 'work'
    })

    const createSpy = MockApiClient.addMockResponse({
      body: { ok: true },
      method: 'POST',
      path: /^\/api\/sessions/
    })

    const profiles = await window.hermesDesktop.api<{ profiles: string[] }>({
      path: '/api/profiles?include_hidden=1',
      profile: 'work'
    })

    const created = await window.hermesDesktop.api<{ ok: boolean }>({
      body: { title: 'Draft' },
      method: 'POST',
      path: '/api/sessions'
    })

    expect(profiles).toEqual({ profiles: ['default', 'work'] })
    expect(created).toEqual({ ok: true })
    expect(profilesSpy).toHaveBeenCalledTimes(1)
    expect(createSpy).toHaveBeenCalledTimes(1)
    expect(MockApiClient.getRequests()).toHaveLength(2)
  })

  it('rejects unregistered routes and clears routes on resetDesktopTestState', async () => {
    installMockApiClient()
    MockApiClient.addMockResponse({ body: { ok: true }, path: '/api/status' })
    await expect(window.hermesDesktop.api({ path: '/api/status' })).resolves.toEqual({ ok: true })

    resetDesktopTestState()
    installMockApiClient()

    await expect(window.hermesDesktop.api({ path: '/api/status' })).rejects.toThrow('MockApiClient: unexpected GET /api/status')
    expect(MockApiClient.getRequests()).toHaveLength(1)
  })
})
