// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { $webappOauthPending, signInSavedConnection } from './browser-saved-connection-oauth'
import { createBrowserSavedConnections } from './browser-saved-connections'

const url = 'https://remote.example'

afterEach(() => {
  vi.useRealTimers()
  vi.restoreAllMocks()
})

function fixture(authMode: 'oauth' | 'token') {
  const api = vi.fn().mockResolvedValueOnce({
    connections: [{ authMode, id: 'existing', kind: 'remote', label: 'Original', url }]
  })
  const saved = createBrowserSavedConnections({
    api,
    bootstrap: { authRequired: true, basePath: '', privateSession: false, token: '' }
  })

  return { api, saved }
}

it.each(['token', 'oauth'] as const)('does not edit or sign in to a duplicate %s row from Add', async mode => {
  const { api, saved } = fixture(mode)
  const draft = { connectionId: null, label: 'New' }

  api.mockRejectedValueOnce(new Error('Unexpected write'))
  await expect.soft(signInSavedConnection(api, saved, `${url}/`, draft)).rejects.toThrow(/already exists/)
  expect(api).toHaveBeenCalledTimes(1)
})

it('returns the saved draft id for retry if starting sign-in fails', async () => {
  const { api, saved } = fixture('token')
  const draft = { connectionId: null, label: 'New' }
  const connection = { id: 'new', kind: 'remote', label: 'New', url: 'https://other.example' }

  api
    .mockResolvedValueOnce({ connection, registry: { connections: [connection] } })
    .mockRejectedValueOnce(new Error('Start failed'))
  await expect(signInSavedConnection(api, saved, connection.url, draft)).resolves.toMatchObject({
    connectionId: 'new',
    connected: false,
    ok: false,
    error: 'Start failed'
  })
})

it.each([true, false])('waits for older gateways to stop reporting pending (success: %s)', async success => {
  vi.useFakeTimers()
  vi.spyOn(window, 'open').mockReturnValue(null)
  const { api, saved } = fixture('oauth')
  const redirectUri = 'http://127.0.0.1:9120/callback'

  api
    .mockResolvedValueOnce({ authorizeUrl: url, expiresAt: Date.now() / 1000 + 60, redirectUri })
    .mockResolvedValueOnce({ pending: true, signedIn: true })
    .mockResolvedValueOnce({ pending: false, signedIn: success })

  const result = signInSavedConnection(api, saved, url)

  await vi.advanceTimersByTimeAsync(0)
  expect($webappOauthPending.get()).toEqual({ connectionId: 'existing', redirectUri })
  await vi.runAllTimersAsync()
  await expect(result).resolves.toMatchObject({ connected: success, ok: success })
  expect($webappOauthPending.get()).toBeNull()
})

it.each([true, false])('keeps the redirect field until the current attempt finishes (success: %s)', async success => {
  vi.useFakeTimers()
  vi.spyOn(window, 'open').mockReturnValue(null)
  const { api, saved } = fixture('oauth')
  const redirectUri = 'http://127.0.0.1:9120/callback'

  api
    .mockResolvedValueOnce({ attemptId: 'new', authorizeUrl: url, expiresAt: Date.now() / 1000 + 60, redirectUri })
    .mockResolvedValueOnce({
      pending: true,
      pendingAttemptIds: ['new', 'other'],
      signedIn: true,
      completedAttemptIds: ['old']
    })
    .mockResolvedValueOnce({
      pending: true,
      pendingAttemptIds: ['other'],
      signedIn: true,
      completedAttemptIds: success ? ['new', 'other-success'] : ['old']
    })

  const result = signInSavedConnection(api, saved, url)

  await vi.advanceTimersByTimeAsync(0)
  expect.soft($webappOauthPending.get()).toEqual({ connectionId: 'existing', redirectUri })
  await vi.runAllTimersAsync()
  await expect(result).resolves.toMatchObject({ connected: success, ok: success })
  expect($webappOauthPending.get()).toBeNull()
})
