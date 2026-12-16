// @vitest-environment jsdom
import { expect, it, vi } from 'vitest'

import { signInSavedConnection } from './browser-saved-connection-oauth'
import { createBrowserSavedConnections } from './browser-saved-connections'

const url = 'https://remote.example'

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
