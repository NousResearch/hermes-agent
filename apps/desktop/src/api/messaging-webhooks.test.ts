import { afterEach, describe, expect, it, vi } from 'vitest'

const hermesApi = vi.hoisted(() => vi.fn())

vi.mock('./client', () => ({
  capabilityScoped: (profile?: string) => ({ profile }),
  hermesApi
}))

import { createWebhook, previewWebhookFilters, WebhookFiltersUnsupportedError } from './messaging'

const FILTER = { equals: 'U1', field: 'payload.event.user' }

afterEach(() => hermesApi.mockReset())

describe('webhook filters reach a backend that enforces them', () => {
  it('creates a filtered route only through the filtered endpoint and never falls back on an older runtime', async () => {
    hermesApi.mockRejectedValueOnce(new Error('405: Method Not Allowed'))

    await expect(createWebhook({ filters: [FILTER], name: 'hook' }, 'beta')).rejects.toBeInstanceOf(
      WebhookFiltersUnsupportedError
    )
    expect(hermesApi).toHaveBeenCalledTimes(1)
    expect(hermesApi).toHaveBeenCalledWith(
      expect.objectContaining({ method: 'POST', path: '/api/webhooks/filtered', profile: 'beta' })
    )

    hermesApi.mockResolvedValueOnce({ secret: 's', url: 'u' })
    await createWebhook({ filters: [], name: 'plain' }, 'beta')
    expect(hermesApi).toHaveBeenLastCalledWith(expect.objectContaining({ path: '/api/webhooks', profile: 'beta' }))
  })

  it('previews on the same backend profile as create', async () => {
    hermesApi.mockResolvedValueOnce({ matched: true, results: [] })

    await previewWebhookFilters({ filters: [FILTER], sample: {} }, 'beta')

    expect(hermesApi).toHaveBeenCalledWith(
      expect.objectContaining({ path: '/api/webhooks/preview-filters', profile: 'beta' })
    )
  })
})
