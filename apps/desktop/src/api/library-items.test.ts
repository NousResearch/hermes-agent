import { beforeEach, expect, it, vi } from 'vitest'

import type { ProfileScope } from './client'

const hermesApi = vi.hoisted(() => vi.fn())

vi.mock('./client', () => ({
  capabilityScoped: (scope: unknown) => scope,
  getApiRequestConnection: () => '',
  hermesApi,
  sessionMutationOwnerPin: () => ({}),
  sessionReadOwnerPin: () => ({})
}))

import { clearLibraryItemsUnsupported, getLibraryItems, resetLibraryItemsCapability } from './library-items'

beforeEach(() => {
  resetLibraryItemsCapability()
  hermesApi.mockReset()
})

it('asks a connection again after its endpoint moves, even when the old gateway had no route', async () => {
  const scope = { connectionId: 'edited', profile: 'design' } as ProfileScope

  hermesApi
    .mockRejectedValueOnce(new Error('No such API endpoint'))
    .mockResolvedValueOnce({ items: null, revision: 'r4' })

  expect(await getLibraryItems('chat', scope, 4)).toBeNull()
  expect(hermesApi).toHaveBeenCalledTimes(1)

  clearLibraryItemsUnsupported('edited')

  expect(await getLibraryItems('chat', scope, 4)).toMatchObject({ revision: 'r4' })
  expect(hermesApi).toHaveBeenCalledTimes(2)
})
