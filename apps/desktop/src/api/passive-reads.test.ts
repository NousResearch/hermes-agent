import { beforeEach, describe, expect, it, vi } from 'vitest'

import { hermesApi } from './client'
import { getProfiles } from './profiles'
import { getSession } from './sessions'

vi.mock('./client', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  hermesApi: vi.fn()
}))

const mockApi = vi.mocked(hermesApi)

// Electron main and the Webapp's relay start a backend, dial an SSH box or wake a Cloud machine for any
// request but one marked `passive`. A lookup that only wants to know where a chat is must carry the mark.
describe('a read that must not start the machine it asks', () => {
  beforeEach(() => {
    mockApi.mockReset()
    mockApi.mockResolvedValue({ id: 'chat', profiles: [] } as never)
  })

  it('asks a saved machine for a chat without starting it', async () => {
    await getSession('chat', { connectionId: 'studio', profile: 'default' }, { passive: true })

    expect(mockApi).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'studio', passive: true, path: '/api/sessions/chat?profile=default' })
    )
  })

  it('asks a saved machine for its agents without starting it', async () => {
    await getProfiles({ connectionId: 'studio' }, { passive: true })

    expect(mockApi).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'studio', passive: true, path: '/api/profiles' })
    )
  })

  it('leaves every other read as it was', async () => {
    await getSession('chat', { connectionId: 'studio', profile: 'default' })
    await getProfiles({ connectionId: 'studio' })

    expect(mockApi.mock.calls.some(([request]) => 'passive' in request)).toBe(false)
  })
})
