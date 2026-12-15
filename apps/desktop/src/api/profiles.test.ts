// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection } from './client'
import { createProfile, exportProfileArchive, PROFILE_CREATE_TIMEOUT_MS } from './profiles'

describe('createProfile request timeout', () => {
  const originalDesktop = window.hermesDesktop

  afterEach(() => {
    window.hermesDesktop = originalDesktop
  })

  it('passes a timeout exceeding default-plugins preflight (120s) + skill seeding (60s)', async () => {
    const api = vi.fn(async () => ({ name: 'work', ok: true, path: '/tmp/work' }))
    window.hermesDesktop = { api } as unknown as Window['hermesDesktop']

    await createProfile({ name: 'work' })

    expect(PROFILE_CREATE_TIMEOUT_MS).toBeGreaterThanOrEqual(180_000)
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({
        path: '/api/profiles',
        method: 'POST',
        body: { name: 'work' },
        timeoutMs: PROFILE_CREATE_TIMEOUT_MS
      })
    )
  })
})

it('keeps a native save path on this device even if the active gateway changed while picking it', async () => {
  const previous = window.hermesDesktop
  const api = vi.fn(async () => ({ archive: '/tmp/agent.tar.gz', ok: true }))
  window.hermesDesktop = { api } as unknown as Window['hermesDesktop']
  setApiRequestConnection('ssh-1')

  try {
    await exportProfileArchive('glam', { output: '/tmp/agent.tar.gz' })
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'local', profile: 'glam', path: '/api/profiles/glam/export' })
    )
    await exportProfileArchive('glam')
    expect(api).toHaveBeenLastCalledWith(expect.objectContaining({ connectionId: 'ssh-1' }))
  } finally {
    setApiRequestConnection(null)
    window.hermesDesktop = previous
  }
})
