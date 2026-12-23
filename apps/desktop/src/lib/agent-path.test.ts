// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setSessionOwnerResolver } from '@/api/client'
import { $connection } from '@/store/session'

import { resolveAgentHostPath } from './agent-path'

describe('resolveAgentHostPath', () => {
  const api = vi.fn()

  beforeEach(() => {
    vi.stubGlobal('window', { hermesDesktop: { api } })
    $connection.set({ mode: 'local', profile: 'default' } as never)
    setSessionOwnerResolver(id => (id === 'sess-1' ? 'work' : null))
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    api.mockReset()
    setSessionOwnerResolver(null)
    $connection.set(null)
  })

  it("asks the local gateway for the host file behind the chat's own container path", async () => {
    api.mockResolvedValueOnce({ mtimeMs: 1, path: '/home/user/projects/report.md' })

    await expect(resolveAgentHostPath('/workspace/report.md', { sessionId: 'sess-1' })).resolves.toBe(
      '/home/user/projects/report.md'
    )
    const request = api.mock.calls[0][0]
    expect(request.path).toContain('/api/fs/stat?path=%2Fworkspace%2Freport.md&session_id=sess-1')
    expect(request.profile).toBe('work')

    // An SSH workspace's answer names a file on that machine, never one on this disk.
    api.mockResolvedValueOnce({ path: '/srv/report.md' })
    await expect(resolveAgentHostPath('/workspace/report.md')).resolves.toBeNull()
    api.mockRejectedValueOnce(new Error('404'))
    await expect(resolveAgentHostPath('/workspace/gone.md')).resolves.toBeNull()
  })

  it('never asks in remote mode or for non-POSIX paths', async () => {
    await expect(resolveAgentHostPath('C:\\report.md')).resolves.toBeNull()
    await expect(resolveAgentHostPath('/\\nas\\share\\report.md')).resolves.toBeNull()
    $connection.set({ mode: 'remote' } as never)
    await expect(resolveAgentHostPath('/workspace/report.md')).resolves.toBeNull()
    expect(api).not.toHaveBeenCalled()
  })
})
