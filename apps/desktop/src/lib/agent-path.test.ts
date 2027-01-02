// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setSessionOwnerResolver } from '@/api/client'
import { $connection } from '@/store/session'

import { resolveAgentHostPath } from './agent-path'

describe('resolveAgentHostPath', () => {
  const api = vi.fn()
  const getConnection = vi.fn()
  const getConnectionFor = vi.fn()
  const chat = { sessionId: 'sess-1' }

  beforeEach(() => {
    vi.stubGlobal('window', { hermesDesktop: { api, getConnection, getConnectionFor } })
    getConnection.mockResolvedValue({ mode: 'local' })
    getConnectionFor.mockResolvedValue({ mode: 'local' })
    $connection.set({ mode: 'local', profile: 'default' } as never)
    setSessionOwnerResolver(id => (id === 'sess-1' ? 'work' : null))
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    api.mockReset()
    getConnection.mockReset()
    getConnectionFor.mockReset()
    setSessionOwnerResolver(null)
    $connection.set(null)
  })

  it("asks the local gateway for the host file behind the chat's own container path", async () => {
    api.mockResolvedValueOnce({ mtimeMs: 1, path: '/home/user/projects/report.md' })

    await expect(resolveAgentHostPath('/workspace/report.md', chat)).resolves.toBe(
      '/home/user/projects/report.md'
    )
    const request = api.mock.calls[0][0]
    expect(request.path).toContain('/api/fs/stat?path=%2Fworkspace%2Freport.md&session_id=sess-1')
    expect(request.profile).toBe('work')

    // An SSH workspace's answer names a file on that machine, never one on this disk.
    api.mockResolvedValueOnce({ path: '/srv/report.md' })
    await expect(resolveAgentHostPath('/workspace/report.md', chat)).resolves.toBeNull()
    api.mockRejectedValueOnce(new Error('404'))
    await expect(resolveAgentHostPath('/workspace/gone.md', chat)).resolves.toBeNull()
  })

  it('never takes a path from another chat or another machine', async () => {
    api.mockResolvedValue({ mtimeMs: 1, path: '/home/remote-alice/report.md' })

    // No chat, or one whose owner is unknown: the foreground profile's sandbox is not its file.
    await expect(resolveAgentHostPath('/workspace/report.md')).resolves.toBeNull()
    await expect(resolveAgentHostPath('/workspace/report.md', { sessionId: 'sess-unknown' })).resolves.toBeNull()

    // The owner's profile follows an SSH/URL override, by name and through the `local` connection.
    getConnection.mockResolvedValue({ mode: 'remote' })
    getConnectionFor.mockResolvedValue({ mode: 'remote' })
    await expect(resolveAgentHostPath('/workspace/report.md', chat)).resolves.toBeNull()
    expect(getConnection).toHaveBeenCalledWith('work')
    const pinned = { ...chat, owner: { connectionId: 'local', profile: 'work' } }
    await expect(resolveAgentHostPath('/workspace/report.md', pinned)).resolves.toBeNull()
    expect(getConnectionFor).toHaveBeenCalledWith({ connectionId: 'local', profile: 'work' })
    expect(api).not.toHaveBeenCalled()
  })

  it('never asks in remote mode or for non-POSIX paths', async () => {
    await expect(resolveAgentHostPath('C:\\report.md', chat)).resolves.toBeNull()
    await expect(resolveAgentHostPath('/\\nas\\share\\report.md', chat)).resolves.toBeNull()
    $connection.set({ mode: 'remote' } as never)
    await expect(resolveAgentHostPath('/workspace/report.md', chat)).resolves.toBeNull()
    expect(api).not.toHaveBeenCalled()
  })
})
