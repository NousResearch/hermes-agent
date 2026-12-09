// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { HermesApiRequest } from '@/global'

import { createBrowserFilesBridge } from './browser-files'
import type { BrowserBootstrap } from './browser-transport'

const bootstrap: BrowserBootstrap = {
  authRequired: false,
  basePath: '',
  privateSession: true,
  token: 'test-token'
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe('createBrowserFilesBridge', () => {
  it('wires renamePath through POST /api/fs/rename with the active profile', async () => {
    const apiMock = vi.fn(async (_request: HermesApiRequest) => ({ ok: true, path: '/srv/work/renamed.md' }))
    const api = <T,>(request: HermesApiRequest) => apiMock(request) as Promise<T>
    const files = createBrowserFilesBridge({
      api,
      bootstrap,
      currentProfile: () => 'work'
    })

    await expect(files.renamePath?.('/srv/work/draft.md', 'renamed.md')).resolves.toEqual({
      path: '/srv/work/renamed.md'
    })

    expect(apiMock).toHaveBeenCalledWith({
      body: { name: 'renamed.md', path: '/srv/work/draft.md' },
      method: 'POST',
      path: '/api/fs/rename',
      profile: 'work'
    })
  })

  it('preserves readDir and readFileText alongside renamePath', async () => {
    const apiMock = vi.fn(async ({ path }: HermesApiRequest): Promise<unknown> => {
      if (path.startsWith('/api/fs/list?')) {
        return { entries: [{ isDirectory: false, name: 'a.txt', path: '/srv/a.txt' }] }
      }

      if (path.startsWith('/api/fs/read-text?')) {
        return { byteSize: 5, path: '/srv/a.txt', text: 'hello' }
      }

      return { ok: true, path: '/srv/b.txt' }
    })
    const api = <T,>(request: HermesApiRequest) => apiMock(request) as Promise<T>

    const files = createBrowserFilesBridge({
      api,
      bootstrap,
      currentProfile: () => null
    })

    await expect(files.readDir('/srv')).resolves.toEqual({
      entries: [{ isDirectory: false, name: 'a.txt', path: '/srv/a.txt' }]
    })
    await expect(files.readFileText('/srv/a.txt')).resolves.toMatchObject({ text: 'hello' })
    await expect(files.renamePath?.('/srv/a.txt', 'b.txt')).resolves.toEqual({ path: '/srv/b.txt' })
  })
})
