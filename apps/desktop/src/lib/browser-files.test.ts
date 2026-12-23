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
})
