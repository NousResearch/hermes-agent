// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import type { SubmissionDestination } from './submission-destination'
import { uploadServerOwnedImage } from './upload-server-image'

afterEach(() => vi.unstubAllGlobals())

it('names an image that is not on disk instead of posting the read error', async () => {
  const api = vi.fn()
  const readFileDataUrl = vi.fn(async (path: string) => ({ error: 'ENOENT', message: 'not here', ok: false, path }))

  vi.stubGlobal('hermesDesktop', { api, readFileDataUrl })

  const destination = {
    connectionMode: 'local',
    owner: 'default',
    source: { connectionId: 'local', profile: 'default' }
  } as unknown as SubmissionDestination

  await expect(
    uploadServerOwnedImage(
      { id: 'image:a', kind: 'image', label: 'a.png' },
      destination,
      '/root/a.png',
      'a.png',
      'sess-1'
    )
  ).rejects.toThrow('Could not read a.png')
  expect(api).not.toHaveBeenCalled()
})
