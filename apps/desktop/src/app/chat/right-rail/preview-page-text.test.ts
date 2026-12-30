// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { runPreviewGuestScript } from './preview-drive-channels'
import { readPreviewPageText } from './preview-page-text'

vi.mock('./preview-drive-channels', () => ({ runPreviewGuestScript: vi.fn() }))

const guest = { getWebContentsId: () => 7 } as unknown as Parameters<typeof readPreviewPageText>[0]
const run = vi.mocked(runPreviewGuestScript)
const withFrame = ['Shop', { site: 'https://pay.example', steps: [{ at: 0, of: 1 }] }]

afterEach(() => vi.unstubAllGlobals())

it.each([
  ['page-1', 'reads'],
  ['page-2', 'refuses']
])('after the frames are read the page is %s: %s', async (after, what) => {
  const readPreviewGuestFrame = vi.fn(async () => ({ parts: ['Card payment'], site: 'https://pay.example' }))

  vi.stubGlobal('hermesDesktop', { readPreviewGuestFrame })
  run.mockResolvedValueOnce({ page: 'page-1', parts: withFrame }).mockResolvedValueOnce(after)

  const text = readPreviewPageText(guest, new AbortController().signal)

  await (what === 'reads'
    ? expect(text).resolves.toMatch(/Shop[^]*pay\.example[^]*Card payment/)
    : expect(text).rejects.toThrow('The page changed'))
})
