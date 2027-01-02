// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { $previewTabs, closeRightRail, openPreview } from '@/store/preview'

import { actOnActivePreview } from './preview-act'

vi.mock('@/lib/host-capabilities', async original => ({ ...(await original<object>()), hostHas: () => false }))

afterEach(closeRightRail)

it('does not say that nothing is open while the Webapp shows a page', async () => {
  expect(await actOnActivePreview({ kind: 'elements' })).toMatchObject({
    error: expect.stringContaining('No page is open')
  })

  const url = 'https://docs.example/'
  openPreview({ kind: 'url', label: '', source: url, url })
  expect($previewTabs.get()).toHaveLength(1)

  for (const kind of ['elements', 'reload']) {
    expect(await actOnActivePreview({ kind })).toMatchObject({ error: expect.stringContaining('A page is open') })
  }
})
