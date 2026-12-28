// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { I18nProvider } from '@/i18n/context'

import ListingEmbed from './listing-embed'

afterEach(cleanup)

const PHOTOS = ['a', 'b', 'c', 'd', 'e'].map(name => `https://photos.example/${name}.jpg`)

const shown = () => (within(screen.getByRole('dialog')).getByRole('img') as HTMLImageElement).src

// The listing viewer pages the whole set, past the three mosaic tiles, with
// the keys, and wraps around; the viewer owning its arrows must not cut that off.
it('pages every listing photo in the viewer with the arrow keys, wrapping at the ends', async () => {
  await act(async () => {
    render(
      <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
        <ListingEmbed code={JSON.stringify({ address: '1 Example Way', images: PHOTOS })} />
      </I18nProvider>
    )
  })

  await act(async () => {
    fireEvent.click(screen.getAllByRole('button', { name: '1 Example Way' })[0]!)
  })
  expect(shown()).toBe(PHOTOS[0])

  for (const expected of [PHOTOS[1], PHOTOS[2], PHOTOS[3], PHOTOS[4], PHOTOS[0]]) {
    await act(async () => {
      fireEvent.keyDown(screen.getByRole('dialog'), { key: 'ArrowRight' })
    })
    expect(shown()).toBe(expected)
  }

  await act(async () => {
    fireEvent.keyDown(screen.getByRole('dialog'), { key: 'ArrowLeft' })
  })
  expect(shown()).toBe(PHOTOS[4])
})
