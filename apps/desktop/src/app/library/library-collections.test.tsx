import { cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { ArtifactRecord } from '../artifacts/artifact-utils'

import { ItemThumb } from './library-collections'

/** jsdom delivers no intersections: every thumbnail is in view as soon as it is watched. */
class InViewObserver {
  constructor(private readonly onChange: IntersectionObserverCallback) {}
  observe(target: Element) {
    const entry = { isIntersecting: true, target } as unknown as IntersectionObserverEntry
    this.onChange([entry], this as unknown as IntersectionObserver)
  }
  unobserve() {}
  disconnect() {}
}

const png = (fill: string) => `data:image/png;base64,${fill}`

const item = (src: string): ArtifactRecord => ({
  id: 'image',
  kind: 'image',
  value: src,
  href: src,
  label: 'cat.png',
  sessionId: 'chat',
  sessionTitle: 'Moodboard',
  timestamp: 1000
})

beforeEach(() => vi.stubGlobal('IntersectionObserver', InViewObserver))

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

it('shows a restored image again after its thumbnail failed to decode', async () => {
  const { container, rerender } = render(<ItemThumb chat={undefined} item={item(png('AAAA'))} />)
  const thumb = () => container.querySelector<HTMLElement>('[data-slot="library-thumb"]')!
  const shown = () => thumb().querySelector('img')?.getAttribute('src')

  await waitFor(() => expect(shown()).toBe(png('AAAA')))
  fireEvent.error(thumb().querySelector('img')!)
  await waitFor(() => expect(thumb().querySelector('.library-thumb-missing')).not.toBeNull())

  // Restoring an older version changes the source: it renders, without the previous source's placeholder.
  rerender(<ItemThumb chat={undefined} item={item(png('BBBB'))} />)
  await waitFor(() => expect(shown()).toBe(png('BBBB')))
  expect(thumb().querySelector('.library-thumb-missing')).toBeNull()
})
