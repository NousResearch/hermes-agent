import { afterEach, expect, it, vi } from 'vitest'

const KEY = 'hermes.desktop.portalReadingWidth.v1'

/** One page load: the store reads what this browser kept. */
async function load(stored?: string) {
  window.localStorage.clear()

  if (stored !== undefined) {
    window.localStorage.setItem(KEY, stored)
  }

  vi.resetModules()

  return import('./portal-reading-width')
}

const root = () => window.document.createElement('html')

afterEach(() => window.localStorage.clear())

it('marks nothing at the default, so the chat keeps its 960px column', async () => {
  const { $portalReadingWidth, installPortalReadingWidthAttribute } = await load()
  const html = root()
  installPortalReadingWidthAttribute(html)

  expect($portalReadingWidth.get()).toBe('comfortable')
  expect(html.attributes).toHaveLength(0)
})

it('keeps every offered width across a reload', async () => {
  const { PORTAL_READING_WIDTHS } = await load()

  for (const width of PORTAL_READING_WIDTHS) {
    const first = await load()
    first.setPortalReadingWidth(width)
    const stored = window.localStorage.getItem(KEY)

    const { $portalReadingWidth, installPortalReadingWidthAttribute } = await load(stored ?? undefined)
    const html = root()
    installPortalReadingWidthAttribute(html)

    expect($portalReadingWidth.get()).toBe(width)
    expect(html.dataset.portalReadingWidth).toBe(width === 'comfortable' ? undefined : width)
  }
})
