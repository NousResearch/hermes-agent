// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

const KEY = 'hermes.desktop.portalGrain.v1'

/** One page load: the store reads what this browser kept. */
async function load(stored?: string) {
  window.localStorage.clear()

  if (stored !== undefined) {
    window.localStorage.setItem(KEY, stored)
  }

  vi.resetModules()

  return import('./portal-grain')
}

const root = () => window.document.createElement('html')

afterEach(() => window.localStorage.clear())

it('marks nothing at the default, so the panels keep their grain', async () => {
  const { $portalGrainShown, installPortalGrainAttribute } = await load()
  const html = root()
  installPortalGrainAttribute(html)

  expect($portalGrainShown.get()).toBe(true)
  expect(html.attributes).toHaveLength(0)
})

it('marks the document grain-off when it is turned off, and unmarks it when turned back on', async () => {
  const { installPortalGrainAttribute, setPortalGrainShown } = await load()
  const html = root()
  installPortalGrainAttribute(html)

  setPortalGrainShown(false)
  expect(html.dataset.portalGrain).toBe('off')
  expect(window.localStorage.getItem(KEY)).toBe('off')

  setPortalGrainShown(true)
  expect(html.attributes).toHaveLength(0)
  expect(window.localStorage.getItem(KEY)).toBeNull()
})

it('paints a saved choice to turn the grain off on the next launch', async () => {
  const { installPortalGrainAttribute } = await load('off')
  const html = root()
  installPortalGrainAttribute(html)

  expect(html.dataset.portalGrain).toBe('off')
})

it('reads a stored value it does not know as grain shown', async () => {
  const { $portalGrainShown } = await load('maybe')

  expect($portalGrainShown.get()).toBe(true)
})
