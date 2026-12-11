// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

const KEY = 'hermes.desktop.portalSidebarStyle.v1'

/** One page load: the store reads what this browser kept. */
async function load(stored?: string) {
  window.localStorage.clear()

  if (stored !== undefined) {
    window.localStorage.setItem(KEY, stored)
  }

  vi.resetModules()

  return import('./portal-sidebar-style')
}

const root = () => window.document.createElement('html')

afterEach(() => window.localStorage.clear())

it('keeps the cards look and marks nothing unless another look was chosen, including a value it does not know', async () => {
  for (const stored of [undefined, 'compact']) {
    const { $portalSidebarStyle, installPortalSidebarStyleAttribute } = await load(stored)
    const html = root()
    installPortalSidebarStyleAttribute(html)

    expect($portalSidebarStyle.get()).toBe('cards')
    expect(html.attributes).toHaveLength(0)
  }
})

it('marks the document with the chosen look and unmarks it on the way back to cards', async () => {
  const { installPortalSidebarStyleAttribute, setPortalSidebarStyle } = await load()
  const html = root()
  installPortalSidebarStyleAttribute(html)

  for (const style of ['slim', 'rows'] as const) {
    setPortalSidebarStyle(style)
    expect(html.dataset.portalSidebar).toBe(style)
    expect(window.localStorage.getItem(KEY)).toBe(style)
  }

  setPortalSidebarStyle('cards')
  expect(html.attributes).toHaveLength(0)
  expect(window.localStorage.getItem(KEY)).toBeNull()
})
