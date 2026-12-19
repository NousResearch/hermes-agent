// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

afterEach(() => window.localStorage.clear())

it('leaves scrollbars alone by default and restores only the selected panels after reload', async () => {
  const root = document.createElement('html')
  const first = await import('./visible-scrollbars')
  const stop = first.installVisibleScrollbars(root)
  expect(root.dataset.visibleScrollbars).toBeUndefined()
  first.toggleScrollbar('preview')
  first.toggleScrollbar('chat')
  expect(root.dataset.visibleScrollbars?.split(' ').sort()).toEqual(['chat', 'preview'])
  first.toggleScrollbar('chat')
  stop()

  vi.resetModules()
  const next = await import('./visible-scrollbars')
  const reloaded = document.createElement('html')
  const unsubscribe = next.installVisibleScrollbars(reloaded)
  expect(reloaded.dataset.visibleScrollbars).toBe('preview')
  next.toggleScrollbar('preview')
  expect(reloaded.dataset.visibleScrollbars).toBeUndefined()
  unsubscribe()
})
