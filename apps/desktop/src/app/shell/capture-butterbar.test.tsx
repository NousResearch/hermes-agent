// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { PreviewBrowserToolbar } from '@/app/chat/right-rail/preview-browser-bar'
import { previewPageHeld, watchPreviewPageUse } from '@/app/chat/right-rail/preview-page-hold'
import { registerButterbar } from '@/store/butterbar'

import { Butterbar } from './butterbar'
import { CaptureButterbar } from './capture-butterbar'

const show = vi.hoisted(() => vi.fn())
vi.mock('@/app/chat/right-rail/show-preview-tab', () => ({ showPreviewTab: show }))

/** Chromium's answer for each Stop button, in the order the bars were mounted. */
let visible: ((isVisible: boolean) => void)[] = []

beforeEach(() => {
  visible = []
  vi.useFakeTimers()
  vi.stubGlobal(
    'IntersectionObserver',
    class {
      disconnect = () => undefined
      observe = () => undefined
      constructor(callback: (entries: { isVisible: boolean }[]) => void) {
        visible.push(isVisible => callback([{ isVisible }]))
      }
    }
  )
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

const page = (tabId: string, site: string, stop = vi.fn(), inUse: 'both' | 'microphone' | null = 'both') => (
  <PreviewBrowserToolbar
    canGoBack={false}
    canGoForward={false}
    capture={{ inUse, site, stop, tabId }}
    consoleOpen={false}
    devToolsOpen={false}
    key={tabId}
    loading={false}
    onBack={() => undefined}
    onForward={() => undefined}
    onNavigate={() => undefined}
    onReload={() => undefined}
    onToggleConsole={() => undefined}
    onToggleDevTools={() => undefined}
    url={site}
  />
)

const app = (...pages: ReturnType<typeof page>[]) => (
  <MemoryRouter>
    {pages}
    <CaptureButterbar />
    <Butterbar />
  </MemoryRouter>
)

const see = (at: number, isVisible: boolean) =>
  act(async () => {
    visible[at](isVisible)
    vi.advanceTimersByTime(500)
  })

const notice = () => screen.queryByRole('list')?.textContent ?? null

it('names each page whose Stop button is out of sight, with its own way back and its own Stop', async () => {
  const [stopA, stopB] = [vi.fn(), vi.fn()]
  const view = render(app(page('a', 'https://a.test', stopA), page('b', 'https://b.test', stopB, 'microphone')))
  await see(0, true)
  await see(1, true)
  expect(notice()).toBeNull()

  await see(0, false)
  await see(1, false)
  expect(notice()).toContain('https://a.test can use your camera and microphone')
  expect(notice()).toContain('https://b.test can use your microphone')

  fireEvent.click(screen.getByRole('button', { name: 'Stop: https://b.test' }))
  expect(stopB).toHaveBeenCalledOnce()
  expect(stopA).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole('button', { name: 'Show page: https://a.test' }))
  expect(show).toHaveBeenCalledWith('a', expect.any(Function))

  // Stopped, and closed.
  view.rerender(app(page('a', 'https://a.test', stopA), page('b', 'https://b.test', stopB, null)))
  expect(notice()).not.toContain('b.test')
  view.rerender(app())
  expect(notice()).toBeNull()
})

it('is not rotated away by another notice', async () => {
  const off = registerButterbar({ id: 'terms', node: 'Terms', priority: 9 })
  render(app(page('a', 'https://a.test')))
  await see(0, false)
  await act(async () => vi.advanceTimersByTime(20_000))
  expect(notice()).toContain('https://a.test')
  expect(screen.queryByText('Terms')).toBeNull()
  off()
})

it('keeps a hidden page that is in a call, past the limit for hidden pages', async () => {
  const end = watchPreviewPageUse(render(<div />).container, 'a')
  const view = render(app(page('a', 'https://a.test', vi.fn(), null)))
  expect(await previewPageHeld('a')).toBe(false)

  view.rerender(app(page('a', 'https://a.test')))
  expect(await previewPageHeld('a')).toBe(true)
  end()
})
