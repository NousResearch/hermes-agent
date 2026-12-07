// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $shellChoice } from '@/store/shell-variant'
import { ThemeProvider } from '@/themes/context'

import { AppearanceSettings } from './appearance-settings'

const initialChoice = $shellChoice.get()

beforeEach(() => {
  $shellChoice.set(true)
  Object.defineProperty(Element.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() })
})

afterEach(() => {
  cleanup()
  $shellChoice.set(initialChoice)
})

function size(el: HTMLElement, scrollHeight: number, clientHeight: number) {
  Object.defineProperty(el, 'scrollHeight', { configurable: true, value: scrollHeight })
  Object.defineProperty(el, 'clientHeight', { configurable: true, value: clientHeight })
}

/** The Appearance page inside a page scroller, with the compact Theme gallery scrolled to `galleryTop`. */
function renderGallery(galleryTop: number) {
  const { container } = render(
    <div data-testid="page" style={{ overflowY: 'auto' }}>
      <MemoryRouter initialEntries={['/settings?tab=appearance']}>
        <QueryClientProvider client={new QueryClient()}>
          <ThemeProvider>
            <AppearanceSettings />
          </ThemeProvider>
        </QueryClientProvider>
      </MemoryRouter>
    </div>
  )

  const page = container.firstElementChild as HTMLElement
  const gallery = container.querySelector<HTMLElement>('.max-h-96.overflow-y-auto')!

  size(page, 4000, 600)
  size(gallery, 860, 384)
  page.scrollTop = 1000
  gallery.scrollTop = galleryTop

  return { gallery, page }
}

const wheel = (deltaY: number, cancelable = true) => new WheelEvent('wheel', { bubbles: true, cancelable, deltaY })

describe('compact Theme gallery wheel handoff', () => {
  it('moves the page once the last palette is in view, in the same gesture', () => {
    const { gallery, page } = renderGallery(476)

    // The first event of a gesture is cancelable; the browser's later ones in a
    // gesture latched to the gallery are not.
    const first = wheel(120)
    gallery.dispatchEvent(first)
    gallery.dispatchEvent(wheel(80, false))

    expect(first.defaultPrevented).toBe(true)
    expect(page.scrollTop).toBe(1200)
  })

  it('moves the page back up from the first palette', () => {
    const { gallery, page } = renderGallery(0)

    gallery.dispatchEvent(wheel(-150))

    expect(page.scrollTop).toBe(850)
  })

  it('leaves the gallery its own wheel while it still has palettes to show', () => {
    const { gallery, page } = renderGallery(200)

    const event = wheel(120)
    gallery.dispatchEvent(event)

    expect(event.defaultPrevented).toBe(false)
    expect(page.scrollTop).toBe(1000)
  })
})
