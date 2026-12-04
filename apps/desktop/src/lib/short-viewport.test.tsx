import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { $browserShortViewport } from './browser-viewport'
import { useShortViewport } from './short-viewport'

function Shortness() {
  return <span data-testid="short">{String(useShortViewport())}</span>
}

const short = () => screen.getByTestId('short').textContent

let mediaShort = false
const listeners = new Set<() => void>()

/** The layout query is the host's own (a squeezed window, or a browser that resizes the layout with the
 *  keyboard); the browser signal is the one `installBrowserViewport` publishes off the visible height. */
function stubMedia() {
  vi.stubGlobal('matchMedia', (query: string) => ({
    addEventListener: (_type: string, listener: () => void) => {
      if (query === '(max-height: 30rem)') {
        listeners.add(listener)
      }
    },
    get matches() {
      return query === '(max-height: 30rem)' && mediaShort
    },
    media: query,
    removeEventListener: (_type: string, listener: () => void) => listeners.delete(listener)
  }))
}

function setMediaShort(value: boolean) {
  act(() => {
    mediaShort = value
    listeners.forEach(listener => listener())
  })
}

afterEach(() => {
  cleanup()
  $browserShortViewport.set(false)
  listeners.clear()
  mediaShort = false
  vi.unstubAllGlobals()
})

it('reports short from the layout media query', () => {
  stubMedia()
  render(<Shortness />)

  expect(short()).toBe('false')

  setMediaShort(true)
  expect(short()).toBe('true')

  setMediaShort(false)
  expect(short()).toBe('false')
})

it('reports short from the browser viewport signal where the layout height does not move', () => {
  stubMedia()
  render(<Shortness />)

  expect(short()).toBe('false')

  act(() => $browserShortViewport.set(true))
  expect(short()).toBe('true')

  act(() => $browserShortViewport.set(false))
  expect(short()).toBe('false')
})

it('stays not-short when neither signal says so', () => {
  stubMedia()
  render(<Shortness />)

  expect(short()).toBe('false')
})
