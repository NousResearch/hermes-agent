// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $textDirection } from '@/store/text-direction'

import { PortalDictationTranscript } from './portal-dictation-transcript'

afterEach(() => {
  cleanup()
  $textDirection.set('auto')
  vi.unstubAllGlobals()
})

describe('PortalDictationTranscript', () => {
  it('draws nothing until the engine streams a word', () => {
    for (const partial of [undefined, '', '   ']) {
      const view = render(<PortalDictationTranscript live partial={partial} />)

      expect(view.container.querySelector("[data-slot='portal-dictation-transcript']")).toBeNull()
      view.unmount()
    }
  })

  it('draws the hypothesis one span per word, in the muted pane', () => {
    const view = render(<PortalDictationTranscript live partial="three four five" />)
    const pane = view.container.querySelector<HTMLElement>("[data-slot='portal-dictation-transcript']")

    expect(pane).toBeTruthy()
    expect(pane!.textContent).toBe('three four five')
    expect(pane!.getAttribute('aria-live')).toBe('polite')
    expect(pane!.hasAttribute('data-live')).toBe(true)
    expect([...pane!.querySelectorAll('.portal-dictation-transcript-word')].map(word => word.textContent)).toEqual([
      'three ',
      'four ',
      'five'
    ])
  })

  it('re-renders only the words that just arrived', () => {
    const view = render(<PortalDictationTranscript live partial="three" />)
    const settled = view.container.querySelector('.portal-dictation-transcript-word')

    view.rerender(<PortalDictationTranscript live partial="three four" />)

    const words = view.container.querySelectorAll('.portal-dictation-transcript-word')

    // The settled word keeps its node: a text node that only changes its contents never restarts
    // the reveal, so nothing already read fades or flashes again.
    expect(words).toHaveLength(2)
    expect(words[0]).toBe(settled)
    expect(view.container.querySelector("[data-slot='portal-dictation-transcript']")!.textContent).toBe('three four')
  })

  it('settles the reveal layer when the stream stops and leaves on an empty take', () => {
    const view = render(<PortalDictationTranscript live partial="three" />)

    view.rerender(<PortalDictationTranscript live={false} partial="three" />)
    expect(view.container.querySelector("[data-slot='portal-dictation-transcript']")!.hasAttribute('data-live')).toBe(
      false
    )

    // Stop / cancel clears `partial` with the take: the pane leaves with it, back to the plain strip.
    view.rerender(<PortalDictationTranscript live={false} partial="" />)
    expect(view.container.querySelector("[data-slot='portal-dictation-transcript']")).toBeNull()
  })

  it('keeps the newest words scrolled into view on update and container resize', () => {
    const resizeCallbacks: ResizeObserverCallback[] = []

    class StubResizeObserver {
      constructor(callback: ResizeObserverCallback) {
        resizeCallbacks.push(callback)
      }
      disconnect = vi.fn()
      observe = vi.fn()
      unobserve = vi.fn()
    }

    vi.stubGlobal('ResizeObserver', StubResizeObserver)

    const view = render(<PortalDictationTranscript live partial="one two" />)
    const pane = view.container.querySelector<HTMLElement>("[data-slot='portal-dictation-transcript']")!
    let scrollHeight = 160

    Object.defineProperty(pane, 'scrollHeight', { configurable: true, get: () => scrollHeight })
    pane.scrollTop = 0

    // New partial words re-pin scrollTop to scrollHeight.
    scrollHeight = 240
    view.rerender(<PortalDictationTranscript live partial="one two three" />)
    expect(pane.scrollTop).toBe(240)

    // Shrinking the window during transcribing keeps the bottom visible with no new partial.
    view.rerender(<PortalDictationTranscript live={false} partial="one two three" />)
    pane.scrollTop = 40
    scrollHeight = 320
    resizeCallbacks.at(-1)?.([], {} as ResizeObserver)
    expect(pane.scrollTop).toBe(320)
  })

  it('propagates forced RTL text direction to match the composer editor', () => {
    $textDirection.set('rtl')
    const view = render(<PortalDictationTranscript live partial="مرحبا بالعالم" />)
    const pane = view.container.querySelector<HTMLElement>("[data-slot='portal-dictation-transcript']")!

    expect(pane.getAttribute('dir')).toBe('rtl')
  })
})
