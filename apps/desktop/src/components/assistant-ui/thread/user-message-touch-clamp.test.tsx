import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $widthClass } from '@/app/redesign/breakpoints'
import { $touchPointer } from '@/lib/touch-interaction'
import { $promptPinned } from '@/store/prompt-pin'

import {
  assistantMessage,
  stubThreadEnvironment,
  stubThreadViewportSize,
  ThreadRuntime,
  userMessage
} from '../test-utils'

import { Thread } from '.'

const PROMPT = 'a long prompt with pasted image notes'

/** ResizeObservers whose deliveries the test drives, since jsdom has no layout. */
const observers = new Map<Element, Set<ResizeObserverCallback>>()

class DrivenResizeObserver {
  private readonly callback: ResizeObserverCallback

  constructor(callback: ResizeObserverCallback) {
    this.callback = callback
  }

  disconnect() {
    for (const callbacks of observers.values()) {
      callbacks.delete(this.callback)
    }
  }

  observe(element: Element) {
    observers.set(element, (observers.get(element) ?? new Set()).add(this.callback))
  }

  unobserve(element: Element) {
    observers.get(element)?.delete(this.callback)
  }
}

stubThreadEnvironment()
vi.stubGlobal('ResizeObserver', DrivenResizeObserver)
stubThreadViewportSize()

/** Report a laid-out height for the innermost observed box holding the prompt. */
function layOutPrompt(blockSize: number) {
  const text = screen.getByText(PROMPT)
  const holders = [...observers.keys()].filter(element => observers.get(element)?.size && element.contains(text))
  const box = holders.find(element => !holders.some(other => other !== element && element.contains(other)))

  expect(box).toBeTruthy()

  const entry = { target: box, borderBoxSize: [{ blockSize, inlineSize: 600 }] } as unknown as ResizeObserverEntry

  act(() => {
    for (const callback of observers.get(box!) ?? []) {
      callback([entry], {} as ResizeObserver)
    }
  })

  return box!.parentElement!
}

function renderTouchThread() {
  render(
    <ThreadRuntime messages={[userMessage('user-1', PROMPT), assistantMessage()]}>
      <Thread />
    </ThreadRuntime>
  )
}

beforeEach(() => {
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'
  // These tests exercise the sticky clamp, which only exists while prompts are pinned: opt in
  // explicitly, since an unset choice leaves compact viewports unpinned.
  $promptPinned.set(true)
  $touchPointer.set(true)
})

afterEach(() => {
  cleanup()
  $promptPinned.set(null)
  $touchPointer.set(false)
  $widthClass.set('wide')
  delete window.document.documentElement.dataset.hermesDesktopHost
  vi.restoreAllMocks()
})

describe('touch user bubble clamp', () => {
  // A tablet has no hover and no tap-to-edit, and the bubble is sticky: an
  // unclamped long prompt pinned at the top of the transcript hid the reply.
  it('clamps a long prompt and lets an explicit toggle hold it open', async () => {
    renderTouchThread()
    await screen.findByText(PROMPT)

    const body = layOutPrompt(400)

    expect(body.classList.contains('sticky-human-clamp')).toBe(true)
    expect(body.dataset.clamped).toBe('true')

    const toggle = screen.getByRole('button', { name: 'Expand message' })

    expect(toggle.getAttribute('aria-expanded')).toBe('false')

    fireEvent.click(toggle)

    expect(toggle.getAttribute('aria-expanded')).toBe('true')
    expect(body.classList.contains('sticky-human-clamp')).toBe(false)

    fireEvent.click(toggle)

    expect(toggle.getAttribute('aria-expanded')).toBe('false')
    expect(body.classList.contains('sticky-human-clamp')).toBe(true)
  })

  it('offers no toggle for a prompt that fits the clamp', async () => {
    renderTouchThread()
    await screen.findByText(PROMPT)

    const body = layOutPrompt(20)

    expect(body.dataset.clamped).toBeUndefined()
    expect(screen.queryByRole('button', { name: 'Expand message' })).toBeNull()
  })

  // Reading scrollHeight outside ResizeObserver timing forces a layout, and the
  // observer delivers every bubble's size at once: a read per bubble between the
  // style writes turns one delivery into a reflow cascade.
  it('sizes the clamp from the observed height without reading scrollHeight', async () => {
    renderTouchThread()
    await screen.findByText(PROMPT)

    const reads: Element[] = []

    vi.spyOn(Element.prototype, 'scrollHeight', 'get').mockImplementation(function (this: Element) {
      reads.push(this)

      return 0
    })

    const body = layOutPrompt(400)

    expect(body.dataset.clamped).toBe('true')
    expect(reads.filter(element => body.contains(element))).toEqual([])
  })

  it('re-measures the clamp when crossing between medium and compact width classes', async () => {
    $widthClass.set('medium')
    const clamp = stubClampMaxHeight('92px')

    renderTouchThread()
    await screen.findByText(PROMPT)

    // A 3-line prompt (~68px) fits inside desktop/medium's 4-line clamp (92px).
    const body = layOutPrompt(68)
    expect(body.dataset.clamped).toBeUndefined()
    expect(screen.queryByRole('button', { name: 'Expand message' })).toBeNull()

    // Crossing into compact (< 640px) tightens .sticky-human-clamp to 1 line (~23.2px):
    // the same 3-line prompt must now clamp and offer the touch expand toggle.
    clamp.maxHeight = '23.2px'
    act(() => {
      $widthClass.set('compact')
    })

    expect(body.dataset.clamped).toBe('true')
    const toggle = screen.getByRole('button', { name: 'Expand message' })
    expect(toggle.getAttribute('aria-expanded')).toBe('false')

    // Returning to medium (>= 640px) lifts the clamp and hides the toggle again.
    clamp.maxHeight = '92px'
    act(() => {
      $widthClass.set('medium')
    })

    expect(body.dataset.clamped).toBeUndefined()
    expect(screen.queryByRole('button', { name: 'Expand message' })).toBeNull()
  })

  // An expanded bubble has the clamp class off, so its limit has to be learned
  // without it: a tablet rotated past 640px with a 3-line prompt open kept a
  // collapse toggle that no longer changed the text.
  it('re-measures an expanded prompt when crossing between compact and medium', async () => {
    $widthClass.set('compact')
    const clamp = stubClampMaxHeight('23.2px')

    renderTouchThread()
    await screen.findByText(PROMPT)

    const body = layOutPrompt(68)

    fireEvent.click(screen.getByRole('button', { name: 'Expand message' }))
    expect(body.classList.contains('sticky-human-clamp')).toBe(false)

    clamp.maxHeight = '92px'
    act(() => {
      $widthClass.set('medium')
    })

    expect(screen.queryByRole('button', { name: 'Expand message' })).toBeNull()

    // Back under 640px the open prompt overflows the 1-line clamp again, so its
    // toggle returns, still open.
    clamp.maxHeight = '23.2px'
    act(() => {
      $widthClass.set('compact')
    })

    expect(screen.getByRole('button', { name: 'Expand message' }).getAttribute('aria-expanded')).toBe('true')
    expect(body.classList.contains('sticky-human-clamp')).toBe(false)
  })
})

/** Resolve `.sticky-human-clamp`'s max-height as the stylesheet would at the current width. */
function stubClampMaxHeight(maxHeight: string) {
  const clamp = { maxHeight }
  const originalGetComputedStyle = window.getComputedStyle.bind(window)

  vi.spyOn(window, 'getComputedStyle').mockImplementation((element, pseudo) => {
    const style = originalGetComputedStyle(element, pseudo)

    if (element instanceof HTMLElement && element.classList.contains('sticky-human-clamp')) {
      return new Proxy(style, {
        get(target, prop, receiver) {
          if (prop === 'maxHeight') {
            return clamp.maxHeight
          }

          const value = Reflect.get(target, prop, receiver)

          return typeof value === 'function' ? value.bind(target) : value
        }
      })
    }

    return style
  })

  return clamp
}
