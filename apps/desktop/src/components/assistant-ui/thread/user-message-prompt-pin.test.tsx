import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $widthClass } from '@/app/redesign/breakpoints'
import { readKey } from '@/lib/storage'
import { $touchPointer } from '@/lib/touch-interaction'
import { $promptPinned } from '@/store/prompt-pin'
import { $portalShell, $shellChoice } from '@/store/shell-variant'

import {
  assistantMessage,
  stubThreadEnvironment,
  stubThreadViewportSize,
  ThreadRuntime,
  userMessage
} from '../test-utils'

import { Thread } from '.'

const PROMPT = 'a long prompt that wraps past one line on a phone'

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
  const entry = { target: box, borderBoxSize: [{ blockSize, inlineSize: 360 }] } as unknown as ResizeObserverEntry

  act(() => {
    for (const callback of observers.get(box!) ?? []) {
      callback([entry], {} as ResizeObserver)
    }
  })

  return box!.parentElement!
}

/** `.sticky-human-clamp`'s one-line compact limit, as the stylesheet resolves it. */
function stubCompactClamp() {
  const originalGetComputedStyle = window.getComputedStyle.bind(window)

  vi.spyOn(window, 'getComputedStyle').mockImplementation((element, pseudo) => {
    const style = originalGetComputedStyle(element, pseudo)

    if (!(element instanceof HTMLElement) || !element.classList.contains('sticky-human-clamp')) {
      return style
    }

    return new Proxy(style, {
      get(target, prop, receiver) {
        if (prop === 'maxHeight') {
          return '23.2px'
        }

        const value = Reflect.get(target, prop, receiver)

        return typeof value === 'function' ? value.bind(target) : value
      }
    })
  })
}

async function renderThread() {
  render(
    <ThreadRuntime messages={[userMessage('user-1', PROMPT), assistantMessage()]}>
      <Thread />
    </ThreadRuntime>
  )
  await screen.findByText(PROMPT)

  return () => screen.getByText(PROMPT).closest<HTMLElement>("[data-slot='aui_user-message-root']")!
}

const pinButton = () => screen.queryByRole('button', { name: 'Pin prompts' })
const expandButton = () => screen.queryByRole('button', { name: 'Expand message' })

beforeEach(() => {
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'
  $promptPinned.set(null)
  $shellChoice.set(true)
  $widthClass.set('compact')
  $touchPointer.set(true)
  stubCompactClamp()
})

afterEach(() => {
  cleanup()
  $promptPinned.set(null)
  $shellChoice.set(null)
  $touchPointer.set(false)
  $widthClass.set('wide')
  delete window.document.documentElement.dataset.hermesDesktopHost
  vi.restoreAllMocks()
})

describe('the prompt pin', () => {
  it('starts a compact prompt unpinned, pins it, and unpins it again without a new measurement', async () => {
    expect($portalShell.get()).toBe(true)
    expect($promptPinned.get()).toBeNull()
    const root = await renderThread()
    const body = layOutPrompt(68)

    // Unset on a compact viewport, the prompt stays in flow and shows whole, so there is nothing
    // to expand.
    expect(root().classList.contains('sticky')).toBe(false)
    expect(root().hasAttribute('data-prompt-unpinned')).toBe(true)
    expect(body.classList.contains('sticky-human-clamp')).toBe(false)
    expect(body.dataset.clamped).toBeUndefined()
    expect(expandButton()).toBeNull()
    expect(pinButton()?.getAttribute('aria-pressed')).toBe('false')
    expect(readKey('hermes.desktop.promptPinned')).toBeNull()

    fireEvent.click(pinButton()!)

    // The click records an explicit choice, persisted for this app/browser origin.
    expect($promptPinned.get()).toBe(true)
    expect(readKey('hermes.desktop.promptPinned')).toBe('true')
    expect(pinButton()?.getAttribute('aria-pressed')).toBe('true')
    expect(root().classList.contains('sticky')).toBe(true)
    expect(root().hasAttribute('data-prompt-unpinned')).toBe(false)
    expect(body.dataset.clamped).toBe('true')
    expect(expandButton()).not.toBeNull()

    fireEvent.click(pinButton()!)

    expect($promptPinned.get()).toBe(false)
    expect(readKey('hermes.desktop.promptPinned')).toBe('false')
    expect(root().classList.contains('sticky')).toBe(false)
    expect(root().hasAttribute('data-prompt-unpinned')).toBe(true)
    expect(body.classList.contains('sticky-human-clamp')).toBe(false)
    expect(body.dataset.clamped).toBeUndefined()
    expect(expandButton()).toBeNull()
    expect(pinButton()?.getAttribute('aria-pressed')).toBe('false')
  })

  it.each(['medium', 'wide'] as const)(
    'keeps prompts pinned on a %s viewport until the user unpins them',
    async width => {
      $widthClass.set(width)
      const root = await renderThread()
      const body = layOutPrompt(68)

      expect($promptPinned.get()).toBeNull()
      expect(root().classList.contains('sticky')).toBe(true)
      expect(root().hasAttribute('data-prompt-unpinned')).toBe(false)
      expect(body.dataset.clamped).toBe('true')
      expect(pinButton()).toBeNull()

      act(() => {
        $promptPinned.set(false)
      })

      // Unpinned, the way back stays on screen.
      expect(root().classList.contains('sticky')).toBe(false)
      expect(root().hasAttribute('data-prompt-unpinned')).toBe(true)
      expect(body.dataset.clamped).toBeUndefined()
      expect(pinButton()?.getAttribute('aria-pressed')).toBe('false')

      fireEvent.click(pinButton()!)

      expect($promptPinned.get()).toBe(true)
      expect(pinButton()).toBeNull()
    }
  )

  it('leaves the classic shell pinned and offers no pin there', async () => {
    $shellChoice.set(false)
    $promptPinned.set(false)
    $widthClass.set('compact')
    const root = await renderThread()
    const body = layOutPrompt(68)

    expect($portalShell.get()).toBe(false)
    expect(root().classList.contains('sticky')).toBe(true)
    expect(root().hasAttribute('data-prompt-unpinned')).toBe(false)
    expect(body.dataset.clamped).toBe('true')
    expect(pinButton()).toBeNull()
  })

  it('offers the pin on a mouse without opening the editor', async () => {
    $touchPointer.set(false)
    const root = await renderThread()
    layOutPrompt(68)

    const pin = pinButton()!

    expect(pin.dataset.slot).toBe('aui_user-prompt-pin')

    fireEvent.pointerDown(pin)
    fireEvent.click(pin)

    expect($promptPinned.get()).toBe(true)
    expect(root().hasAttribute('data-prompt-unpinned')).toBe(false)
    expect(window.document.querySelector('[data-slot="aui_edit-composer-root"]')).toBeNull()
  })
})
