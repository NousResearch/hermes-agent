// @vitest-environment jsdom
import { cleanup, createEvent, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $touchPointer } from '@/lib/touch-interaction'
import { $shellChoice } from '@/store/shell-variant'

import { PortalPrimaryActions } from './portal-actions'

function wrap(ui: React.ReactNode) {
  return render(
    <MemoryRouter>
      <I18nProvider configClient={null} initialLocale="en">
        {ui}
      </I18nProvider>
    </MemoryRouter>
  )
}

const base = {
  busy: false,
  canSteer: false,
  canSubmit: true,
  cardWaiting: false,
  disabled: false,
  onQueue: vi.fn(),
  onStartConversation: vi.fn(),
  onStop: vi.fn()
}

beforeEach(() => {
  $shellChoice.set(true)
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  $touchPointer.set(false)
  vi.clearAllMocks()
})

describe('PortalPrimaryActions', () => {
  it('offers Queue while a run is live and there is text to park', () => {
    wrap(<PortalPrimaryActions {...base} busy hasComposerPayload />)

    const queue = screen.getByRole('button', { name: 'Queue message' })

    fireEvent.click(queue)
    expect(base.onQueue).toHaveBeenCalledTimes(1)
  })
})

describe('composer buttons on a touch host (#169453)', () => {
  const point = (x: number, y: number) => ({ clientX: x, clientY: y, identifier: 0 })

  /** The browser's part of a tap whose click never comes. */
  function touch(button: HTMLElement, { at = 0, to = [10, 10] }: { at?: number; to?: [number, number] } = {}) {
    const start = createEvent.touchStart(button, { changedTouches: [point(10, 10)], touches: [point(10, 10)] })
    const end = createEvent.touchEnd(button, { changedTouches: [point(...to)], touches: [] })
    Object.defineProperty(start, 'timeStamp', { value: 5_000 })
    Object.defineProperty(end, 'timeStamp', { value: 5_000 + at })
    fireEvent(button, start)
    fireEvent(button, end)
  }

  it.each([
    ['Talk to Hermes', { hasComposerPayload: false }, 'onStartConversation'],
    ['Stop', { busy: true, hasComposerPayload: false }, 'onStop'],
    ['Queue message', { busy: true, hasComposerPayload: true }, 'onQueue']
  ] as const)('one tap on %s acts once, with or without the browser click', (name, state, action) => {
    $touchPointer.set(true)
    wrap(<PortalPrimaryActions {...base} {...state} />)
    const button = screen.getByRole('button', { name })

    touch(button, { at: 80, to: [12, 11] })
    expect(base[action]).toHaveBeenCalledTimes(1)

    const click = createEvent.click(button, { detail: 1 })
    Object.defineProperty(click, 'timeStamp', { value: 5_090 })
    fireEvent(button, click)
    expect(base[action]).toHaveBeenCalledTimes(1)

    // Keyboard and screen readers send a click with no detail, whenever they like.
    fireEvent.click(button, { detail: 0 })
    expect(base[action]).toHaveBeenCalledTimes(2)
  })

  it('a scroll, a long press and a disabled button do not start voice', () => {
    $touchPointer.set(true)
    const { unmount } = wrap(<PortalPrimaryActions {...base} hasComposerPayload={false} />)
    const talk = screen.getByRole('button', { name: 'Talk to Hermes' })

    touch(talk, { at: 80, to: [10, 60] })
    touch(talk, { at: 900 })
    unmount()

    wrap(<PortalPrimaryActions {...base} disabled hasComposerPayload={false} />)
    touch(screen.getByRole('button', { name: 'Talk to Hermes' }), { at: 80 })
    expect(base.onStartConversation).not.toHaveBeenCalled()
  })

  it('Stop that turns into Talk under the finger starts no voice', () => {
    $touchPointer.set(true)
    const view = wrap(<PortalPrimaryActions {...base} busy hasComposerPayload={false} />)
    const button = screen.getByRole('button', { name: 'Stop' })

    fireEvent.touchStart(button, { changedTouches: [point(10, 10)], touches: [point(10, 10)] })
    view.rerender(
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <PortalPrimaryActions {...base} hasComposerPayload={false} />
        </I18nProvider>
      </MemoryRouter>
    )
    expect(screen.getByRole('button', { name: 'Talk to Hermes' })).toBe(button)
    // The finger's own node (the Stop icon) is gone, and its touchend with it: only the click comes.
    fireEvent.click(button, { detail: 1 })

    expect(base.onStartConversation).not.toHaveBeenCalled()
    expect(base.onStop).not.toHaveBeenCalled()
  })

  it('a mouse click right after a touch acts too', () => {
    $touchPointer.set(true)
    wrap(<PortalPrimaryActions {...base} hasComposerPayload={false} />)
    const talk = screen.getByRole('button', { name: 'Talk to Hermes' })

    touch(talk, { at: 80 })
    const click = new PointerEvent('click', { bubbles: true, cancelable: true, detail: 1, pointerType: 'mouse' })
    Object.defineProperty(click, 'timeStamp', { value: 5_300 })
    fireEvent(talk, click)
    expect(base.onStartConversation).toHaveBeenCalledTimes(2)
  })
})
