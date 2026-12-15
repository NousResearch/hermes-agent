// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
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

describe('PortalPrimaryActions (Yuna pixel parity)', () => {
  it('renders Send as an icon-only circle: no visible label, one arrow glyph', () => {
    wrap(<PortalPrimaryActions {...base} hasComposerPayload />)

    const send = screen.getByRole('button', { name: 'Send' })

    expect(send.className).toContain('portal-composer-send')
    expect(send.className).toContain('rounded-full')
    expect(send.textContent).toBe('')
    expect(send.querySelector('svg, .codicon')).toBeTruthy()
  })

  it('renders Talk to Hermes as a circle with the audio-waveform glyph, never a mic', () => {
    wrap(<PortalPrimaryActions {...base} hasComposerPayload={false} />)

    const talk = screen.getByRole('button', { name: 'Talk to Hermes' })

    expect(talk.className).toContain('portal-composer-talk')
    expect(talk.className).toContain('rounded-full')
    expect(talk.textContent).toBe('')
    expect(talk.querySelector('.codicon-mic')).toBeNull()
    expect(talk.querySelector('svg')).toBeTruthy()
  })

  it('renders Stop as its own high-contrast circle while a run is live', () => {
    wrap(<PortalPrimaryActions {...base} busy hasComposerPayload />)

    const stop = screen.getByRole('button', { name: 'Stop' })

    expect(stop.className).toContain('portal-composer-stop')
    expect(stop.className).toContain('rounded-full')
    expect(screen.queryByRole('button', { name: 'Send' })).toBeNull()
  })

  it('keeps Queue a 10px icon button right before Stop', () => {
    wrap(<PortalPrimaryActions {...base} busy hasComposerPayload />)

    const queue = screen.getByRole('button', { name: 'Queue message' })

    expect(queue.className).toContain('portal-composer-queue')
    fireEvent.click(queue)
    expect(base.onQueue).toHaveBeenCalledTimes(1)
  })
})

describe('Talk to Hermes on a touch host (#169453)', () => {
  const point = (x: number, y: number) => ({ clientX: x, clientY: y, identifier: 0 })

  // Returns whether the browser may still run the touchend default (its own synthetic click).
  function tap(button: HTMLElement, from: [number, number], to: [number, number] = from) {
    fireEvent.touchStart(button, { touches: [point(...from)], changedTouches: [point(...from)] })

    return fireEvent.touchEnd(button, { touches: [], changedTouches: [point(...to)] })
  }

  it('one still tap starts the conversation once and cancels the browser click', () => {
    $touchPointer.set(true)
    wrap(<PortalPrimaryActions {...base} hasComposerPayload={false} />)

    const talk = screen.getByRole('button', { name: 'Talk to Hermes' })

    expect(tap(talk, [10, 10], [12, 11])).toBe(false)
    expect(base.onStartConversation).toHaveBeenCalledTimes(1)
  })

  it('a swipe across the button is a scroll, not a tap', () => {
    $touchPointer.set(true)
    wrap(<PortalPrimaryActions {...base} hasComposerPayload={false} />)

    const talk = screen.getByRole('button', { name: 'Talk to Hermes' })

    expect(tap(talk, [10, 10], [10, 60])).toBe(true)
    expect(base.onStartConversation).not.toHaveBeenCalled()
  })

  it('a disabled Talk button stays inert to a tap', () => {
    $touchPointer.set(true)
    wrap(<PortalPrimaryActions {...base} disabled hasComposerPayload={false} />)

    tap(screen.getByRole('button', { name: 'Talk to Hermes' }), [10, 10])
    expect(base.onStartConversation).not.toHaveBeenCalled()
  })

  it('leaves a pointer host to the regular click', () => {
    wrap(<PortalPrimaryActions {...base} hasComposerPayload={false} />)

    const talk = screen.getByRole('button', { name: 'Talk to Hermes' })

    expect(tap(talk, [10, 10])).toBe(true)
    expect(base.onStartConversation).not.toHaveBeenCalled()
    fireEvent.click(talk)
    expect(base.onStartConversation).toHaveBeenCalledTimes(1)
  })
})
