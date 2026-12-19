import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { RootTooltipProvider, suppressNonKeyboardFocusOpen, Tip } from './tooltip'

// Radix opens tooltips on ANY trigger focus; menus/dialogs restore focus to
// their trigger on close, which left tips stuck open after a mouse pick (e.g.
// the composer model pill). The trigger's focus handler must preventDefault —
// which Radix's composed handler honors — for non-keyboard focus only.
//
// The regression these guard: `:focus-visible` on its own says "true" for a
// mouse pick out of a Radix menu, because the menu's autofocus/arrow-key
// navigation puts Chromium in keyboard modality before focus returns to the
// trigger. Only the last real input device separates the two cases.

const focusEvent = (matchesImpl: (selector: string) => boolean) => {
  const preventDefault = vi.fn()

  return {
    event: {
      currentTarget: { matches: matchesImpl } as unknown as HTMLElement,
      preventDefault
    } as unknown as React.FocusEvent<HTMLElement>,
    preventDefault
  }
}

const focusVisible = (selector: string) => selector === ':focus-visible'
const notFocusVisible = (selector: string) => selector !== ':focus-visible'

describe('suppressNonKeyboardFocusOpen', () => {
  it('suppresses the focus-open when a mouse pick restores focus to the trigger', () => {
    // The menu leaves Chromium in keyboard modality, so :focus-visible matches
    // even though the user clicked — this is the model-pill bug.
    const { event, preventDefault } = focusEvent(focusVisible)

    suppressNonKeyboardFocusOpen(event, 'pointer')

    expect(preventDefault).toHaveBeenCalledOnce()
  })

  it('keeps the focus-open for keyboard (Tab) focus — a11y path', () => {
    const { event, preventDefault } = focusEvent(focusVisible)

    suppressNonKeyboardFocusOpen(event, 'keyboard')

    expect(preventDefault).not.toHaveBeenCalled()
  })

  it('still suppresses a programmatic focus that is not focus-visible in keyboard modality', () => {
    const { event, preventDefault } = focusEvent(notFocusVisible)

    suppressNonKeyboardFocusOpen(event, 'keyboard')

    expect(preventDefault).toHaveBeenCalledOnce()
  })

  it('falls back to the modality when :focus-visible is unsupported', () => {
    const unsupported = () => {
      throw new Error('unsupported selector')
    }

    const keyboard = focusEvent(unsupported)

    suppressNonKeyboardFocusOpen(keyboard.event, 'keyboard')

    expect(keyboard.preventDefault).not.toHaveBeenCalled()

    const pointer = focusEvent(unsupported)

    suppressNonKeyboardFocusOpen(pointer.event, 'pointer')

    expect(pointer.preventDefault).toHaveBeenCalledOnce()
  })
})

// A disabled Tip refuses Radix's open, and Radix's provider counts the request as an open before the
// refusal: the page stayed warm for good and every later tip in the app opened with no delay.
describe('a disabled Tip and the shared warm window', () => {
  afterEach(cleanup)

  const wait = (ms: number) => new Promise(resolve => setTimeout(resolve, ms))

  function renderPair() {
    render(
      <RootTooltipProvider>
        <Tip disabled label="Hidden">
          <button type="button">Hidden</button>
        </Tip>
        <Tip label="Plain">
          <button type="button">Plain</button>
        </Tip>
      </RootTooltipProvider>
    )

    return screen.getByRole('button', { name: 'Hidden' })
  }

  async function expectPlainTipWaitsItsDelay() {
    // Well past the 300ms cooldown: the page must be cold again.
    await wait(400)
    fireEvent.pointerMove(screen.getByRole('button', { name: 'Plain' }), { pointerType: 'mouse' })

    expect(screen.queryByRole('tooltip')).toBeNull()
    expect((await screen.findByRole('tooltip')).textContent).toContain('Plain')
  }

  it('leaves the page cold after a hover that outlasts the open delay', async () => {
    const hidden = renderPair()

    fireEvent.pointerMove(hidden, { pointerType: 'mouse' })
    await wait(300)

    expect(screen.queryByRole('tooltip')).toBeNull()

    fireEvent.pointerLeave(hidden, { pointerType: 'mouse' })
    await expectPlainTipWaitsItsDelay()
  })

  it('leaves the page cold after keyboard focus', async () => {
    const hidden = renderPair()
    const native = hidden.matches.bind(hidden)

    // jsdom never matches `:focus-visible`; state the focus ring a Tab paints in Chromium.
    Object.defineProperty(hidden, 'matches', {
      configurable: true,
      value: (selector: string) => selector === ':focus-visible' || native(selector)
    })
    fireEvent.keyDown(hidden, { key: 'Tab' })
    act(() => hidden.focus())

    expect(screen.queryByRole('tooltip')).toBeNull()

    act(() => hidden.blur())
    await expectPlainTipWaitsItsDelay()
  })
})
