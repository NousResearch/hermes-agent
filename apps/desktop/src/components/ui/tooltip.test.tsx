import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { middleClickHandlers } from '@/lib/middle-click'

import {
  RootTooltipProvider,
  suppressNonKeyboardFocusOpen,
  Tip,
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger
} from './tooltip'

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

// Radix's provider counts an open request as an open before a disabled Tip can refuse it: the page stayed
// warm, and tips opened with no delay, until some other tip opened and closed.
describe('a disabled Tip and the shared warm window', () => {
  // These tests are about delays, so they own the clock: a busy runner eats a real 100ms margin.
  beforeEach(() => void vi.useFakeTimers())
  afterEach(() => {
    cleanup()
    vi.useRealTimers()
  })

  const wait = (ms: number) => act(() => void vi.advanceTimersByTime(ms))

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

  function expectPlainTipWaitsItsDelay() {
    fireEvent.pointerMove(screen.getByRole('button', { name: 'Plain' }), { pointerType: 'mouse' })

    expect(screen.queryByRole('tooltip')).toBeNull()
    wait(200)
    expect(screen.getByRole('tooltip').textContent).toContain('Plain')
  }

  it('leaves the page cold after a hover that outlasts the open delay', () => {
    const hidden = renderPair()

    fireEvent.pointerMove(hidden, { pointerType: 'mouse' })
    wait(300)

    expect(screen.queryByRole('tooltip')).toBeNull()

    fireEvent.pointerLeave(hidden, { pointerType: 'mouse' })
    expectPlainTipWaitsItsDelay()
  })

  it('leaves the page cold after keyboard focus', () => {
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
    expectPlainTipWaitsItsDelay()
  })

  it('closes for good and cools the page when it is disabled with its tip open', () => {
    const pair = (disabled: boolean) => (
      <RootTooltipProvider>
        <Tip disabled={disabled} label="Toggled">
          <button type="button">Toggled</button>
        </Tip>
        <Tip label="Plain">
          <button type="button">Plain</button>
        </Tip>
      </RootTooltipProvider>
    )

    const { rerender } = render(pair(false))
    const toggled = screen.getByRole('button', { name: 'Toggled' })

    fireEvent.pointerMove(toggled, { pointerType: 'mouse' })
    wait(200)
    expect(screen.getByRole('tooltip').textContent).toContain('Toggled')

    rerender(pair(true))
    expect(screen.queryByRole('tooltip')).toBeNull()
    fireEvent.pointerLeave(toggled, { pointerType: 'mouse' })
    // It really opened, so the page is warm for the 300ms cooldown.
    wait(400)
    // Radix is attached by now, and must not hear the hover of a disabled Tip any more than before.
    fireEvent.pointerMove(toggled, { pointerType: 'mouse' })
    wait(300)
    fireEvent.pointerLeave(toggled, { pointerType: 'mouse' })
    expectPlainTipWaitsItsDelay()

    fireEvent.pointerLeave(screen.getByRole('button', { name: 'Plain' }), { pointerType: 'mouse' })
    rerender(pair(false))
    expect(screen.queryByRole('tooltip')).toBeNull()
  })

  it('hides the hover from Radix without cancelling it for a handler above', () => {
    // A context menu's long press, for one, reads the same pointermove and skips a prevented one.
    expect(fireEvent.pointerMove(renderPair(), { pointerType: 'mouse' })).toBe(true)
  })
})

// The tip is portaled out of the row's DOM, but React still bubbles its
// synthetic events through the tree that opened it. A floating label must not
// become a second hit area for the row underneath: clicking it resumes nothing,
// and a middle gesture only counts when BOTH ends land on the row itself.
describe('portaled tooltip content activation', () => {
  afterEach(cleanup)

  function Row({ onAction, onRow }: { onAction: () => void; onRow: () => void }) {
    return (
      <div data-testid="row" onClick={onRow} {...middleClickHandlers(onRow)}>
        <Tip
          hoverable
          label={
            <>
              Floating <button onClick={onAction}>copy</button> path
            </>
          }
          open
        >
          <button>row title</button>
        </Tip>
      </div>
    )
  }

  const setup = (handlers: { onAction: () => void; onRow: () => void }) => {
    render(<Row {...handlers} />)

    return { row: screen.getByTestId('row'), tip: screen.getByRole('tooltip') }
  }

  it('does not activate the row when the floating label is clicked', () => {
    const onRow = vi.fn()
    const { tip } = setup({ onAction: vi.fn(), onRow })

    fireEvent.click(tip)

    expect(onRow).not.toHaveBeenCalled()
  })

  it('runs a caller-supplied TooltipContent onClick without bubbling to the parent row', () => {
    const onRow = vi.fn()
    const onContentClick = vi.fn()

    render(
      <TooltipProvider>
        <div onClick={onRow}>
          <Tooltip open>
            <TooltipTrigger asChild>
              <span>Row label</span>
            </TooltipTrigger>
            <TooltipContent onClick={onContentClick}>Floating tip</TooltipContent>
          </Tooltip>
        </div>
      </TooltipProvider>
    )

    fireEvent.click(screen.getByText('Floating tip'))

    expect(onContentClick).toHaveBeenCalledTimes(1)
    expect(onRow).not.toHaveBeenCalled()
  })

  it('lets native document and window listeners see presses and releases on a hoverable tip', () => {
    const onRow = vi.fn()
    const onWindowMouseUp = vi.fn()
    const onWindowPointerUp = vi.fn()
    const onDocPointerDown = vi.fn()

    window.addEventListener('mouseup', onWindowMouseUp)
    window.addEventListener('pointerup', onWindowPointerUp)
    window.document.addEventListener('pointerdown', onDocPointerDown)

    try {
      const { tip } = setup({ onAction: vi.fn(), onRow })

      fireEvent.pointerDown(tip)
      fireEvent.pointerUp(tip)
      fireEvent.mouseUp(tip)

      expect(onRow).not.toHaveBeenCalled()
      expect(onDocPointerDown).toHaveBeenCalledTimes(1)
      expect(onWindowPointerUp).toHaveBeenCalledTimes(1)
      expect(onWindowMouseUp).toHaveBeenCalledTimes(1)
    } finally {
      window.removeEventListener('mouseup', onWindowMouseUp)
      window.removeEventListener('pointerup', onWindowPointerUp)
      window.document.removeEventListener('pointerdown', onDocPointerDown)
    }
  })

  it('does not leave middle-click armed when a press on the row releases on the tip and a later press starts outside', () => {
    const onRow = vi.fn()
    const { row, tip } = setup({ onAction: vi.fn(), onRow })

    // Press on row, release over tip (skips row pointerup).
    fireEvent.pointerDown(row, { button: 1 })
    fireEvent.pointerUp(tip, { button: 1 })
    expect(onRow).not.toHaveBeenCalled()

    // Later press on document body (empty space), release over row -> must NOT fire.
    fireEvent.pointerDown(window.document.body, { button: 1 })
    fireEvent.pointerUp(row, { button: 1 })
    expect(onRow).not.toHaveBeenCalled()
  })

  it('still runs a control inside the tip, exactly once', () => {
    const onAction = vi.fn()
    const onRow = vi.fn()
    setup({ onAction, onRow })

    fireEvent.click(screen.getByRole('button', { name: 'copy' }))

    expect(onAction).toHaveBeenCalledOnce()
    expect(onRow).not.toHaveBeenCalled()
  })

  it('activates a row only when a middle click starts and ends on it', () => {
    const onRow = vi.fn()
    const { row, tip } = setup({ onAction: vi.fn(), onRow })

    fireEvent.pointerDown(tip, { button: 1 })
    fireEvent.pointerUp(tip, { button: 1 })
    expect(onRow).not.toHaveBeenCalled()

    fireEvent.pointerDown(row, { button: 1 })
    fireEvent.pointerUp(tip, { button: 1 })
    expect(onRow).not.toHaveBeenCalled()

    fireEvent.pointerDown(row, { button: 1 })
    fireEvent.pointerUp(row, { button: 1 })
    expect(onRow).toHaveBeenCalledOnce()
  })
})
