// @vitest-environment jsdom
// Chrome on Android drops the click of a tap on Send while the soft keyboard
// is open: the keyboard collapses between pointerdown and pointerup, the
// composer reflows, and the browser never synthesizes the click (#167389).
// The composer submits from the tap's pointerup instead, and swallows the
// trailing click when the browser does deliver one. The primary action slot
// reuses its button element, so a stray click after a send would land on Stop
// — the guard must stop that too.
import { act, cleanup, createEvent, fireEvent, render, screen } from '@testing-library/react'
import { useState } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $shellChoice } from '@/store/shell-variant'

import { PortalPrimaryActions } from './portal/portal-actions'

function wrap(ui: React.ReactNode) {
  return render(
    <MemoryRouter>
      <I18nProvider configClient={null} initialLocale="en">
        {ui}
      </I18nProvider>
    </MemoryRouter>
  )
}

/** The real composer form: a submit event means one send. Sending makes the
 *  turn busy and empties the box, which is what swaps Send for Stop in the same slot. */
function Harness({ onSubmit, onStop }: { onSubmit: () => void; onStop: () => void }) {
  const [busy, setBusy] = useState(false)

  return (
    <form
      onSubmit={event => {
        event.preventDefault()
        onSubmit()
        setBusy(true)
      }}
    >
      <textarea aria-label="Message" defaultValue="hello" />
      <PortalPrimaryActions
        busy={busy}
        canSteer={false}
        canSubmit
        cardWaiting={false}
        disabled={false}
        hasComposerPayload={!busy}
        onQueue={vi.fn()}
        onStartConversation={vi.fn()}
        onStop={onStop}
      />
    </form>
  )
}

const tapAt = (clientX: number, clientY: number) => ({
  clientX,
  clientY,
  isPrimary: true,
  pointerId: 1,
  pointerType: 'touch'
})

function renderComposer() {
  const onSubmit = vi.fn()
  const onStop = vi.fn()

  wrap(<Harness onStop={onStop} onSubmit={onSubmit} />)

  const editor = screen.getByRole('textbox')

  act(() => editor.focus())

  return { editor, onSubmit, onStop, send: screen.getByRole('button', { name: 'Send' }) }
}

beforeEach(() => {
  $shellChoice.set(true)
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  delete window.document.documentElement.dataset.hermesDesktopHost
})

describe('composer Send on a touch tap (#167389)', () => {
  it('submits from pointerup when Chrome drops the click, with the editor still focused', () => {
    const { editor, onSubmit, onStop, send } = renderComposer()

    expect(window.document.activeElement).toBe(editor)

    fireEvent.pointerDown(send, tapAt(120, 300))
    fireEvent.pointerUp(send, tapAt(120, 300))

    // No click was fired: the keyboard collapse suppressed it.
    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(onStop).not.toHaveBeenCalled()
    // The send put the turn in flight, so the slot now holds Stop — untouched.
    expect(screen.getByRole('button', { name: 'Stop' })).toBeTruthy()
  })

  it('keeps the editor focused through the touch press', () => {
    const { editor, send } = renderComposer()
    const down = createEvent.pointerDown(send, tapAt(120, 300))

    fireEvent(send, down)

    expect(down.defaultPrevented).toBe(true)
    expect(window.document.activeElement).toBe(editor)
  })

  it('submits once when the browser also delivers the trailing click, and never clicks Stop', () => {
    const { onSubmit, onStop, send } = renderComposer()

    fireEvent.pointerDown(send, tapAt(120, 300))
    fireEvent.pointerUp(send, tapAt(120, 300))
    // The synthesized click lands on the same button element, now rendered as Stop.
    fireEvent.click(send, { detail: 1 })

    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(onStop).not.toHaveBeenCalled()
  })

  it('mouse activation still submits through the click, once', () => {
    const { onSubmit, send } = renderComposer()
    const mouse = { clientX: 120, clientY: 300, isPrimary: true, pointerId: 2, pointerType: 'mouse' }

    fireEvent.pointerDown(send, mouse)
    fireEvent.pointerUp(send, mouse)

    expect(onSubmit).not.toHaveBeenCalled()

    fireEvent.click(send)

    expect(onSubmit).toHaveBeenCalledTimes(1)
  })

  it('keyboard activation (Enter or Space is a detail-0 click) still submits', () => {
    const { onSubmit, send } = renderComposer()

    fireEvent.click(send, { detail: 0 })

    expect(onSubmit).toHaveBeenCalledTimes(1)
  })

  it('a drag is not a tap: pointerup does not submit', () => {
    const { onSubmit, send } = renderComposer()

    fireEvent.pointerDown(send, tapAt(120, 300))
    fireEvent.pointerUp(send, tapAt(120, 380))

    expect(onSubmit).not.toHaveBeenCalled()
  })

  it('a tap on Stop after a dropped-click send still stops, once', () => {
    const { onSubmit, onStop, send } = renderComposer()

    fireEvent.pointerDown(send, tapAt(120, 300))
    fireEvent.pointerUp(send, tapAt(120, 300))

    const stop = screen.getByRole('button', { name: 'Stop' })

    fireEvent.pointerDown(stop, tapAt(120, 300))
    fireEvent.pointerUp(stop, tapAt(120, 300))
    fireEvent.click(stop, { detail: 1 })

    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(onStop).toHaveBeenCalledTimes(1)
  })

  it('a keyboard activation of Stop right after a dropped-click send still stops', () => {
    const { onSubmit, onStop, send } = renderComposer()

    fireEvent.pointerDown(send, tapAt(120, 300))
    fireEvent.pointerUp(send, tapAt(120, 300))

    // Space on the focused primary action is a detail-0 click, not a tap tail.
    fireEvent.click(screen.getByRole('button', { name: 'Stop' }), { detail: 0 })

    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(onStop).toHaveBeenCalledTimes(1)
  })

  it('a second finger while another touch is down does not submit', () => {
    const { onSubmit, send } = renderComposer()
    const secondary = { ...tapAt(120, 300), isPrimary: false, pointerId: 2 }

    fireEvent.pointerDown(send, secondary)
    fireEvent.pointerUp(send, secondary)

    expect(onSubmit).not.toHaveBeenCalled()
  })
})
