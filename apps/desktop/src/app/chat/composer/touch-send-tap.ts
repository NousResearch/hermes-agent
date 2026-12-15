import type { MouseEvent as ReactMouseEvent, PointerEvent as ReactPointerEvent } from 'react'
import { useCallback, useRef } from 'react'

// A press that stays near its origin and ends quickly was a tap, not a scroll
// or a long press.
const TAP_MAX_MOVE_PX = 12
const TAP_MAX_MS = 600

// A synthesized click follows the tap's pointerup within a frame. One arriving
// later belongs to a new press and must act.
const TRAILING_CLICK_MS = 1000

interface TapStart {
  at: number
  x: number
  y: number
}

/**
 * Send for touch, from the tap itself.
 *
 * Chromium on Android can drop the click of a tap on Send while the soft
 * keyboard is open: the keyboard starts closing on the press, the visual
 * viewport and the composer move between pointerdown and pointerup, and the
 * browser never synthesizes the click. Enter still sends, and a tap after the
 * keyboard has collapsed sends, so the form and the draft are fine — only the
 * click is missing (#167389).
 *
 * Submitting from the tap's own `pointerup` runs inside the gesture and needs
 * no click. The button is a `type="submit"` inside the composer form, so
 * `requestSubmit()` goes through the same `onSubmit` a click would. Mouse and
 * keyboard activation keep using the click path.
 *
 * Touch devices that do synthesize the click would otherwise send twice: the
 * submit at pointerup sets a short-lived guard that swallows that trailing
 * click. The guard is essential for the primary action slot — React reuses
 * the button element, so once a send makes the composer busy the slot renders
 * Stop (portal) or the stop-labelled submit button (classic), and the
 * trailing click would otherwise stop the run that was just started.
 */
export function useTouchSendTap(onTouchSubmit?: () => void) {
  const start = useRef<TapStart | null>(null)
  const submittedAt = useRef(0)

  const onPointerDown = useCallback((event: ReactPointerEvent<HTMLButtonElement>) => {
    // A second finger while another touch is down is not a tap on Send: Chrome
    // delivers its pointerup with no click, so the fallback would send from a
    // gesture the user never aimed at the button.
    if (event.pointerType === 'touch' && !event.isPrimary) {
      start.current = null
      return
    }

    // A press always starts a new gesture; any previous tap's click has
    // already been delivered by now.
    submittedAt.current = 0
    start.current =
      event.pointerType === 'touch' ? { at: event.timeStamp, x: event.clientX, y: event.clientY } : null
  }, [])

  const onPointerUp = useCallback(
    (event: ReactPointerEvent<HTMLButtonElement>) => {
      const began = start.current
      start.current = null

      if (event.pointerType !== 'touch' || !event.isPrimary || !began) {
        return
      }

      if (event.timeStamp - began.at > TAP_MAX_MS) {
        return
      }

      if (Math.hypot(event.clientX - began.x, event.clientY - began.y) > TAP_MAX_MOVE_PX) {
        return
      }

      const button = event.currentTarget

      // The portal Stop is a plain button: its click is the only thing that
      // should end the run, and it never submits the form.
      if (button.type !== 'submit' || button.disabled) {
        return
      }

      const form = button.form

      if (!form) {
        return
      }

      submittedAt.current = performance.now()
      form.requestSubmit()
      onTouchSubmit?.()
    },
    [onTouchSubmit]
  )

  const onPointerCancel = useCallback(() => {
    // A drag, scroll or selection took the gesture; no tap completes.
    start.current = null
  }, [])

  /** True when this click is the tail of a tap that already submitted. */
  const swallowTrailingClick = useCallback((event: ReactMouseEvent<HTMLButtonElement>) => {
    const submitted = submittedAt.current

    // Keyboard and assistive activations are detail-0 clicks; they are never
    // the synthesized tail of a touch tap, so the guard must not eat them —
    // pressing Stop from the keyboard right after a send has to work.
    if (!submitted || event.detail === 0) {
      return false
    }

    submittedAt.current = 0

    if (performance.now() - submitted > TRAILING_CLICK_MS) {
      return false
    }

    // Prevent the button's default form submit as well as its handler.
    event.preventDefault()
    event.stopPropagation()
    return true
  }, [])

  return { onPointerCancel, onPointerDown, onPointerUp, swallowTrailingClick }
}
