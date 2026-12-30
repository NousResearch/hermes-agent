import { useStore } from '@nanostores/react'
import { type MouseEvent as ReactMouseEvent, type TouchEvent as ReactTouchEvent, useMemo } from 'react'

import { isMacPlatform } from '@/lib/platform'
import { $touchPointer } from '@/lib/touch-interaction'

import { placeCaretEnd } from './rich-editor'

// A tap, not a scroll, drag or long press (which iOS hands to selection).
const TAP_MAX_MOVE_PX = 10
const TAP_MAX_MS = 500
// A browser that sends its own click after a cancelled touchend sends it within this.
const TRAILING_CLICK_MS = 1000

/** Text-entry attributes for the composer editor. Desktop keeps them off: the
 *  composer takes paths, code and commands, and Chromium's macOS
 *  text-replacement path shares the autocorrect gate (spellcheck stays off, so
 *  smart quotes and dashes stay out). Settings can turn spelling marks on; the
 *  autocorrect gate then closes, so macOS still rewrites nothing. A touch host
 *  types prose on a soft keyboard and gets the platform's casing, correction
 *  and spelling. */
export function composerTextEntryProps(touch: boolean, spellCheck = false) {
  return touch
    ? ({ autoCapitalize: 'sentences', autoCorrect: 'on', spellCheck: true } as const)
    : ({ autoCapitalize: 'off', autoCorrect: isMacPlatform() && !spellCheck ? 'on' : 'off', spellCheck } as const)
}

const stillAt = (from: { x: number; y: number }, touch: { clientX: number; clientY: number }) =>
  Math.hypot(touch.clientX - from.x, touch.clientY - from.y) <= TAP_MAX_MOVE_PX

function placeCaretAt(editor: HTMLElement, x: number, y: number) {
  const range = document.caretRangeFromPoint?.(x, y)
  const selection = window.getSelection()

  if (range && selection && editor.contains(range.startContainer)) {
    selection.removeAllRanges()
    selection.addRange(range)
  } else {
    placeCaretEnd(editor)
  }
}

interface TapTracker {
  /** True when this touchend lifts the only finger of a short, still tap. */
  ended: (event: ReactTouchEvent<HTMLElement>) => boolean
  onTouchCancel: () => void
  onTouchMove: (event: ReactTouchEvent<HTMLElement>) => void
  onTouchStart: (event: ReactTouchEvent<HTMLElement>) => void
}

function tapTracker(): TapTracker {
  let start: { at: number; x: number; y: number } | null = null

  return {
    ended: event => {
      const touch = event.changedTouches[0]
      const began = start
      start = null

      // Another finger still down makes this a pinch or a two-finger gesture.
      if (!began || !touch || event.touches.length > 0) {
        return false
      }

      return stillAt(began, touch) && event.timeStamp - began.at <= TAP_MAX_MS
    },
    onTouchCancel: () => {
      start = null
    },
    // A scroll that comes back near its start before lifting is still a scroll.
    // A second finger landing outside the target never fires touchstart here,
    // but every touchmove lists it.
    onTouchMove: event => {
      const touch = event.touches.length === 1 ? event.touches[0] : undefined

      if (start && (!touch || !stillAt(start, touch))) {
        start = null
      }
    },
    onTouchStart: event => {
      const touch = event.touches.length === 1 ? event.touches[0] : undefined
      start = touch ? { at: event.timeStamp, x: touch.clientX, y: touch.clientY } : null
    }
  }
}

/** Focus the editor from the touchend of a short, still tap. iPhone Safari
 *  drops the synthetic click of a single tap on the composer (a long press
 *  still works), so the editor never gets focus or the keyboard. A focus()
 *  inside touchend runs in the user gesture, so iOS opens the keyboard. An
 *  already focused editor is left to the browser, which moves the caret. */
export function touchTapFocusHandlers() {
  const { ended, ...tracking } = tapTracker()

  return {
    ...tracking,
    onTouchEnd(event: ReactTouchEvent<HTMLElement>) {
      const editor = event.currentTarget
      const touch = event.changedTouches[0]

      if (
        !ended(event) ||
        !touch ||
        editor.getAttribute('contenteditable') === 'false' ||
        document.activeElement === editor
      ) {
        return
      }

      editor.focus()
      placeCaretAt(editor, touch.clientX, touch.clientY)
    }
  }
}

/** Click a composer button from the touchend of a short, still tap. iPhone
 *  Safari drops the synthetic click of a single tap here too (the first tap on
 *  Talk to Hermes only took the hover style, #169453). Cancelling the touchend
 *  keeps the browser from sending its own click as well, so the button acts
 *  exactly once; one that arrives anyway is dropped. click() inside touchend runs
 *  in the user gesture, so the microphone request it leads to is allowed. A
 *  disabled button ignores click(). */
function touchTapClickHandlers() {
  const { ended, onTouchStart, ...tracking } = tapTracker()
  let tappedAt: null | number = null
  let pressed: null | string = null
  // The button became another one under the finger (Stop turning into Talk): act on neither.
  const replaced = (button: Element) => pressed !== null && button.getAttribute('aria-label') !== pressed

  return {
    ...tracking,
    onClickCapture(event: ReactMouseEvent<HTMLButtonElement>) {
      const mouse = (event.nativeEvent as PointerEvent).pointerType === 'mouse'

      // `detail` 0 is a keyboard, screen reader or scripted click, ours included.
      const trailing = tappedAt !== null && event.timeStamp - tappedAt < TRAILING_CLICK_MS

      // Replacing the button's icon also loses its touchend: this click is all that arrives then.
      if (event.detail > 0 && !mouse && (trailing || replaced(event.currentTarget))) {
        event.preventDefault()
        event.stopPropagation()
      }

      pressed = null
      tappedAt = null
    },
    onTouchEnd(event: ReactTouchEvent<HTMLButtonElement>) {
      const tapped = ended(event)

      if (replaced(event.currentTarget)) {
        event.preventDefault()

        return
      }

      if (!tapped) {
        return
      }

      event.preventDefault()
      event.currentTarget.click()
      tappedAt = event.timeStamp
    },
    onTouchStart(event: ReactTouchEvent<HTMLElement>) {
      pressed = event.currentTarget.getAttribute('aria-label')
      tappedAt = null
      onTouchStart(event)
    }
  }
}

/** Spread on a composer button that acts on click, so one tap is enough on a touch host
 *  (`touchTapClickHandlers`). Undefined elsewhere: mouse and keyboard keep the plain click.
 *  `anyHost`: for a touch on every host, where a lost tap would do harm. */
export function useTouchTapClick(anyHost = false) {
  const touchPointer = useStore($touchPointer) || anyHost

  return useMemo(() => (touchPointer ? touchTapClickHandlers() : undefined), [touchPointer])
}
