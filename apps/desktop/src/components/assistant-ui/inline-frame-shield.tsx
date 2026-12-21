import { type CSSProperties, type RefObject, useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'

/**
 * HOST-OWNED WHEEL SHIELD for an inline sandboxed frame.
 *
 * Why it exists. A wheel over a cross-process frame goes to the frame, never to the
 * transcript, so the transcript sees a scroll with no input event behind it and cannot
 * tell the reader from the frame's own script (scrollIntoView, focus). Guessing from the
 * pointer position (pointer-near, size caps, expiry) was shown to be forgeable by the
 * frame's script. This replaces the guess with a fact: while the frame is "at rest" a
 * host element lies over it, so the browser sends the real wheel to the transcript, which
 * scrolls through its existing listeners and marks reader input.
 *
 * What it costs. While at rest the frame does not receive the pointer: not wheel, not
 * hover, and (best effort, measured in Chromium only) not click. The reader makes ONE
 * explicit, accessible choice per box (a click, or Enter or Space, on the shield) and then
 * the frame has the pointer and the keyboard. The shield never forwards, replays or
 * synthesises any event into the frame, and carries no message to or from the frame.
 * The turn-on belongs to the human's click or key on a real button. This is best effort: it
 * is not a guarantee that a first click can never reach a box on every browser, GPU or
 * platform, and nothing here stops a box page from taking focus inside itself (that was
 * already so before the shield).
 *
 * Giving the box back. The shield returns when the pointer leaves the box, the pointer is
 * over anything outside it, focus leaves the frame, Escape is pressed while the APP has
 * focus (a cross-origin frame never shows its keys to the app, so Escape does nothing while
 * focus is inside the box), or an accepted decision is delivered. On every return, if the
 * frame itself holds focus, the frame is blurred and focus goes to the shield, so the next
 * Enter or Space turns the box on again instead of landing on a decision button inside it.
 * If focus is anywhere else in the app it is left where it is.
 */
export const FRAME_SHIELD_LABEL = 'Interact with this box'
export const frameShieldOnNotice = (name: string) =>
  `Box controls are on${name ? ` for ${name}` : ''}. Press Tab or Shift+Tab past the box controls to leave the box.`

export const frameShieldOffNotice = (name: string) =>
  `Box controls are off${name ? ` for ${name}` : ''}. Scrolling follows the conversation.`

/** Functional layout stays inline so the shield never depends on a stylesheet loading. */
const SHIELD_STYLE: CSSProperties = {
  position: 'absolute',
  inset: 0,
  zIndex: 1,
  display: 'block',
  width: '100%',
  height: '100%',
  margin: 0,
  padding: 0,
  border: 0,
  borderRadius: 'inherit',
  // NOT 'transparent'. Measured in Chromium 1254: a fully transparent overlay on a cross-process frame stopped
  // catching clicks after the frame had been wheeled while on (the click reached the frame). A 2% grey fill
  // is invisible but keeps the shield in the browser's hit-test data, and the same sequence then holds.
  background: 'rgba(128, 128, 128, 0.02)',
  cursor: 'pointer',
  // Touch pans still reach the transcript through the shield.
  touchAction: 'auto'
}

const VISUALLY_HIDDEN: CSSProperties = {
  position: 'absolute',
  width: 1,
  height: 1,
  margin: -1,
  overflow: 'hidden',
  clip: 'rect(0 0 0 0)',
  whiteSpace: 'nowrap'
}

export interface FrameShieldState {
  /** True while the frame has the pointer: the shield is not drawn. */
  interactive: boolean
  activate: () => void
  release: () => void
  /** Ref for the shield button, so focus can come back to it. */
  buttonRef: RefObject<HTMLButtonElement | null>
  /** What the polite status region says: empty until the reader has turned the box on once. */
  notice: 'off' | 'on' | null
}

/**
 * State and the ways back to "shielded". `boxRef` wraps the frame and the shield, `frameRef`
 * is the iframe itself.
 */
export function useFrameShield(
  frameRef: RefObject<HTMLIFrameElement | null>,
  boxRef: RefObject<HTMLElement | null>
): FrameShieldState {
  const [interactive, setInteractive] = useState(false)
  const [notice, setNotice] = useState<'off' | 'on' | null>(null)
  const buttonRef = useRef<HTMLButtonElement | null>(null)
  // Source of truth for the handlers: set BEFORE the frame is blurred, so the blur event that
  // our own blur() raises finds the box already released and does nothing.
  const onRef = useRef(false)
  const returnFocus = useRef(false)

  const activate = useCallback(() => {
    onRef.current = true
    setInteractive(true)
    setNotice('on')
  }, [])

  const release = useCallback(() => {
    if (!onRef.current) {
      return
    }

    onRef.current = false

    // Only a frame that really holds the page's focus is blurred; focus anywhere else is the
    // reader's own and is left alone.
    const frame = frameRef.current

    if (frame && frame.ownerDocument.activeElement === frame) {
      returnFocus.current = true
      frame.blur()
    }

    setInteractive(false)
    setNotice('off')
  }, [frameRef])

  // The shield button is back in the page: give it the focus the frame gave up, but only if
  // nothing else has taken it meanwhile.
  useLayoutEffect(() => {
    if (interactive || !returnFocus.current) {
      return
    }

    returnFocus.current = false
    const doc = buttonRef.current?.ownerDocument
    const active = doc?.activeElement

    if (doc && (!active || active === doc.body)) {
      buttonRef.current?.focus()
    }
  }, [interactive])

  useEffect(() => {
    if (!interactive) {
      return
    }

    const frame = frameRef.current
    const box = boxRef.current

    // The shield button is leaving the page: put the keyboard where the reader just chose.
    frame?.focus()

    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        release()
      }
    }

    // A pointer anywhere in the app outside this box ends the interaction. (Moves inside the
    // frame are never seen by the app; leaving it is.)
    const onMove = (event: PointerEvent) => {
      const target = event.target as Node | null

      if (!box || !target || !box.contains(target)) {
        release()
      }
    }

    document.addEventListener('keydown', onKey, true)
    document.addEventListener('pointermove', onMove, true)
    box?.addEventListener('pointerleave', release)
    frame?.addEventListener('blur', release)

    return () => {
      document.removeEventListener('keydown', onKey, true)
      document.removeEventListener('pointermove', onMove, true)
      box?.removeEventListener('pointerleave', release)
      frame?.removeEventListener('blur', release)
    }
  }, [boxRef, frameRef, interactive, release])

  return { activate, buttonRef, interactive, notice, release }
}

/**
 * The shield: one real button over the frame. Rendered BEFORE the frame in the document so
 * Shift+Tab out of the frame lands on it, and the frame is taken out of the tab order
 * (`tabIndex={-1}` on the iframe, set by the caller) while it is drawn, so the keyboard path
 * is the same one explicit stop. `name` is the file the box shows, so several boxes in one
 * conversation have different names.
 */
export function FrameShield({
  name,
  onActivate,
  shield
}: {
  name: string
  onActivate: () => void
  shield: FrameShieldState
}) {
  const suffix = name ? `: ${name}` : ''

  const text =
    shield.notice === 'on' ? frameShieldOnNotice(name) : shield.notice === 'off' ? frameShieldOffNotice(name) : ''

  return (
    <>
      {shield.interactive ? null : (
        <button
          aria-label={`${FRAME_SHIELD_LABEL}${suffix}`}
          className="outline-offset-[-2px] hover:outline-2 hover:outline-[color-mix(in_srgb,currentColor_35%,transparent)] focus-visible:outline-2 focus-visible:outline-[var(--ui-accent,currentColor)]"
          data-slot="aui_frame-shield"
          onClick={onActivate}
          ref={shield.buttonRef}
          style={SHIELD_STYLE}
          title="Click to use this box. Scroll to keep reading."
          type="button"
        />
      )}
      <span aria-live="polite" role="status" style={VISUALLY_HIDDEN}>
        {text}
      </span>
    </>
  )
}
