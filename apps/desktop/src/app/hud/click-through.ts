import { type RefObject, useEffect } from 'react'

/**
 * Whether the OS window should hand the mouse to whatever is behind it.
 *
 * `hit` is what the document reports under the cursor, `active` what holds
 * focus; both are answered against the shell by where they sit in the tree.
 *
 * - Anything that CONTAINS the shell is the scaffolding the HUD hangs in — the
 *   React mount, `<body>`, the document. Those are full-window and
 *   hit-testable, so a hit on one means the cursor is over nothing. Naming them
 *   was the earlier mistake: the list had `<body>` and `<html>` and missed
 *   `#root`, so every point in the window reported something and the window
 *   never went transparent at all.
 * - Focus BESIDE the shell is a portalled dialog, popover or menu, and it owns
 *   the next click — including the one outside itself that dismisses it, which
 *   the hit test cannot see coming. That pins the window solid.
 * - Focus INSIDE the shell is normally the HUD's resting state — except for
 *   the composer caret. On Windows the native window must stay solid while the
 *   editor owns focus: making it click-through can immediately reactivate the
 *   application underneath, steal the caret, and collapse the transcript.
 */
export function hudIgnoresMouse(
  root: Element,
  hit: Element | null,
  active: Element | null,
  windowFocused: boolean
): boolean {
  // A long-press drag in progress owns the window until it lets go. The cursor
  // outruns the window it is moving, so the hit test goes empty mid-drag and
  // would otherwise hand the mouse away underneath the user's own hand.
  if (root.querySelector('[data-hud-grabbing]') !== null) {
    return false
  }

  const overSomething = hit !== null && !hit.contains(root)

  const composerFocused =
    windowFocused &&
    active !== null &&
    root.contains(active) &&
    active.closest('[data-slot="composer-rich-input"]') !== null

  const overlayFocused = windowFocused && active !== null && !root.contains(active) && !active.contains(root)

  return !composerFocused && !overSomething && !overlayFocused
}

/**
 * Let clicks fall through the HUD everywhere it isn't really there.
 *
 * The one thing about HUD mode that CSS cannot express, because it is a
 * property of the OS WINDOW rather than of the page. It asks the document what
 * is under the cursor rather than keeping a second copy of the answer, so the
 * stylesheet stays the one place that decides what the HUD is made of.
 *
 * An always-on-top window eats every click inside its rectangle, visible or
 * not — and most of the HUD's rectangle is a faded-out band over whatever the
 * user is actually working in. `pointer-events: none` doesn't help: that is a
 * page-level property, and the click never reaches the page.
 *
 * So the window itself is made mouse-transparent except where it is genuinely
 * interactive: wherever the cursor is over something the HUD paints, and
 * whenever a portalled overlay holds focus. `forward: true` keeps mousemove
 * flowing while ignoring, which is what lets it re-arm when the cursor comes
 * back to the bar. That option is macOS/Windows only, so on Linux main polls
 * the cursor and pushes it in through `onCursor` — the same point, the same
 * decision, a different courier.
 *
 * It follows that nothing in HUD mode may declare `-webkit-app-region: drag`
 * on macOS/Windows: a draggable region swallows the page's mouse events, so
 * the moves never arrive and the window is stranded on whatever it last
 * decided — usually transparent, which is also why pressing the handle fell
 * through to the app behind. Dragging there is `useHudComposerDrag` instead.
 *
 * Linux is the exception: the solidity decision is fed from MAIN's cursor
 * poll (`startHudCursorFeed`), which a drag region cannot starve — so the
 * HUD composer root declares `-webkit-app-region: drag` (input carved out
 * as no-drag) and the compositor moves the window natively. That is also
 * the only move that works on Wayland, where `setBounds` position is a no-op.
 */
export function useHudClickThrough(rootRef: RefObject<HTMLElement | null>): void {
  useEffect(() => {
    const root = rootRef.current
    const setIgnoreMouse = window.hermesDesktop?.hud?.setIgnoreMouse

    if (!root || !setIgnoreMouse) {
      return
    }

    let ignoring: boolean | null = null
    // Where the cursor was last seen, so a focus change can re-decide without
    // waiting for the next move (blurring with the cursor parked on the bar
    // must not make the bar untouchable until you jiggle the mouse).
    let point: { x: number; y: number } | null = null
    // Whether the pointer's whereabouts have been observed at all. `point`
    // alone cannot say: null is both "never seen" (startup, under a possibly
    // stationary cursor) and "known to have left" (blur, mouseleave, the
    // native feed's off-window null) — and those two want opposite answers.
    let observed = false

    // Hit-test rather than enumerate. Everything the HUD doesn't want to catch
    // — the shell's dead space, the sheet, the faded band — is
    // `pointer-events: none` in the stylesheet, so whatever the document hands
    // back is something real: the bar, a control, the exit chip, a popover, a
    // dialog. Listing those instead is how links and dialogs ended up
    // unclickable, since portalled overlays live outside the shell.
    const apply = () => {
      // Before the first pointer observation the window has no idea whether it
      // is under the cursor. Deciding "nothing there" from a missing point is
      // what made a freshly opened HUD swallow its first clicks: it armed
      // click-through immediately, so the click that landed on the bar before
      // any mousemove existed went to the app behind it. Stay solid until the
      // pointer's whereabouts are known. A known departure is different: it
      // falls through with no hit, which hands the window back (subject to
      // the focus pins in `hudIgnoresMouse`) — the deliberate hand-back the
      // native off-window notification exists for.
      if (!observed) {
        if (ignoring !== false) {
          ignoring = false
          setIgnoreMouse(false)
        }

        return
      }

      const hit = point ? document.elementFromPoint(point.x, point.y) : null
      const next = hudIgnoresMouse(root, hit, document.activeElement, document.hasFocus())

      if (ignoring !== next) {
        ignoring = next
        setIgnoreMouse(next)
      }
    }

    const onMove = (event: MouseEvent) => {
      observed = true
      point = { x: event.clientX, y: event.clientY }
      apply()
    }

    // Linux's stand-in for mousemove, pushed from main because `forward` is not
    // supported there and the moves stop the moment the window starts ignoring
    // — leaving the bar permanently click-through. Same decision, same hit
    // test; only where the point came from differs, and on macOS and Windows
    // this never fires. `null` is the cursor leaving the window, which is the
    // `onLost` answer.
    const offCursor = window.hermesDesktop?.hud?.onCursor?.(next => {
      // An explicit null is a known departure, not startup uncertainty: the
      // feed has looked and the cursor is off-window.
      observed = true
      point = next
      apply()
    })

    // Whenever we stop knowing where the cursor is, hand the window back. Solid
    // is only ever right under a cursor we can still see: the last point we saw
    // is usually the bar, and holding that answer means the whole rectangle
    // keeps eating clicks long after the cursor has left for another app. It
    // costs nothing to give up — `forward: true` keeps the moves arriving while
    // ignoring, so the bar is solid again well before a click reaches it.
    const onLost = () => {
      observed = true
      point = null
      apply()
    }

    apply()
    window.addEventListener('mousemove', onMove)
    window.addEventListener('blur', onLost)
    window.addEventListener('focus', apply)
    document.addEventListener('mouseleave', onLost)
    document.addEventListener('focusin', apply)
    document.addEventListener('focusout', apply)

    return () => {
      setIgnoreMouse(false)
      offCursor?.()
      window.removeEventListener('mousemove', onMove)
      window.removeEventListener('blur', onLost)
      window.removeEventListener('focus', apply)
      document.removeEventListener('mouseleave', onLost)
      document.removeEventListener('focusin', apply)
      document.removeEventListener('focusout', apply)
    }
  }, [rootRef])
}
