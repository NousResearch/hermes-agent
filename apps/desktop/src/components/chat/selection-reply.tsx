import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'

import { markActiveComposer, requestComposerInsertRefs } from '@/app/chat/composer/focus'
import { useI18n } from '@/i18n'
import { browserUiScale, layoutViewport, toLayoutRect } from '@/lib/browser-zoom'
import { writeClipboardText } from '@/lib/clipboard'
import { encodeQuote } from '@/lib/reply-quote'

/** Messages whose text can be replied to: Hermes's replies and the user's own. */
const MESSAGE_ROOT = '[data-slot="aui_assistant-message-root"],[data-slot="aui_user-message-root"]'
/** A selection that starts or ends in a text field (the inline edit composer, a form) is theirs. */
const EDITABLE = 'input,textarea,[contenteditable="true"],[contenteditable=""]'

const GAP = 10
const EDGE = 8
const FALLBACK_SIZE = { height: 44, width: 224 }
const MOD = /Mac|iPhone|iPad/.test(window.navigator.platform) ? '⌥' : 'Alt+'
const COPIED_MS = 900
const FAILED_MS = 1600

interface Placement {
  /** The toolbar size this placement was computed for. */
  height: number
  width: number
  below: boolean
  /** Horizontal shift of the arrow from the popup's centre, when the popup is clamped to the viewport. */
  arrowShift: number
  left: number
  top: number
}

const elementOf = (node: Node | null): Element | null =>
  node ? (node.nodeType === Node.ELEMENT_NODE ? (node as Element) : node.parentElement) : null

const surfaceOf = (el: Element) => el.closest<HTMLElement>('[data-composer-target]')?.dataset.composerTarget

interface Hit {
  /** The selection was made left-to-right / top-to-bottom, so its focus end is the range's end. */
  forward: boolean
  range: Range
  text: string
}

/** The selection, when it is a reply-able passage of THIS chat surface; else null. */
function replyableSelection(target: string): Hit | null {
  const selection = window.getSelection()

  if (!selection || selection.isCollapsed || selection.rangeCount === 0) {
    return null
  }

  const anchor = elementOf(selection.anchorNode)
  const focus = elementOf(selection.focusNode)

  if (!anchor || !focus || anchor.closest(EDITABLE) || focus.closest(EDITABLE)) {
    return null
  }

  if (!anchor.closest(MESSAGE_ROOT) || !focus.closest(MESSAGE_ROOT)) {
    return null
  }

  // Tiles each mount their own popup; the selection must start AND end inside this surface, or a
  // drag from one tile into the next would quote two chats as if they were one.
  if (surfaceOf(anchor) !== target || surfaceOf(focus) !== target) {
    return null
  }

  const text = selection.toString()
  const range = selection.getRangeAt(0)

  return text.trim()
    ? {
        forward: selection.anchorNode === range.startContainer && selection.anchorOffset === range.startOffset,
        range,
        text
      }
    : null
}

/** Is the live selection still exactly the passage that was copied (same nodes, same offsets)? */
const sameSpot = (selection: Selection | null, copied: Range) => {
  const now = selection && selection.rangeCount ? selection.getRangeAt(0) : null

  return (
    !!now &&
    now.startContainer === copied.startContainer &&
    now.startOffset === copied.startOffset &&
    now.endContainer === copied.endContainer &&
    now.endOffset === copied.endOffset
  )
}

interface Box {
  bottom: number
  left: number
  right: number
  top: number
}

const scrollerOf = (el: Element | null): Element | null => {
  for (let node = el; node && node !== document.documentElement; node = node.parentElement) {
    if (/(auto|scroll|overlay)/.test(getComputedStyle(node).overflowY)) {
      return node
    }
  }

  return null
}

const intersect = (a: Box, b: Box): Box | null => {
  const box = {
    bottom: Math.min(a.bottom, b.bottom),
    left: Math.max(a.left, b.left),
    right: Math.min(a.right, b.right),
    top: Math.max(a.top, b.top)
  }

  return box.bottom > box.top && box.right > box.left ? box : null
}

/**
 * Where the toolbar goes: beside the part of the selection that is actually on screen, at the end
 * the user stopped dragging. Null when none of it is visible (scrolled out of the transcript), so
 * the popup hides instead of floating over the header, and returns when the text scrolls back.
 */
function placementFor(hit: Hit, size: { height: number; width: number }): Placement | null {
  const anchorEl = elementOf(hit.range.commonAncestorContainer)
  const measured = hit.range.getBoundingClientRect()
  const scale = browserUiScale(anchorEl, measured)
  const viewport = layoutViewport()
  const scroller = scrollerOf(anchorEl)
  const view: Box = { bottom: viewport.height, left: 0, right: viewport.width, top: 0 }
  const clip = (scroller && intersect(view, toLayoutRect(scroller.getBoundingClientRect(), scale))) || view

  const lines = (typeof hit.range.getClientRects === 'function' ? Array.from(hit.range.getClientRects()) : [])
    .filter(box => box.width || box.height)
    .map(box => toLayoutRect(box, scale))

  const visible = (lines.length ? lines : [toLayoutRect(measured, scale)])
    .map(box => intersect(box, clip))
    .filter((box): box is Box => box !== null)

  if (!visible.length) {
    return null
  }

  const rect = hit.forward ? visible[visible.length - 1] : visible[0]
  const half = size.width / 2
  const centre = (rect.left + rect.right) / 2
  const clamped = Math.min(Math.max(centre, half + EDGE), Math.max(half + EDGE, viewport.width - half - EDGE))
  const fitsAbove = rect.top - GAP - size.height >= EDGE
  const fitsBelow = rect.bottom + GAP + size.height <= viewport.height - EDGE

  // A selection taller than the window leaves no room either side: sit inside it, at the top.
  const top = fitsAbove
    ? rect.top - GAP
    : fitsBelow
      ? rect.bottom + GAP
      : Math.min(Math.max(rect.top + EDGE, EDGE), viewport.height - size.height - EDGE)

  return { arrowShift: centre - clamped, below: !fitsAbove, height: size.height, left: clamped, top, width: size.width }
}

const ReplyIcon = () => (
  <svg fill="none" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} viewBox="0 0 24 24">
    <path d="M9 14 4 9l5-5" />
    <path d="M4 9h10a6 6 0 0 1 6 6v3" />
  </svg>
)

const CopyIcon = () => (
  <svg fill="none" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} viewBox="0 0 24 24">
    <rect height="11" rx="2" width="11" x="9" y="9" />
    <path d="M5 15V5a1 1 0 0 1 1-1h10" />
  </svg>
)

const CheckIcon = () => (
  <svg fill="none" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} viewBox="0 0 24 24">
    <path d="m5 12 5 5L20 7" />
  </svg>
)

/**
 * Select-to-reply. Highlight text in the transcript and a small popup offers
 * **Reply** (quote it into the composer) and **Copy text**.
 *
 * One instance per chat surface (the main chat and each tile); each answers only
 * for selections inside its own surface. The popup waits for the pointer to be
 * released, so it never chases a drag in progress.
 */
export function SelectionReply({ target }: { target: string }) {
  const { t } = useI18n()
  const [placement, setPlacement] = useState<Placement | null>(null)
  const [feedback, setFeedback] = useState<'copied' | 'failed' | null>(null)
  const draggingRef = useRef(false)
  const frameRef = useRef(0)
  const feedbackTimerRef = useRef<number | undefined>(undefined)
  const popupRef = useRef<HTMLDivElement | null>(null)
  // Escape hides the popup for THIS selection; a different selection brings it back.
  const dismissedTextRef = useRef<null | string>(null)
  // Bumped whenever the selection the popup was serving is gone, so a slow copy or an old timer
  // finishing late can never touch a newer selection.
  const epochRef = useRef(0)
  const lastTextRef = useRef('')
  // Pointer-drag flag lives outside the effect: it is gesture state, not a mirror of reactive data.
  const setDragging = (value: boolean) => {
    draggingRef.current = value
  }

  const setDismissed = (text: null | string) => {
    dismissedTextRef.current = text
  }

  const bumpEpoch = () => {
    epochRef.current += 1
  }

  const endEpoch = () => {
    bumpEpoch()
    window.clearTimeout(feedbackTimerRef.current)
    setFeedback(null)
  }

  const refresh = useCallback(() => {
    window.cancelAnimationFrame(frameRef.current)
    frameRef.current = window.requestAnimationFrame(() => {
      const hit = draggingRef.current ? null : replyableSelection(target)

      if (hit && hit.text !== lastTextRef.current) {
        lastTextRef.current = hit.text
        epochRef.current += 1
        window.clearTimeout(feedbackTimerRef.current)
        setFeedback(null)
      }

      // Place by the real toolbar once it is on screen, not a guessed width: labels and zoom change it.
      const shown = popupRef.current?.getBoundingClientRect()
      const size = shown?.width ? { height: shown.height, width: shown.width } : FALLBACK_SIZE
      const next = hit && hit.text !== dismissedTextRef.current ? placementFor(hit, size) : null

      setPlacement(current => {
        if (!next || !current) {
          return next
        }

        return current.left === next.left &&
          current.top === next.top &&
          current.below === next.below &&
          current.width === next.width &&
          current.height === next.height &&
          current.arrowShift === next.arrowShift
          ? current
          : next
      })
    })
  }, [target])

  useEffect(() => {
    const onPointerDown = (event: PointerEvent) => {
      // A press on the popup itself is an action, not the start of a new selection.
      if (popupRef.current?.contains(event.target as Node)) {
        return
      }

      setDragging(true)
      setDismissed(null)
      endEpoch()
      setPlacement(null)
    }

    const onPointerUp = () => {
      if (draggingRef.current) {
        setDragging(false)
        // Let the browser settle the selection (double / triple click) before reading it.
        window.setTimeout(refresh, 0)
      }
    }

    const onKeyUp = (event: KeyboardEvent) => {
      if (event.shiftKey || event.key === 'Shift') {
        refresh()
      }
    }

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setDismissed(window.getSelection()?.toString() || null)
        endEpoch()
        setPlacement(null)
      }
    }

    const onSelectionChange = () => {
      if (draggingRef.current) {
        return
      }

      if (window.getSelection()?.isCollapsed) {
        setPlacement(null)
      } else {
        // Keyboard selections (Select All, Shift+arrows) end any feedback still running for the old one.
        refresh()
      }
    }

    document.addEventListener('pointerdown', onPointerDown, true)
    document.addEventListener('pointerup', onPointerUp, true)
    document.addEventListener('pointercancel', onPointerUp, true)
    document.addEventListener('keyup', onKeyUp)
    document.addEventListener('keydown', onKeyDown)
    document.addEventListener('selectionchange', onSelectionChange)
    // The transcript scrolls (and streams) under a held selection: follow it instead of dropping it.
    window.addEventListener('scroll', refresh, true)
    window.addEventListener('resize', refresh)

    return () => {
      document.removeEventListener('pointerdown', onPointerDown, true)
      document.removeEventListener('pointerup', onPointerUp, true)
      document.removeEventListener('pointercancel', onPointerUp, true)
      document.removeEventListener('keyup', onKeyUp)
      document.removeEventListener('keydown', onKeyDown)
      document.removeEventListener('selectionchange', onSelectionChange)
      window.removeEventListener('scroll', refresh, true)
      window.removeEventListener('resize', refresh)
      window.cancelAnimationFrame(frameRef.current)
      window.clearTimeout(feedbackTimerRef.current)
      bumpEpoch()
    }
  }, [refresh])

  // Reset the feedback tick whenever the popup goes away, so the next selection starts clean.
  useLayoutEffect(() => {
    if (!placement) {
      setFeedback(null)
    }
  }, [placement])

  // The first placement used a guessed size; re-place once the real toolbar has been measured.
  useLayoutEffect(() => {
    const box = popupRef.current?.getBoundingClientRect()

    if (placement && box?.width && (box.width !== placement.width || box.height !== placement.height)) {
      refresh()
    }
  })

  const dismiss = () => {
    endEpoch()
    window.getSelection()?.removeAllRanges()
    setPlacement(null)
  }

  const reply = () => {
    const hit = replyableSelection(target)
    const quote = hit ? encodeQuote(hit.text) : ''

    if (quote) {
      markActiveComposer(target)
      // Backtick-fenced so a trailing "." or "?" stays part of the quote.
      requestComposerInsertRefs([{ kind: 'quote', value: `\`${quote}\`` }], { target })
    }

    dismiss()
  }

  const showFeedback = (kind: 'copied' | 'failed', epoch: number, then?: () => void) => {
    setFeedback(kind)
    feedbackTimerRef.current = window.setTimeout(
      () => {
        if (epoch === epochRef.current) {
          then ? then() : setFeedback(null)
        }
      },
      kind === 'copied' ? COPIED_MS : FAILED_MS
    )
  }

  const copy = async () => {
    const hit = replyableSelection(target)

    // Nothing left to copy: say nothing rather than claim "Copied".
    if (!hit) {
      setPlacement(null)

      return
    }

    window.clearTimeout(feedbackTimerRef.current)
    const epoch = epochRef.current

    try {
      // The text exactly as selected: indentation in code is part of it.
      await writeClipboardText(hit.text)
    } catch {
      if (epoch === epochRef.current) {
        showFeedback('failed', epoch)
      }

      return
    }

    // The selection moved on while the write was in flight: this tick belongs to the old one.
    if (epoch === epochRef.current) {
      // Close the popup, and clear the highlight only if it is still the passage that was copied.
      const copied = hit.range.cloneRange()

      showFeedback('copied', epoch, () => (sameSpot(window.getSelection(), copied) ? dismiss() : endEpoch()))
    }
  }

  // While the toolbar is up: Option/Alt+R replies and Option/Alt+C copies, even with the cursor in the
  // composer (it keeps focus while you read, so a bare letter there is just text). Bare R and C work too
  // when focus is not in a text field.
  useEffect(() => {
    if (!placement) {
      return
    }

    const onKey = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.isComposing || event.metaKey || event.ctrlKey) {
        return
      }

      const active = window.document.activeElement
      const typing = (event.target as Element | null)?.closest?.(EDITABLE) || active?.closest(EDITABLE)
      // `code`, not `key`: Option+C types "ç" on a Mac.
      const letter = event.altKey ? event.code.replace('Key', '').toLowerCase() : event.key.toLowerCase()

      if ((typing && !event.altKey) || (letter !== 'r' && letter !== 'c')) {
        return
      }

      event.preventDefault()
      letter === 'r' ? reply() : void copy()
    }

    document.addEventListener('keydown', onKey)

    return () => document.removeEventListener('keydown', onKey)
  })

  if (!placement) {
    return null
  }

  return createPortal(
    <div
      aria-label={t.composer.selectionActions}
      data-placement={placement.below ? 'below' : 'above'}
      data-slot="selection-reply"
      onMouseDown={event => event.preventDefault()}
      ref={popupRef}
      role="toolbar"
      style={{
        ['--arrow-left' as string]: `calc(50% + ${placement.arrowShift}px)`,
        left: placement.left,
        top: placement.top,
        translate: placement.below ? '-50% 0' : '-50% -100%'
      }}
    >
      <button data-primary="" onClick={reply} type="button">
        <ReplyIcon />
        {t.composer.selectionReply}
        <kbd aria-hidden>{MOD}R</kbd>
      </button>
      <span aria-hidden data-divider="" />
      <button onClick={() => void copy()} type="button">
        {feedback === 'copied' ? <CheckIcon /> : <CopyIcon />}
        {feedback === 'copied'
          ? t.composer.selectionCopied
          : feedback === 'failed'
            ? t.composer.selectionCopyFailed
            : t.composer.selectionCopy}
        {!feedback && <kbd aria-hidden>{MOD}C</kbd>}
      </button>
    </div>,
    document.body
  )
}
