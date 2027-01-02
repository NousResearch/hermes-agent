import type { WritableAtom } from 'nanostores'
import type { KeyboardEvent as ReactKeyboardEvent, PointerEvent as ReactPointerEvent, RefObject } from 'react'
import { useCallback, useEffect, useRef, useState } from 'react'

import { Tip } from '@/components/ui/tooltip'
import { browserUiScale } from '@/lib/browser-zoom'
import { ESCAPE_PRIORITY, isTopEscapeLayer, pushEscapeLayer } from '@/lib/escape-layers'
import { rafCoalesce } from '@/lib/raf-coalesce'

const KEY_STEP_PX = 16
// Before the first layout (or in a renderer without one) a section still keeps a caption and a row.
const FALLBACK_MIN_PX = 72

export interface SectionBounds {
  max: number
  min: number
  now: number
}

/** Where a section's bottom edge can actually go, in layout pixels: from its caption plus the first
 *  row, down to its own content or to where Agents reaches its CSS floor, whichever comes first.
 *  Agents' floor is read from the stylesheet, so the stop on screen and the stop stored agree. */
function sectionBounds(section: HTMLElement): SectionBounds {
  const now = section.offsetHeight
  const caption = section.querySelector<HTMLElement>('.portal-section-header')?.offsetHeight ?? 0
  const firstRow =
    section.querySelector<HTMLElement>(
      '.portal-section-scroll > .portal-session-item, .portal-section-scroll > .portal-session-row, .portal-section-scroll .portal-session-row'
    )?.offsetHeight ?? 0
  const scroller = section.querySelector<HTMLElement>('.portal-section-scroll')
  // Touch gives the sash its own reserved strip under the rows (see the sidebar stylesheet), so a
  // section height carries it. Desktop reserves nothing and every number below is unchanged.
  const strip = Number.parseFloat(getComputedStyle(section).paddingBottom) || 0
  const content = scroller?.scrollHeight ? caption + scroller.scrollHeight + strip : Number.POSITIVE_INFINITY
  const agents = section.parentElement?.querySelector<HTMLElement>("[data-slot='agent-section']")

  const room = agents
    ? Math.max(0, agents.offsetHeight - (Number.parseFloat(getComputedStyle(agents).minHeight) || 0))
    : Number.POSITIVE_INFINITY

  const min = Math.min(now, (caption + firstRow || FALLBACK_MIN_PX) + strip)

  return { max: Math.max(min, Math.min(content, now + room)), min, now }
}

const clampTo = ({ max, min }: SectionBounds, height: number) => Math.round(Math.min(max, Math.max(min, height)))

/** Puts the section under the resized rules at the height it has now. The stock split can hold a
 *  section below its cap to keep Agents' floor; without this the edge would jump down at the press.
 *  `held` is the section under this one when it competes for the same room (Group chats, under
 *  Pinned): frozen too, or it would take the room Agents gives up before this one can. `gesture`
 *  marks a real press — the one event allowed to hold stock Pinned, so a passive measure (the
 *  observer, a focus, a keyboard step) never writes what a later window change would trap it at.
 *  Returns what ends it; the section's own height is the caller's to set. */
function holdHeight(section: HTMLElement, held: HTMLElement | null, gesture = false): () => void {
  const height = section.offsetHeight
  // A section sized by hand holds its own height already: freezing it would fight the saved
  // max-height it renders with, and it cannot grow into the room this one takes anyway.
  const stock = held && !held.matches('[data-resized], [data-resizing]') ? held : null
  // Stock Pinned above Group chats is held by the stylesheet instead of an inline max-height: the
  // rule it reads is scoped to a Group chats that is being sized or was sized, so the gesture's
  // height comes back to the stock share the moment Delete clears it. `frozen` must stay null
  // there, or the inline max-height would outlive the rule and pin Pinned for good. A press writes
  // it even beside a Group chats already sized by hand: the reloaded height must still move under
  // the pointer with Pinned steady.
  const above = stock?.dataset.slot === 'pinned-section' ? stock : null
  // A read that is not a gesture (a focus, the observer, the frame after one) may borrow the split
  // for the length of the measurement — Pinned's own share is what Agents' room is read against —
  // but it must hand it straight back: a nudge is what holds it, and Delete is what lets it go.
  const temporary =
    !gesture && above?.dataset.open === 'true' && !above.style.getPropertyValue('--portal-pin-at-group-resize')

  if (above?.dataset.open === 'true' && (gesture || temporary)) {
    above.style.setProperty('--portal-pin-at-group-resize', `${above.offsetHeight}px`)
  }

  const frozen = above ? null : stock
  const heldHeight = frozen?.offsetHeight

  section.setAttribute('data-resizing', '')
  section.style.maxHeight = `${height}px`
  frozen?.style.setProperty('max-height', `${heldHeight}px`)

  return () => {
    section.removeAttribute('data-resizing')
    frozen?.style.removeProperty('max-height')

    if (temporary) {
      above.style.removeProperty('--portal-pin-at-group-resize')
    }
  }
}

/** The section right under `section` in the column, when it shares the room this one takes. */
export function sectionUnder(section: HTMLElement | null, slot: string): HTMLElement | null {
  return section?.parentElement?.querySelector<HTMLElement>(`:scope > [data-slot='${slot}']`) ?? null
}

/** Hands stock Pinned back its own share: the gesture's hold is only for the gesture. */
function clearPinnedHold(section: HTMLElement | null, slot: string | undefined): void {
  const above = slot ? sectionUnder(section, slot) : null

  if (above?.dataset.slot === 'pinned-section') {
    above.style.removeProperty('--portal-pin-at-group-resize')
  }
}

/** Bounds as they are once the section has been sized by hand: Agents' resized floor applies, so
 *  the first End from the stock split reaches the same stop a drag does. */
function resizedBounds(section: HTMLElement, held: HTMLElement | null, gesture = false): SectionBounds {
  if (section.hasAttribute('data-resizing')) {
    return sectionBounds(section)
  }

  const cap = section.style.maxHeight
  const release = holdHeight(section, held, gesture)

  try {
    return sectionBounds(section)
  } finally {
    release()
    section.style.maxHeight = cap
  }
}

const KEY_TARGETS: Partial<Record<string, (range: SectionBounds) => number>> = {
  ArrowDown: range => range.now + KEY_STEP_PX,
  ArrowUp: range => range.now - KEY_STEP_PX,
  End: range => range.max,
  Home: range => range.min
}

export interface SectionResizeHandleProps {
  /** The stored height this strip saves to and resets with (`null` restores the stock split). */
  atom: WritableAtom<null | number>
  className: string
  /** The section right under this one that shares its room, when there is one. */
  heldSelector?: string
  label: string
  sectionId: string
  sectionRef: RefObject<HTMLElement | null>
  testId: string
}

/** A section's drag strip, centred in the gap under it. A drag previews on the section itself, once
 *  per frame, and is saved on release; Escape or a cancelled pointer puts the edge back. Arrow keys
 *  nudge, Home/End go to the ends, Delete/Backspace or a double-click return to the stock split. */
export function SectionResizeHandle({
  atom,
  className,
  heldSelector,
  label,
  sectionId,
  sectionRef,
  testId
}: SectionResizeHandleProps) {
  const [bounds, setBounds] = useState<null | SectionBounds>(null)
  const [dragging, setDragging] = useState(false)
  const endDragRef = useRef<(() => void) | null>(null)
  const settleFrameRef = useRef(0)
  const releaseRef = useRef<(() => void) | null>(null)

  const readBounds = useCallback(
    (gesture = false) => {
      const section = sectionRef.current

      if (!section) {
        return null
      }

      // Back on the stock split (a Delete, a collapse, an unmount): no gesture holds Pinned now.
      if (!section.matches('[data-resizing], [data-resized]')) {
        clearPinnedHold(section, heldSelector)
      }

      const next = resizedBounds(section, heldSelector ? sectionUnder(section, heldSelector) : null, gesture)
      setBounds(next)

      return next
    },
    [heldSelector, sectionRef]
  )

  const measure = useCallback(() => readBounds(), [readBounds])

  // The separator's values follow the section as the window or the list changes size. The column
  // is observed too: a window resize moves Agents' floor and the section's own content, neither of
  // which changes the section's size when a saved height caps it.
  useEffect(() => {
    const section = sectionRef.current
    const column = section?.parentElement ?? null

    measure()

    const observer =
      section && typeof ResizeObserver !== 'undefined'
        ? new ResizeObserver(entries => {
            if (endDragRef.current) {
              return
            }

            // A window or a column the sidebar gave room to moves stock Pinned: the height one
            // gesture found is stale, and holding it would trap Pinned at an old small share.
            if (column && entries.some(entry => entry.target === column)) {
              clearPinnedHold(section, heldSelector)
            }

            measure()
          })
        : null

    if (section) {
      observer?.observe(section)

      if (column) {
        observer?.observe(column)
      }
    }

    // Pinned's own state is the other way the held height goes stale: collapsed or reopened, sized
    // by hand, or grown past the two rows that keep it out of the three-or-more share. The sidebar
    // draws Pinned only while it holds rows, so it can arrive after this strip and leave again: the
    // observer is attached to whichever section is there now, and re-attached as the column's own
    // children change.
    let pinnedObserver: MutationObserver | null = null

    const watchPinned = () => {
      pinnedObserver?.disconnect()
      pinnedObserver = null

      const pinned = heldSelector ? sectionUnder(section, heldSelector) : null

      if (!pinned || typeof MutationObserver === 'undefined') {
        return
      }

      pinnedObserver = new MutationObserver(() => {
        if (!endDragRef.current) {
          clearPinnedHold(section, heldSelector)
        }
      })
      pinnedObserver.observe(pinned, { attributeFilter: ['data-many', 'data-open', 'data-resized'], attributes: true })
    }

    watchPinned()

    const columnObserver =
      heldSelector === 'pinned-section' && column && typeof MutationObserver !== 'undefined'
        ? new MutationObserver(watchPinned)
        : null

    if (columnObserver && column) {
      columnObserver.observe(column, { childList: true })
    }

    return () => {
      observer?.disconnect()
      columnObserver?.disconnect()
      pinnedObserver?.disconnect()
      endDragRef.current?.()
      // No frame may come after this one: let go now. The release is one-shot, so an unmount that
      // asks again cannot strip a Group chats height set by hand in the meantime.
      cancelAnimationFrame(settleFrameRef.current)

      releaseRef.current?.()
    }
  }, [heldSelector, measure, sectionRef])

  const start = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      const section = sectionRef.current

      if (event.button !== 0 || !section || endDragRef.current) {
        return
      }

      event.preventDefault()
      setDragging(true)
      // A gesture that ended in the last frame must not strip this one's floor.
      cancelAnimationFrame(settleFrameRef.current)

      const handle = event.currentTarget
      const pointerId = event.pointerId
      const startY = event.clientY
      const startCap = section.style.maxHeight
      // Agents' resized floor applies from the press, so the stop is measured against it.
      const release = holdHeight(section, heldSelector ? sectionUnder(section, heldSelector) : null, true)
      // One release per gesture: the frame that follows it and an unmount both ask, and a second run
      // would strip a Group chats height set by hand in the meantime.
      let released = false

      releaseRef.current = () => {
        if (released) {
          return
        }

        released = true
        release()
      }
      const range = sectionBounds(section)
      // Pointer travel is in screen pixels; under the Webapp's UI scale the CSS height is not.
      const scale = browserUiScale(section) || 1
      const previousCursor = document.body.style.cursor
      const previousUserSelect = document.body.style.userSelect
      let latest: null | number = null

      const paint = rafCoalesce<number>(next => {
        section.style.maxHeight = `${next}px`
      })

      handle.setPointerCapture?.(pointerId)
      document.body.style.cursor = 'row-resize'
      document.body.style.userSelect = 'none'
      const releaseEscape = pushEscapeLayer(ESCAPE_PRIORITY.drag)

      const move = (moveEvent: PointerEvent) => {
        if (moveEvent.pointerId !== pointerId) {
          return
        }

        latest = clampTo(range, range.now + (moveEvent.clientY - startY) / scale)
        paint.push(latest)
      }

      const end = (commit: boolean) => {
        endDragRef.current = null
        setDragging(false)
        window.removeEventListener('pointermove', move, true)
        window.removeEventListener('pointerup', onUp, true)
        window.removeEventListener('pointercancel', onCancel, true)
        window.removeEventListener('keydown', onKey, true)
        window.removeEventListener('blur', onBlur)
        handle.removeEventListener('lostpointercapture', onBlur)
        releaseEscape()
        paint.finish()
        document.body.style.cursor = previousCursor
        document.body.style.userSelect = previousUserSelect

        if (handle.hasPointerCapture?.(pointerId)) {
          handle.releasePointerCapture(pointerId)
        }

        // A press that ends where it began, a shaky click included, sizes nothing.
        if (commit && latest !== null && latest !== range.now) {
          atom.set(latest)
        } else {
          section.style.maxHeight = startCap
        }

        // Agents' resized floor hands over from the gesture to the saved height after React has
        // marked the section, and the strip's values are read from that settled layout.
        settleFrameRef.current = requestAnimationFrame(() => {
          releaseRef.current?.()
          measure()
        })
      }

      const onUp = (upEvent: PointerEvent) => upEvent.pointerId === pointerId && end(true)
      const onCancel = (cancelEvent: PointerEvent) => cancelEvent.pointerId === pointerId && end(false)
      const onBlur = () => end(true)

      const onKey = (keyEvent: KeyboardEvent) => {
        if (keyEvent.key !== 'Escape' || keyEvent.defaultPrevented || !isTopEscapeLayer(ESCAPE_PRIORITY.drag)) {
          return
        }

        keyEvent.preventDefault()
        keyEvent.stopPropagation()
        end(false)
      }

      endDragRef.current = () => end(false)
      window.addEventListener('pointermove', move, true)
      window.addEventListener('pointerup', onUp, true)
      window.addEventListener('pointercancel', onCancel, true)
      window.addEventListener('keydown', onKey, true)
      window.addEventListener('blur', onBlur)
      handle.addEventListener('lostpointercapture', onBlur)
    },
    [atom, heldSelector, measure, sectionRef]
  )

  const onKeyDown = useCallback(
    (event: ReactKeyboardEvent<HTMLDivElement>) => {
      if (event.key === 'Delete' || event.key === 'Backspace') {
        event.preventDefault()
        event.stopPropagation()
        atom.set(null)
        requestAnimationFrame(measure)

        return
      }

      const toTarget = KEY_TARGETS[event.key]
      const range = toTarget ? readBounds(true) : null

      if (!toTarget || !range) {
        return
      }

      event.preventDefault()
      event.stopPropagation()
      atom.set(clampTo(range, toTarget(range)))
      requestAnimationFrame(measure)
    },
    [atom, measure, readBounds]
  )

  return (
    <Tip disabled={dragging} label={label}>
      <div
        aria-controls={sectionId}
        aria-keyshortcuts="Delete"
        aria-label={label}
        aria-orientation="horizontal"
        aria-valuemax={bounds?.max}
        aria-valuemin={bounds?.min}
        aria-valuenow={bounds ? clampTo(bounds, bounds.now) : undefined}
        className={className}
        data-testid={testId}
        onDoubleClick={() => {
          atom.set(null)
          requestAnimationFrame(measure)
        }}
        onFocus={measure}
        onKeyDown={onKeyDown}
        onPointerDown={start}
        role="separator"
        tabIndex={0}
      />
    </Tip>
  )
}
