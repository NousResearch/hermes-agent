import { useStore } from '@nanostores/react'
import type { ComponentProps, KeyboardEvent as ReactKeyboardEvent, PointerEvent as ReactPointerEvent } from 'react'
import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { FadeScroll } from '@/components/ui/fade-scroll'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { browserUiScale } from '@/lib/browser-zoom'
import { ESCAPE_PRIORITY, isTopEscapeLayer, pushEscapeLayer } from '@/lib/escape-layers'
import { Eye, EyeOff } from '@/lib/icons'
import { rafCoalesce } from '@/lib/raf-coalesce'
import {
  $portalPinnedByActivity,
  $portalPinnedSectionHeight,
  $portalPinnedSectionOpen,
  $portalPinnedShowDetails
} from '@/store/agent-sidebar-preferences'
import { recordIaAction } from '@/store/ia-metrics'

import { FocusedSessionList } from './focused-session-list'
import { byChatActivity, type TurnActivity } from './portal/agent-chat-order'
import { PortalSectionHeader } from './portal/portal-section-header'

const KEY_STEP_PX = 16
// Before the first layout (or in a renderer without one) Pinned still keeps a caption and a row.
const FALLBACK_MIN_PX = 72

interface PinnedBounds {
  max: number
  min: number
  now: number
}

/** Where Pinned's bottom edge can actually go, in layout pixels: from its caption plus the first
 *  row, down to its own content or to where Agents reaches its CSS floor, whichever comes first.
 *  Agents' floor is read from the stylesheet, so the stop on screen and the stop stored agree. */
function pinnedBounds(section: HTMLElement): PinnedBounds {
  const now = section.offsetHeight
  const caption = section.querySelector<HTMLElement>('.portal-section-header')?.offsetHeight ?? 0
  const firstRow = section.querySelector<HTMLElement>('.portal-section-scroll .portal-session-row')?.offsetHeight ?? 0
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

const clampTo = ({ max, min }: PinnedBounds, height: number) => Math.round(Math.min(max, Math.max(min, height)))

/** Puts the section under the resized rules at the height it has now. The stock split can hold
 *  Pinned below its cap to keep Agents' floor; without this the edge would jump down at the press.
 *  Group chats is held too, or it would take the room Agents gives up before Pinned can.
 *  Returns what ends it; Pinned's own height is the caller's to set. */
function holdHeights(section: HTMLElement): () => void {
  const groups = section.parentElement?.querySelector<HTMLElement>("[data-slot='group-chats-section']")
  const height = section.offsetHeight
  const groupsHeight = groups?.offsetHeight

  section.setAttribute('data-resizing', '')
  section.style.maxHeight = `${height}px`
  groups?.style.setProperty('max-height', `${groupsHeight}px`)

  return () => {
    section.removeAttribute('data-resizing')
    groups?.style.removeProperty('max-height')
  }
}

/** Bounds as they are once Pinned has been sized by hand: Agents' resized floor applies, so the
 *  first End from the stock split reaches the same stop a drag does. */
function resizedBounds(section: HTMLElement): PinnedBounds {
  if (section.hasAttribute('data-resizing')) {
    return pinnedBounds(section)
  }

  const cap = section.style.maxHeight
  const release = holdHeights(section)

  try {
    return pinnedBounds(section)
  } finally {
    release()
    section.style.maxHeight = cap
  }
}

const KEY_TARGETS: Partial<Record<string, (range: PinnedBounds) => number>> = {
  ArrowDown: range => range.now + KEY_STEP_PX,
  ArrowUp: range => range.now - KEY_STEP_PX,
  End: range => range.max,
  Home: range => range.min
}

interface ResizeHandleProps {
  label: string
  sectionId: string
  sectionRef: { current: HTMLElement | null }
}

/** The drag strip on Pinned's bottom edge, centred in the gap above Agents. A drag previews on the
 *  section itself, once per frame, and is saved on release; Escape or a cancelled pointer puts the
 *  edge back. Arrow keys nudge, Home/End go to the ends, Delete or a double-click returns to the
 *  stock cap. */
function PinnedResizeHandle({ label, sectionId, sectionRef }: ResizeHandleProps) {
  const [bounds, setBounds] = useState<null | PinnedBounds>(null)
  const [dragging, setDragging] = useState(false)
  const endDragRef = useRef<(() => void) | null>(null)
  const settleFrameRef = useRef(0)
  const releaseRef = useRef<(() => void) | null>(null)

  const measure = useCallback(() => {
    const section = sectionRef.current

    if (!section) {
      return null
    }

    const next = resizedBounds(section)
    setBounds(next)

    return next
  }, [sectionRef])

  // The separator's values follow the section as the window or the list changes size. The column
  // is observed too: a window resize moves Agents' floor and Pinned's own content, neither of
  // which changes the section's size when a saved height caps it.
  useEffect(() => {
    const section = sectionRef.current
    const column = section?.parentElement ?? null

    measure()

    const observer =
      section && typeof ResizeObserver !== 'undefined'
        ? new ResizeObserver(() => !endDragRef.current && measure())
        : null

    if (section) {
      observer?.observe(section)

      if (column) {
        observer?.observe(column)
      }
    }

    return () => {
      observer?.disconnect()
      endDragRef.current?.()
      // No frame may come after this one: let go now.
      cancelAnimationFrame(settleFrameRef.current)
      releaseRef.current?.()
    }
  }, [measure, sectionRef])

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
      const release = holdHeights(section)
      releaseRef.current = release
      const range = pinnedBounds(section)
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
          $portalPinnedSectionHeight.set(latest)
        } else {
          section.style.maxHeight = startCap
        }

        // Agents' resized floor hands over from the gesture to the saved height after React has
        // marked the section, and the strip's values are read from that settled layout.
        settleFrameRef.current = requestAnimationFrame(() => {
          release()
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
    [measure, sectionRef]
  )

  const onKeyDown = useCallback(
    (event: ReactKeyboardEvent<HTMLDivElement>) => {
      if (event.key === 'Delete' || event.key === 'Backspace') {
        event.preventDefault()
        event.stopPropagation()
        $portalPinnedSectionHeight.set(null)
        requestAnimationFrame(measure)

        return
      }

      const toTarget = KEY_TARGETS[event.key]
      const range = toTarget ? measure() : null

      if (!toTarget || !range) {
        return
      }

      event.preventDefault()
      event.stopPropagation()
      $portalPinnedSectionHeight.set(clampTo(range, toTarget(range)))
      requestAnimationFrame(measure)
    },
    [measure]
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
        className="portal-pinned-resize"
        data-testid="portal-pinned-resize"
        onDoubleClick={() => {
          $portalPinnedSectionHeight.set(null)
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

interface DetailsToggleProps {
  hideLabel: string
  showLabel: string
}

/** The eye at the end of Pinned's caption: shows or hides each row's agent and machine. It comes
 *  up on hover or focus while details show, and stays in view while they are hidden, so the
 *  shorter rows always point back to the control that shortened them. */
function PinnedDetailsToggle({ hideLabel, showLabel }: DetailsToggleProps) {
  const shown = useStore($portalPinnedShowDetails)
  const label = shown ? hideLabel : showLabel

  return (
    <Tip label={label}>
      <Button
        aria-label={label}
        className="portal-section-action portal-pinned-details-toggle"
        data-testid="portal-pinned-details-toggle"
        onClick={() => $portalPinnedShowDetails.set(!shown)}
        size="icon-xs"
        variant="ghost"
      >
        {shown ? <Eye aria-hidden /> : <EyeOff aria-hidden />}
      </Button>
    </Tip>
  )
}

function PinnedOrderMenu({ updated }: { updated: boolean }) {
  const { t } = useI18n()
  const f = t.sidebar.filter

  return (
    <DropdownMenu>
      <Tip label={f.ordering}>
        <DropdownMenuTrigger asChild>
          <Button
            aria-label={f.ordering}
            className="portal-section-action"
            size="icon-xs"
            type="button"
            variant="ghost"
          >
            <Codicon aria-hidden name={updated ? 'clock' : 'list-ordered'} size="0.875rem" />
          </Button>
        </DropdownMenuTrigger>
      </Tip>
      <DropdownMenuContent align="end">
        <DropdownMenuRadioGroup
          onValueChange={value => $portalPinnedByActivity.set(value === 'updated')}
          value={updated ? 'updated' : 'manual'}
        >
          <DropdownMenuRadioItem value="manual">{f.manual}</DropdownMenuRadioItem>
          <DropdownMenuRadioItem value="updated">{f.updated}</DropdownMenuRadioItem>
        </DropdownMenuRadioGroup>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

interface PinnedSessionsProps extends ComponentProps<typeof FocusedSessionList> {
  turnActivity?: TurnActivity
}

/** Pinned is drawn only while it holds rows (HADESK-132); an empty one is the sidebar's own drop
 *  shelf (see PortalPinnedShelf). */
export function SimplifiedPinnedSessions({ turnActivity, ...props }: PinnedSessionsProps) {
  const { t } = useI18n()
  const byActivity = useStore($portalPinnedByActivity)
  // Explicit sidebar sorts supply already ranked rows, without a manual reorder callback.
  const updated = Boolean(props.onReorder && byActivity)
  const sessions = useMemo(
    () => (updated ? [...props.sessions].sort(byChatActivity(turnActivity)) : props.sessions),
    [props.sessions, turnActivity, updated]
  )
  const pinsOpen = useStore($portalPinnedSectionOpen)
  const height = useStore($portalPinnedSectionHeight)
  const showDetails = useStore($portalPinnedShowDetails)
  const sectionRef = useRef<HTMLElement | null>(null)
  const sectionId = useId()
  const resized = pinsOpen && height !== null

  return (
    <section
      aria-label={t.sidebar.pinned}
      className="portal-section"
      data-details-hidden={showDetails ? undefined : ''}
      data-many={pinsOpen && sessions.length > 2 ? '' : undefined}
      data-open={pinsOpen}
      data-resized={resized ? '' : undefined}
      data-session-pin-drop=""
      data-slot="pinned-section"
      id={sectionId}
      ref={sectionRef}
      // A dragged height replaces the stock 45% cap; the column's flexbox still shrinks it when
      // the window gets shorter than what was dragged.
      style={resized ? { maxHeight: height } : undefined}
    >
      <PortalSectionHeader
        action={
          pinsOpen && (
            <>
              {props.onReorder && sessions.length > 1 && <PinnedOrderMenu updated={updated} />}
              <PinnedDetailsToggle hideLabel={t.sidebar.hidePinnedDetails} showLabel={t.sidebar.showPinnedDetails} />
            </>
          )
        }
        label={t.sidebar.pinned}
        onToggle={() => {
          recordIaAction(pinsOpen ? 'ia.section.pinned_collapsed' : 'ia.section.pinned_expanded')
          $portalPinnedSectionOpen.set(!pinsOpen)
        }}
        open={pinsOpen}
      />
      {pinsOpen && (
        <FadeScroll className="portal-section-scroll" maxHeight="none">
          <FocusedSessionList
            {...props}
            agentDetails={showDetails}
            onReorder={updated ? undefined : props.onReorder}
            preserveRootOrder={!updated}
            sessions={sessions}
            showAgent
          />
        </FadeScroll>
      )}
      {pinsOpen && <PinnedResizeHandle label={t.sidebar.resizePinned} sectionId={sectionId} sectionRef={sectionRef} />}
    </section>
  )
}
