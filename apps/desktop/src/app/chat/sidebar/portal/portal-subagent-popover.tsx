import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { useI18n } from '@/i18n'
import { ESCAPE_PRIORITY, isTopEscapeLayer, pushEscapeLayer } from '@/lib/escape-layers'
import { OVERLAY_SURFACE } from '@/lib/keybinds/combo'
import { useStoreSelector } from '@/lib/use-session-slice'
import { $findInPage } from '@/store/find-in-page'
import { $interfaceMode } from '@/store/interface-mode'
import { $sessionDotStateById } from '@/store/session-dot-state'
import { $sessionSubagentSummaryById, EMPTY_SUBAGENT_SUMMARY } from '@/store/session-subagent-summary'

import { PortalStatusGlyph } from './portal-live-mark'

const HOVER_OPEN_DELAY_MS = 280
const HIDE_GRACE_MS = 160
const POPOVER_GAP_PX = 8
const VIEWPORT_MARGIN_PX = 8
const HEADER_CENTER_OFFSET_PX = 22

export interface SubagentPopoverTarget {
  anchorEl: HTMLElement
  popoverId: string
  sessionId: string
}

export const $subagentPopoverTarget = atom<SubagentPopoverTarget | null>(null)

let openTimer: number | null = null
let hideTimer: number | null = null
// The row under the pointer, directly or through its popover. It and keyboard focus inside the row
// each hold the popover open: a hide waits until both have left (WCAG 1.4.13), and Escape dismisses
// it regardless. Both timers ask when they fire, so one row's blur or hover-out never cancels
// another row's pending open.
let pointerAnchor: HTMLElement | null = null

function clearTimers() {
  if (openTimer !== null) {
    window.clearTimeout(openTimer)
    openTimer = null
  }

  if (hideTimer !== null) {
    window.clearTimeout(hideTimer)
    hideTimer = null
  }
}

export const subagentPopoverIdFor = (sessionId: string) =>
  `portal-subagent-popover-${sessionId.replace(/[^a-zA-Z0-9_-]/g, '_')}`

export function isSubagentPopoverEligible(dotState: string, activeSubagents: number): boolean {
  return (dotState === 'working' || dotState === 'delegating') && activeSubagents > 0
}

export function scheduleSubagentPopoverOpen(target: SubagentPopoverTarget, immediate = false) {
  clearTimers()

  if (immediate || $subagentPopoverTarget.get()?.sessionId === target.sessionId) {
    $subagentPopoverTarget.set(target)

    return
  }

  openTimer = window.setTimeout(() => {
    openTimer = null

    // The row may have stopped qualifying during the delay: replacing a shown row's details with
    // ones the host then refuses would leave neither.
    if (target.anchorEl.isConnected && heldOpen(target) && eligibleNow(target.sessionId)) {
      $subagentPopoverTarget.set(target)

      return
    }

    // Scheduling this open set aside the shown row's pending hide; it lands now instead.
    const shown = $subagentPopoverTarget.get()

    if (shown && !heldOpen(shown)) {
      $subagentPopoverTarget.set(null)
    }
  }, HOVER_OPEN_DELAY_MS)
}

function eligibleNow(sessionId: string): boolean {
  return isSubagentPopoverEligible(
    $sessionDotStateById.get()[sessionId] ?? 'idle',
    $sessionSubagentSummaryById.get()[sessionId]?.activeCount ?? 0
  )
}

export function cancelSubagentPopoverHide() {
  if (hideTimer !== null) {
    window.clearTimeout(hideTimer)
    hideTimer = null
  }
}

/** Record the row the pointer is over (or the row whose popover it is over); null when it leaves. */
export function noteSubagentPopoverPointer(anchorEl: HTMLElement | null) {
  pointerAnchor = anchorEl
}

function heldOpen({ anchorEl }: SubagentPopoverTarget): boolean {
  return pointerAnchor === anchorEl || anchorEl.contains(document.activeElement)
}

export function scheduleSubagentPopoverHide(immediate = false) {
  if (immediate) {
    clearTimers()
    $subagentPopoverTarget.set(null)

    return
  }

  cancelSubagentPopoverHide()
  hideTimer = window.setTimeout(() => {
    hideTimer = null
    const target = $subagentPopoverTarget.get()

    if (target && !heldOpen(target)) {
      $subagentPopoverTarget.set(null)
    }
  }, HIDE_GRACE_MS)
}

export function closeSubagentPopover() {
  scheduleSubagentPopoverHide(true)
}

/** A row leaving the list takes its details with it: the host beside the list doesn't re-render when
 *  a group collapses or a filter drops the row, so nothing else would notice. */
export function releaseSubagentPopoverAnchor(anchorEl: HTMLElement) {
  if (pointerAnchor === anchorEl) {
    pointerAnchor = null
  }

  if ($subagentPopoverTarget.get()?.anchorEl === anchorEl) {
    $subagentPopoverTarget.set(null)
  }
}

function measurePopoverPosition(anchorEl: HTMLElement, popoverHeight: number, popoverWidth: number) {
  const rowRect = anchorEl.getBoundingClientRect()
  const sidebar = anchorEl.closest<HTMLElement>('.portal-sidebar')
  const sideRect = sidebar ? sidebar.getBoundingClientRect() : rowRect
  const isRtl = typeof document !== 'undefined' && document.documentElement.dir === 'rtl'
  const rawLeft = isRtl ? sideRect.left - popoverWidth - POPOVER_GAP_PX : sideRect.right + POPOVER_GAP_PX
  const maxLeft = Math.max(VIEWPORT_MARGIN_PX, window.innerWidth - popoverWidth - VIEWPORT_MARGIN_PX)
  const left = Math.max(VIEWPORT_MARGIN_PX, Math.min(maxLeft, rawLeft))
  const desiredTop = rowRect.top + rowRect.height / 2 - HEADER_CENTER_OFFSET_PX
  const maxTop = Math.max(VIEWPORT_MARGIN_PX, window.innerHeight - popoverHeight - VIEWPORT_MARGIN_PX)
  const top = Math.max(VIEWPORT_MARGIN_PX, Math.min(maxTop, desiredTop))

  return { left: Math.round(left), top: Math.round(top) }
}

/** Hover/focus subagent details popover (HADESK-284 § 4 & § 6, WCAG 1.4.13). */
export function PortalSubagentPopoverHost() {
  const target = useStore($subagentPopoverTarget)
  const mode = useStore($interfaceMode)
  const { t } = useI18n()
  const popoverRef = useRef<HTMLDivElement | null>(null)
  const [coords, setCoords] = useState<{ left: number; top: number } | null>(null)
  // A page or overlay covering the sidebar leaves it mounted, focus and hover state included.
  const sidebarVisible = usePaneVisible()

  const dotState = useStoreSelector($sessionDotStateById, states =>
    target ? (states[target.sessionId] ?? 'idle') : 'idle'
  )

  const summary = useStoreSelector($sessionSubagentSummaryById, map =>
    target ? (map[target.sessionId] ?? EMPTY_SUBAGENT_SUMMARY) : EMPTY_SUBAGENT_SUMMARY
  )

  const eligible = Boolean(
    sidebarVisible && target && target.anchorEl.isConnected && isSubagentPopoverEligible(dotState, summary.activeCount)
  )

  // Only the shown details go: a pending open for another row stays.
  useEffect(() => {
    if (target && !eligible) {
      $subagentPopoverTarget.set(null)
    }
  }, [eligible, target])

  // Escape belongs to the open popover (desktop AGENTS.md: one cancel gesture does one thing). It claims
  // the key on the window's capture phase, ahead of the composer's own Esc (stop the turn) and every
  // window-level cancel, and registers its layer so the global dispatcher yields too. A dialog or menu
  // holding focus keeps its own Escape, and a drag in flight still outranks the popover. So does an open
  // Find in Page bar: its window listener ignores `defaultPrevented`, so when it registered after this
  // one (opened under a resting pointer) a single press would close both.
  useEffect(() => {
    if (!eligible) {
      return
    }

    const releaseLayer = pushEscapeLayer(ESCAPE_PRIORITY.subagentPopover)

    const onKeyDown = (event: KeyboardEvent) => {
      if (
        event.key !== 'Escape' ||
        event.defaultPrevented ||
        $findInPage.get().active ||
        !isTopEscapeLayer(ESCAPE_PRIORITY.subagentPopover) ||
        (event.target instanceof Element && event.target.closest(OVERLAY_SURFACE))
      ) {
        return
      }

      event.preventDefault()
      event.stopPropagation()
      closeSubagentPopover()
    }

    window.addEventListener('keydown', onKeyDown, true)

    return () => {
      window.removeEventListener('keydown', onKeyDown, true)
      releaseLayer()
    }
  }, [eligible])

  useLayoutEffect(() => {
    if (!eligible || !target) {
      setCoords(null)

      return
    }

    const update = () => {
      const el = popoverRef.current
      const width = el?.offsetWidth || 280
      const height = el?.offsetHeight || 120
      setCoords(measurePopoverPosition(target.anchorEl, height, width))
    }

    update()
    window.addEventListener('resize', update)
    window.addEventListener('scroll', update, true)

    return () => {
      window.removeEventListener('resize', update)
      window.removeEventListener('scroll', update, true)
    }
  }, [eligible, summary.tasks.length, target])

  if (!eligible || !target || typeof document === 'undefined') {
    return null
  }

  const r = t.sidebar.row
  const count = summary.activeCount
  const taskStatusText = { done: r.taskStatusDone, failed: t.common.failed, working: r.taskStatusRunning }

  const heading =
    dotState === 'working'
      ? mode === 'simple'
        ? r.popoverWorkingSimple(count)
        : r.popoverWorkingAdvanced(count)
      : mode === 'simple'
        ? r.popoverDelegatingSimple(count)
        : r.popoverDelegatingAdvanced(count)

  const content = (
    <div
      className="portal-subagent-popover"
      data-positioned={coords ? 'true' : undefined}
      data-slot="subagent-popover"
      id={target.popoverId}
      onMouseEnter={() => {
        noteSubagentPopoverPointer(target.anchorEl)
        cancelSubagentPopoverHide()
      }}
      onMouseLeave={() => {
        noteSubagentPopoverPointer(null)
        scheduleSubagentPopoverHide()
      }}
      ref={popoverRef}
      role="tooltip"
      style={coords ? { left: `${coords.left}px`, top: `${coords.top}px` } : undefined}
    >
      <div className="portal-subagent-popover-status" data-state={dotState}>
        <PortalStatusGlyph state={dotState} />
        <span>{heading}</span>
      </div>
      {summary.tasks.length > 0 && (
        <ul className="portal-subagent-popover-list">
          {summary.tasks.map(task => {
            const active = task.status === 'running' || task.status === 'queued'
            const failed = task.status === 'failed' || task.status === 'interrupted'
            const glyphState = active ? 'working' : failed ? 'failed' : 'done'

            return (
              <li className="portal-subagent-popover-row" data-done={!active || undefined} key={task.id}>
                <PortalStatusGlyph state={glyphState} />
                <span className="portal-subagent-popover-task">
                  {mode === 'advanced' && (
                    <>
                      <code className="portal-subagent-popover-id">{task.id}</code>
                      <span aria-hidden="true" className="portal-subagent-popover-sep">
                        {' · '}
                      </span>
                    </>
                  )}
                  <span className="portal-subagent-popover-goal">{task.goal}</span>
                </span>
                <span className="portal-subagent-popover-state">{taskStatusText[glyphState]}</span>
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )

  return createPortal(content, document.body)
}
