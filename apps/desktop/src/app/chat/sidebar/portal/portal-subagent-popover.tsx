import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { PortalStatusGlyph } from '@/components/ui/portal-status-glyph'
import { OverflowTip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { layoutRect, layoutViewport, onBrowserZoomSettled } from '@/lib/browser-zoom'
import { ESCAPE_PRIORITY, isTopEscapeLayer, pushEscapeLayer } from '@/lib/escape-layers'
import { OVERLAY_SURFACE } from '@/lib/keybinds/combo'
import { useStoreSelector } from '@/lib/use-session-slice'
import { $findInPage } from '@/store/find-in-page'
import { $interfaceMode } from '@/store/interface-mode'
import { $sessionDotStateById } from '@/store/session-dot-state'
import { $sessionSubagentSummaryById, EMPTY_SUBAGENT_SUMMARY } from '@/store/session-subagent-summary'

const HOVER_OPEN_DELAY_MS = 280
const HIDE_GRACE_MS = 160
const POPOVER_GAP_PX = 8
const VIEWPORT_MARGIN_PX = 8
const HEADER_CENTER_OFFSET_PX = 22
// Overlap one 2.75rem task row per PageUp/PageDown step so a row clipped at the fold lands fully in view.
const POPOVER_SCROLL_OVERLAP_PX = 44
// Same slack OverflowTip uses for sub-pixel rounding.
const TITLE_TRUNCATION_SLACK_PX = 2

/** The full title of the row the popover is anchored to, while that row shows it cut off. The
 *  popover replaces the row's overflow tooltip, so it carries the name that tooltip would show;
 *  read from the anchor itself so a rename or a second row for the same chat cannot desync it. */
function useAnchorTruncatedTitle(anchorEl: HTMLElement | null): string | undefined {
  const [title, setTitle] = useState<string | undefined>(undefined)

  useLayoutEffect(() => {
    const el = anchorEl?.querySelector<HTMLElement>('[data-slot="session-title"]')

    if (!el) {
      setTitle(undefined)

      return
    }

    const read = () =>
      setTitle(
        el.scrollWidth > el.clientWidth + TITLE_TRUNCATION_SLACK_PX ? el.textContent?.trim() || undefined : undefined
      )

    read()
    const observer = new MutationObserver(read)
    observer.observe(el, { characterData: true, childList: true, subtree: true })
    const resize = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(read)
    resize?.observe(el)

    return () => {
      observer.disconnect()
      resize?.disconnect()
    }
  }, [anchorEl])

  return title
}

export interface SubagentPopoverTarget {
  anchorEl: HTMLElement
  popoverId: string
  sessionId: string
  tapTrigger?: HTMLButtonElement
}

export const $subagentPopoverTarget = atom<SubagentPopoverTarget | null>(null)

let openTimer: number | null = null
let hideTimer: number | null = null
// The row under the pointer, directly or through its popover. It and keyboard focus inside the row
// each hold the popover open: a hide waits until both have left (WCAG 1.4.13), and Escape dismisses
// it regardless. Both timers ask when they fire, so one row's blur or hover-out never cancels
// another row's pending open.
let pointerAnchor: HTMLElement | null = null
// Mounted scrollable task list of the active popover host; cleared when the list unmounts.
let activeListEl: HTMLUListElement | null = null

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
  const shown = $subagentPopoverTarget.get()
  // Incidental hover or focus on the trigger must not replace a tap-opened target.
  if (shown?.tapTrigger && !target.tapTrigger && (!immediate || shown.anchorEl === target.anchorEl)) {
    return
  }

  clearTimers()

  if (immediate || shown?.sessionId === target.sessionId) {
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

/** Record the hovered row, directly or through its popover; touch contact is not hover. */
export function noteSubagentPopoverPointer(pointerType: string, anchorEl: HTMLElement | null): boolean {
  if (pointerType === 'touch') {
    return false
  }

  pointerAnchor = anchorEl
  return true
}

function heldOpen({ anchorEl, tapTrigger }: SubagentPopoverTarget): boolean {
  return Boolean(tapTrigger) || pointerAnchor === anchorEl || anchorEl.contains(document.activeElement)
}

/** Handle unmodified PageUp/PageDown for the open, focused, overflowing popover list.
 *  Called once from `use-keybinds.ts` so paging is independent of window capture-listener order and
 *  `conversation.scrollPageUp/Down` yields while the focused row's popover is scrollable
 *  (desktop AGENTS.md: keyboard ownership follows focus). */
export function handleSubagentPopoverScrollKey(event: KeyboardEvent): boolean {
  if (
    event.defaultPrevented ||
    event.isComposing ||
    event.altKey ||
    event.ctrlKey ||
    event.metaKey ||
    event.shiftKey ||
    !isTopEscapeLayer(ESCAPE_PRIORITY.subagentPopover) ||
    (event.target instanceof Element && event.target.closest(OVERLAY_SURFACE))
  ) {
    return false
  }

  const direction = event.key === 'PageDown' ? 1 : event.key === 'PageUp' ? -1 : 0

  if (direction === 0) {
    return false
  }

  const target = $subagentPopoverTarget.get()
  const list = activeListEl

  if (
    !target ||
    !target.anchorEl.isConnected ||
    !target.anchorEl.contains(document.activeElement) ||
    !list ||
    !list.isConnected ||
    list.clientHeight <= 0 ||
    list.scrollHeight <= list.clientHeight
  ) {
    return false
  }

  const maxScrollTop = Math.max(0, list.scrollHeight - list.clientHeight)
  const step = Math.max(1, list.clientHeight - POPOVER_SCROLL_OVERLAP_PX)

  list.scrollTop = Math.max(0, Math.min(maxScrollTop, list.scrollTop + direction * step))
  event.preventDefault()
  event.stopPropagation()

  return true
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

function measurePopoverPosition(
  { anchorEl, tapTrigger }: SubagentPopoverTarget,
  popoverHeight: number,
  popoverWidth: number,
  popoverEl?: HTMLElement | null
) {
  const rowRect = layoutRect(anchorEl)
  const sidebar = anchorEl.closest<HTMLElement>('.portal-sidebar')
  const sideRect = sidebar ? layoutRect(sidebar) : rowRect
  const viewport = layoutViewport(undefined, popoverEl ?? anchorEl)
  const isRtl = typeof document !== 'undefined' && document.documentElement.dir === 'rtl'
  const rawLeft = isRtl ? sideRect.left - popoverWidth - POPOVER_GAP_PX : sideRect.right + POPOVER_GAP_PX
  const maxLeft = Math.max(VIEWPORT_MARGIN_PX, viewport.width - popoverWidth - VIEWPORT_MARGIN_PX)
  const left = Math.round(Math.max(VIEWPORT_MARGIN_PX, Math.min(maxLeft, rawLeft)))
  // If clamping puts the popover over its touch trigger, leave the trigger reachable for a second tap.
  if (tapTrigger && left < rowRect.right && left + popoverWidth > rowRect.left) {
    const belowTop = rowRect.bottom + POPOVER_GAP_PX
    const below = viewport.height - VIEWPORT_MARGIN_PX - belowTop
    const aboveBottom = rowRect.top - POPOVER_GAP_PX
    const above = aboveBottom - VIEWPORT_MARGIN_PX
    return below >= above
      ? { left, maxHeight: below, top: belowTop }
      : { bottom: viewport.height - aboveBottom, left, maxHeight: above }
  }

  const desiredTop = rowRect.top + rowRect.height / 2 - HEADER_CENTER_OFFSET_PX
  const maxTop = Math.max(VIEWPORT_MARGIN_PX, viewport.height - popoverHeight - VIEWPORT_MARGIN_PX)
  const top = Math.max(VIEWPORT_MARGIN_PX, Math.min(maxTop, desiredTop))

  return { left, top: Math.round(top) }
}

/** Hover/focus subagent details popover (HADESK-284 § 4 & § 6, WCAG 1.4.13). */
export function PortalSubagentPopoverHost() {
  const target = useStore($subagentPopoverTarget)
  const mode = useStore($interfaceMode)
  const { t } = useI18n()
  const popoverRef = useRef<HTMLDivElement | null>(null)
  const listRef = useRef<HTMLUListElement | null>(null)
  const [coords, setCoords] = useState<ReturnType<typeof measurePopoverPosition> | null>(null)
  const anchorTitle = useAnchorTruncatedTitle(target?.anchorEl ?? null)

  const setListEl = useCallback((node: HTMLUListElement | null) => {
    if (node === null && activeListEl === listRef.current) {
      activeListEl = null
    } else if (node !== null) {
      activeListEl = node
    }

    listRef.current = node
  }, [])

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

    const onClickOutside = (event: MouseEvent) => {
      const trigger = $subagentPopoverTarget.get()?.tapTrigger
      if (
        trigger &&
        event.target instanceof Node &&
        !trigger.contains(event.target) &&
        !popoverRef.current?.contains(event.target)
      ) {
        closeSubagentPopover()
      }
    }

    window.addEventListener('keydown', onKeyDown, true)
    document.addEventListener('click', onClickOutside, true)

    return () => {
      window.removeEventListener('keydown', onKeyDown, true)
      document.removeEventListener('click', onClickOutside, true)
      releaseLayer()
    }
  }, [eligible])

  // Switching the shared host to another row (including another row for the same session, e.g.
  // Pinned vs. Agent in search) starts that row's task list at the top without disturbing live
  // task updates on the same row.
  useLayoutEffect(() => {
    if (listRef.current) {
      listRef.current.scrollTop = 0
    }
  }, [target?.anchorEl, target?.sessionId])

  useLayoutEffect(() => {
    if (!eligible || !target) {
      setCoords(null)

      return
    }

    const update = () => {
      const el = popoverRef.current
      const width = el?.offsetWidth || 280
      const height = el?.offsetHeight || 120
      setCoords(measurePopoverPosition(target, height, width, el))
    }

    const onScroll = (event: Event) => {
      if (event.target === listRef.current) {
        return
      }

      update()
    }

    update()
    window.addEventListener('resize', update)
    window.addEventListener('scroll', onScroll, true)
    const unsubscribeZoom = onBrowserZoomSettled(update)

    return () => {
      unsubscribeZoom()
      window.removeEventListener('resize', update)
      window.removeEventListener('scroll', onScroll, true)
    }
  }, [anchorTitle, eligible, summary.tasks.length, target])

  if (!eligible || !target || typeof document === 'undefined') {
    return null
  }

  const r = t.sidebar.row
  const count = summary.activeCount
  const taskStatusText = { done: r.taskStatusDone, failed: t.common.failed, working: r.taskStatusRunning }

  const heading = summary.tasks.some(task => task.status === 'queued')
    ? t.statusStack.subagents(count)
    : dotState === 'working'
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
      onPointerEnter={event => {
        if (noteSubagentPopoverPointer(event.pointerType, target.anchorEl)) {
          cancelSubagentPopoverHide()
        }
      }}
      onPointerLeave={event => {
        if (noteSubagentPopoverPointer(event.pointerType, null)) {
          scheduleSubagentPopoverHide()
        }
      }}
      ref={popoverRef}
      role="tooltip"
      style={coords ?? undefined}
    >
      {anchorTitle && <div className="portal-subagent-popover-title">{anchorTitle}</div>}
      <div className="portal-subagent-popover-status" data-state={dotState}>
        <PortalStatusGlyph state={dotState} />
        <span>{heading}</span>
      </div>
      {summary.tasks.length > 0 && (
        <ul className="portal-subagent-popover-list" ref={setListEl}>
          {summary.tasks.map(task => {
            const active = task.status === 'running' || task.status === 'queued'
            const failed = task.status === 'failed' || task.status === 'interrupted'
            const glyphState = active ? 'working' : failed ? 'failed' : 'done'

            return (
              <li className="portal-subagent-popover-row" data-done={!active || undefined} key={task.id}>
                {task.status === 'queued' ? (
                  <span
                    aria-hidden="true"
                    className="size-2 shrink-0 rounded-full bg-current opacity-40"
                    data-glyph="dot"
                  />
                ) : (
                  <PortalStatusGlyph state={glyphState} />
                )}
                <OverflowTip label={mode === 'advanced' ? `${task.id} · ${task.goal}` : task.goal} placement="row">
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
                </OverflowTip>
                <span className="portal-subagent-popover-state">
                  {task.status === 'queued' ? t.agents.queued : taskStatusText[glyphState]}
                </span>
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )

  return createPortal(content, document.body)
}
