import { PointerSensor, useSensor, useSensors } from '@dnd-kit/core'
import { arrayMove } from '@dnd-kit/sortable'
import { useStore } from '@nanostores/react'
import { Fragment, type KeyboardEvent, useCallback, useEffect, useRef, useState } from 'react'

import { $apiRequestScope } from '@/api/client'
import { sessionDotLabel } from '@/app/chat/session-status-dot'
import { openSession } from '@/app/open-session'
import { useStableNavigate } from '@/app/stable-navigate'
import { formatMessageTimestamp } from '@/components/assistant-ui/thread/timestamp'
import { queryVisible } from '@/components/pane-shell/pane-visibility'
import { Button } from '@/components/ui/button'
import { RowButton } from '@/components/ui/row-button'
import { OverflowTip, Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { type Translations, useI18n } from '@/i18n'
import { sessionTitle } from '@/lib/chat-runtime'
import { MoreHorizontal } from '@/lib/icons'
import { SESSION_ROW_AREAS } from '@/lib/session-row-slots'
import { coarseElapsed } from '@/lib/time'
import { useStoreSelector, useStoresSelector } from '@/lib/use-session-slice'
import { recordIaAction } from '@/store/ia-metrics'
import { $interfaceMode, type InterfaceMode } from '@/store/interface-mode'
import { $activeGatewayProfile, defaultAgentDisplayName } from '@/store/profile'
import { $projectOwnerBySessionId, $projects } from '@/store/projects'
import { $activeSessionId, knownSessionOwner, ownerLookupSessionRows, sessionPinId } from '@/store/session'
import { $sessionColorById, $sessionColorOverrides, sessionColorFor } from '@/store/session-color'
import { $sessionDotStateById, hasLiveTurn, type SessionDotState } from '@/store/session-dot-state'
import { $focusedSessionIsTile } from '@/store/session-focus'
import { canOpenSessionOwner } from '@/store/session-owner-open'
import { sessionOwnerRouteFromRow } from '@/store/session-request-router'
import { $sessionTiles, runtimeSessionOwner } from '@/store/session-states'
import { $sessionSubagentSummaryById } from '@/store/session-subagent-summary'

import { PIN_DROP_SELECTOR, startSessionDrag, UNPIN_DROP_SELECTOR } from '../session-drag'

import { mergeVisibleReorder } from './order'
import {
  capAgentChats,
  liftsFoldedUnread,
  MAX_FOLDED_UNREAD_KEEP,
  MAX_FOLDED_VISITED_KEEP
} from './portal/agent-chat-cap'
import { PortalRowMark } from './portal/portal-live-mark'
import { buildRowStatusSegments, rowRunningStatusText, useTitleRevealMask } from './portal/portal-row-indicator'
import {
  $subagentPopoverTarget,
  isSubagentPopoverEligible,
  noteSubagentPopoverPointer,
  releaseSubagentPopoverAnchor,
  scheduleSubagentPopoverHide,
  scheduleSubagentPopoverOpen,
  subagentPopoverIdFor
} from './portal/portal-subagent-popover'
import { PortalTypeLabel } from './portal/portal-type-label'
import { type OutsideDrop, ReorderableList, shellOwnsPress, useSortableBindings } from './reorderable-list'
import { SessionActionsMenu, SessionContextMenu } from './session-actions-menu'
import { SessionRowSlot } from './session-row-slots'
import { sessionRowKey } from './simplified-session-identity'
import { groupSessionBranches } from './simplified-session-tree'

/** An agent card's cap: its most recent chats, stepped "Show more" (+10) and paired "Show less". */
export interface SessionListCap {
  limit: number
  showAll: boolean
  onToggle: () => void
  /** Additional chats currently revealed above `limit` (stepped Show more mode). */
  extra?: number
  onShowMore?: () => void
  onShowLess?: () => void
}
interface SessionFoldState {
  shown: SessionInfo[]
  hiddenCount: number
  isExpanded: boolean
  foldable: boolean
}

function resolveSessionFold(
  ordered: SessionInfo[],
  cap: SessionListCap | undefined,
  searching: boolean,
  keep: (row: SessionInfo) => boolean,
  isUnread: (row: SessionInfo) => boolean,
  now: number
): SessionFoldState {
  if (!cap || searching) {
    return { foldable: false, hiddenCount: 0, isExpanded: false, shown: ordered }
  }

  const softKeep = (row: SessionInfo) =>
    (row.unread === true || isUnread(row)) && liftsFoldedUnread(row.last_active || row.started_at, now)
  const extra = cap.extra ?? 0
  const folded = capAgentChats(ordered, cap.limit + extra, keep, {
    maxSoftKeep: MAX_FOLDED_UNREAD_KEEP,
    softKeep
  })
  const baseFolded = capAgentChats(ordered, cap.limit, keep, {
    maxSoftKeep: MAX_FOLDED_UNREAD_KEEP,
    softKeep
  })
  const shown = cap.showAll ? ordered : folded
  const hiddenCount = Math.max(0, ordered.length - shown.length)
  const isExpanded = cap.showAll || extra > 0
  const foldable = hiddenCount > 0 || (isExpanded && baseFolded.length < ordered.length)

  return { foldable, hiddenCount, isExpanded, shown }
}

function SessionFoldBar({
  cap,
  fold,
  onCollapse
}: {
  cap: SessionListCap
  fold: SessionFoldState
  onCollapse: () => void
}) {
  const { t } = useI18n()

  return (
    <div
      className="portal-session-more-row"
      data-expanded={fold.isExpanded ? 'true' : undefined}
      data-slot="portal-session-more-row"
    >
      {fold.hiddenCount > 0 && (
        <RowButton
          aria-expanded={fold.isExpanded}
          className="portal-session-more"
          onClick={cap.onShowMore ?? cap.onToggle}
        >
          {t.simplifiedAgents.showMoreChats}
        </RowButton>
      )}
      {fold.isExpanded && (
        <RowButton
          aria-expanded={true}
          className="portal-session-more portal-session-less"
          onClick={event => {
            const group = event.currentTarget.closest('[data-slot="agent-group"]')
            onCollapse()
            ;(cap.onShowLess ?? cap.onToggle)()
            requestAnimationFrame(() => group?.scrollIntoView?.({ block: 'nearest' }))
          }}
        >
          {t.simplifiedAgents.showFewerChats}
        </RowButton>
      )}
    </div>
  )
}

interface SimplifiedSessionListProps {
  cap?: SessionListCap
  searching?: boolean
  showAgent?: boolean
  /** With `showAgent`: a row's profile label with its machine, when the agents span several. */
  agentLabel?: (row: SessionInfo) => null | string
  sessions: SessionInfo[]
  activeSessionId: string | null
  pinnedIds: ReadonlySet<string>
  pinPending?: (row: SessionInfo) => boolean
  ambiguousIds: ReadonlySet<string>
  onResumeSession: (id: string, row?: SessionInfo) => void
  onDeleteSession: (id: string, session?: SessionInfo) => void
  onArchiveSession: (id: string, session?: SessionInfo) => void
  onBranchSession: (id: string, profile?: string, session?: SessionInfo) => void
  onUpdate: (row: SessionInfo, field: 'pinned' | 'unread', value: boolean) => void
  /** Makes the rows draggable: called with every row of the list in its new order. */
  onReorder?: (rows: SessionInfo[]) => void
}

type ListSurface = 'search' | 'pinned' | 'agent'

const OPEN_METRIC = {
  search: 'ia.session.opened_search',
  pinned: 'ia.session.opened_pinned',
  agent: 'ia.session.opened_agent'
} as const

const PIN_METRIC = {
  search: 'ia.pin.search_request',
  pinned: 'ia.pin.pinned_request',
  agent: 'ia.pin.agent_request'
} as const

/** Live status marks the row. Every row leads with a dot, quiet when settled (notif 16292:15533,
 *  16292:15604), so the titles of a list share one inset. */
function SessionRowMark({ row, state }: { row: SessionInfo; state: SessionDotState }) {
  // A settled row leads with the session's resolved color — the user's override
  // or the inherited project color, the same resolution classic's
  // `SessionStatusDot` makes — so picking a color is visible here too (HADESK-73).
  // Subscribed to every store the resolver reads, and re-resolved on each
  // notification: a color set from the row menu (or a project color landing
  // later) repaints the mark in place. Reading it through `sessionColorFor` from
  // a subscription that only watched the map would go stale for a row the map
  // misses. With no color the CSS ink stands, keeping the shared row inset.
  const color = useStoresSelector(
    [$sessionColorById, $projects, $projectOwnerBySessionId, $sessionColorOverrides],
    () => sessionColorFor(row)
  )

  return <PortalRowMark color={color} slot="session-status" state={state} />
}

function formatRowAge(
  row: SessionInfo,
  now: number,
  t: Translations
): { absolute: string; age: string; iso: string } {
  const timestamp = new Date((row.last_active || row.started_at) * 1000)
  const { unit, value } = coarseElapsed(now - timestamp.getTime())
  const units = { day: t.sidebar.row.ageDay, hour: t.sidebar.row.ageHour, minute: t.sidebar.row.ageMin }
  const age = unit === 'second' ? t.sidebar.row.ageNow : `${value}${units[unit]}`

  return { absolute: formatMessageTimestamp(timestamp, t.assistant.thread), age, iso: timestamp.toISOString() }
}

interface SessionRowTrailingMetaProps {
  activeSubagents: number
  dotState: SessionDotState
  mode: InterfaceMode
  now: number
  onTransitionStart: (revealAtMs: number) => void
  pinned: boolean
  row: SessionInfo
  showAgent?: boolean
  agentLabel?: (row: SessionInfo) => null | string
}

function SessionRowTrailingMeta({
  activeSubagents,
  agentLabel,
  dotState,
  mode,
  now,
  onTransitionStart,
  pinned,
  row,
  showAgent
}: SessionRowTrailingMetaProps) {
  const { t } = useI18n()
  const { absolute, age, iso } = formatRowAge(row, now, t)
  const live = hasLiveTurn(dotState)
  const segments = buildRowStatusSegments(dotState, activeSubagents, mode, age, t.sidebar.row)
  const profile = showAgent && !live ? agentLabel?.(row) || defaultAgentDisplayName(row.profile || 'default') : null
  const label = (
    <PortalTypeLabel
      align="end"
      live={live}
      onTransitionStart={onTransitionStart}
      segments={segments}
      slotKey={`row:${sessionRowKey(row)}`}
    />
  )

  return (
    <span className="portal-session-meta" data-slot="session-meta">
      {profile && (
        <>
          <span
            aria-label={`${t.simplifiedAgents.agents}: ${profile}`}
            className="portal-session-meta-agent"
            title={profile}
          >
            {profile}
          </span>
          <span aria-hidden="true" className="portal-session-meta-sep">
            ·
          </span>
        </>
      )}
      {!showAgent && pinned && <span aria-label={t.sidebar.pinned} className="sr-only" role="img" />}
      {live ? (
        label
      ) : (
        <time aria-label={`${age}, ${absolute}`} dateTime={iso} title={absolute}>
          {label}
        </time>
      )}
    </span>
  )
}

interface SessionRowProps extends Omit<
  SimplifiedSessionListProps,
  'sessions' | 'activeSessionId' | 'cap' | 'onReorder'
> {
  row: SessionInfo
  selected: boolean
  surface: ListSurface
  now: number
  /** TUI-style stem (`├─ ` / `└─ `) of a row nested under its fork parent. */
  branchStem?: string
  /** Drag bindings and the keyboard move, when the list can be reordered. */
  sortable?: ReturnType<typeof useSortableBindings>
  onMove?: (step: -1 | 1) => void
}

const MOVE_STEP: Record<string, -1 | 1> = { ArrowUp: -1, ArrowDown: 1 }

/** A row of a list the user can arrange: dragged by the row itself, or moved with Alt+Up/Down. */
function SortableSessionRow(props: SessionRowProps) {
  return <SessionRow {...props} sortable={useSortableBindings(sessionRowKey(props.row))} />
}

/**
 * Esc, for a row that is the handle of two drags at once (HADESK-167).
 *
 * The shared session drag takes Esc with a window CAPTURE listener registered on this same press:
 * it runs first and stops the key, so dnd-kit — which cancels its drag from a listener on the
 * document — never hears it. The row would stay lifted until release, and the release would still
 * move it (HADESK-58). Registered ahead of the session, on the same capture phase so the session's
 * own abort still runs after this one, and handed to the document alone: it does not bubble on to
 * the window, where the app's own Escape layers listen.
 */
function handEscapeToListDrag() {
  const forward = (event: globalThis.KeyboardEvent) => {
    if (event.key !== 'Escape') {
      return
    }

    // Drop every listener BEFORE forwarding: otherwise the synthetic Escape below would be caught
    // by this very window-capture listener and recurse forever.
    off()
    // Deferred a microtask so the session drag's own window-capture abort (registered on this same
    // press, ahead of this listener) finishes and removes itself first — a synchronous dispatch
    // would still be swallowed by that capture listener and never reach dnd-kit on the document.
    queueMicrotask(() => {
      document.dispatchEvent(new globalThis.KeyboardEvent('keydown', { code: 'Escape', key: 'Escape' }))
    })
  }

  const off = () => {
    window.removeEventListener('keydown', forward, true)
    window.removeEventListener('pointerup', off, true)
    window.removeEventListener('pointercancel', off, true)
    window.removeEventListener('blur', off)
  }

  window.addEventListener('keydown', forward, true)
  window.addEventListener('pointerup', off, true)
  window.addEventListener('pointercancel', off, true)
  // The window losing focus (a dialog, another app) ends the press: without this the listeners
  // outlive the gesture and a later Escape/pointerup would still fire them.
  window.addEventListener('blur', off, { once: true })
}

function SessionRow({ row, selected, surface, now, branchStem, sortable, onMove, ...props }: SessionRowProps) {
  const { t } = useI18n()
  const navigate = useStableNavigate()
  const rowRef = useRef<HTMLDivElement | null>(null)
  const title = sessionTitle(row)
  const dotState = useStoreSelector($sessionDotStateById, states => states[row.id] ?? 'idle')
  const activeSubagents = useStoreSelector($sessionSubagentSummaryById, map => map[row.id]?.activeCount ?? 0)
  const mode = useStore($interfaceMode)
  const popoverOpenHere = useStoreSelector($subagentPopoverTarget, target => target?.sessionId === row.id)
  const { onTransitionStart, revealing, titleRef, titleStyle } = useTitleRevealMask()
  const liveTurn = hasLiveTurn(dotState)
  const popoverEligible = isSubagentPopoverEligible(dotState, activeSubagents)
  const popoverId = subagentPopoverIdFor(row.id)
  const stateLabel =
    rowRunningStatusText(dotState, activeSubagents, mode, t.sidebar.row) ?? sessionDotLabel(dotState, t.sidebar.row)
  const rowAccessibleName = stateLabel ? `${title}, ${stateLabel}` : title

  // The row element can be replaced while this row stays mounted (a twin drops its context-menu
  // wrapper), so the release follows the element, not the component.
  const attachRow = useCallback((rowEl: HTMLDivElement | null) => {
    rowRef.current = rowEl

    return () => {
      rowRef.current = null

      if (rowEl) {
        releaseSubagentPopoverAnchor(rowEl)
      }
    }
  }, [])

  const pinned = props.pinnedIds.has(sessionRowKey(row))
  const ambiguous = props.ambiguousIds.has(row.id)
  // Carried into a pane a chat opens there (split · stack · link), as it does from classic. A row
  // whose id is live in two profiles has no single owner to open: its menu stands down too.
  const carryable = !ambiguous && Boolean(row.id)

  const actions = {
    archived: Boolean(row.archived),
    onArchive: () => props.onArchiveSession(row.id, row),
    onBranch: () => props.onBranchSession(row.id, row.profile, row),
    onDelete: () => props.onDeleteSession(row.id, row),
    onPin: props.pinPending?.(row)
      ? undefined
      : () => {
          recordIaAction(PIN_METRIC[surface], 'menu')
          props.onUpdate(row, 'pinned', !pinned)
        },
    onToggleUnread: () => props.onUpdate(row, 'unread', row.unread !== true),
    ownerRoute: sessionOwnerRouteFromRow(row),
    pinned,
    profile: row.profile,
    sessionId: row.id,
    title,
    unread: row.unread === true
  }

  // The row is the click target (a modified click opens a tab or window), its title the one
  // focusable button, as in the classic sidebar: plugin decorations (`sessionRow.*`) sit in the row
  // beside that button, never inside it, so an interactive one stays a control of its own.
  // Both wear aria-current: the row for the selection rule, the button so Tab announces the page.
  const titleSpan = (
    <span
      className={revealing ? 'portal-session-title portal-title-reveal' : 'portal-session-title'}
      data-slot="session-title"
      ref={titleRef}
      style={titleStyle}
    >
      {title}
    </span>
  )

  const button = (
    <div
      aria-current={selected ? 'page' : undefined}
      className="portal-session-row"
      data-branch={branchStem ? '' : undefined}
      data-working={liveTurn ? 'true' : undefined}
      onClick={event => {
        recordIaAction(OPEN_METRIC[surface])

        if (surface === 'search') {
          recordIaAction('ia.search.selected')
        }

        if (event.metaKey || event.ctrlKey) {
          openSession(row.id, navigate, event.shiftKey ? 'window' : 'tab', {
            workspaceMode: 'sessions',
            ownerRoute: sessionOwnerRouteFromRow(row)
          })
        } else if (canOpenSessionOwner(row.id, sessionOwnerRouteFromRow(row))) {
          props.onResumeSession(row.id, row)
        }
      }}
      // Alt+Up/Down moves the row a place, the keyboard's way to the order a drag makes.
      onKeyDown={
        onMove &&
        ((event: KeyboardEvent<HTMLElement>) => {
          const step = MOVE_STEP[event.key]

          if (step && event.altKey) {
            event.preventDefault()
            event.stopPropagation()
            onMove(step)
          }
        })
      }
      onMouseEnter={event => {
        noteSubagentPopoverPointer(event.currentTarget)

        if (popoverEligible) {
          scheduleSubagentPopoverOpen({ anchorEl: event.currentTarget, popoverId, sessionId: row.id }, false)
        }
      }}
      onMouseLeave={event => {
        noteSubagentPopoverPointer(null)

        if (popoverEligible) {
          scheduleSubagentPopoverHide()
        }
      }}
      // The row is the drag handle for both gestures at once, as the classic row is
      // (session-row.tsx): the list's own reorder (dnd-kit), and the shared session drag that
      // carries a chat into a pane — or, the other way, lands it back in a list as a pin · unpin.
      // Each declines where the other commits, so no timing rule arbitrates them. A press that
      // started in the row's menu or a dialog is not a grab, and a finger scrolls the list.
      onPointerDown={event => {
        // Primary button only: a right/middle click never arms either drag, so neither the shared
        // session drag nor the Esc forwarder can be left listening.
        if (event.button !== 0 || !shellOwnsPress(event) || event.pointerType === 'touch') {
          return
        }

        // The ⋯ cluster keeps its own press, as the classic row's does (session-row.tsx).
        if (carryable && !(event.target as HTMLElement).closest('.portal-row-action')) {
          // Esc belongs to both drags: hand it to the list's before the session takes it.
          if (sortable) {
            handEscapeToListDrag()
          }

          startSessionDrag(
            {
              id: row.id,
              ownerRoute: sessionOwnerRouteFromRow(row),
              profile: row.profile || 'default',
              title
            },
            event,
            {
              // Pin · unpin belong to the list's own drag here: it commits them through the
              // sidebar's owner-qualified write (the outside drops below), and a second resolver on
              // this press would resolve one drop twice.
              pins: false
            }
          )
        }

        sortable?.dragHandleProps.onPointerDown?.(event)
      }}
      ref={attachRow}
    >
      {branchStem && (
        <span aria-hidden className="portal-session-stem" data-slot="session-branch-stem">
          {branchStem}
        </span>
      )}
      <SessionRowMark row={row} state={dotState} />
      {/* Wrappers with no box: a row no plugin decorates (or one it declines) keeps its geometry. */}
      <span className="contents" data-slot="session-row-leading">
        <SessionRowSlot area={SESSION_ROW_AREAS.leading} sessionId={sessionPinId(row)} />
      </span>
      <RowButton
        aria-current={selected ? 'page' : undefined}
        aria-describedby={popoverOpenHere ? popoverId : undefined}
        aria-label={rowAccessibleName}
        className="portal-session-open"
        onBlur={() => {
          if (popoverOpenHere) {
            scheduleSubagentPopoverHide()
          }
        }}
        onFocus={() => {
          if (popoverEligible && rowRef.current) {
            scheduleSubagentPopoverOpen({ anchorEl: rowRef.current, popoverId, sessionId: row.id }, true)
          }
        }}
      >
        {popoverEligible ? titleSpan : <OverflowTip label={title}>{titleSpan}</OverflowTip>}
      </RowButton>
      <span className="contents" data-slot="session-row-trailing">
        <SessionRowSlot area={SESSION_ROW_AREAS.trailing} sessionId={sessionPinId(row)} />
      </span>
      <SessionRowTrailingMeta
        activeSubagents={activeSubagents}
        agentLabel={props.agentLabel}
        dotState={dotState}
        mode={mode}
        now={now}
        onTransitionStart={onTransitionStart}
        pinned={pinned}
        row={row}
        showAgent={props.showAgent}
      />
    </div>
  )

  const item = (
    <div
      className="portal-session-item"
      data-actions={ambiguous ? undefined : ''}
      data-dragging={sortable?.dragging || undefined}
      data-session-key={sessionRowKey(row)}
      ref={sortable?.ref}
      style={sortable?.style}
    >
      {button}
      {!ambiguous && (
        <Tooltip>
          <SessionActionsMenu {...actions}>
            <TooltipTrigger asChild>
              <Button
                aria-label={`${t.sidebar.row.sessionActions}: ${title}`}
                className="portal-row-action"
                size="icon-xs"
                variant="ghost"
              >
                <MoreHorizontal aria-hidden />
              </Button>
            </TooltipTrigger>
          </SessionActionsMenu>
          <TooltipContent>{t.sidebar.row.sessionActions}</TooltipContent>
        </Tooltip>
      )}
    </div>
  )

  // shortcut: legacy actions accept bare IDs; restore menus for twins when those actions accept owners.
  return ambiguous ? item : <SessionContextMenu {...actions}>{item}</SessionContextMenu>
}

function useFocusedOwner(activeSessionId: string | null) {
  const activeScope = useStore($apiRequestScope)
  const activeProfile = useStore($activeGatewayProfile)
  const focusedIsTile = useStore($focusedSessionIsTile)
  const tiles = useStore($sessionTiles)
  const activeRuntime = useStore($activeSessionId)
  const focusedTile = focusedIsTile ? tiles.find(tile => tile.storedSessionId === activeSessionId) : undefined

  const owner =
    focusedTile?.ownerRoute ??
    runtimeSessionOwner(focusedIsTile ? focusedTile?.runtimeId : activeRuntime) ??
    knownSessionOwner(ownerLookupSessionRows(), activeSessionId)

  const profile = (typeof owner === 'string' ? owner : owner?.profile) || activeProfile
  const connection = owner && typeof owner === 'object' ? owner.connectionId : activeScope.connectionId

  return (row: SessionInfo) =>
    row.id === activeSessionId &&
    (row.profile || 'default') === profile &&
    (row.connection_id || activeScope.connectionId) === connection
}

/** Live age labels refresh each minute while the list shows them. */
function useMinuteClock(enabled: boolean) {
  const [now, setNow] = useState(Date.now)

  useEffect(() => {
    if (!enabled) {
      return
    }

    const timer = window.setInterval(() => setNow(Date.now()), 60_000)

    return () => window.clearInterval(timer)
  }, [enabled])

  return now
}

/** A flat v2 list: owner-qualified keys, live status marks and the desktop's row menu. */
export function SimplifiedSessionList({
  cap,
  sessions,
  activeSessionId,
  onReorder,
  ...props
}: SimplifiedSessionListProps) {
  const { t } = useI18n()
  const sensors = useSensors(useSensor(PointerSensor, { activationConstraint: { distance: 6 } }))
  const isSelected = useFocusedOwner(activeSessionId)
  const dots = useStore($sessionDotStateById)
  const now = useMinuteClock(true)
  const surface: ListSurface = props.searching ? 'search' : props.showAgent ? 'pinned' : 'agent'
  const isPinned = (row: SessionInfo) => props.pinnedIds.has(sessionRowKey(row))

  // Chats opened from past the fold, most recent first: they stay put after the user moves on
  // instead of vanishing behind Show more the moment another chat is selected. `held` is the
  // selection Show less set aside: it is not remembered again until the user leaves it.
  const [visited, setVisited] = useState<{ held: readonly string[]; keys: readonly string[] }>({
    held: [],
    keys: []
  })

  // A search lists pinned matches first, then the rest. They are a partition of their own: a row
  // moves only among its partition, so no drag or Alt+arrow can land somewhere the pinned-first
  // order undoes. (A resting agent list holds no pinned chats — the Pinned section owns them — so
  // its first partition is empty and every row can still be dragged onto Pinned.)
  const partition = (rows: SessionInfo[]) =>
    props.showAgent ? [rows] : [rows.filter(isPinned), rows.filter(row => !isPinned(row))]

  const parts = partition(sessions)
  const ordered = parts.flat()
  // Forks and delegate runs nest under their parent within a partition, as in the classic sidebar.
  // The cap, the drag and Alt+arrow work on top-level rows; a nested row rides with its parent.
  const groups = parts.map(groupSessionBranches)

  const topRows = groups.flat().map(group => group.row)

  // A search lists every match; otherwise the cap keeps the selected chats and chats with a live
  // turn unconditionally, and bounds extra unread rows (backend or client dot) so unread bursts
  // never swallow sibling agents.
  const foldAt = cap && !cap.showAll && !props.searching ? cap.limit + (cap.extra ?? 0) : null
  // A nested child is opened through its top-level parent: the group is what the cap keeps.
  const opened = groups
    .flat()
    .filter(group => isSelected(group.row) || group.children.some(child => isSelected(child.session)))
    .map(group => sessionRowKey(group.row))

  if (foldAt !== null) {
    const indexOf = new Map(topRows.map((row, index) => [sessionRowKey(row), index]))
    // A key leaves once its chat is gone or back inside the visible window.
    const pastFold = (key: string) => (indexOf.get(key) ?? -1) >= foldAt
    const held = visited.held.filter(key => opened.includes(key))

    const keys = [...new Set([...opened.filter(key => !held.includes(key)), ...visited.keys])]
      .filter(pastFold)
      .slice(0, MAX_FOLDED_VISITED_KEEP)

    if (keys.join('\n') !== visited.keys.join('\n') || held.join('\n') !== visited.held.join('\n')) {
      setVisited({ held, keys })
    }
  }

  const keep = (row: SessionInfo) =>
    isSelected(row) || hasLiveTurn(dots[row.id] ?? 'idle') || visited.keys.includes(sessionRowKey(row))

  // A parent stays past the cap while any row nested under it would (selected, mid-turn, or held).
  const keepGroup = new Map(
    groups.flat().map(group => [group.row, keep(group.row) || group.children.some(child => keep(child.session))])
  )

  const fold = resolveSessionFold(
    topRows,
    cap,
    Boolean(props.searching),
    row => keepGroup.get(row) ?? keep(row),
    row => (dots[row.id] ?? 'idle') === 'unread',
    now
  )

  const shown = new Set(fold.shown)
  const reorder = props.searching ? undefined : onReorder

  // Rows past the cap and in the other partition keep their places: only the moved ones trade slots.
  const byKey = new Map(ordered.map(row => [sessionRowKey(row), row]))

  const commit = (keys: string[]) => {
    reorder?.(
      mergeVisibleReorder(
        ordered.map(row => sessionRowKey(row)),
        keys
      ).map(key => byKey.get(key)!)
    )
  }

  const move = (keys: string[], index: number, step: -1 | 1, target: HTMLElement) => {
    const to = index + step

    if (to < 0 || to >= keys.length) {
      return
    }

    commit(arrayMove(keys, index, to))
    // The moved row keeps the focus it was moved with.
    requestAnimationFrame(() => target.focus())
  }

  // A row the list's own drag can carry out of its list: one with a menu to pin · unpin by hand —
  // a row that is ambiguous, or mid-write, keeps its place.
  const droppable = (key: string) => {
    const row = byKey.get(key)

    return Boolean(row && !props.ambiguousIds.has(row.id) && !props.pinPending?.(row))
  }

  // Let go over Pinned, a chat is pinned: the row menu's Pin, by hand.
  // ponytail: the row is clipped by its list as it leaves it, so the ring on Pinned is the only
  // feedback up there; dnd-kit's DragOverlay if the row should be seen all the way.
  const pinDrop: OutsideDrop = {
    accepts: droppable,
    onDrop: key => props.onUpdate(byKey.get(key)!, 'pinned', true),
    target: () => queryVisible<HTMLElement>(PIN_DROP_SELECTOR)
  }

  // And let go anywhere but Pinned, a pinned chat is unpinned — the row menu's Unpin, by hand.
  // The pinned list is the only one that offers it: a chat dragged out of it has nothing to pin.
  const unpinDrop: OutsideDrop = {
    accepts: droppable,
    onDrop: key => props.onUpdate(byKey.get(key)!, 'pinned', false),
    target: () => queryVisible<HTMLElement>(UNPIN_DROP_SELECTOR)
  }

  const lists = groups.map((partGroups, part) => {
    const visible = partGroups.filter(group => shown.has(group.row))
    const rows = visible.map(group => group.row)
    const keys = rows.map(row => sessionRowKey(row))
    // The unpinned chats of an agent's list can also be carried onto Pinned, even a lone one; and
    // a pinned chat can be carried back out of Pinned, so a lone pinned one is draggable too.
    const pinnable = reorder && !props.showAgent && part === 1
    const unpinnable = reorder && props.showAgent && rows.length > 0
    const sortable = reorder && (rows.length > 1 || pinnable || unpinnable)
    const Row = sortable ? SortableSessionRow : SessionRow
    // Which way this list carries a chat out of it — onto Pinned, or out of it: one or the other.
    const outside = unpinnable ? unpinDrop : pinnable ? pinDrop : undefined

    const list = visible.flatMap(({ children, row }, index) => [
      <Row
        {...props}
        key={keys[index]}
        now={now}
        onMove={sortable ? step => move(keys, index, step, document.activeElement as HTMLElement) : undefined}
        row={row}
        selected={isSelected(row)}
        surface={surface}
      />,
      // Nested rows are not reorderable on their own: their place is under their parent.
      ...children.map(child => (
        <SessionRow
          {...props}
          branchStem={child.branchStem}
          key={sessionRowKey(child.session)}
          now={now}
          row={child.session}
          selected={isSelected(child.session)}
          surface={surface}
        />
      ))
    ])

    // Each partition owns its drag context, so a drag cannot cross into the other.
    return (
      <Fragment key={part}>
        {sortable ? (
          <ReorderableList ids={keys} onReorder={commit} outside={outside} sensors={sensors}>
            {list}
          </ReorderableList>
        ) : (
          list
        )}
      </Fragment>
    )
  })

  return (
    <div className="portal-session-list">
      {lists}
      {fold.foldable && cap && (
        <SessionFoldBar cap={cap} fold={fold} onCollapse={() => setVisited({ held: opened, keys: [] })} />
      )}
    </div>
  )
}
