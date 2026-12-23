import { PointerSensor, useSensor, useSensors } from '@dnd-kit/core'
import { arrayMove } from '@dnd-kit/sortable'
import { useStore } from '@nanostores/react'
import {
  Fragment,
  type HTMLAttributes,
  type KeyboardEvent,
  memo,
  type MouseEvent,
  type PointerEvent,
  useCallback,
  useEffect,
  useRef,
  useState
} from 'react'

import { $apiRequestScope } from '@/api/client'
import { sessionDotLabel } from '@/app/chat/session-status-dot'
import { PlatformSourceGlyph } from '@/app/messaging/platform-icon'
import { openSession, type OpenSessionNavigate } from '@/app/open-session'
import { useStableNavigate } from '@/app/stable-navigate'
import { formatMessageTimestamp } from '@/components/assistant-ui/thread/timestamp'
import { queryVisible } from '@/components/pane-shell/pane-visibility'
import { ActionsContextMenu, ActionsMenu, type MenuKit, renderActionItem } from '@/components/ui/actions-menu'
import { Button } from '@/components/ui/button'
import { RowButton } from '@/components/ui/row-button'
import {
  isKeyboardFocusVisible,
  OverflowTip,
  Tip,
  Tooltip,
  TooltipContent,
  TooltipTrigger
} from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { type Translations, useI18n } from '@/i18n'
import { sessionTitle } from '@/lib/chat-runtime'
import { displayPath } from '@/lib/display-path'
import { CornerDownRight, MoreHorizontal } from '@/lib/icons'
import { SESSION_ROW_AREAS } from '@/lib/session-row-slots'
import { messagingSessionSource, sessionSourceLabel } from '@/lib/session-source'
import { coarseElapsed } from '@/lib/time'
import { useStoreSelector, useStoresSelector } from '@/lib/use-session-slice'
import { recordIaAction } from '@/store/ia-metrics'
import { $interfaceMode, type InterfaceMode } from '@/store/interface-mode'
import { $activeGatewayProfile, defaultAgentDisplayName } from '@/store/profile'
import { $projectOwnerBySessionId, $projects } from '@/store/projects'
import { $activeSessionId, $freshDraftReady, $messages, knownSessionOwner, ownerLookupSessionRows, sessionMatchesStoredId, sessionPinId } from '@/store/session'
import { $sessionColorById, $sessionColorOverrides, sessionColorFor } from '@/store/session-color'
import { $sessionDotStateById, hasLiveTurn, type SessionDotState } from '@/store/session-dot-state'
import { $focusedSessionIsTile, $focusedTreePaneId } from '@/store/session-focus'
import { canOpenSessionOwner } from '@/store/session-owner-open'
import { sessionOwnerRouteFromRow } from '@/store/session-request-router'
import { $sessionTiles, runtimeSessionOwner } from '@/store/session-states'
import { $sessionSubagentSummaryById } from '@/store/session-subagent-summary'
import { $unreadWriteGuard, guardedUnread } from '@/store/session-unread-remote'
import { recordMessagingSourceTooltipShown } from '@/store/sidebar-messaging'

import { PIN_DROP_SELECTOR, startSessionDrag, UNPIN_DROP_SELECTOR } from '../session-drag'

import { mergeVisibleReorder } from './order'
import {
  capAgentChats,
  liftsFoldedUnread,
  MAX_FOLDED_UNREAD_KEEP,
  MAX_FOLDED_VISITED_KEEP
} from './portal/agent-chat-cap'
import { type PortalBranchCopy, usePortalBranchCopy } from './portal/portal-branch-copy'
import {
  branchDisplayTitle,
  firstNewUserMessageText,
  groupPortalBranches,
  type PortalBranchCluster,
  visibleBranchesForCluster
} from './portal/portal-branch-groups'
import { PortalRowMark } from './portal/portal-live-mark'
import type { PortalWorktreeTag, PortalWorktreeTags } from './portal/portal-project-worktree-tags'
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
import { deleteProvisionalChat, NEW_SESSION_DRAFT_ID } from './provisional-chats'
import { type OutsideDrop, ReorderableList, shellOwnsPress, useSortableBindings } from './reorderable-list'
import { SessionActionsMenu, SessionContextMenu } from './session-actions-menu'
import { resolveSessionRowClick } from './session-row-gesture'
import { SessionRowSlot } from './session-row-slots'
import { sessionRowKey } from './simplified-session-identity'
import { WINDOW_ROWS_AT, WindowedRows } from './windowed-rows'

/** An agent card's cap: its most recent chats, stepped "Show more" (+10) and paired "Show less". */
export interface SessionListCap {
  limit: number
  showAll: boolean
  onToggle: () => void
  /** Additional chats currently revealed above `limit` (stepped Show more mode). */
  extra?: number
  onShowMore?: () => void
  onShowLess?: () => void
  /** Older chats the backend has not sent yet: the agent pages them in once its loaded ones are all
   *  shown, so paging lives inside the expanded agent that owns it (HADESK-268). */
  loadMore?: { loading: boolean; onLoad: () => void }
}
interface SessionFoldState {
  shown: PortalBranchCluster[]
  hiddenCount: number
  isExpanded: boolean
  /** Show less is offered only when folding back would hide a chat: a page that brought in no
   *  more of this list leaves it expanded with nothing to fold. */
  collapsible: boolean
  foldable: boolean
}

function clusterRows(cluster: PortalBranchCluster): SessionInfo[] {
  return cluster.branches.length ? [cluster.parent, ...cluster.branches] : [cluster.parent]
}

function isProvisionalCluster(cluster: PortalBranchCluster): boolean {
  return Boolean(cluster.parent.provisional)
}

function storedClusterIndices(clusters: readonly PortalBranchCluster[]): Map<string, number> {
  const indexOf = new Map<string, number>()
  let storedIndex = 0

  for (const cluster of clusters) {
    if (!isProvisionalCluster(cluster)) {
      indexOf.set(sessionRowKey(cluster.parent), storedIndex)
      storedIndex += 1
    }
  }

  return indexOf
}

function resolveSessionFold(
  ordered: PortalBranchCluster[],
  cap: SessionListCap | undefined,
  searching: boolean,
  keep: (row: SessionInfo) => boolean,
  isUnread: (row: SessionInfo) => boolean,
  now: number
): SessionFoldState {
  if (!cap || searching) {
    return { collapsible: false, foldable: false, hiddenCount: 0, isExpanded: false, shown: ordered }
  }

  const keepCluster = (cluster: PortalBranchCluster) => clusterRows(cluster).some(keep)
  const softKeepCluster = (cluster: PortalBranchCluster) =>
    clusterRows(cluster).some(
      row => (row.unread === true || isUnread(row)) && liftsFoldedUnread(row.last_active || row.started_at, now)
    )
  const extra = cap.extra ?? 0
  const folded = capAgentChats(ordered, cap.limit + extra, keepCluster, {
    maxSoftKeep: MAX_FOLDED_UNREAD_KEEP,
    softKeep: softKeepCluster,
    uncounted: isProvisionalCluster
  })
  const baseFolded = capAgentChats(ordered, cap.limit, keepCluster, {
    maxSoftKeep: MAX_FOLDED_UNREAD_KEEP,
    softKeep: softKeepCluster,
    uncounted: isProvisionalCluster
  })
  const shown = cap.showAll ? ordered : folded
  const hiddenCount = Math.max(0, ordered.length - shown.length)
  const isExpanded = cap.showAll || extra > 0
  const collapsible = isExpanded && baseFolded.length < ordered.length
  const foldable = hiddenCount > 0 || Boolean(cap.loadMore) || collapsible

  return { collapsible, foldable, hiddenCount, isExpanded, shown }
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
  // An expanded list whose older chats are still behind the fold pages and steps together:
  // Load more must not wait for Show more to reveal every loaded chat first (HADESK-837).
  const paged = fold.isExpanded && fold.hiddenCount > 0 && cap.loadMore

  return (
    <div
      className="portal-session-more-row"
      data-expanded={fold.isExpanded ? 'true' : undefined}
      data-paged={paged ? 'true' : undefined}
      data-slot="portal-session-more-row"
    >
      {fold.hiddenCount > 0 ? (
        <RowButton
          aria-expanded={fold.isExpanded}
          className="portal-session-more"
          onClick={cap.onShowMore ?? cap.onToggle}
        >
          {/* A floor when the backend still holds older chats: the count says how many the list
              already folds, not how many exist, and the plus keeps that honest. */}
          {`${t.simplifiedAgents.showMoreChats} (${fold.hiddenCount}${cap.loadMore ? '+' : ''})`}
        </RowButton>
      ) : (
        cap.loadMore && (
          <RowButton
            aria-busy={cap.loadMore.loading || undefined}
            className="portal-session-more"
            data-load-more=""
            disabled={cap.loadMore.loading}
            onClick={cap.loadMore.onLoad}
          >
            {cap.loadMore.loading ? t.sidebar.loading : t.sidebar.loadMore}
          </RowButton>
        )
      )}
      {fold.isExpanded && fold.hiddenCount > 0 && cap.loadMore && (
        <RowButton
          aria-busy={cap.loadMore.loading || undefined}
          className="portal-session-more portal-session-load"
          data-load-more=""
          disabled={cap.loadMore.loading}
          onClick={cap.loadMore.onLoad}
        >
          {cap.loadMore.loading ? t.sidebar.loading : t.sidebar.loadMore}
        </RowButton>
      )}
      {fold.collapsible && (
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
  /** Per-chat worktree branch tags (HADESK-531); absent unless the project spans 2+ lanes. */
  branchTags?: PortalWorktreeTags
  cap?: SessionListCap
  searching?: boolean
  /** Outside the Archived view, an archived chat a search found is tagged and stepped back
   *  (HADESK-792). The Archived view leaves it unset: every row there is archived. */
  markArchived?: boolean
  /** Full non-archived session list used to recover parent context when only a branch matches search. */
  contextSessions?: readonly SessionInfo[]
  showAgent?: boolean
  /** With `showAgent`: a row's profile label with its machine, when the agents span several. */
  agentLabel?: (row: SessionInfo) => null | string
  /** With `showAgent`: false leaves only the age, giving the title the rest of the row. */
  agentDetails?: boolean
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

function storedRowPinActions(
  pending: boolean | undefined,
  toggle: (via: 'click' | 'menu') => void
): { click?: () => void; menu?: () => void } {
  return pending ? {} : { click: () => toggle('click'), menu: () => toggle('menu') }
}

function storedRowClickMutations(
  ambiguous: boolean,
  onArchive: () => void,
  onPin: (() => void) | undefined
): { onArchive?: () => void; onPin?: () => void } {
  return ambiguous ? {} : { onArchive, onPin }
}

/** Provisional drafts only front their own tab; stored chats keep the classic shortcuts. */
function activateSessionRow(input: {
  event: MouseEvent<HTMLElement>
  navigate: OpenSessionNavigate
  onArchive?: () => void
  onPin?: () => void
  onResumeSession: (id: string, row?: SessionInfo) => void
  row: SessionInfo
  surface: ListSurface
}): void {
  // The window intent already falls back to a tab without a standalone window bridge.
  const action = input.row.provisional ? 'resume' : resolveSessionRowClick(input.event, { canOpenWindow: true })

  if (action === 'pin' || action === 'archive') {
    input.event.preventDefault()
    input.event.stopPropagation()

    if (action === 'pin') {
      input.onPin?.()
    } else {
      input.onArchive?.()
    }

    return
  }

  recordIaAction(OPEN_METRIC[input.surface])

  if (input.surface === 'search') {
    recordIaAction('ia.search.selected')
  }

  if (input.row.provisional) {
    input.onResumeSession(input.row.id, input.row)

    return
  }

  if (action === 'newTab' || action === 'newWindow') {
    openSession(input.row.id, input.navigate, action === 'newWindow' ? 'window' : 'tab', {
      workspaceMode: 'sessions',
      ownerRoute: sessionOwnerRouteFromRow(input.row)
    })
  } else if (canOpenSessionOwner(input.row.id, sessionOwnerRouteFromRow(input.row))) {
    input.onResumeSession(input.row.id, input.row)
  }
}

/** Arm the row's two drags, or decline the press: a right/middle click and a
 *  touch scroll never grab; the ⋯ cluster keeps its own press. Both drags share
 *  one press and decline where the other commits, so no timing rule arbitrates
 *  them. */
function beginRowGesture(input: {
  carryable: boolean
  event: PointerEvent<HTMLDivElement>
  onSessionDrag: () => void
  reorderHandle?: HTMLAttributes<HTMLElement>
}): void {
  if (input.event.button !== 0 || !shellOwnsPress(input.event) || input.event.pointerType === 'touch') {
    return
  }

  // The ⋯ cluster keeps its own press, as the classic row's does (session-row.tsx).
  if (input.carryable && !(input.event.target as HTMLElement).closest('.portal-row-action')) {
    // Esc belongs to both drags: hand it to the list's before the session takes it.
    if (input.reorderHandle) {
      handEscapeToListDrag()
    }

    input.onSessionDrag()
  }

  input.reorderHandle?.onPointerDown?.(input.event)
}

/** Live status marks the row. Every row keeps the mark's slot, empty when settled (HADESK-443),
 *  so the titles of a list share one inset. */
function SessionRowMark({ row, state }: { row: SessionInfo; state: SessionDotState }) {
  // A settled row leads with the session's resolved color — the user's override
  // or the inherited project color, the same resolution classic's
  // `SessionStatusDot` makes — so picking a color is visible here too (HADESK-73).
  // Subscribed to every store the resolver reads, and re-resolved on each
  // notification: a color set from the row menu (or a project color landing
  // later) repaints the mark in place. Reading it through `sessionColorFor` from
  // a subscription that only watched the map would go stale for a row the map
  // misses. With no color the settled mark stays empty, keeping the shared row inset.
  const color = useStoresSelector(
    [$sessionColorById, $projects, $projectOwnerBySessionId, $sessionColorOverrides],
    () => sessionColorFor(row)
  )

  return <PortalRowMark color={color} slot="session-status" state={state} />
}

/** The row's spoken name: title, its parent when it is a branch, worktree branch when tagged,
 *  messaging platform origin, and live status. Kept out of `SessionRow` so the accessible-name
 *  format stays one contract and the row carries no branch for it. */
function sessionRowAccessibleName(
  row: SessionInfo,
  title: string,
  branchParent: SessionInfo | null | undefined,
  branchTag: PortalWorktreeTag | undefined,
  stateLabel: string | undefined,
  t: Translations,
  branchCopy: PortalBranchCopy
): string {
  const messagingSource = messagingSessionSource(row.source)
  const messagingPlatform = messagingSource ? (sessionSourceLabel(messagingSource) ?? messagingSource) : undefined

  return [
    title,
    branchParent ? branchCopy.branchOf(sessionTitle(branchParent)) : undefined,
    branchTag ? t.sidebar.row.branchTag(branchTag.branchLabel) : undefined,
    messagingPlatform,
    stateLabel
  ]
    .filter(Boolean)
    .join(', ')
}

/** An archived chat a search found outside the Archived view (HADESK-792): its spoken and
 *  visible "Archived", and the row attribute that steps its title back. */
function archivedRowMark(row: SessionInfo, mark: boolean | undefined, t: Translations) {
  const label = mark && row.archived ? t.sidebar.filter.archived : undefined

  return {
    attr: label ? ('true' as const) : undefined,
    label,
    spoken: (name: string) => (label ? `${name}, ${label}` : name)
  }
}

/** Visual twin of the accessible name's "Archived", worn like the worktree branch chip. */
function ArchivedRowTag({ label }: { label?: string }) {
  if (!label) {
    return null
  }

  return (
    <span aria-hidden="true" className="portal-session-branch" data-slot="session-archived-tag">
      {label}
    </span>
  )
}

/** The faint corner arrow before a nested branch's title (HADESK-585). Decorative: the row's
 *  accessible name already says "branch of <parent>", and a non-branch row renders nothing. */
function BranchArrow({ branchParent }: { branchParent?: SessionInfo | null }) {
  if (!branchParent) {
    return null
  }

  return (
    <span aria-hidden="true" className="portal-branch-arrow" data-slot="branch-arrow">
      <CornerDownRight aria-hidden="true" height={11} width={10} />
    </span>
  )
}

function formatRowAge(row: SessionInfo, now: number, t: Translations): { absolute: string; age: string; iso: string } {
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
  agentDetails?: boolean
}

function SessionSourceBadge({ source }: { source: string }) {
  const platformLabel = sessionSourceLabel(source) ?? source
  const wasOpenRef = useRef(false)
  const handleOpenChange = useCallback((open: boolean) => {
    if (open && !wasOpenRef.current) {
      recordMessagingSourceTooltipShown()
    }

    wasOpenRef.current = open
  }, [])

  return (
    <Tip label={platformLabel} onOpenChange={handleOpenChange} placement="row" side="top">
      <PlatformSourceGlyph
        aria-label={platformLabel}
        className="portal-session-source-badge"
        data-messaging-source={source}
        data-slot="session-source-badge"
        platformId={source}
        platformName={platformLabel}
        role="img"
        tabIndex={0}
      />
    </Tip>
  )
}

function SessionRowTrailingMeta({
  activeSubagents,
  agentDetails = true,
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
  const profile =
    showAgent && agentDetails && !live ? agentLabel?.(row) || defaultAgentDisplayName(row.profile || 'default') : null
  const messagingSource = messagingSessionSource(row.source)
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
          <OverflowTip label={profile} placement="row">
            <span aria-label={`${t.simplifiedAgents.agents}: ${profile}`} className="portal-session-meta-agent">
              {profile}
            </span>
          </OverflowTip>
          <span aria-hidden="true" className="portal-session-meta-sep">
            ·
          </span>
        </>
      )}
      {!showAgent && pinned && <span aria-label={t.sidebar.pinned} className="sr-only" role="img" />}
      {messagingSource && <SessionSourceBadge source={messagingSource} />}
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
  /** Drag bindings and the keyboard move, when the list can be reordered. */
  sortable?: ReturnType<typeof useSortableBindings>
  onMove?: (row: SessionInfo, step: -1 | 1) => void
  /** Set when rendered as an indented branch row beneath its parent chat. */
  branchParent?: SessionInfo | null
  /** How deep a branch row sits: 1 under the top-level chat, 2 under one of its branches, … */
  branchDepth?: number
  /** True when this parent row was pulled in solely as context for a search-matched branch. */
  searchContextParent?: boolean
}

const MOVE_STEP: Record<string, -1 | 1> = { ArrowUp: -1, ArrowDown: 1 }

/** Deeper branches stop indenting here so their titles stay readable (portal-sidebar.css). */
const MAX_BRANCH_INDENT_DEPTH = 4

const branchDepthAttr = (depth?: number) => (depth ? Math.min(depth, MAX_BRANCH_INDENT_DEPTH) : undefined)

/** Room a chat's … menu needs beside its button: English's ~224px menu, longer locales' labels,
 *  the 6px offset and the viewport's edge, as the machine row's dropdown budgets it. */
const ROW_MENU_ROOM_PX = 320
const ROW_MENU_BESIDE_LTR = { align: 'start', side: 'right' } as const
// Radix's `side` is physical: under dir=rtl the sidebar sits on the window's right edge, so the
// menu opens to the LEFT, into the canvas, instead of across the sidebar.
const ROW_MENU_BESIDE_RTL = { align: 'start', side: 'left' } as const
const ROW_MENU_BELOW = { align: 'end', side: 'bottom' } as const

type RowMenuPlacement = typeof ROW_MENU_BELOW | typeof ROW_MENU_BESIDE_LTR | typeof ROW_MENU_BESIDE_RTL

/** Free room on the canvas side of the trigger, and the placement that opens into it. */
function besidePlacement(trigger: HTMLElement): [room: number, placement: RowMenuPlacement] {
  const rect = trigger.getBoundingClientRect()

  return getComputedStyle(trigger).direction === 'rtl'
    ? [rect.left, ROW_MENU_BESIDE_RTL]
    : [window.innerWidth - rect.right, ROW_MENU_BESIDE_LTR]
}

/** HADESK-467: a chat's … menu opens beside the button, toward the canvas (right in LTR, left in
 *  RTL), top-aligned to it, so it never covers the chats under the row; a window with no room
 *  there keeps the below/end drop. Decided on each open (pointer or keyboard), before the menu
 *  mounts. */
function useRowMenuPlacement() {
  const triggerRef = useRef<HTMLButtonElement | null>(null)
  const [placement, setPlacement] = useState<RowMenuPlacement>(ROW_MENU_BESIDE_LTR)

  const onOpenChange = (next: boolean) => {
    if (next && triggerRef.current) {
      const [room, beside] = besidePlacement(triggerRef.current)
      setPlacement(room >= ROW_MENU_ROOM_PX ? beside : ROW_MENU_BELOW)
    }
  }

  return { onOpenChange, placement, triggerRef }
}

function sameRowAgeBucket(row: SessionInfo, prevNow: number, nextNow: number): boolean {
  if (prevNow === nextNow) {
    return true
  }

  const ts = (row.last_active || row.started_at) * 1000
  const a = coarseElapsed(prevNow - ts)
  const b = coarseElapsed(nextNow - ts)

  return a.unit === b.unit && (a.unit === 'second' || a.value === b.value)
}

const SESSION_ROW_DIRECT_KEYS = [
  'row',
  'selected',
  'surface',
  'sortable',
  'onMove',
  'branchParent',
  'branchDepth',
  'searchContextParent',
  'searching',
  'markArchived',
  'showAgent',
  'agentDetails',
  'onResumeSession',
  'onDeleteSession',
  'onArchiveSession',
  'onBranchSession',
  'onUpdate'
] as const

function sessionRowMetaEqual(prev: SessionRowProps, next: SessionRowProps, row: SessionRowProps['row']): boolean {
  const key = sessionRowKey(row)

  if (
    prev.pinnedIds.has(key) !== next.pinnedIds.has(key) ||
    prev.ambiguousIds.has(row.id) !== next.ambiguousIds.has(row.id) ||
    Boolean(prev.pinPending?.(row)) !== Boolean(next.pinPending?.(row)) ||
    prev.branchTags?.get(row.id) !== next.branchTags?.get(row.id)
  ) {
    return false
  }

  return !(next.showAgent && next.agentDetails !== false && prev.agentLabel?.(row) !== next.agentLabel?.(row))
}

/** Exported for render-boundary unit tests. */
export function sessionRowPropsEqual(prev: SessionRowProps, next: SessionRowProps): boolean {
  if (!SESSION_ROW_DIRECT_KEYS.every(key => prev[key] === next[key])) {
    return false
  }

  if (prev.row.provisional) {
    return true
  }

  const row = next.row

  return sessionRowMetaEqual(prev, next, row) && sameRowAgeBucket(row, prev.now, next.now)
}

/** A row of a list the user can arrange: dragged by the row itself, or moved with Alt+Up/Down. */
const SortableSessionRow = memo(function SortableSessionRow(props: SessionRowProps) {
  return <SessionRow {...props} sortable={useSortableBindings(sessionRowKey(props.row))} />
}, sessionRowPropsEqual)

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

function StoredSessionRow({
  row,
  selected,
  surface,
  now,
  sortable,
  onMove,
  branchParent,
  branchDepth,
  searchContextParent,
  ...props
}: SessionRowProps) {
  const { t } = useI18n()
  const branchCopy = usePortalBranchCopy()
  const navigate = useStableNavigate()
  const rowRef = useRef<HTMLDivElement | null>(null)
  const liveBranchMessage = useStoreSelector($messages, messages =>
    branchParent && selected && !row.first_branch_message ? firstNewUserMessageText(row, messages) : null
  )
  const title = branchParent
    ? branchDisplayTitle(liveBranchMessage ? { ...row, first_branch_message: liveBranchMessage } : row, branchParent)
    : sessionTitle(row)
  // Search and project rows may not be in the loaded slices that feed the global dots.
  const unread = useStoreSelector($unreadWriteGuard, guard => guardedUnread(row, guard.get(row.id)))
  const dotState = useStoreSelector($sessionDotStateById, states => states[row.id] ?? (unread ? 'unread' : 'idle'))
  const activeSubagents = useStoreSelector($sessionSubagentSummaryById, map => map[row.id]?.activeCount ?? 0)
  const mode = useStore($interfaceMode)
  const popoverOpenHere = useStoreSelector($subagentPopoverTarget, target => target?.sessionId === row.id)
  const { onTransitionStart, revealing, titleRef, titleStyle } = useTitleRevealMask()
  const liveTurn = hasLiveTurn(dotState)
  const popoverEligible = isSubagentPopoverEligible(dotState, activeSubagents)
  const popoverId = subagentPopoverIdFor(row.id)
  const stateLabel =
    rowRunningStatusText(dotState, activeSubagents, mode, t.sidebar.row) ?? sessionDotLabel(dotState, t.sidebar.row)
  const branchTag = props.branchTags?.get(row.id)
  const [branchTipOpen, setBranchTipOpen] = useState(false)
  const archived = archivedRowMark(row, props.markArchived, t)
  const spokenName = sessionRowAccessibleName(row, title, branchParent, branchTag, stateLabel, t, branchCopy)
  const rowAccessibleName = archived.spoken(spokenName)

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
  // whose id is live in two owners has no single target a bare-id drop can name, so both its drag
  // and its menus stand down (see the twin guard below). A provisional new-chat row renders
  // `ProvisionalSessionRow` instead: it has no stored chat to drag, pin or label until the first
  // send promotes it, so its menus offer Delete alone.
  const carryable = !ambiguous && Boolean(row.id)
  const menu = useRowMenuPlacement()

  const pin = storedRowPinActions(props.pinPending?.(row), via => {
    recordIaAction(PIN_METRIC[surface], via)
    props.onUpdate(row, 'pinned', !pinned)
  })

  const actions = {
    archived: Boolean(row.archived),
    onArchive: () => props.onArchiveSession(row.id, row),
    onBranch: () => props.onBranchSession(row.id, row.profile, row),
    onDelete: () => props.onDeleteSession(row.id, row),
    onPin: pin.menu,
    onToggleUnread: () => props.onUpdate(row, 'unread', !unread),
    ownerRoute: sessionOwnerRouteFromRow(row),
    pinned,
    profile: row.profile,
    sessionId: row.id,
    title,
    unread
  }

  // The row is the click target for the classic sidebar shortcuts, its title the one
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
      data-archived={archived.attr}
      data-working={liveTurn ? 'true' : undefined}
      onClick={event =>
        activateSessionRow({
          event,
          navigate,
          ...storedRowClickMutations(ambiguous, actions.onArchive, pin.click),
          onResumeSession: props.onResumeSession,
          row,
          surface
        })
      }
      // Alt+Up/Down moves the row a place, the keyboard's way to the order a drag makes.
      onKeyDown={
        onMove &&
        ((event: KeyboardEvent<HTMLElement>) => {
          const step = MOVE_STEP[event.key]

          if (step && event.altKey) {
            event.preventDefault()
            event.stopPropagation()
            onMove(row, step)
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
      onPointerDown={event =>
        beginRowGesture({
          carryable,
          event,
          onSessionDrag: () =>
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
                // sidebar's owner-qualified write (the outside drops below), and a second resolver
                // on this press would resolve one drop twice.
                pins: false
              }
            ),
          reorderHandle: sortable?.dragHandleProps
        })
      }
      ref={attachRow}
    >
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
          setBranchTipOpen(false)

          if (popoverOpenHere) {
            scheduleSubagentPopoverHide()
          }
        }}
        onFocus={event => {
          // The branch pill is a visual duplicate of the row's accessible name, so it is not its
          // own tab stop. Keyboard focus on the row reveals its worktree tip instead.
          if (branchTag && isKeyboardFocusVisible(event.currentTarget)) {
            setBranchTipOpen(true)
          }

          if (popoverEligible && rowRef.current) {
            scheduleSubagentPopoverOpen({ anchorEl: rowRef.current, popoverId, sessionId: row.id }, true)
          }
        }}
      >
        <BranchArrow branchParent={branchParent} />
        {popoverEligible ? titleSpan : <OverflowTip label={title}>{titleSpan}</OverflowTip>}
      </RowButton>
      {branchTag && (
        <Tip
          hoverable
          label={displayPath(branchTag.worktreePath)}
          onOpenChange={setBranchTipOpen}
          open={branchTipOpen}
          placement="row"
        >
          <span aria-hidden="true" className="portal-session-branch" data-slot="session-branch-tag">
            {branchTag.branchLabel}
          </span>
        </Tip>
      )}
      <ArchivedRowTag label={archived.label} />
      <span className="contents" data-slot="session-row-trailing">
        <SessionRowSlot area={SESSION_ROW_AREAS.trailing} sessionId={sessionPinId(row)} />
      </span>
      <SessionRowTrailingMeta
        activeSubagents={activeSubagents}
        agentDetails={props.agentDetails}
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
      data-branch-depth={branchDepthAttr(branchDepth)}
      data-branch-row={branchParent ? 'true' : undefined}
      data-dragging={sortable?.dragging || undefined}
      data-search-context-parent={searchContextParent ? 'true' : undefined}
      data-session-key={sessionRowKey(row)}
      ref={sortable?.ref}
      style={sortable?.style}
    >
      {button}
      {!ambiguous && (
        <Tooltip>
          <SessionActionsMenu {...actions} {...menu.placement} onOpenChange={menu.onOpenChange}>
            <TooltipTrigger asChild>
              <Button
                aria-label={`${t.sidebar.row.sessionActions}: ${title}`}
                className="portal-row-action"
                ref={menu.triggerRef}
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

  // A genuine twin (the same stored id under two DIFFERENT owners) keeps its menu closed: most verbs
  // still resolve the id into that owner before mutating, so offering them could delete/rename the
  // wrong machine's twin. `ambiguousSessionIds` normalizes untagged ambient and `local` to one owner,
  // so a search hit for the local row it shadows is never miscast as a twin (HADESK-608).
  return ambiguous ? item : <SessionContextMenu {...actions}>{item}</SessionContextMenu>
}

/** A new chat that has not been sent yet: a real, selectable row under its agent,
 *  but no stored conversation to rename, pin, label, branch or export. The muted
 *  ink comes from `data-provisional` (portal-sidebar.css), and activating it
 *  fronts the draft tab that owns the unsent prompt (HADESK-587).
 *
 *  Its right-click and ⋯ menus carry Delete alone, so a right-click lands on the
 *  row's own menu instead of falling through to the app menu, and an unsent
 *  draft can be cleared out of the list. `deleteProvisionalChat` keeps the
 *  sessionless main draft off every backend. No confirm: an unsent draft has no
 *  history to lose. A draft tab whose first send has not listed a real row yet
 *  does have history, so `deleteProvisionalChat` asks the usual confirm there. */
function ProvisionalSessionRow({
  onDeleteSession,
  onResumeSession,
  row,
  selected
}: {
  onDeleteSession: (id: string, row?: SessionInfo) => void
  onResumeSession: (id: string, row?: SessionInfo) => void
  row: SessionInfo
  selected: boolean
}) {
  const { t } = useI18n()
  const title = sessionTitle(row)
  const menu = useRowMenuPlacement()

  const items = (kit: MenuKit) =>
    renderActionItem(kit, {
      className: 'text-destructive focus:text-destructive',
      icon: 'trash',
      label: t.common.delete,
      onSelect: () => deleteProvisionalChat(row, onDeleteSession),
      variant: 'destructive'
    })

  return (
    <ActionsContextMenu ariaLabel={t.sidebar.row.sessionActions} items={items}>
      <div className="portal-session-item" data-actions="" data-session-key={sessionRowKey(row)}>
        <div
          aria-current={selected ? 'page' : undefined}
          className="portal-session-row"
          data-provisional="true"
          onClick={() => onResumeSession(row.id, row)}
        >
          <SessionRowMark row={row} state="idle" />
          <span className="contents" data-slot="session-row-leading">
            <SessionRowSlot area={SESSION_ROW_AREAS.leading} sessionId={sessionPinId(row)} />
          </span>
          <RowButton aria-current={selected ? 'page' : undefined} aria-label={title} className="portal-session-open">
            <span className="portal-session-title" data-slot="session-title">
              {title}
            </span>
          </RowButton>
          <span className="contents" data-slot="session-row-trailing">
            <SessionRowSlot area={SESSION_ROW_AREAS.trailing} sessionId={sessionPinId(row)} />
          </span>
        </div>
        <Tooltip>
          <ActionsMenu
            {...menu.placement}
            ariaLabel={t.sidebar.row.sessionActions}
            items={items}
            onOpenChange={menu.onOpenChange}
          >
            <TooltipTrigger asChild>
              <Button
                aria-label={`${t.sidebar.row.sessionActions}: ${title}`}
                className="portal-row-action"
                ref={menu.triggerRef}
                size="icon-xs"
                variant="ghost"
              >
                <MoreHorizontal aria-hidden />
              </Button>
            </TooltipTrigger>
          </ActionsMenu>
          <TooltipContent>{t.sidebar.row.sessionActions}</TooltipContent>
        </Tooltip>
      </div>
    </ActionsContextMenu>
  )
}

/** Every list row: an ordinary stored chat gets the full row, while a draft's
 *  provisional row stays a light, history-free placeholder. Memoised: a row reads its own live
 *  status, so a list re-rendering for one chat leaves the others alone. */
const SessionRow = memo(function SessionRow(props: SessionRowProps) {
  return props.row.provisional ? (
    <ProvisionalSessionRow
      onDeleteSession={props.onDeleteSession}
      onResumeSession={props.onResumeSession}
      row={props.row}
      selected={props.selected}
    />
  ) : (
    <StoredSessionRow {...props} />
  )
}, sessionRowPropsEqual)

/** Who owns the focused chat: the profile and connection a row must match to read as selected. */
function focusedOwner(activeSessionId: string | null) {
  const scopeConnection = $apiRequestScope.get().connectionId
  const focusedIsTile = $focusedSessionIsTile.get()
  const focusedTile = focusedIsTile
    ? $sessionTiles.get().find(tile => tile.storedSessionId === activeSessionId)
    : undefined

  const owner =
    focusedTile?.ownerRoute ??
    runtimeSessionOwner(focusedIsTile ? focusedTile?.runtimeId : $activeSessionId.get()) ??
    knownSessionOwner(ownerLookupSessionRows(), activeSessionId)

  const profile = (typeof owner === 'string' ? owner : owner?.profile) || $activeGatewayProfile.get()
  const connection = owner && typeof owner === 'object' ? owner.connectionId : scopeConnection

  return { connection, profile, scopeConnection }
}

const UNSET = '\u0001'
const NULL = '\u0002'
const encodeOwnerPart = (value: null | string | undefined) =>
  value === undefined ? UNSET : value === null ? NULL : value
const decodeOwnerPart = (part: string) => (part === UNSET ? undefined : part === NULL ? null : part)

/** Stands for "a chat outside this list is focused": no row's id, and not the draft's null. */
export const FOCUSED_ELSEWHERE = '\u0000focused-elsewhere'

function useFocusedOwner(activeSessionId: string | null) {
  // Read as one key: these stores move on every chat switch, but a list re-renders only when the
  // owner its rows are matched against does.
  const ownerKey = useStoresSelector(
    [$apiRequestScope, $activeGatewayProfile, $focusedSessionIsTile, $sessionTiles, $activeSessionId],
    () => {
      // No row here can be the focused chat, so its owner is irrelevant: keep the key still, or a
      // resume binding another agent's runtime would re-render every list in the sidebar.
      if (activeSessionId === null || activeSessionId === FOCUSED_ELSEWHERE) {
        return ''
      }

      const { connection, profile, scopeConnection } = focusedOwner(activeSessionId)

      return [profile, connection, scopeConnection].map(encodeOwnerPart).join('\u0000')
    }
  )

  const [profile, connection, scopeConnection] = ownerKey.split('\u0000').map(decodeOwnerPart)

  return (row: SessionInfo) =>
    activeSessionId !== null &&
    sessionMatchesStoredId(row, activeSessionId) &&
    (row.profile || 'default') === profile &&
    (row.connection_id || scopeConnection) === connection
}

const minuteClockListeners = new Set<(now: number) => void>()
let minuteClockTimer: number | null = null
let minuteClockVisCleanup: (() => void) | null = null

function emitMinuteClock() {
  const now = Date.now()

  for (const listener of minuteClockListeners) {
    listener(now)
  }
}

function syncMinuteClockTimer() {
  const hidden = typeof document !== 'undefined' && document.visibilityState === 'hidden'
  const shouldRun = minuteClockListeners.size > 0 && !hidden

  if (shouldRun && minuteClockTimer === null) {
    minuteClockTimer = window.setInterval(emitMinuteClock, 60_000)
  } else if (!shouldRun && minuteClockTimer !== null) {
    window.clearInterval(minuteClockTimer)
    minuteClockTimer = null
  }
}

/** Live age labels refresh each minute while visible; one shared timer serves every mounted list. */
function useMinuteClock(enabled: boolean) {
  const [now, setNow] = useState(Date.now)

  useEffect(() => {
    if (!enabled || typeof window === 'undefined') {
      return
    }

    minuteClockListeners.add(setNow)

    if (minuteClockListeners.size === 1 && typeof document !== 'undefined') {
      const onVisibility = () => {
        if (document.visibilityState !== 'hidden') {
          emitMinuteClock()
        }

        syncMinuteClockTimer()
      }

      document.addEventListener('visibilitychange', onVisibility)
      minuteClockVisCleanup = () => document.removeEventListener('visibilitychange', onVisibility)
    }

    syncMinuteClockTimer()

    return () => {
      minuteClockListeners.delete(setNow)

      if (minuteClockListeners.size === 0 && minuteClockVisCleanup) {
        minuteClockVisCleanup()
        minuteClockVisCleanup = null
      }

      syncMinuteClockTimer()
    }
  }, [enabled])

  return now
}

// One object for the list's life: dnd-kit rebuilds its sensors, and with them the context every
// sortable row reads, whenever the options are a new one.
const ROW_DRAG_SENSOR = { activationConstraint: { distance: 6 } }

/** A flat v2 list: owner-qualified keys, live status marks and the desktop's row menu. */
export function SimplifiedSessionList({
  cap,
  sessions,
  activeSessionId,
  onReorder,
  ...props
}: SimplifiedSessionListProps) {
  const { t } = useI18n()
  const branchCopy = usePortalBranchCopy()
  const sensors = useSensors(useSensor(PointerSensor, ROW_DRAG_SENSOR))
  const isSelected = useFocusedOwner(activeSessionId)
  // The sessionless main draft has no stored id to match: it is selected while
  // the fresh draft is the chat on screen (main workspace focused, no session).
  const mainDraftSelected = useStoresSelector([$freshDraftReady, $focusedTreePaneId], () => {
    const focusedPaneId = $focusedTreePaneId.get()

    return (
      $freshDraftReady.get() && activeSessionId === null && (focusedPaneId === 'workspace' || focusedPaneId == null)
    )
  })
  const isRowSelected = (row: SessionInfo) => {
    if (!row.provisional) {
      return isSelected(row)
    }

    return row.id === NEW_SESSION_DRAFT_ID ? mainDraftSelected : row.id === activeSessionId
  }
  // Rows paint their own dot; the list reads live status for its fold alone, as one letter per
  // session, so it re-renders when a chat's fold standing changes and not on every other flip.
  const foldStatus = useStoreSelector($sessionDotStateById, states =>
    cap && !props.searching
      ? sessions
          .map(row => (hasLiveTurn(states[row.id] ?? 'idle') ? 'l' : states[row.id] === 'unread' ? 'u' : '-'))
          .join('')
      : ''
  )
  const foldStatusOf = new Map(sessions.map((row, index) => [row.id, foldStatus[index]]))
  const now = useMinuteClock(true)
  const surface: ListSurface = props.searching ? 'search' : props.showAgent ? 'pinned' : 'agent'
  const isPinned = (row: SessionInfo) => props.pinnedIds.has(sessionRowKey(row))
  const [expandedBranchParents, setExpandedBranchParents] = useState<Record<string, boolean>>({})

  // Chats opened from past the fold, most recent first: they stay put after the user moves on
  // instead of vanishing behind Show more the moment another chat is selected. `held` is the
  // selection Show less set aside: it is not remembered again until the user leaves it.
  const [visited, setVisited] = useState<{ held: readonly string[]; keys: readonly string[] }>({
    held: [],
    keys: []
  })

  const allClusters = groupPortalBranches(sessions, {
    contextSessions: props.contextSessions,
    preserveOrder: Boolean(props.showAgent || props.searching),
    searching: Boolean(props.searching)
  })

  // A search lists pinned matches first, then the rest. They are a partition of their own: a row
  // moves only among its partition, so no drag or Alt+arrow can land somewhere the pinned-first
  // order undoes. (A resting agent list holds no pinned chats — the Pinned section owns them — so
  // its first partition is empty and every row can still be dragged onto Pinned.)
  const partitionClusters = (clusters: PortalBranchCluster[]) =>
    props.showAgent
      ? [clusters]
      : [
          clusters.filter(cluster => isPinned(cluster.parent)),
          clusters.filter(cluster => !isPinned(cluster.parent))
        ]

  const orderedClusters = partitionClusters(allClusters).flat()

  // A search lists every match; otherwise the cap keeps the selected chats and chats with a live
  // turn unconditionally, and bounds extra unread rows (backend or client dot) so unread bursts
  // never swallow sibling agents.
  const foldAt = cap && !cap.showAll && !props.searching ? cap.limit + (cap.extra ?? 0) : null
  const opened = orderedClusters
    .filter(cluster => !isProvisionalCluster(cluster) && clusterRows(cluster).some(isRowSelected))
    .map(cluster => sessionRowKey(cluster.parent))

  if (foldAt !== null) {
    const indexOf = storedClusterIndices(orderedClusters)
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
    row.provisional ||
    isRowSelected(row) ||
    foldStatusOf.get(row.id) === 'l' ||
    visited.keys.includes(sessionRowKey(row))

  const fold = resolveSessionFold(
    orderedClusters,
    cap,
    Boolean(props.searching),
    keep,
    row => foldStatusOf.get(row.id) === 'u',
    now
  )
  const { shown } = fold
  const reorder = props.searching ? undefined : onReorder

  // Rows past the cap and in the other partition keep their places: only the moved ones trade slots.
  const clusterByParentKey = new Map(orderedClusters.map(cluster => [sessionRowKey(cluster.parent), cluster]))
  const byKey = new Map(orderedClusters.flatMap(cluster => clusterRows(cluster).map(row => [sessionRowKey(row), row])))

  const commit = (keys: string[]) => {
    reorder?.(
      mergeVisibleReorder(
        orderedClusters.map(cluster => sessionRowKey(cluster.parent)),
        keys
      )
        .flatMap(key => {
          const cluster = clusterByParentKey.get(key)

          return cluster ? clusterRows(cluster) : []
        })
        // A provisional draft has no place in the persisted arrangement.
        .filter(row => !row.provisional)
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

  // One mover for every row, so a memoised row is not handed a new one per render: it finds the
  // row's partition and place when the key is pressed.
  const sortableParts: string[][] = []
  const moveRowRef = useRef<(row: SessionInfo, step: -1 | 1) => void>(() => {})
  moveRowRef.current = (row, step) => {
    const key = sessionRowKey(row)
    const keys = sortableParts.find(part => part.includes(key))

    if (keys) {
      move(keys, keys.indexOf(key), step, document.activeElement as HTMLElement)
    }
  }
  const moveRow = useCallback((row: SessionInfo, step: -1 | 1) => moveRowRef.current(row, step), [])

  // A row the list's own drag can carry out of its list: one with a menu to pin · unpin by hand —
  // a row that is ambiguous, or mid-write, keeps its place.
  const droppable = (key: string) => {
    const row = byKey.get(key)

    return Boolean(row && !row.provisional && !props.ambiguousIds.has(row.id) && !props.pinPending?.(row))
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

  const handlersRef = useRef({
    onArchiveSession: props.onArchiveSession,
    onBranchSession: props.onBranchSession,
    onDeleteSession: props.onDeleteSession,
    onResumeSession: props.onResumeSession,
    onUpdate: props.onUpdate
  })
  handlersRef.current = {
    onArchiveSession: props.onArchiveSession,
    onBranchSession: props.onBranchSession,
    onDeleteSession: props.onDeleteSession,
    onResumeSession: props.onResumeSession,
    onUpdate: props.onUpdate
  }
  const stableHandlers = useRef({
    onArchiveSession: (id: string, session?: SessionInfo) => handlersRef.current.onArchiveSession(id, session),
    onBranchSession: (id: string, profile?: string, session?: SessionInfo) =>
      handlersRef.current.onBranchSession(id, profile, session),
    onDeleteSession: (id: string, session?: SessionInfo) => handlersRef.current.onDeleteSession(id, session),
    onResumeSession: (id: string, row?: SessionInfo) => handlersRef.current.onResumeSession(id, row),
    onUpdate: (row: SessionInfo, field: 'pinned' | 'unread', value: boolean) =>
      handlersRef.current.onUpdate(row, field, value)
  }).current

  const lists = partitionClusters(shown).map((clusters, part) => {
    const keys = clusters.map(cluster => sessionRowKey(cluster.parent))
    // Draft rows are selectable but never arrangeable: they have no persisted
    // chat identity, so keyboard moves and drags may not name them.
    const sortableKeys = keys.filter(key => !byKey.get(key)?.provisional)
    // The unpinned chats of an agent's list can also be carried onto Pinned, even a lone one; and
    // a pinned chat can be carried back out of Pinned, so a lone pinned one is draggable too.
    const pinnable = reorder && !props.showAgent && part === 1
    const unpinnable = reorder && props.showAgent && sortableKeys.length > 0
    const sortable = reorder && sortableKeys.length > 0 && (sortableKeys.length > 1 || pinnable || unpinnable)
    // Which way this list carries a chat out of it — onto Pinned, or out of it: one or the other.
    const outside = unpinnable ? unpinDrop : pinnable ? pinDrop : undefined

    if (sortable) {
      sortableParts.push(sortableKeys)
    }

    const renderCluster = (index: number) => {
      const cluster = clusters[index]
      const parentKey = keys[index]
      const rowSortable = sortable && !cluster.parent.provisional
      const Row = rowSortable ? SortableSessionRow : SessionRow
      const parentRow = (
        <Row
          agentDetails={props.agentDetails}
          agentLabel={props.agentLabel}
          ambiguousIds={props.ambiguousIds}
          branchTags={props.branchTags}
          key={parentKey}
          markArchived={props.markArchived}
          now={now}
          onArchiveSession={stableHandlers.onArchiveSession}
          onBranchSession={stableHandlers.onBranchSession}
          onDeleteSession={stableHandlers.onDeleteSession}
          onMove={rowSortable ? moveRow : undefined}
          onResumeSession={stableHandlers.onResumeSession}
          onUpdate={stableHandlers.onUpdate}
          pinnedIds={props.pinnedIds}
          pinPending={props.pinPending}
          row={cluster.parent}
          searchContextParent={cluster.searchContextParent}
          searching={props.searching}
          selected={isRowSelected(cluster.parent)}
          showAgent={props.showAgent}
          surface={surface}
        />
      )

      if (cluster.branches.length === 0) {
        return parentRow
      }

      const branchesExpanded = Boolean(props.searching || expandedBranchParents[parentKey])
      const { hiddenCount, visible } = visibleBranchesForCluster(
        cluster.branches,
        branchesExpanded,
        isSelected,
        cluster.nesting
      )

      return (
        <div className="portal-session-cluster" data-slot="portal-session-cluster" key={parentKey}>
          {parentRow}
          <div className="portal-branch-list" data-slot="portal-branch-list">
            {visible.map(branch => (
              <SessionRow
                agentDetails={props.agentDetails}
                agentLabel={props.agentLabel}
                ambiguousIds={props.ambiguousIds}
                branchDepth={cluster.nesting.get(branch.id)?.depth}
                branchParent={cluster.nesting.get(branch.id)?.parent ?? cluster.parent}
                branchTags={props.branchTags}
                key={sessionRowKey(branch)}
                markArchived={props.markArchived}
                now={now}
                onArchiveSession={stableHandlers.onArchiveSession}
                onBranchSession={stableHandlers.onBranchSession}
                onDeleteSession={stableHandlers.onDeleteSession}
                onResumeSession={stableHandlers.onResumeSession}
                onUpdate={stableHandlers.onUpdate}
                pinnedIds={props.pinnedIds}
                pinPending={props.pinPending}
                row={branch}
                searching={props.searching}
                selected={isSelected(branch)}
                showAgent={props.showAgent}
                surface={surface}
              />
            ))}
            {hiddenCount > 0 && (
              <div className="portal-branch-more-item" data-slot="portal-branch-more-item">
                <RowButton
                  aria-expanded={false}
                  className="portal-branch-more"
                  data-branch-more={parentKey}
                  onClick={event => {
                    const branchList = event.currentTarget.closest('[data-slot="portal-branch-list"]')
                    const revealIndex = visible.length
                    setExpandedBranchParents(current => ({ ...current, [parentKey]: true }))
                    requestAnimationFrame(() => {
                      const buttons = branchList?.querySelectorAll<HTMLElement>('[data-slot="row-button"]')
                      buttons?.[revealIndex]?.focus()
                    })
                  }}
                >
                  <span aria-hidden="true" className="portal-branch-more-spacer" data-slot="branch-more-spacer" />
                  {branchCopy.moreBranches(hiddenCount)}
                </RowButton>
              </div>
            )}
          </div>
        </div>
      )
    }

    // An open project or a search can hold thousands of chats: past WINDOW_ROWS_AT only the rows
    // near the sidebar's viewport mount (the drag context still holds every key).
    const list =
      clusters.length > WINDOW_ROWS_AT ? (
        <WindowedRows keys={keys} renderRow={renderCluster} />
      ) : (
        clusters.map((_, index) => renderCluster(index))
      )

    // Each partition owns its drag context, so a drag cannot cross into the other.
    return (
      <Fragment key={part}>
        {sortable ? (
          <ReorderableList ids={sortableKeys} onReorder={commit} outside={outside} sensors={sensors}>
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
