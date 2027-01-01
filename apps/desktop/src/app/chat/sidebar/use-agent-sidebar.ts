import { useStore } from '@nanostores/react'
import { type ComponentProps, type SetStateAction, useCallback, useEffect, useMemo, useState } from 'react'

import { type SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { sessionMatchesSearch } from '@/lib/session-search'
import { allMessagingSessionSourceIds, normalizeSessionSource } from '@/lib/session-source'
import { useRowHandlers } from '@/lib/use-row-handlers'
import { useStoreSelector } from '@/lib/use-session-slice'
import { $agentChatDepths, $agentChatPages, agentChatPage } from '@/store/agent-chat-pages'
import { $hiddenSidebarAgents, $sidebarAgentExpanded, agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import {
  $pinnedSessionIds,
  $sessionsLimit,
  $sidebarOrdering,
  $sidebarShowArchived,
  $sidebarShowRoutines,
  $sidebarStatusFilter
} from '@/store/layout'
import { notifyError } from '@/store/notifications'
import { $pinnedOrder, inPinnedOrder, rememberPinnedRows } from '@/store/pinned-order'
import { $portalNonExplicitShelfSessions, $portalProjectSessions } from '@/store/portal-projects'
import {
  $portalCarriedSessions,
  $portalNoProjectPreviewSessions,
  sidebarPortalCarriedRows,
  sidebarPortalNoProjectPreviewRows,
  withPortalCarriedMembership
} from '@/store/portal-projects-carried'
import { $sessionListProfileScope, messagingTotalsKey, sidebarProfileForScope } from '@/store/profile'
import {
  $cronSessions,
  $messagingPlatformTotals,
  $messagingSessions,
  $messagingTruncated,
  $selectedStoredSessionId,
  $sessionProfilesTruncated,
  $sessions,
  $sessionsLoadError,
  $sessionsLoading,
  sessionOwnerRouteFromRow,
  sessionPinId
} from '@/store/session'
import { $listedSessionStatusById, type SessionDotState } from '@/store/session-dot-state'
import { distinctChatCount } from '@/store/session-messaging-pages'
import { $unconfirmedPinWrites, isUnconfirmedPinWriteForRow } from '@/store/session-pin-sync'
import { $removedSessionIds } from '@/store/session-removal'
import { $sessionTiles, sessionOwnerOpenable } from '@/store/session-states'
import { markSessionUnread } from '@/store/session-unread-remote'
import { $sessionWindows } from '@/store/session-windows'
import { $archivedSessions, $archivedSessionsLoading, loadArchivedSessions } from '@/store/sidebar-archive'
import { $sidebarEffectiveHideMessaging, $sidebarMessagingEligible } from '@/store/sidebar-messaging'

import { byChatActivity, type TurnActivity } from './portal/agent-chat-order'
import { fullWindowConnections, messagingPageOwners } from './portal/agent-paging'
import { isDelegatedSubagent } from './portal/portal-branch-groups'
import {
  effectivePortalOrdering,
  filterPortalSessions,
  hasPortalSessionFilter,
  narrowingStatusFilter
} from './portal/portal-session-filter'
import { openProvisionalChat, useProvisionalChats } from './provisional-chats'
import { openAgentBotChat } from './simplified-bot-chat-row'
import { sessionOwnerKey, sessionRowKey, useAmbientOwnerConnectionId } from './simplified-session-identity'
import { ambiguousSessionIds, onePinnedRowPerChat, searchHitsWithoutCopies, simplifiedPins } from './simplified-session-model'
import { useIaSearchMetrics } from './use-ia-search-metrics'
import { useSidebarTurnActivity } from './use-sidebar-turn-activity'
import {
  agentKey,
  agentOwner,
  savedConnectionFilter,
  sessionAgentKey,
  type SimplifiedAgent,
  useSimplifiedAgents,
  useSimplifiedOwner
} from './use-simplified-agents'
import { useSimplifiedPinWrites } from './use-simplified-pin-writes'
import { useSimplifiedSessionSearch } from './use-simplified-session-search'

import type { ChatSidebar } from './index'

// A loaded row owns the rich metadata, but must not make a session look older than its search hit.
function withReportedActivity(row: SessionInfo, reportedActivity: ReadonlyMap<string, number>): SessionInfo {
  const reported = reportedActivity.get(sessionRowKey(row))

  return reported !== undefined && reported > (row.last_active || row.started_at)
    ? { ...row, last_active: reported }
    : row
}

/** Session ownership and writes for the normal agent sidebar. */
const NO_DOT_STATES: Readonly<Record<string, SessionDotState>> = Object.freeze({})

/** Preserve truthful `is_running: true` from `projects.tree` rows (e.g. a turn running in another
 *  CLI process with an active turn lease) when a loaded `$sessions` row for the same chat replaces
 *  it without carrying `is_running` (#175950). */
export function mergeSidebarCandidateRows(
  groups: readonly (readonly SessionInfo[])[],
  runningTreeSources: readonly (readonly SessionInfo[])[],
  keyFor: (row: SessionInfo) => string,
  ownerKeyFor: (row: SessionInfo) => string
): SessionInfo[] {
  const runningKeys = new Set<string>()

  for (const source of runningTreeSources) {
    for (const row of source) {
      if (row.is_running) {
        runningKeys.add(ownerKeyFor(row))
      }
    }
  }

  const byKey = new Map<string, SessionInfo>()

  for (const group of groups) {
    for (const row of group) {
      byKey.set(keyFor(row), row)
    }
  }

  const values = [...byKey.values()]

  if (runningKeys.size === 0) {
    return values
  }

  return values.map(row =>
    row.is_running === undefined && runningKeys.has(ownerKeyFor(row)) ? { ...row, is_running: true } : row
  )
}

/** Carry live-turn activity onto candidate rows that merging cloned or replaced (e.g. preserving
 *  `is_running: true` from a project-tree row) so object-keyed `TurnActivity` lookups still hit. */
function resolveMergedTurnActivity(
  rows: readonly SessionInfo[],
  turns: TurnActivity | undefined,
  ownerKeyFor: (row: SessionInfo) => string
): TurnActivity | undefined {
  if (!turns?.size) {
    return turns
  }

  const activityByOwner = new Map<string, number>()

  for (const [row, activity] of turns) {
    activityByOwner.set(ownerKeyFor(row), activity)
  }

  let next: Map<SessionInfo, number> | undefined

  for (const row of rows) {
    if (turns.has(row)) {
      continue
    }

    const activity = activityByOwner.get(ownerKeyFor(row))

    if (activity !== undefined) {
      next ??= new Map(turns)
      next.set(row, activity)
    }
  }

  return next ?? turns
}

export function useAgentSidebar(props: ComponentProps<typeof ChatSidebar>) {
  const { t } = useI18n()
  const owner = useSimplifiedOwner()
  // The twin guard and the merged search rows read the ambient owner at render; subscribing
  // here keys their memos on it, so a connection switch cannot leave them on the old machine.
  const ambientOwner = useAmbientOwnerConnectionId()
  const connectionsRegistry = useStore($connectionsRegistry)
  const fleetRoster = useStore($fleetRoster)
  // Which gateway each connection reaches, by its install id: the roster's live answer, else the one
  // the registry recorded. Two connections to one gateway share it, so they name one owner — a chat
  // listed through both is one chat, not a twin of itself. Reads before the pin slice so its owner
  // checks fold the same pairs, and stays separate from the open-route rule below (which is fed by
  // the pin slice itself).
  const installIdOf = useMemo(() => {
    const ids = new Map<string, string>()

    for (const connection of connectionsRegistry?.connections ?? []) {
      if (connection.installId) {
        ids.set(connection.id, connection.installId)
      }
    }

    for (const source of fleetRoster?.sources ?? []) {
      if (source.installId) {
        ids.set(source.connectionId, source.installId)
      }
    }

    return (connectionId: string) => ids.get(connectionId)
  }, [connectionsRegistry, fleetRoster])
  const pinWrites = useSimplifiedPinWrites(owner, props.onRetrySessions, installIdOf)
  const sessions = useStore($sessions)
  const sessionsLimit = useStore($sessionsLimit)
  const sessionWindows = useStore($sessionWindows)
  const messaging = useStore($messagingSessions)
  const cron = useStore($cronSessions)
  const removed = useStore($removedSessionIds)
  const carried = useStore($portalCarriedSessions)
  const portalProjectSessions = useStore($portalProjectSessions)
  const portalNonExplicitShelf = useStore($portalNonExplicitShelfSessions)
  const portalNoProjectPreview = useStore($portalNoProjectPreviewSessions)
  const pinIds = useStore($pinnedSessionIds)
  const pinnedOrder = useStore($pinnedOrder)
  const unconfirmed = useStore($unconfirmedPinWrites)
  const loading = useStore($sessionsLoading)
  const archivedLoading = useStore($archivedSessionsLoading)
  const error = useStore($sessionsLoadError)
  const truncated = useStore($sessionProfilesTruncated)
  const pages = useStore($agentChatPages)
  const messagingTruncated = useStore($messagingTruncated)
  const messagingTotals = useStore($messagingPlatformTotals)
  const messagingProfile = sidebarProfileForScope(useStore($sessionListProfileScope))
  const ordering = useStore($sidebarOrdering)
  const statusFilter = useStore($sidebarStatusFilter)
  const showArchived = useStore($sidebarShowArchived)
  const showRoutines = useStore($sidebarShowRoutines)
  const messagingEligible = useStore($sidebarMessagingEligible)
  const hideMessaging = useStore($sidebarEffectiveHideMessaging)
  const archivedSessions = useStore($archivedSessions)
  // Each row paints its own dot. Up here live status is read by the status sort and a narrowing
  // status filter alone, so only they subscribe: otherwise every turn starting or ending anywhere
  // would re-render the whole sidebar.
  const readsStatus = ordering === 'status' || narrowingStatusFilter(statusFilter).length > 0
  const dotStates = useStoreSelector($listedSessionStatusById, states => (readsStatus ? states : NO_DOT_STATES))
  const statusOrArchivedFiltering = hasPortalSessionFilter(statusFilter, showArchived)
  const filtering = hasPortalSessionFilter(statusFilter, showArchived, hideMessaging)
  // Unsent new chats are never in `$sessions`; they ride one provisional row each
  // until a send turns the same identity into a listed chat (HADESK-587).
  const provisionalChats = useProvisionalChats()

  useEffect(() => {
    if (showArchived) {
      void loadArchivedSessions()
    }
  }, [showArchived])
  const pageableMessaging = useMemo(
    () =>
      allMessagingSessionSourceIds().filter(platform => {
        const loaded = distinctChatCount(
          messaging.filter(
            row =>
              normalizeSessionSource(row.source) === platform &&
              (messagingProfile === 'all' || (row.profile || 'default') === messagingProfile)
          )
        )

        const total = messagingTotals[messagingTotalsKey(messagingProfile, platform)]

        return loaded > 0 && (total === undefined ? messagingTruncated : loaded < total)
      }),
    [messaging, messagingProfile, messagingTotals, messagingTruncated]
  )

  const [query, setQuery] = useState('')
  const expanded = useStore($sidebarAgentExpanded)
  const hiddenAgents = useStore($hiddenSidebarAgents)
  const setExpanded = (value: SetStateAction<Record<string, boolean>>) => {
    $sidebarAgentExpanded.set(typeof value === 'function' ? value($sidebarAgentExpanded.get()) : value)
  }

  const [revealSession, setRevealSession] = useState<{ key: string } | null>(null)
  const [loadingMore, setLoadingMore] = useState(false)

  const trimmedQuery = query.trim()
  const isSearching = Boolean(trimmedQuery)
  const liveActivity = useSidebarTurnActivity(owner)
  const turnActivity =
    effectivePortalOrdering(ordering) === 'updated' && !isSearching && !showArchived ? liveActivity : undefined

  // The open-route guard below is fed by the pins that already fold these install ids (HADESK-1258).

  const allowed = useMemo(() => savedConnectionFilter(connectionsRegistry), [connectionsRegistry])
  const { allCandidates, resolvedTurnActivity } = useMemo(() => {
    const keyFor = (row: SessionInfo) => sessionRowKey(row, sessionPinId(row))
    const carriedRows = sidebarPortalCarriedRows(carried, owner)
    const shelfRows: SessionInfo[] = []
    const projectPageRows: SessionInfo[] = []

    for (const entry of Object.values(portalProjectSessions)) {
      shelfRows.push(...(entry.shelfSessions ?? []))
      projectPageRows.push(...(entry.sessions ?? []))
    }

    for (const rows of Object.values(portalNonExplicitShelf)) {
      shelfRows.push(...rows)
    }

    const noProjectPreviewRows = sidebarPortalNoProjectPreviewRows(portalNoProjectPreview, owner)

    // Older chats this window moved or pinned/running/loose-preview rows come first, so a loaded row for the same chat replaces them.
    const pinned = withPortalCarriedMembership(pinWrites.rows, carriedRows, keyFor)
    const ownerKeyFor = (row: SessionInfo) => sessionOwnerKey(row, sessionPinId(row), ambientOwner)

    const merged = mergeSidebarCandidateRows(
      [noProjectPreviewRows, shelfRows, carriedRows, pinned, cron, messaging, sessions],
      [noProjectPreviewRows, shelfRows, projectPageRows],
      keyFor,
      ownerKeyFor
    ).filter(
      row =>
        allowed(row.connection_id?.trim() || owner) &&
        !row.hidden &&
        !isDelegatedSubagent(row) &&
        !removed.has(row.id) &&
        !removed.has(sessionRowKey(row))
    )
    const resolved = resolveMergedTurnActivity(merged, turnActivity, ownerKeyFor)

    return {
      allCandidates: merged.sort(byChatActivity(resolved)),
      resolvedTurnActivity: resolved
    }
  }, [
    allowed,
    ambientOwner,
    carried,
    portalNoProjectPreview,
    portalNonExplicitShelf,
    portalProjectSessions,
    owner,
    sessions,
    messaging,
    cron,
    removed,
    turnActivity,
    pinWrites.rows
  ])

  const all = useMemo(() => allCandidates.filter(row => !row.archived), [allCandidates])

  const archivedCandidates = useMemo(
    () =>
      archivedSessions
        .filter(row => !row.hidden && row.archived && !removed.has(row.id) && !removed.has(sessionRowKey(row)))
        .sort(byChatActivity()),
    [archivedSessions, removed]
  )

  const matches = useCallback(
    (row: SessionInfo) =>
      !trimmedQuery ||
      sessionMatchesSearch(row, trimmedQuery) ||
      (row.profile ?? 'default').toLowerCase().includes(trimmedQuery.toLowerCase()),
    [trimmedQuery]
  )

  const search = useSimplifiedSessionSearch(trimmedQuery)
  const restingPool = showArchived ? archivedCandidates : all
  const searchRows = useMemo(() => {
    if (!isSearching) {
      return restingPool
    }

    const listed = showArchived ? archivedCandidates : allCandidates
    const shown = listed.filter(matches)

    return [
      ...new Map(
        [
          ...searchHitsWithoutCopies(search.rows, shown, listed, ambientOwner, installIdOf),
          ...shown.map(row => withReportedActivity(row, search.reportedActivity))
        ].map(row => [sessionOwnerKey(row, row.id, ambientOwner), row])
      ).values()
    ]
  }, [
    allCandidates,
    ambientOwner,
    archivedCandidates,
    installIdOf,
    isSearching,
    matches,
    restingPool,
    search.reportedActivity,
    search.rows,
    showArchived
  ])

  // Archived chats stay out of the resting list unless the Archived filter or search is active;
  // routine runs stay out of the per-agent chats unless the Routines filter or search is active
  // (Classic parity: Routines owns run history). Both remain in `all`, so a pinned run keeps its
  // Pinned row and search can still find one to open.
  const rows = useMemo(() => {
    const visible = searchRows.filter(
      row =>
        allowed(row.connection_id?.trim() || owner) &&
        !row.hidden &&
        !isDelegatedSubagent(row) &&
        (showArchived
          ? Boolean(row.archived)
          : isSearching || (!row.archived && (showRoutines || normalizeSessionSource(row.source) !== 'cron'))) &&
        !removed.has(row.id) &&
        !removed.has(sessionRowKey(row))
    )

    const filtered = filterPortalSessions(visible, statusFilter, dotStates, hideMessaging)
    // Provisional rows belong to the resting, unfiltered list: a status filter
    // (running, unread, …) has nothing to say about a chat that has never run,
    // and the archived view is history the draft is not part of yet. Hiding
    // messaging chats still keeps local unsent drafts visible. In a search they
    // compete by their own title like any other row.
    const provisional =
      showArchived || statusOrArchivedFiltering
        ? []
        : provisionalChats.filter(row => allowed(row.connection_id?.trim() || owner) && (!isSearching || matches(row)))

    return provisional.length ? [...provisional, ...filtered] : filtered
  }, [
    allowed,
    dotStates,
    hideMessaging,
    isSearching,
    matches,
    owner,
    provisionalChats,
    removed,
    searchRows,
    showArchived,
    showRoutines,
    statusFilter,
    statusOrArchivedFiltering
  ])
  useIaSearchMetrics(trimmedQuery, search.pending, search.failed, rows.length)
  const agents = useSimplifiedAgents(rows)

  // Search keystrokes re-render this hook; the pin bucket, its key set and owner collisions only move
  // when the sessions, pins or filters they read from do.
  const pinnedBase = useMemo(
    () =>
      showArchived
        ? []
        : filterPortalSessions(
            inPinnedOrder(
              simplifiedPins(all, pinIds, unconfirmed, pinWrites.value, ambientOwner, installIdOf, row =>
                isUnconfirmedPinWriteForRow(row, unconfirmed, installIdOf)
              ),
              pinnedOrder
            ),
            statusFilter,
            dotStates,
            hideMessaging
          ),
    [
      all,
      ambientOwner,
      dotStates,
      hideMessaging,
      installIdOf,
      pinIds,
      pinWrites.value,
      pinnedOrder,
      showArchived,
      statusFilter,
      unconfirmed
    ]
  )
  // The first sight of a pinned chat gives it its slot, here where every machine's pins are listed.
  useEffect(() => {
    rememberPinnedRows(pinIds, pinnedBase)
  }, [pinIds, pinnedBase])

  // Every row is handed these two sets, so each is a new object only when its members change: one
  // chat starting anywhere re-buckets the list, and must not redraw every row for it.
  const pinnedKey = JSON.stringify(pinnedBase.map(row => sessionRowKey(row)))
  const pinnedIds = useMemo(() => new Set<string>(JSON.parse(pinnedKey)), [pinnedKey])
  // Only a pinned main chat is held to one route, so the selection is read through the pins: opening
  // an unpinned chat leaves the pinned rows (and everything built on them) alone.
  const selectedPinnedId = useStoreSelector($selectedStoredSessionId, id =>
    id && pinnedBase.some(row => row.id === id) ? id : null
  )
  // Likewise the open tiles: only what the click guard reads of a pinned chat's own tile, so opening,
  // moving or binding any other tab leaves the sidebar alone.
  const openPinnedTiles = useStoreSelector($sessionTiles, tiles =>
    JSON.stringify(
      tiles
        .filter(tile => pinnedBase.some(row => row.id === tile.storedSessionId))
        .map(tile => [tile.storedSessionId, tile.runtimeId, tile.ownerRoute])
    )
  )
  const ambiguousKey = useMemo(
    () => JSON.stringify([...ambiguousSessionIds([...all, ...rows], ambientOwner, installIdOf)]),
    [all, ambientOwner, installIdOf, rows]
  )
  const ambiguousIds = useMemo(() => new Set<string>(JSON.parse(ambiguousKey)), [ambiguousKey])
  const rowHandlers = useRowHandlers({
    onArchiveSession: props.onArchiveSession,
    onBranchSession: props.onBranchSession,
    onDeleteSession: props.onDeleteSession,
    onResumePinned: resumePinned,
    onResumeSession: (id: string, row?: SessionInfo) => {
      // A provisional row has no stored conversation to resume: it fronts the
      // draft tab (or main workspace) that already owns the unsent prompt.
      if (row?.provisional) {
        openProvisionalChat(row.id)

        return
      }

      if (row?.bot_chat) {
        const key = sessionAgentKey(row, agents.owner)
        const agent = agents.agents.find(item => agentKey(item) === key)

        if (agent && openAgentBotChat(agent)) {
          return
        }
      }

      props.onResumeSession(id, row)
    },
    onUpdate: (row: SessionInfo, field: 'pinned' | 'unread', value: boolean) => {
      void updateRow(row, field, value)
    },
    onLoadMore: loadMore
  })

  // Handed to every list. Only a search draws from the whole pool, so only a search hands it over:
  // it is new on every message anywhere.
  const contextSessions = isSearching ? all : undefined
  const pinPending = pinWrites.pending
  const shared = useMemo(
    () => ({
      contextSessions,
      searching: isSearching,
      markArchived: !showArchived,
      pinnedIds,
      pinPending,
      ambiguousIds,
      onArchiveSession: rowHandlers.onArchiveSession,
      onBranchSession: rowHandlers.onBranchSession,
      onDeleteSession: rowHandlers.onDeleteSession,
      onResumeSession: rowHandlers.onResumeSession,
      onUpdate: rowHandlers.onUpdate
    }),
    [ambiguousIds, contextSessions, isSearching, pinPending, pinnedIds, rowHandlers, showArchived]
  )

  async function updateRow(row: SessionInfo, field: 'pinned' | 'unread', value: boolean) {
    try {
      if (field === 'pinned') {
        await pinWrites.setPinned(row, value)

        return
      }

      await markSessionUnread(row, value)
      search.saveUnread(row, value)
      await props.onRetrySessions()
    } catch (error) {
      notifyError(error, t.errors.genericFailure)
    }
  }

  async function loadMore(agent?: SimplifiedAgent) {
    setLoadingMore(true)

    try {
      const owner = agent && agentOwner(agent)
      // The agent's own list holds its messaging chats too. The platforms are paged for everyone only
      // while nothing says whose the unloaded ones are (an older backend).
      const known = owner && agentChatPage(pages, owner, agents.owner)?.messaging !== undefined
      const pagePlatforms = () =>
        Promise.all(props.onLoadMoreMessaging ? pageableMessaging.map(platform => props.onLoadMoreMessaging!(platform)) : [])
      await Promise.all([props.onLoadMoreSessions(owner), known ? undefined : pagePlatforms()])

      // Without a depth of its own the agent was not read by itself: the shared page grew instead.
      if (known && $agentChatDepths.get()[agentSidebarKey(owner)] === undefined) {
        await pagePlatforms()
      }
    } catch (error) {
      notifyError(error, t.errors.genericFailure)
    } finally {
      setLoadingMore(false)
    }
  }

  function resumePinned(id: string, row?: SessionInfo) {
    // A pinned click only reveals the row's twin when its agent list is already open: expanding a
    // group the user collapsed would overwrite that choice (HADESK-996).
    if (row) {
      setRevealSession({ key: sessionRowKey(row) })
    }

    props.onResumeSession(id, row)
  }

  // Older chats are paged in from inside the agent that owns them (HADESK-268), so each agent answers
  // for its own profile's page flag. The flags are keyed by profile alone and come from the machine
  // the list was read from (portal-agent-groups' chat counts read them the same way).
  const messagingPages = useMemo(
    () =>
      messagingPageOwners({
        messaging,
        platforms: props.onLoadMoreMessaging ? pageableMessaging : [],
        scope: messagingProfile,
        totals: messagingTotals
      }),
    [messaging, messagingProfile, messagingTotals, pageableMessaging, props.onLoadMoreMessaging]
  )

  const fullConnections = useMemo(
    () => fullWindowConnections(sessions, sessionWindows, sessionsLimit, agents.owner),
    [agents.owner, sessionWindows, sessions, sessionsLimit]
  )

  const agentHasMore = useCallback(
    (agent: SimplifiedAgent) => {
      const profile = agent.targetProfile || agent.profile
      const open = (other: SimplifiedAgent) =>
        !hiddenAgents.includes(agentKey(other)) && (expanded[agentKey(other)] ?? true)

      // Until a page says whose they are, unloaded messaging chats stay reachable: from the agents
      // they were loaded from, or from every open agent once all of those are folded.
      const unowned =
        messagingPages.maybe.has(profile) ||
        (messagingPages.unknown &&
          !agents.agents.some(
            other =>
              other.connectionId === agents.owner &&
              messagingPages.maybe.has(other.targetProfile || other.profile) &&
              open(other)
          ))

      if (showArchived) {
        return false
      }

      // A backend that does not count an agent's chats leaves the shared page to go by: it came back
      // full, so it may have cut any of its machine's agents. The per-profile flags and messaging
      // totals describe only the window's own connection.
      const page = agentChatPage(pages, agentOwner(agent), agents.owner)
      const own = agent.connectionId === agents.owner
      const older = page?.recents ?? ((own && truncated[profile]) || fullConnections.has(agent.connectionId ?? ''))
      const olderChats = page?.messaging ?? (own && (messagingPages.owners.has(profile) || unowned))

      return Boolean(older || (!hideMessaging && olderChats))
    },
    [agents, expanded, fullConnections, hiddenAgents, hideMessaging, messagingPages, pages, showArchived, truncated]
  )

  // A connection is unusable while unreachable or signed out: it may list the chat but cannot open
  // it. The install-id fold above already names which gateway a connection reaches.
  const gateway = useMemo(() => {
    const unusable = new Set<string>()

    for (const source of fleetRoster?.sources ?? []) {
      if (!source.reachable || source.needsSignIn) {
        unusable.add(source.connectionId)
      }
    }

    // Only an open chat (a tile or the main chat) is held to one route.
    const open = new Set((JSON.parse(openPinnedTiles) as [string][]).map(([storedSessionId]) => storedSessionId))

    if (selectedPinnedId) {
      open.add(selectedPinnedId)
    }

    return {
      installIdOf,
      // The click's own guard (simplified-session-list.tsx), so the kept copy is one it accepts.
      openable: (row: SessionInfo) => !open.has(row.id) || sessionOwnerOpenable(row.id, sessionOwnerRouteFromRow(row)),
      unusable
    }
  }, [fleetRoster, installIdOf, openPinnedTiles, selectedPinnedId])

  // Hidden agents drop out before the copies collapse, so a chat whose kept copy would sit under a
  // hidden agent still shows through its visible one.
  const pinned = useMemo(
    () =>
      onePinnedRowPerChat(
        pinnedBase.filter(row => matches(row) && (query.trim() || !hiddenAgents.includes(sessionAgentKey(row, owner)))),
        gateway,
        owner
      ).map(row => (isSearching ? withReportedActivity(row, search.reportedActivity) : row)),
    [gateway, hiddenAgents, isSearching, matches, owner, pinnedBase, query, search.reportedActivity]
  )

  return {
    t,
    all,
    query,
    setQuery,
    search,
    rows,
    shared,
    agents,
    expanded,
    setExpanded,
    revealSession,
    loading: loading || (showArchived && archivedLoading),
    error,
    loadingMore,
    loadMore: rowHandlers.onLoadMore,
    resumePinned: rowHandlers.onResumePinned,
    ordering,
    turnActivity: resolvedTurnActivity,
    statusFilter,
    showArchived,
    showRoutines,
    hideMessaging,
    messagingEligible,
    dotStates,
    filtering,
    statusOrArchivedFiltering,
    pinned,
    agentHasMore
  }
}
