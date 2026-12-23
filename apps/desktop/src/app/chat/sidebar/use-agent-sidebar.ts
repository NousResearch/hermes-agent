import { useStore } from '@nanostores/react'
import { type ComponentProps, type SetStateAction, useCallback, useEffect, useMemo, useState } from 'react'

import { type SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { sessionMatchesSearch } from '@/lib/session-search'
import { allMessagingSessionSourceIds, normalizeSessionSource } from '@/lib/session-source'
import { SECOND } from '@/lib/time'
import { useStoreSelector } from '@/lib/use-session-slice'
import { $hiddenSidebarAgents, $sidebarAgentExpanded, canonicalSidebarOwner } from '@/store/agent-sidebar-preferences'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import {
  $pinnedSessionIds,
  $sessionsLimit,
  $sidebarOrdering,
  $sidebarShowArchived,
  $sidebarStatusFilter
} from '@/store/layout'
import { notifyError } from '@/store/notifications'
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
import { $sessionDotStateById, type SessionDotState, showsRunningArc } from '@/store/session-dot-state'
import { $unconfirmedPinWrites, isUnconfirmedPinWriteForRow } from '@/store/session-pin-sync'
import { $removedSessionIds } from '@/store/session-removal'
import { $sessionTiles, sessionOwnerOpenable } from '@/store/session-states'
import { markSessionUnread } from '@/store/session-unread-remote'
import { $sessionWindows } from '@/store/session-windows'
import { $archivedSessions, $archivedSessionsLoading, loadArchivedSessions } from '@/store/sidebar-archive'
import { $sidebarEffectiveHideMessaging, $sidebarMessagingEligible } from '@/store/sidebar-messaging'

import { byChatActivity } from './portal/agent-chat-order'
import { fullWindowConnections, messagingPageOwners } from './portal/agent-paging'
import { isDelegatedSubagent } from './portal/portal-branch-groups'
import {
  effectivePortalOrdering,
  filterPortalSessions,
  hasPortalSessionFilter,
  narrowingStatusFilter
} from './portal/portal-session-filter'
import { openProvisionalChat, useProvisionalChats } from './provisional-chats'
import { type SidebarSession, sidebarSessionOwner, type SidebarSessionView } from './session-view'
import { sessionOwnerKey, sessionRowKey, useAmbientOwnerConnectionId } from './simplified-session-identity'
import { ambiguousSessionIds, sharedChatRoutes, simplifiedPins } from './simplified-session-model'
import { useIaSearchMetrics } from './use-ia-search-metrics'
import { useSidebarTurnActivity } from './use-sidebar-turn-activity'
import {
  agentKey,
  agentOwner,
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

export function useAgentSidebar(props: ComponentProps<typeof ChatSidebar>, view?: SidebarSessionView) {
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
  const unconfirmed = useStore($unconfirmedPinWrites)
  const loading = useStore($sessionsLoading)
  const archivedLoading = useStore($archivedSessionsLoading)
  const error = useStore($sessionsLoadError)
  const truncated = useStore($sessionProfilesTruncated)
  const messagingTruncated = useStore($messagingTruncated)
  const messagingTotals = useStore($messagingPlatformTotals)
  const messagingProfile = sidebarProfileForScope(useStore($sessionListProfileScope))
  const ordering = useStore($sidebarOrdering)
  const statusFilter = useStore($sidebarStatusFilter)
  const showArchived = useStore($sidebarShowArchived)
  const messagingEligible = useStore($sidebarMessagingEligible)
  const hideMessaging = useStore($sidebarEffectiveHideMessaging)
  const archivedSessions = useStore($archivedSessions)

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
        const loaded = messaging.filter(
          row =>
            normalizeSessionSource(row.source) === platform &&
            (messagingProfile === 'all' || (row.profile || 'default') === messagingProfile)
        ).length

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

  const allCandidates = useMemo(() => {
    const keyFor = (row: SessionInfo) => sessionRowKey(row, sessionPinId(row))
    const carriedRows = sidebarPortalCarriedRows(carried, owner)
    const liveConnectionIds = connectionsRegistry
      ? new Set(connectionsRegistry.connections.map(connection => connection.id))
      : null
    const shelfRowAllowed = (row: SessionInfo) => {
      if (!liveConnectionIds) {
        return true
      }

      const cid = row.connection_id?.trim()

      return !cid || cid === 'local' || liveConnectionIds.has(cid)
    }
    const shelfRows: SessionInfo[] = []

    for (const entry of Object.values(portalProjectSessions)) {
      if (entry.shelfSessions?.length) {
        for (const row of entry.shelfSessions) {
          if (shelfRowAllowed(row)) {
            shelfRows.push(row)
          }
        }
      }
    }

    for (const rows of Object.values(portalNonExplicitShelf)) {
      if (rows.length) {
        for (const row of rows) {
          if (shelfRowAllowed(row)) {
            shelfRows.push(row)
          }
        }
      }
    }

    const noProjectPreviewRows = sidebarPortalNoProjectPreviewRows(portalNoProjectPreview, owner).filter(
      shelfRowAllowed
    )

    // Older chats this window moved or pinned/running/loose-preview rows come first, so a loaded row for the same chat replaces them.
    const pinned = withPortalCarriedMembership(pinWrites.rows, carriedRows, keyFor)

    return [
      ...new Map(
        [...noProjectPreviewRows, ...shelfRows, ...carriedRows, ...pinned, ...cron, ...messaging, ...sessions].map(
          row => [keyFor(row), row]
        )
      ).values()
    ]
      .filter(
        row => !row.hidden && !isDelegatedSubagent(row) && !removed.has(row.id) && !removed.has(sessionRowKey(row))
      )
      .sort(byChatActivity(turnActivity))
  }, [
    carried,
    connectionsRegistry,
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
        .sort((a, b) => (b.last_active ?? b.started_at) - (a.last_active ?? a.started_at)),
    [archivedSessions, removed]
  )

  const group = isSearching || showArchived || typeof view?.render !== 'function' ? undefined : view.group
  // Each row paints its own dot. Subscribe above the rows only when a status change
  // can move a chat between sections, reorder it or filter it out.
  const readsStatus = group || ordering === 'status' || narrowingStatusFilter(statusFilter).length > 0
  const dotStates = useStoreSelector($sessionDotStateById, states => (readsStatus ? states : NO_DOT_STATES))

  const matches = useCallback(
    (row: SessionInfo) =>
      !trimmedQuery ||
      sessionMatchesSearch(row, trimmedQuery) ||
      (row.profile ?? 'default').toLowerCase().includes(trimmedQuery.toLowerCase()),
    [trimmedQuery]
  )

  const search = useSimplifiedSessionSearch(trimmedQuery)
  const restingPool = showArchived ? archivedCandidates : all
  const searchRows = useMemo(
    () =>
      isSearching
        ? [
            ...new Map(
              [
                ...search.rows,
                ...(showArchived ? archivedCandidates : allCandidates)
                  .filter(matches)
                  .map(row => withReportedActivity(row, search.reportedActivity))
              ].map(row => [sessionOwnerKey(row, row.id, ambientOwner), row])
            ).values()
          ]
        : restingPool,
    [
      allCandidates,
      ambientOwner,
      archivedCandidates,
      isSearching,
      matches,
      restingPool,
      search.reportedActivity,
      search.rows,
      showArchived
    ]
  )

  // Archived chats stay out of the resting list unless the Archived filter or search is active;
  // routine runs stay out of the per-agent chats unless search is active (Classic parity:
  // Routines owns run history). Both remain in `all`, so a pinned run keeps its Pinned row and
  // search can still find one to open.
  const candidates = useMemo(() => {
    const visible = searchRows.filter(
      row =>
        !row.hidden &&
        !isDelegatedSubagent(row) &&
        (showArchived
          ? Boolean(row.archived)
          : isSearching || (!row.archived && normalizeSessionSource(row.source) !== 'cron')) &&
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
        : isSearching
          ? provisionalChats.filter(row => matches(row))
          : provisionalChats

    return provisional.length ? [...provisional, ...filtered] : filtered
  }, [
    dotStates,
    hideMessaging,
    isSearching,
    matches,
    provisionalChats,
    removed,
    searchRows,
    showArchived,
    statusFilter,
    statusOrArchivedFiltering
  ])
  const roster = useSimplifiedAgents(candidates)
  const include = view?.includeOwner
  const inScope = useCallback(
    (row: SessionInfo) => !include || include(sidebarSessionOwner(row, owner)),
    [include, owner]
  )
  const rows = useMemo(() => (include ? candidates.filter(inScope) : candidates), [candidates, inScope, include])
  const agents = useMemo(
    () =>
      include
        ? { ...roster, agents: roster.agents.filter(agent => include(canonicalSidebarOwner(agentOwner(agent)))) }
        : roster,
    [roster, include]
  )
  useIaSearchMetrics(trimmedQuery, search.pending, search.failed, rows.length)

  // Search keystrokes alone must not recompute the pin bucket, its keys or owner collisions.
  const pinnedBase = useMemo(
    () =>
      showArchived
        ? []
        : filterPortalSessions(
            simplifiedPins(all, pinIds, unconfirmed, pinWrites.value, ambientOwner, installIdOf, row =>
              isUnconfirmedPinWriteForRow(row, unconfirmed, installIdOf)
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
      showArchived,
      statusFilter,
      unconfirmed
    ]
  )
  const pinnedIds = useMemo(() => new Set(pinnedBase.map(row => sessionRowKey(row))), [pinnedBase])
  const ambiguousIds = useMemo(
    () => ambiguousSessionIds([...all, ...candidates], ambientOwner, installIdOf),
    [all, ambientOwner, candidates, installIdOf]
  )
  const shared = {
    contextSessions: all,
    searching: Boolean(query.trim()),
    markArchived: !showArchived,
    pinnedIds,
    pinPending: pinWrites.pending,
    onResumeSession: (id: string, row?: SessionInfo) => {
      // A provisional row has no stored conversation to resume: it fronts the
      // draft tab (or main workspace) that already owns the unsent prompt.
      if (row?.provisional) {
        openProvisionalChat(row.id)

        return
      }

      props.onResumeSession(id, row)
    },
    onDeleteSession: props.onDeleteSession,
    onArchiveSession: props.onArchiveSession,
    onBranchSession: props.onBranchSession,
    ambiguousIds,
    onUpdate: (row: SessionInfo, field: 'pinned' | 'unread', value: boolean) => {
      void updateRow(row, field, value)
    }
  }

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

  async function loadMore() {
    setLoadingMore(true)

    try {
      await Promise.all([
        props.onLoadMoreSessions(),
        ...(props.onLoadMoreMessaging ? pageableMessaging.map(platform => props.onLoadMoreMessaging!(platform)) : [])
      ])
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

      // Another machine's agent pages by its connection's window: the per-profile flags and messaging
      // totals describe only the window's own connection.
      if (agent.connectionId !== agents.owner) {
        return fullConnections.has(agent.connectionId ?? '')
      }

      return Boolean(truncated[profile]) || (!hideMessaging && (messagingPages.owners.has(profile) || unowned))
    },
    [agents, expanded, fullConnections, hiddenAgents, hideMessaging, messagingPages, showArchived, truncated]
  )

  const sectionRows = useMemo(() => {
    if (!group) {
      return []
    }

    return rows.filter(row => {
      const key = sessionAgentKey(row, owner)

      return (
        !row.provisional &&
        !pinnedIds.has(sessionRowKey(row)) &&
        agents.sessionsByAgent.has(key) &&
        !hiddenAgents.includes(key)
      )
    })
  }, [agents.sessionsByAgent, group, hiddenAgents, owner, pinnedIds, rows])

  // Only a chat listed twice above the agents can change which copy it keeps, so the selection and the
  // open tiles are read through those: opening, moving or binding any other chat leaves the sidebar alone.
  const listedTwice = useMemo(() => {
    const copies = new Map<string, string[]>()

    for (const row of [...pinnedBase, ...sectionRows]) {
      const chat = sessionPinId(row)
      copies.set(chat, [...(copies.get(chat) ?? []), row.id])
    }

    return new Set([...copies.values()].filter(ids => ids.length > 1).flat())
  }, [pinnedBase, sectionRows])
  const selectedTwinId = useStoreSelector($selectedStoredSessionId, id => (id && listedTwice.has(id) ? id : null))
  const openTwinTiles = useStoreSelector($sessionTiles, tiles =>
    JSON.stringify(
      tiles
        .filter(tile => listedTwice.has(tile.storedSessionId))
        .map(tile => [tile.storedSessionId, tile.runtimeId, tile.ownerRoute])
    )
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
    const open = new Set((JSON.parse(openTwinTiles) as [string][]).map(([storedSessionId]) => storedSessionId))

    if (selectedTwinId) {
      open.add(selectedTwinId)
    }

    return {
      installIdOf,
      // The click's own guard (simplified-session-list.tsx), so the kept copy is one it accepts.
      openable: (row: SessionInfo) => !open.has(row.id) || sessionOwnerOpenable(row.id, sessionOwnerRouteFromRow(row)),
      unusable
    }
  }, [fleetRoster, installIdOf, openTwinTiles, selectedTwinId])

  // Hidden agents drop out before the copies collapse, so a chat whose kept copy would sit under a
  // hidden agent still shows through its visible one.
  const pinned = useMemo(() => {
    const visible = pinnedBase.filter(
      row => inScope(row) && matches(row) && (query.trim() || !hiddenAgents.includes(sessionAgentKey(row, owner)))
    )
    return Array.from(sharedChatRoutes(visible, gateway, owner), ({ row }) =>
      isSearching ? withReportedActivity(row, search.reportedActivity) : row
    )
  }, [gateway, hiddenAgents, inScope, isSearching, matches, owner, pinnedBase, query, search.reportedActivity])

  const partition = useMemo(() => {
    const sections = new Map<string, { items: SidebarSession[]; list: SessionInfo[] }>()
    const listedAbove = group ? new Set(pinnedIds) : pinnedIds
    if (group) {
      for (const { row, copies } of sharedChatRoutes(sectionRows, gateway, owner)) {
        const state = dotStates[row.id] ?? 'idle'
        const item: SidebarSession = {
          sessionId: sessionPinId(row),
          ...sidebarSessionOwner(row, owner),
          source: normalizeSessionSource(row.source) ?? '',
          state,
          running: showsRunningArc(state),
          lastActiveMs: (row.last_active || row.started_at) * SECOND
        }
        const key = group(item)
        if (typeof key !== 'string' || !key) {
          continue
        }
        const bucket = sections.get(key) ?? { items: [], list: [] }
        bucket.items.push(item)
        bucket.list.push(row)
        sections.set(key, bucket)
        // A second route to the same chat must not leak back into an agent's list.
        listedAbove.add(sessionRowKey(row))
        copies?.forEach(copy => listedAbove.add(sessionRowKey(copy)))
      }
    }
    return { sections, listedAbove }
  }, [dotStates, gateway, group, owner, pinnedIds, sectionRows])

  return {
    t,
    all,
    query,
    setQuery,
    search,
    rows,
    shared,
    grouped: Boolean(group),
    partition,
    roster,
    agents,
    expanded,
    setExpanded,
    revealSession,
    loading: loading || (showArchived && archivedLoading),
    error,
    loadingMore,
    loadMore,
    resumePinned,
    ordering,
    turnActivity,
    statusFilter,
    showArchived,
    hideMessaging,
    messagingEligible,
    dotStates,
    filtering: filtering || Boolean(include),
    statusOrArchivedFiltering,
    pinned,
    agentHasMore
  }
}
