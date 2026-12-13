import { useStore } from '@nanostores/react'
import { type ComponentProps, type SetStateAction, useCallback, useEffect, useMemo, useState } from 'react'

import { mutateSessionHttp } from '@/api/sessions'
import { type SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { sessionMatchesSearch } from '@/lib/session-search'
import { allMessagingSessionSourceIds, normalizeSessionSource } from '@/lib/session-source'
import { DAY, SECOND } from '@/lib/time'
import { useStoreSelector } from '@/lib/use-session-slice'
import {
  $hiddenSidebarAgents,
  $portalAttentionSections,
  $portalOwnerFilter,
  $sidebarAgentExpanded,
  sidebarDeviceKey
} from '@/store/agent-sidebar-preferences'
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
import { machineOrderKey } from '@/store/portal-agent-order'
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
import { $sessionDotStateById, hasLiveTurn, showsRunningArc } from '@/store/session-dot-state'
import { $unconfirmedPinWrites } from '@/store/session-pin-sync'
import { $removedSessionIds } from '@/store/session-removal'
import { $sessionTiles, sessionOwnerOpenable } from '@/store/session-states'
import { $sessionWindows } from '@/store/session-windows'
import { $archivedSessions, $archivedSessionsLoading, loadArchivedSessions } from '@/store/sidebar-archive'
import { $sidebarEffectiveHideMessaging, $sidebarMessagingEligible } from '@/store/sidebar-messaging'

import { fullWindowConnections, messagingPageOwners } from './portal/agent-paging'
import { isDelegatedSubagent } from './portal/portal-branch-groups'
import { filterPortalSessions, hasPortalSessionFilter } from './portal/portal-session-filter'
import { openProvisionalChat, useProvisionalChats } from './provisional-chats'
import { sessionOwnerKey, sessionRowKey, useAmbientOwnerConnectionId } from './simplified-session-identity'
import { ambiguousSessionIds, sharedChatRoutes, simplifiedPins } from './simplified-session-model'
import { useIaSearchMetrics } from './use-ia-search-metrics'
import { agentKey, sessionAgentKey, type SimplifiedAgent, useSimplifiedAgents, useSimplifiedOwner } from './use-simplified-agents'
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
export function useAgentSidebar(props: ComponentProps<typeof ChatSidebar>) {
  const { t } = useI18n()
  const owner = useSimplifiedOwner()
  // The twin guard and the merged search rows read the ambient owner at render; subscribing
  // here keys their memos on it, so a connection switch cannot leave them on the old machine.
  const ambientOwner = useAmbientOwnerConnectionId()
  const pinWrites = useSimplifiedPinWrites(owner, props.onRetrySessions)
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
  const dotStates = useStore($sessionDotStateById)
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
  const connectionsRegistry = useStore($connectionsRegistry)
  const fleetRoster = useStore($fleetRoster)
  // The open tiles and the main chat decide which copy of a pinned chat the click guard accepts.
  const sessionTiles = useStore($sessionTiles)

  const setExpanded = (value: SetStateAction<Record<string, boolean>>) => {
    $sidebarAgentExpanded.set(typeof value === 'function' ? value($sidebarAgentExpanded.get()) : value)
  }

  const [revealSession, setRevealSession] = useState<{ key: string } | null>(null)
  const [loadingMore, setLoadingMore] = useState(false)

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
      .sort((a, b) => (b.last_active ?? b.started_at) - (a.last_active ?? a.started_at))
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

  const trimmedQuery = query.trim()
  const isSearching = Boolean(trimmedQuery)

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
  // Keep the complete roster for the picker and project claims, even when a device is filtered out.
  const roster = useSimplifiedAgents(candidates)
  const selection = useStore($portalOwnerFilter)
  const selected = useMemo(() => new Set(selection), [selection])
  const inScope = useCallback(
    (row: SessionInfo) =>
      !selected.size ||
      selected.has(sidebarDeviceKey(row.connection_id || owner)) ||
      selected.has(sessionAgentKey(row, owner)),
    [owner, selected]
  )
  const rows = useMemo(() => (selected.size ? candidates.filter(inScope) : candidates), [candidates, inScope, selected])
  const agents = useMemo(() => {
    if (!selected.size) {
      return roster
    }

    return {
      ...roster,
      agents: roster.agents.filter(
        agent => selected.has(sidebarDeviceKey(agent.connectionId)) || selected.has(agentKey(agent))
      )
    }
  }, [roster, selected])
  useIaSearchMetrics(trimmedQuery, search.pending, search.failed, rows.length)

  // Search keystrokes re-render this hook; the pin bucket, its key set and owner collisions only move
  // when the sessions, pins or filters they read from do.
  const pinnedBase = useMemo(
    () =>
      showArchived
        ? []
        : filterPortalSessions(
            simplifiedPins(all, pinIds, unconfirmed, pinWrites.value, ambientOwner),
            statusFilter,
            dotStates,
            hideMessaging
          ),
    [all, ambientOwner, dotStates, hideMessaging, pinIds, pinWrites.value, showArchived, statusFilter, unconfirmed]
  )
  const pinnedIds = useMemo(() => new Set(pinnedBase.map(row => sessionRowKey(row))), [pinnedBase])
  const ambiguousIds = useMemo(
    () => ambiguousSessionIds([...all, ...candidates], ambientOwner),
    [all, ambientOwner, candidates]
  )
  const shared = {
    contextSessions: all,
    searching: Boolean(query.trim()),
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
    const scope = { connectionId: row.connection_id || undefined, profile: row.profile || 'default' }

    try {
      if (field === 'pinned') {
        await pinWrites.setPinned(row, value)

        return
      }

      await mutateSessionHttp(row.id, 'PATCH', { [field]: value }, scope)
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
    if (row) {
      setRevealSession({ key: sessionRowKey(row) })
      const owner = row.connection_id || agents.owner
      setExpanded(current => ({
        ...current,
        [JSON.stringify(['gateway', machineOrderKey(owner)])]: true,
        [sessionAgentKey(row, agents.owner)]: true
      }))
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

  const attentionSections = useStore($portalAttentionSections) && !isSearching && !showArchived
  const attentionRows = useMemo(() => {
    if (!attentionSections) {
      return []
    }

    // Desktop and CLI chats are also stored as `local` or `gui` by the shared gateway.
    return rows.filter(row => {
      const key = sessionAgentKey(row, owner)

      return (
        !row.provisional &&
        !pinnedIds.has(sessionRowKey(row)) &&
        ['acp', 'cli', 'desktop', 'gui', 'local', 'tui'].includes(normalizeSessionSource(row.source) ?? '') &&
        agents.sessionsByAgent.has(key) &&
        !hiddenAgents.includes(key)
      )
    })
  }, [agents.sessionsByAgent, attentionSections, hiddenAgents, owner, pinnedIds, rows])

  // Only twins in a shared section can change which copy it keeps. All other selection
  // stays local to the affected lists, including twins in the ordinary per-agent view.
  const selectedTwinId = useStoreSelector($selectedStoredSessionId, id =>
    id && ambiguousIds.has(id) && (pinnedBase.some(row => row.id === id) || attentionRows.some(row => row.id === id))
      ? id
      : null
  )

  // Which gateway each connection reaches, by its install id: the roster's live answer, else the one
  // the registry recorded. Two connections to one gateway share it. A connection is unusable while
  // unreachable or signed out: it may list the chat but cannot open it.
  const gateway = useMemo(() => {
    const ids = new Map<string, string>()
    const unusable = new Set<string>()

    for (const connection of connectionsRegistry?.connections ?? []) {
      if (connection.installId) {
        ids.set(connection.id, connection.installId)
      }
    }

    for (const source of fleetRoster?.sources ?? []) {
      if (source.installId) {
        ids.set(source.connectionId, source.installId)
      }

      if (!source.reachable || source.needsSignIn) {
        unusable.add(source.connectionId)
      }
    }

    // Only an open chat (a tile or the main chat) is held to one route.
    const open = new Set(sessionTiles.map(tile => tile.storedSessionId))

    if (selectedTwinId) {
      open.add(selectedTwinId)
    }

    return {
      installIdOf: (connectionId: string) => ids.get(connectionId),
      // The click's own guard (simplified-session-list.tsx), so the kept copy is one it accepts.
      openable: (row: SessionInfo) => !open.has(row.id) || sessionOwnerOpenable(row.id, sessionOwnerRouteFromRow(row)),
      unusable
    }
  }, [connectionsRegistry, fleetRoster, selectedTwinId, sessionTiles])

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

  const [lastExpiry, setLastExpiry] = useState(0)
  const attention = useMemo(() => {
    const active: SessionInfo[] = []
    const earlier: SessionInfo[] = []
    const working: SessionInfo[] = []
    const now = Math.max(Date.now(), lastExpiry)
    let nextExpiry = Infinity
    const listedAbove = attentionRows.length ? new Set(pinnedIds) : pinnedIds

    for (const { row, copies } of sharedChatRoutes(attentionRows, gateway, owner)) {
      // Match the row spinner: is_active can stay true for five minutes after a turn ends.
      const state = dotStates[row.id] ?? 'idle'
      // Earlier is still in the queue. Keep every route out of the agent lists.
      listedAbove.add(sessionRowKey(row))
      copies?.forEach(copy => listedAbove.add(sessionRowKey(copy)))
      if (!hasLiveTurn(state)) {
        const expires = (row.last_active || row.started_at) * SECOND + 3 * DAY
        if (expires <= now) {
          earlier.push(row)
          continue
        }

        nextExpiry = Math.min(nextExpiry, expires)
      }

      const section = showsRunningArc(state) ? working : active
      section.push(row)
    }

    return { active, earlier, working, listedAbove, nextExpiry, enabled: attentionSections }
  }, [attentionRows, attentionSections, dotStates, gateway, lastExpiry, owner, pinnedIds])
  // A quiet window only needs a wakeup when the next idle chat moves to Earlier.
  useEffect(() => {
    const deadline = attention.nextExpiry
    if (!Number.isFinite(deadline)) {
      return
    }

    // Bound the timeout even if a remote gateway's clock is far ahead.
    const wake = Math.min(deadline, Math.max(Date.now(), lastExpiry) + 3 * DAY)
    const timer = window.setTimeout(() => setLastExpiry(wake), wake - Date.now())
    return () => window.clearTimeout(timer)
  }, [attention.nextExpiry, lastExpiry])

  return {
    t,
    all,
    query,
    setQuery,
    search,
    rows,
    shared,
    agents,
    roster,
    expanded,
    setExpanded,
    revealSession,
    loading: loading || (showArchived && archivedLoading),
    error,
    loadingMore,
    loadMore,
    resumePinned,
    ordering,
    statusFilter,
    showArchived,
    hideMessaging,
    messagingEligible,
    dotStates,
    filtering: filtering || selected.size > 0,
    statusOrArchivedFiltering,
    pinned,
    attention,
    agentHasMore
  }
}
