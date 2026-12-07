import { useCallback, useEffect, useLayoutEffect, useRef } from 'react'

import { ambientOwnerConnectionId } from '@/api/client'
import { getApiRequestConnection, listAllProfileSessions, listSidebarSessions, type SessionInfo } from '@/hermes'
import { sameCronSignature } from '@/lib/session-signatures'
import {
  isMessagingSource,
  LOCAL_SESSION_SOURCE_IDS,
  MESSAGING_SESSION_SOURCE_IDS,
  normalizeSessionSource
} from '@/lib/session-source'
import { latestCoveredRows } from '@/store/covered-session-rows'
import { nextDeltaFenceTick } from '@/store/delta-refresh-watermarks'
import { gatewayActivationEpoch } from '@/store/gateway'
import { currentGatewaySwitchToken, isCurrentGatewaySwitch } from '@/store/gateway-switch'
import { captureIaPinCounts } from '@/store/ia-pin-metrics'
import {
  $pinnedSessionIds,
  $sessionsLimit,
  $sidebarFiltersActive,
  bumpSessionsLimit,
  raiseSessionsLimit,
  SIDEBAR_FILTERED_PAGE_SIZE,
  SIDEBAR_SESSIONS_PAGE_SIZE
} from '@/store/layout'
import { captureMembershipWriteEpoch, keepLandedPortalMemberships } from '@/store/portal-projects-sync'
import { messagingTotalsKey, normalizeProfileKey, sidebarProfileForScope } from '@/store/profile'
import {
  $messagingSessions,
  $selectedStoredSessionId,
  $sessions,
  carryForwardFailedProfileSessions,
  CRON_SECTION_LIMIT,
  keepFailedProfileMeta,
  mergeSessionPage,
  MESSAGING_SECTION_LIMIT,
  type MessagingListServer,
  messagingListServerForFetch,
  setCorruptSessionStores,
  setCronSessions,
  setMessagingListServer,
  setMessagingPlatformTotals,
  setMessagingSessions,
  setMessagingTruncated,
  setSessionProfilesFailed,
  setSessionProfilesTruncated,
  setSessionProfilesUsage,
  setSessions,
  setSessionsLoadError,
  setSessionsLoading,
  stampMessagingRowsWithListServer
} from '@/store/session'
import { sessionIdsOutsideSource } from '@/store/session-live-source'
import { messagingWindowEdge, reconcileMessagingRefresh } from '@/store/session-messaging-pages'
import {
  $removedSessionIds,
  captureSessionTombstoneGenerations,
  sessionRemovalIntersected,
  type SessionTombstoneGenerationSnapshot,
  tombstoneRowIds
} from '@/store/session-removal'
import { $sessionTiles, $workingSessionIds, getRecentlySettledSessionIds } from '@/store/session-states'
import {
  ensureSidebarSnapshotForScope,
  finishSidebarSnapshotRefresh,
  isSidebarSnapshotLive,
  isSidebarSnapshotPainted,
  markSidebarSnapshotLive,
  sidebarSnapshotScopeForProfile
} from '@/store/sidebar-snapshot'

import { refreshCronJobs as refreshCronJobsStore } from '../../cron/cron-actions'

import {
  botModeFetchScope,
  sidebarFetchProfile,
  sidebarRetryProfiles,
  watchSidebarFetchProfile
} from './bot-mode-fetch-scope'
import { recordListSliceRefreshCommit } from './session-list-refresh-coverage'

// The recents list is local-only: cron rows have their own section, kanban
// dispatcher workers are read on the board, finite one-shot runs (`hermes -z`,
// `chat -q`) are not conversations, and each messaging platform
// (telegram, discord, …) is fetched separately into its own self-managed
// sidebar section (refreshMessagingSessions). Excluding them here keeps
// "Load more" paging through interactive local chats instead of
// interleaving gateway threads that bury them. ACP rows are editor-driven
// conversations: every editor wake mints an auto-titled row, so they would
// bury local chats — and they were never ended before #118216, which also
// kept prune/archive away from them.
const SIDEBAR_EXCLUDED_SOURCES = [
  'acp',
  'cron',
  'kanban',
  'oneshot',
  'subagent',
  'tool',
  ...MESSAGING_SESSION_SOURCE_IDS
]

// The messaging slice is the inverse: drop cron + every local source so only
// external-platform conversations remain, then split per platform in the UI.
const MESSAGING_EXCLUDED_SOURCES = ['cron', ...LOCAL_SESSION_SOURCE_IDS]

// Drop rows the user just deleted/archived: ANY list fetch (full refresh,
// "Load more" paging, a per-platform messaging page, the cron slice) can race
// an in-flight delete RPC, and the backend page still carries the doomed row
// until the DELETE commits — so it flashed back into the sidebar (#50928).
// Honoring the optimistic tombstone at every ingestion point keeps the removal
// stable; the tombstone self-clears once projects.tree confirms the delete,
// and a failed delete untombstones immediately, so nothing is filtered on the
// non-destructive paths. A tombstone matches the row on ANY id the
// conversation has answered to (tip, root, and every intermediate lineage
// segment) — armed on one name, it must still catch the same conversation
// returning under another (#123685).
type ScopedProfileScanError = { connection_id?: string; error?: string; profile?: string }

/** Keep only errors belonging to `primaryConnectionId` (or untagged errors,
 *  which come from the primary gateway) for profile-name-only stores like
 *  `$sessionProfilesFailed` and `profiles_truncated` / `profiles_usage`. */
function ownerScopedProfileErrors<T extends ScopedProfileScanError>(
  errors: T[] | null | undefined,
  primaryConnectionId: null | string
): T[] | undefined {
  if (!errors?.length) {
    return undefined
  }

  const owner = (primaryConnectionId ?? '').trim() || 'local'
  const scoped = errors.filter(error => ((error.connection_id ?? '').trim() || owner) === owner)

  return scoped.length > 0 ? scoped : undefined
}

function carryForwardOwnedProfileErrors(
  previous: SessionInfo[],
  incoming: SessionInfo[],
  errors: ScopedProfileScanError[] | null | undefined,
  defaultOwner: null | string
): SessionInfo[] {
  if (!errors?.length || previous.length === 0) {
    return incoming
  }

  const fallbackOwner = (defaultOwner ?? '').trim() || 'local'
  const byOwner = new Map<string, ScopedProfileScanError[]>()

  for (const error of errors) {
    const owner = (error.connection_id ?? '').trim() || fallbackOwner
    const group = byOwner.get(owner)

    if (group) {
      group.push(error)
    } else {
      byOwner.set(owner, [error])
    }
  }

  const recency = (session: SessionInfo): number => Math.max(session.last_active || 0, session.started_at || 0)
  const ownerOf = (session: SessionInfo): string => (session.connection_id ?? '').trim() || 'local'
  let next = incoming

  for (const [owner, ownerErrors] of byOwner) {
    const ownedPrevious = previous.filter(session => ownerOf(session) === owner)
    const ownedIncoming = next.filter(session => ownerOf(session) === owner)
    const otherIncoming = next.filter(session => ownerOf(session) !== owner)
    const carriedOwner = carryForwardFailedProfileSessions(ownedPrevious, ownedIncoming, ownerErrors)

    if (carriedOwner !== ownedIncoming) {
      next = [...otherIncoming, ...carriedOwner].sort((a, b) => recency(b) - recency(a))
    }
  }

  return next
}

/** Carry forward rows from uncovered gateways using connection-scoped identity
 *  (`connection_id + profile + id`) so a healthy copy on another gateway with
 *  the same profile and session id never suppresses an offline gateway's copy. */
function carryForwardUncoveredConnections(
  coveredPrevious: SessionInfo[],
  incoming: SessionInfo[],
  uncovered: readonly string[] | undefined
): SessionInfo[] {
  if (!uncovered?.length || coveredPrevious.length === 0) {
    return incoming
  }

  const unread = new Set(uncovered)
  const keyOf = (session: SessionInfo): string =>
    `${(session.connection_id ?? '').trim() || 'local'}\0${(session.profile ?? '').trim() || 'default'}\0${session.id}`
  const incomingKeys = new Set(incoming.map(keyOf))
  const carried: SessionInfo[] = []

  for (const session of coveredPrevious) {
    const owner = (session.connection_id ?? '').trim() || 'local'

    if (session.hidden || !unread.has(owner) || incomingKeys.has(keyOf(session))) {
      continue
    }

    incomingKeys.add(keyOf(session))
    carried.push(session)
  }

  if (carried.length === 0) {
    return incoming
  }

  const recency = (session: SessionInfo): number => Math.max(session.last_active || 0, session.started_at || 0)

  return [...incoming, ...carried].sort((a, b) => recency(b) - recency(a))
}

function dropTombstoned(sessions: SessionInfo[]): SessionInfo[] {
  const tombstones = $removedSessionIds.get()

  if (!tombstones.size) {
    return sessions
  }

  const tombstoned = (session: SessionInfo): boolean => tombstoneRowIds(session).some(id => tombstones.has(id))

  const kept = sessions.filter(session => !tombstoned(session))

  return kept.length === sessions.length ? sessions : kept
}

// A fetch whose page was READ before an archive/delete committed can land
// after the projects.tree prune has already dropped the tombstone (the tree is
// right to prune — the id is gone from its snapshot), so `dropTombstoned` has
// nothing left to honor and the stale row resurrected through the keep set
// (#123685). The tombstone's generation counter survives the prune: capture it
// at fetch start, and reject any row whose removal lifecycle moved toward
// removal underneath the request. A release edge (failed RPC, unarchive)
// re-admits the row as before.
function dropRemovalRaced(sessions: SessionInfo[], snapshot: SessionTombstoneGenerationSnapshot): SessionInfo[] {
  const raced = (session: SessionInfo): boolean =>
    tombstoneRowIds(session).some(id => sessionRemovalIntersected(snapshot, id))

  const kept = sessions.filter(session => !raced(session))

  return kept.length === sessions.length ? sessions : kept
}

/** Publish a messaging refresh page and report whether it hit the cap. A
 *  capped page keeps the rows "Load more" paged in past it (see
 *  {@link reconcileMessagingRefresh}); `fetched` is the raw page before the
 *  messaging-source filter and any carried-forward rows: the cap applies to
 *  its length and the window's edge is read from it. */
function publishMessagingRefresh(
  rows: SessionInfo[],
  fetched: readonly SessionInfo[] | undefined,
  profileScope: string,
  sessionProfile: string,
  listServer: MessagingListServer | null
): { carried: SessionInfo[]; truncated: boolean } {
  const windowEdge = messagingWindowEdge(fetched, MESSAGING_SECTION_LIMIT)

  const scope = {
    connectionId: listServer?.connectionId ?? null,
    profile: botModeFetchScope(profileScope)?.displayProfile ?? sessionProfile
  }

  let carried: SessionInfo[] = []
  setMessagingSessions(prev => {
    const next = reconcileMessagingRefresh(prev, rows, windowEdge, scope)
    // reconcileMessagingRefresh returns [...rows, ...paged]; everything past rows.length
    // is a Load-more survivor carried forward from `prev` without a fresh server row.
    carried = next.slice(rows.length)

    return sameCronSignature(prev, next) ? prev : next
  })

  return { carried, truncated: windowEdge !== null }
}

// Rows a session refresh must preserve even if the aggregator omits them:
// in-flight first turns (message_count 0), pinned rows aged off the page, the
// actively-viewed chat (its "working" flag clears a beat before the aggregator
// sees the persisted row), and sessions whose turn just settled (same race, but
// for a chat the user has already navigated away from). `listProfile` is the
// profile the page lists ('all' = the unified view). Pass `scope` to only
// keep the active row when it belongs to the profile being paged.
function sessionsToKeep(listProfile: string, scope?: string): Set<string> {
  // A gateway PICK is a live activation: the outgoing backend keeps its socket
  // and its turns stay busy in the mirror (the fleet rail reports them there).
  // A scoped page belongs to the backend it was fetched from, so a row that is
  // busy on another one is not "live, not listed yet" — it is that backend's
  // conversation. Keeping it paints it into this sidebar as if it lived here;
  // the turn itself is untouched either way, only the row is dropped. The same
  // goes for a turn there that finished a beat before this page landed. The
  // unified view lists every connected gateway's chats, so there every live
  // row is this list's own. The source is the fetch's own request scope
  // (`'local'` for the local pool), which switches ahead of `$connection`.
  const foreign = new Set(listProfile === 'all' ? [] : sessionIdsOutsideSource(ambientOwnerConnectionId()))
  const local = (id: string) => !foreign.has(id)

  const keep = new Set<string>([
    ...$workingSessionIds.get().filter(local),
    ...$pinnedSessionIds.get(),
    ...getRecentlySettledSessionIds().filter(local)
  ])

  // Open tiles are user-visible state exactly like the selected row: a branch
  // child is a DRAFT until its first real turn, so the aggregator can't return
  // it — without this the next background refresh silently dropped the
  // optimistic `draft: branch #N` row while its tab was open, and the sidebar
  // showed no trace of the branch until first send.
  for (const tile of $sessionTiles.get()) {
    keep.add(tile.storedSessionId)
  }

  const active = $selectedStoredSessionId.get()

  if (active) {
    const session = scope ? $sessions.get().find(s => s.id === active) : null

    if (!scope || !session || normalizeProfileKey(session.profile) === scope) {
      keep.add(active)
    }
  }

  return keep
}

interface RefreshSnapshot {
  /** A live page (populated or explicitly empty) already settled for this scope. */
  live: boolean
  /** Rows on screen came from the cache when this refresh opened. */
  painted: boolean
  scope: null | string
}

/** Paint the cached page for the refresh's (machine, profile) before its RPC
 *  leaves. No descriptor observed yet means no machine coordinate, so the
 *  cache is a no-op until one lands. */
function openRefreshSnapshot(sessionProfile: string): RefreshSnapshot {
  const scope = sidebarSnapshotScopeForProfile(sessionProfile)

  if (scope) {
    ensureSidebarSnapshotForScope(scope)
  }

  return {
    live: scope !== null && isSidebarSnapshotLive(scope),
    painted: scope !== null && isSidebarSnapshotPainted(scope),
    scope
  }
}

/** Re-read the scope for the connection serving the NEXT attempt: a gateway
 *  activation can re-point the window mid-request, and the page must be cached
 *  under the machine that answered it. */
function retargetRefreshSnapshot(snapshot: RefreshSnapshot, sessionProfile: string): void {
  const scope = sidebarSnapshotScopeForProfile(sessionProfile)

  if (scope === snapshot.scope) {
    return
  }

  snapshot.scope = scope

  if (scope) {
    ensureSidebarSnapshotForScope(scope)
  }

  snapshot.live = scope !== null && isSidebarSnapshotLive(scope)
  snapshot.painted = scope !== null && isSidebarSnapshotPainted(scope)
}

/** Whether a refresh should arm the sidebar's loading flag: initial empty loads
 *  (never yet settled live) and provisional cache paints need it; settled live
 *  lists (populated or explicitly empty) refresh silently. */
function shouldRaiseSessionsLoading(snapshot: RefreshSnapshot): boolean {
  return ($sessions.get().length === 0 && !snapshot.live) || snapshot.painted
}

/** Whether a hard failure or retryable scan error should surface the Retry
 *  banner: any refresh over an empty list (including a previously settled empty
 *  list) or over provisional cache-painted rows must still offer Retry, whereas
 *  failures over already-populated live rows leave those rows undisturbed. */
function shouldOfferEmptyListRetry(showLoading: boolean): boolean {
  return showLoading || $sessions.get().length === 0
}

/** Arm the sidebar's loading/error flags before a refresh leaves. */
function beginRefreshLoadingUi(showLoading: boolean, surfaceEmptyError: boolean, shouldPublish: () => boolean): void {
  if (!shouldPublish()) {
    return
  }

  if (surfaceEmptyError) {
    setSessionsLoadError(false)
  }

  if (showLoading) {
    setSessionsLoading(true)
  }
}

/** Cache-painted failure surface: a provisional list must still surface a hard
 *  failure instead of silently keeping stale rows. */
function noteSnapshotFailure(owns: boolean, showLoading: boolean, snapshot: RefreshSnapshot): void {
  if (!owns) {
    return
  }

  if (showLoading || snapshot.painted || (snapshot.scope !== null && isSidebarSnapshotPainted(snapshot.scope))) {
    setSessionsLoadError(true)
  }
}

/** Cache-written error surface: a provisional list must still surface a hard
 *  failure instead of silently keeping stale rows. */
function shouldSurfaceSessionsLoadError(args: {
  loading: boolean
  recentsErrors: Array<{ profile?: string }> | undefined
  recentsSessions: SessionInfo[] | undefined
  scopedRetry: boolean
  snapshot: RefreshSnapshot
  storage: Record<string, string> | undefined
}): boolean {
  const provisional =
    args.loading ||
    args.snapshot.painted ||
    (args.snapshot.scope !== null && isSidebarSnapshotPainted(args.snapshot.scope))
  const retryable =
    Boolean(args.scopedRetry) ||
    Boolean(
      args.recentsErrors?.filter(error => error.profile === undefined || !args.storage?.[error.profile]).length
    )

  return provisional && retryable && (args.recentsSessions?.length ?? 0) === 0
}

/** Adopt the live page as the cache only for the scope that actually answered,
 *  and never when the scope failed with no authoritative rows (that failure
 *  would erase a good cache). */
function markSnapshotIfAuthoritative(args: {
  committed: SessionInfo[] | null
  errors: Array<{ profile?: string }> | undefined
  recentsSessions: SessionInfo[] | undefined
  sessionProfile: string
  snapshot: RefreshSnapshot
}): void {
  if (args.snapshot.scope === null) {
    return
  }

  if (args.errors?.length && (args.recentsSessions?.length ?? 0) === 0) {
    return
  }

  if (sidebarSnapshotScopeForProfile(args.sessionProfile) !== args.snapshot.scope) {
    return
  }

  markSidebarSnapshotLive(args.snapshot.scope, args.committed)
}

/** Finish the scope that actually served the request, never an obsolete one. */
function finishRefreshSnapshot(snapshot: RefreshSnapshot, owns: boolean): void {
  if (owns && snapshot.scope) {
    finishSidebarSnapshotRefresh(snapshot.scope)
  }
}

interface UseSessionListActionsArgs {
  profileScope: string
}

/** Owns the sidebar's session-list fetching + paging: recents, cron runs/jobs,
 *  and the per-platform messaging slices. Returns the callbacks the controller
 *  wires into the sidebar and refresh effects. */
export function useSessionListActions({ profileScope }: UseSessionListActionsArgs) {
  const profileScopeRef = useRef(profileScope)
  const loadMoreMessagingRequestRef = useRef<Record<string, number>>({})
  const refreshMessagingSessionsRequestRef = useRef(0)
  const refreshSessionsRequestRef = useRef(0)

  useLayoutEffect(() => {
    profileScopeRef.current = profileScope
  }, [profileScope])

  /** Refresh the active profile's messaging-platform sidebar slice. In Bot
   *  Mode with a selected bot, refresh THAT bot's profile instead — its
   *  Telegram DM-topic threads live there, invisible under the ambient scope
   *  (#126732). */
  const refreshMessagingSessions = useCallback(async () => {
    const sessionProfile = sidebarFetchProfile(profileScope)

    // A callback captured before a profile switch may still be queued by an
    // event subscription. Do not let it start a request against the old scope.
    // In Bot Mode the scope is the selected bot: a bot switch voids the page
    // the same way a profile switch does.
    if (sidebarFetchProfile(profileScopeRef.current) !== sessionProfile) {
      return
    }

    const requestId = refreshMessagingSessionsRequestRef.current + 1
    refreshMessagingSessionsRequestRef.current = requestId

    // Same removal-race guard as the recents refresh (#123685).
    const removalSnapshot = captureSessionTombstoneGenerations()

    const owns = () =>
      refreshMessagingSessionsRequestRef.current === requestId &&
      sidebarFetchProfile(profileScopeRef.current) === sessionProfile

    let listServer: MessagingListServer | null = null
    let fetchStartedAt = 0
    let fetchConn: null | string = null

    const fetchPage = () => {
      fetchStartedAt = nextDeltaFenceTick()
      fetchConn = getApiRequestConnection()
      listServer = messagingListServerForFetch(sessionProfile, fetchConn)

      return listAllProfileSessions(MESSAGING_SECTION_LIMIT, 1, 'exclude', 'recent', sessionProfile, {
        excludeSources: MESSAGING_EXCLUDED_SOURCES
      })
    }

    try {
      let activationEpoch = gatewayActivationEpoch()
      let result = await fetchPage()

      // Same re-read as refreshSessions: a mid-request activation voids this
      // page, and nothing else asks again when the route atoms did not move.
      while (owns() && gatewayActivationEpoch() !== activationEpoch) {
        activationEpoch = gatewayActivationEpoch()
        result = await fetchPage()
      }

      if (!owns()) {
        return
      }

      // Drop any non-messaging source the broad exclude didn't catch (custom
      // sources) — those stay in local recents, not a platform section.
      const page = stampMessagingRowsWithListServer(result.sessions.filter(s => isMessagingSource(s.source)), listServer)
      const previousMessaging = $messagingSessions.get()
      const previousMessagingRows = new Set(previousMessaging)
      const fetchedMessagingRows = new Set(page)
      const carriedPage = carryForwardOwnedProfileErrors(previousMessaging, page, result.errors, fetchConn)
      const rows = dropRemovalRaced(dropTombstoned(carryForwardUncoveredConnections(
        latestCoveredRows('messaging', previousMessaging, carriedPage, result.uncovered_connections),
        carriedPage,
        result.uncovered_connections
      )), removalSnapshot)
      const failedCarriedMessaging = rows.filter(
        row => previousMessagingRows.has(row) && !fetchedMessagingRows.has(row)
      )

      setMessagingListServer(listServer)

      const { carried: carriedMessaging, truncated } = publishMessagingRefresh(
        rows,
        result.sessions,
        profileScope,
        sessionProfile,
        listServer
      )
      recordListSliceRefreshCommit('messaging', {
        carriedRows: [...failedCarriedMessaging, ...carriedMessaging],
        connectionId: fetchConn,
        errors: ownerScopedProfileErrors(result.errors, fetchConn),
        fetchedRows: page,
        sessionProfile,
        startedAt: fetchStartedAt,
        uncoveredConnections: result.uncovered_connections
      })
      // Hit the cap → at least one platform may have more on disk than loaded,
      // so platform sections offer their own per-platform "load more".
      setMessagingTruncated(truncated)
    } catch {
      // Non-fatal: the messaging sections just stay empty/stale.
    }
  }, [profileScope])

  /** Page one messaging platform without replacing another platform's rows.
   *  In Bot Mode with a selected bot, pages THAT bot's profile (fetch via its
   *  logical route, match rows by its backend target) so its Telegram threads
   *  page without switching the ambient scope (#126732). */
  const loadMoreMessagingForPlatform = useCallback(
    async (platform: string) => {
      const sessionProfile = sidebarFetchProfile(profileScope)
      const displayProfile = botModeFetchScope(profileScope)?.displayProfile ?? sessionProfile

      if (sidebarFetchProfile(profileScopeRef.current) !== sessionProfile) {
        return
      }

      // Totals are keyed by the backend profile rows carry, so the render
      // lookup (display scope) hits what this fetch stores.
      const requestKey = messagingTotalsKey(displayProfile, platform)
      const requestId = (loadMoreMessagingRequestRef.current[requestKey] ?? 0) + 1
      loadMoreMessagingRequestRef.current[requestKey] = requestId

      const inProfile = (s: SessionInfo) =>
        displayProfile === 'all' || normalizeProfileKey(s.profile) === displayProfile

      const inPlatform = (s: SessionInfo) => normalizeSessionSource(s.source) === platform && inProfile(s)
      const loaded = $messagingSessions.get().filter(inPlatform).length

      // Same removal-race guard as the recents refresh: this page was read
      // before an archive could commit and can outlive the tombstone prune.
      const removalSnapshot = captureSessionTombstoneGenerations()

      const owns = () =>
        loadMoreMessagingRequestRef.current[requestKey] === requestId &&
        sidebarFetchProfile(profileScopeRef.current) === sessionProfile

      let listServer: MessagingListServer | null = null

      let fetchConn: null | string = null

      const fetchPage = () => {
        fetchConn = getApiRequestConnection()
        listServer = messagingListServerForFetch(sessionProfile, fetchConn)

        return listAllProfileSessions(loaded + SIDEBAR_SESSIONS_PAGE_SIZE, 1, 'exclude', 'recent', sessionProfile, {
          source: platform
        })
      }

      let result

      try {
        let activationEpoch = gatewayActivationEpoch()
        result = await fetchPage()

        while (owns() && gatewayActivationEpoch() !== activationEpoch) {
          activationEpoch = gatewayActivationEpoch()
          result = await fetchPage()
        }
      } catch {
        // Non-fatal: leave the platform's loaded rows and total unchanged.
        return
      }

      if (!owns()) {
        return
      }

      const incoming = dropRemovalRaced(dropTombstoned(
        stampMessagingRowsWithListServer(result.sessions.filter(inPlatform), listServer)
      ), removalSnapshot)

      setMessagingListServer(listServer)

      setMessagingSessions(prev => [
        ...prev.filter(s => !inPlatform(s)),
        ...mergeSessionPage(
          prev.filter(inPlatform),
          carryForwardUncoveredConnections(
            prev.filter(inPlatform),
            carryForwardOwnedProfileErrors(prev.filter(inPlatform), incoming, result.errors, fetchConn),
            result.uncovered_connections
          ),
          sessionsToKeep(displayProfile)
        )
      ])

      const total = result.total ?? incoming.length

      // The all-profiles total spans every profile; each profile's share, stored under the key a
      // concrete scope reads, says whose agent the unloaded chats page into (HADESK-268).
      const shares =
        displayProfile === 'all'
          ? Object.entries(result.profile_totals ?? {}).map(([profile, count]) => [
              messagingTotalsKey(normalizeProfileKey(profile), platform),
              count
            ])
          : []

      setMessagingPlatformTotals(prev => ({
        ...prev,
        ...Object.fromEntries(shares),
        [requestKey]: Math.max(total, incoming.length)
      }))
    },
    [profileScope]
  )

  /** Refresh cron jobs only while the profile that requested them remains active.
   *  Jobs stay on the ambient profile in Bot Mode: the jobs overlay, Run now
   *  and Manage all write `$cronJobs` for `$profileScope`, so a bot-scoped
   *  list here would be replaced by their next refresh. */
  const refreshCronJobs = useCallback(async () => {
    const sessionProfile = sidebarProfileForScope(profileScope)

    if (sidebarProfileForScope(profileScopeRef.current) !== sessionProfile) {
      return
    }

    try {
      await refreshCronJobsStore(sessionProfile)
    } catch {
      // Non-fatal: the cron section just keeps its last-known jobs.
    }
  }, [profileScope])

  /** Refresh every sidebar session slice without committing an obsolete profile response.
   *  In Bot Mode with a selected bot, scope the whole payload to THAT bot's
   *  profile (fetch via its logical route) so its Telegram threads land in
   *  the messaging slice instead of the ambient profile's (#126732). */
  const refreshSessions = useCallback(
    async (shouldPublish: () => boolean = () => true) => {
      const sessionProfile = sidebarFetchProfile(profileScope)
      // Failure maps are keyed by the backend name too (a remote alias fetches as the alias).
      const retryProfiles = sidebarRetryProfiles(profileScope)

      if (!shouldPublish() || sidebarFetchProfile(profileScopeRef.current) !== sessionProfile) {
        return
      }

      // Paint the last page for this exact (machine, profile) before the RPC
      // leaves: a cold launch or a context switch shows populated rows while
      // the live list is still in flight. Live rows are never replaced.
      const snapshot = openRefreshSnapshot(sessionProfile)

      const requestId = refreshSessionsRequestRef.current + 1
      refreshSessionsRequestRef.current = requestId
      const switchToken = currentGatewaySwitchToken()
      // The loading flag exists to drive the initial skeletons (they only render
      // while the list is empty). Turn-complete / reconnect refreshes over a
      // populated or already-settled live empty list must not flip it true→false
      // and flash skeletons for no visible change.
      // A cache-painted page is provisional: until a live page lands, a hard
      // failure still needs the retry surface, hence the painted arm.
      const showLoading = shouldRaiseSessionsLoading(snapshot)
      const surfaceEmptyError = shouldOfferEmptyListRetry(showLoading)
      beginRefreshLoadingUi(showLoading, surfaceEmptyError, shouldPublish)

      const owns = () =>
        shouldPublish() &&
        refreshSessionsRequestRef.current === requestId &&
        sidebarFetchProfile(profileScopeRef.current) === sessionProfile

      // Snapshot the removal lifecycle BEFORE the first read: a page read
      // pre-archive-commit can land post-prune, and only the generation
      // delta (not tombstone membership) still names the doomed row then.
      const removalSnapshot = captureSessionTombstoneGenerations()
      // Same for project moves: a page read before a membership write landed still has the old
      // `project_id`, and must not put the chat back in its old project. Re-taken per request
      // (`fetchPage`), so a re-read page owns every move that landed before it was asked for.
      let membershipEpoch = captureMembershipWriteEpoch()
      const recordPinCounts = captureIaPinCounts(sessionProfile)

      try {
        const limit = $sessionsLimit.get()

        // Require at least one message so abandoned/empty "Untitled" drafts (one
        // was created per TUI/desktop launch before the lazy-create fix) don't
        // clutter the sidebar.
        // Unified cross-profile list (served read-only off each profile's
        // state.db; no per-profile backend is spawned). Single-profile users get
        // the same rows tagged profile="default".
        // Scope every sidebar slice to the active profile (not always 'all') so a profile
        // with few recent sessions isn't windowed out of the cross-profile
        // recency page and never inherits another profile's cron or messaging
        // sections. ALL_PROFILES remains the explicit unified view.
        // Batched: one request opens each profile DB once and returns all three
        // source-scoped slices, instead of three separate listAllProfileSessions
        // calls that each reopened + re-counted every profile DB per refresh.
        let listServer: MessagingListServer | null = null
        let fetchStartedAt = 0
        let fetchConn: null | string = null

        const fetchPage = () => {
          fetchStartedAt = nextDeltaFenceTick()
          fetchConn = getApiRequestConnection()
          retargetRefreshSnapshot(snapshot, sessionProfile)
          listServer = messagingListServerForFetch(sessionProfile, fetchConn)
          membershipEpoch = captureMembershipWriteEpoch()

          return listSidebarSessions({
            recentsProfile: sessionProfile,
            recentsLimit: limit,
            recentsExclude: SIDEBAR_EXCLUDED_SOURCES,
            cronLimit: CRON_SECTION_LIMIT,
            messagingLimit: MESSAGING_SECTION_LIMIT,
            messagingExclude: MESSAGING_EXCLUDED_SOURCES
          })
        }

        let activationEpoch = gatewayActivationEpoch()
        let result = await fetchPage()

        // A gateway activation that landed mid-request voids this page: it may
        // describe the source the window just left. But every activation bumps
        // the epoch, including a re-activation of the route already in front
        // (a resume or profile click through ensureGatewayAgent), and those
        // move no route atom, so no effect asks for the list again. Dropping
        // the page there left the sidebar on "No sessions" while the backend
        // held the rows (#67600). Still the newest refresh for this scope, so
        // re-read under the current epoch instead.
        while (owns() && gatewayActivationEpoch() !== activationEpoch) {
          activationEpoch = gatewayActivationEpoch()
          result = await fetchPage()
        }

        if (owns()) {
          recordPinCounts(result)
          const recents = result.recents
          const recentsErrors = recents.errors ?? result.errors
          const primaryRecentsErrors = ownerScopedProfileErrors(recentsErrors, fetchConn)

          const scopedRetry =
            recents.retry === true ||
            retryProfiles.some(
              name =>
                (name !== 'all' && recents.profiles_failed?.[name]?.retry === true) ||
                result.profiles_failed?.[name]?.retry === true
            )

          setCorruptSessionStores(result.storage)
          setSessionsLoadError(
            shouldSurfaceSessionsLoadError({
              loading: surfaceEmptyError,
              recentsErrors: primaryRecentsErrors,
              recentsSessions: recents.sessions,
              scopedRetry,
              snapshot,
              storage: result.storage
            })
          )
          setSessionProfilesFailed(primaryRecentsErrors)

          // Drop rows the user just deleted/archived: a refresh can race an
          // in-flight mutation and the backend page still carries the doomed row.
          // Honoring the optimistic tombstone keeps the removal from flashing back
          // (the tombstone self-clears once projects.tree confirms the delete).
          // Signature-gate the swap (same pattern as cron/messaging): a refresh
          // that returns content-identical rows must keep the previous array
          // identity, or every sidebar memo keyed on $sessions recomputes and the
          // whole list re-renders once per turn/broadcast for nothing.
          let committedRecents: SessionInfo[] | null = null
          let carriedRecents: SessionInfo[] = []
          setSessions(prev => {
            // An unverified snapshot is not a reconciliation baseline: its rows
            // may have been deleted/archived server-side, so they must not
            // survive through the pin/selection/tile keep set. Start from the
            // authoritative page instead.
            const previous = snapshot.painted ? [] : prev
            const previousRows = new Set(previous)
            const fetchedRows = new Set(recents.sessions ?? [])
            // A gateway this answer did not cover keeps the rows of the last answer that covered
            // it, else its rows on screen (a cache-painted list included). Apply partial
            // per-profile carry-forward first so `latestCoveredRows` remembers the complete page.
            const carriedPage = carryForwardOwnedProfileErrors(
              previous,
              recents.sessions ?? [],
              recents.errors ?? result.errors,
              fetchConn
            )
            const incoming = dropTombstoned(
              carryForwardUncoveredConnections(
                latestCoveredRows('recents', prev, carriedPage, recents.uncovered_connections),
                carriedPage,
                recents.uncovered_connections
              )
            )

            // Filter AFTER the merge: the guard must also catch survivors
            // (a stale previous slice can still hold the doomed row through
            // the keep set once the tombstone prune has cleared membership).
            const merged = dropRemovalRaced(
              mergeSessionPage(previous, incoming, sessionsToKeep(sessionProfile)),
              removalSnapshot
            )
            // Exact survivors carried from `previous` (never fetched rows, even when
            // mergeSessionPage preserves a previous non-local connection_id on an untagged fetch).
            carriedRecents = merged.filter(row => previousRows.has(row) && !fetchedRows.has(row))
            const next = keepLandedPortalMemberships(merged, membershipEpoch)

            committedRecents = next

            return sameCronSignature(prev, next) ? prev : next
          })
          recordListSliceRefreshCommit('recents', {
            carriedRows: carriedRecents,
            connectionId: fetchConn,
            errors: primaryRecentsErrors,
            fetchedRows: recents.sessions,
            sessionProfile,
            startedAt: fetchStartedAt,
            uncoveredConnections: recents.uncovered_connections
          })
          // The live page is now the cache: it replaces the snapshot (pins and
          // the selected row survive the merge) or clears it on an explicit
          // empty page, so deleted/archived rows cannot resurrect next launch.
          markSnapshotIfAuthoritative({
            committed: committedRecents,
            errors: recentsErrors,
            recentsSessions: recents.sessions,
            sessionProfile,
            snapshot
          })
          // "Is there another page?" instead of an exact total: the backend
          // reports which profiles filled their window, which costs nothing on
          // top of the rows it already read (the old exact totals ran a COUNT(*)
          // per profile DB on every refresh). Reference-stable when unchanged so
          // the sidebar's group memos don't recompute per refresh.
          setSessionProfilesTruncated(prev => {
            const next = keepFailedProfileMeta(prev, recents.profiles_truncated ?? {}, primaryRecentsErrors)
            const prevKeys = Object.keys(prev)

            return prevKeys.length === Object.keys(next).length && prevKeys.every(key => prev[key] === next[key])
              ? prev
              : next
          })
          // Same identity gate: these totals only move when a session bills, and
          // a fresh object every refresh would repaint every profile header.
          setSessionProfilesUsage(prev => {
            const next = keepFailedProfileMeta(prev, recents.profiles_usage ?? {}, primaryRecentsErrors)
            const prevKeys = Object.keys(prev)

            return prevKeys.length === Object.keys(next).length &&
              prevKeys.every(
                key => prev[key]?.tokens === next[key]?.tokens && prev[key]?.cost_usd === next[key]?.cost_usd
              )
              ? prev
              : next
          })

          // Cron section: latest N cron sessions (kept so a pinned cron run still
          // resolves via sessionByAnyId), signature-gated like above. The
          // optimistic tombstone applies here too — the batched page can carry
          // a cron run whose delete/archive RPC is still in flight (#50928).
          let carriedCron: SessionInfo[] = []
          setCronSessions(prev => {
            const previousRows = new Set(prev)
            const page = dropRemovalRaced(dropTombstoned(result.cron.sessions ?? []), removalSnapshot)
            const fetchedRows = new Set(page)
            // Filter the carried rows too: the remembered rows can hold a run whose removal is in flight.
            const carriedCronPage = carryForwardOwnedProfileErrors(
              prev,
              page,
              result.cron.errors ?? result.errors,
              fetchConn
            )
            const incoming = dropRemovalRaced(dropTombstoned(carryForwardUncoveredConnections(
              latestCoveredRows('cron', prev, carriedCronPage, result.cron.uncovered_connections),
              carriedCronPage,
              result.cron.uncovered_connections
            )), removalSnapshot)
            carriedCron = incoming.filter(row => previousRows.has(row) && !fetchedRows.has(row))

            return sameCronSignature(prev, incoming) ? prev : incoming
          })
          recordListSliceRefreshCommit('cron', {
            carriedRows: carriedCron,
            connectionId: fetchConn,
            errors: ownerScopedProfileErrors(result.cron.errors ?? result.errors, fetchConn),
            fetchedRows: result.cron.sessions,
            sessionProfile,
            startedAt: fetchStartedAt,
            uncoveredConnections: result.cron.uncovered_connections
          })

          // Messaging sections: drop any non-messaging source the broad exclude
          // didn't catch (custom sources stay in local recents), then split per
          // platform in the UI.
          const messagingErrors = result.messaging.errors ?? result.errors
          const messagingPage = stampMessagingRowsWithListServer(
            (result.messaging.sessions ?? []).filter(s => isMessagingSource(s.source)), listServer
          )
          const previousMessaging = $messagingSessions.get()
          const previousMessagingRows = new Set(previousMessaging)
          const fetchedMessagingRows = new Set(messagingPage)
          const carriedMessagingPage = carryForwardOwnedProfileErrors(
            previousMessaging,
            messagingPage,
            messagingErrors,
            fetchConn
          )

          const messagingRows = dropRemovalRaced(
            dropTombstoned(
              carryForwardUncoveredConnections(
                latestCoveredRows('messaging', previousMessaging, carriedMessagingPage, result.messaging.uncovered_connections),
                carriedMessagingPage,
                result.messaging.uncovered_connections
              )
            ),
            removalSnapshot
          )
          const failedCarriedMessaging = messagingRows.filter(
            row => previousMessagingRows.has(row) && !fetchedMessagingRows.has(row)
          )

          setMessagingListServer(listServer)

          const { carried: carriedMessaging, truncated: messagingCapped } = publishMessagingRefresh(
            messagingRows,
            result.messaging.sessions,
            profileScope,
            sessionProfile,
            listServer
          )
          recordListSliceRefreshCommit('messaging', {
            carriedRows: [...failedCarriedMessaging, ...carriedMessaging],
            connectionId: fetchConn,
            errors: ownerScopedProfileErrors(messagingErrors, fetchConn),
            fetchedRows: messagingPage,
            sessionProfile,
            startedAt: fetchStartedAt,
            uncoveredConnections: result.messaging.uncovered_connections
          })

          // Hit the cap → at least one platform may have more on disk than loaded.
          setMessagingTruncated(prev => (messagingErrors?.length ? prev : messagingCapped))
        }
      } catch (error) {
        noteSnapshotFailure(owns(), surfaceEmptyError, snapshot)

        throw error
      } finally {
        // A cache-painted refresh ends here whether the page landed or failed;
        // the quiet busy state must not outlive its request.
        finishRefreshSnapshot(snapshot, owns())

        // The newest refresh may inherit discovery over a populated cache, but
        // a newer switch owns its wipe-raised barrier. Switch generation, not
        // activation epoch, preserves release after a failed source activation;
        // an explicit owner predicate can still revoke that right.
        if (
          shouldPublish() &&
          refreshSessionsRequestRef.current === requestId &&
          isCurrentGatewaySwitch(switchToken)
        ) {
          setSessionsLoading(false)
        }
      }

      // Cron *jobs* are a distinct API (getCronJobs), not a session slice.
      if (shouldPublish() && sidebarFetchProfile(profileScopeRef.current) === sessionProfile) {
        void refreshCronJobs()
      }
    },
    [profileScope, refreshCronJobs]
  )

  const loadMoreSessions = useCallback(async () => {
    bumpSessionsLimit()
    await refreshSessions()
  }, [refreshSessions])

  // A filter searches the loaded page, so switching one on has to deepen the
  // page — otherwise "merged PRs" answers for the last 50 rows and reads as
  // "you only have 6 merged PRs". Clearing the filters hands the window back:
  // the list refreshes on every settled turn, and paying for 300 rows a turn
  // once the view is unfiltered again buys nothing. Whatever the user had
  // paged to by hand is what it returns to.
  const unfilteredLimit = useRef<null | number>(null)

  useEffect(
    () =>
      $sidebarFiltersActive.subscribe(active => {
        if (active) {
          unfilteredLimit.current ??= $sessionsLimit.get()

          if (raiseSessionsLimit(SIDEBAR_FILTERED_PAGE_SIZE)) {
            void refreshSessions()
          }
        } else if (unfilteredLimit.current !== null) {
          const restored = unfilteredLimit.current
          unfilteredLimit.current = null

          if ($sessionsLimit.get() > restored) {
            $sessionsLimit.set(restored)
            void refreshSessions()
          }
        }
      }),
    [refreshSessions]
  )

  // A Bot Mode switch moves the fetch scope while $profileScope stays put
  // (#126732): refresh the slices for the bot now selected.
  useEffect(
    () =>
      watchSidebarFetchProfile(
        () => profileScopeRef.current,
        () => {
          void refreshSessions()
          void refreshMessagingSessions()
        }
      ),
    [refreshMessagingSessions, refreshSessions]
  )

  return {
    loadMoreMessagingForPlatform,
    loadMoreSessions,
    refreshCronJobs,
    refreshMessagingSessions,
    refreshSessions
  }
}
