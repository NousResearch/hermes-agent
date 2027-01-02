import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { isMissingRpcMethod } from '@/lib/gateway-rpc'
import { $backgroundRunningSessionIds } from '@/store/composer-status'
import { primaryWireSource } from '@/store/connection-wire'
import {
  $gateway,
  activeGatewayProfileKey,
  gatewayRouteState,
  isActivePrimary,
  primaryGatewayProfile
} from '@/store/gateway'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import {
  $sessionsChangeTick,
  changeEventsAvailableForConnection,
  sessionsChangeNoticeForTick,
  sessionsNoticeMatchesOwner
} from '@/store/live-sync'
import {
  $liveWorkRoster,
  $liveWorkRosterRoutes,
  rosterSourceHasWork,
  setLiveWorkRosterRoutes,
  setLiveWorkRosterSource
} from '@/store/live-work-roster'
import { onPeerChange, tellPeers } from '@/store/peer-windows'
import { $portalProjectSessions } from '@/store/portal-projects'
import { $onBattery, batteryPollInterval } from '@/store/power'
import {
  $connection,
  $cronSessions,
  $gatewayState,
  $messagingSessions,
  $sessionOwnerHintsVersion,
  $sessions,
  $unlistedSessionOwnerRows,
  ownerLookupSessionRows
} from '@/store/session'
import { $delegatingSessionIds } from '@/store/session-dot-state'
import { ambientRequestFor } from '@/store/session-gone-latch'
import { isSessionOwnerRoute, requestForSessionProfile, type SessionOwnerScope } from '@/store/session-request-router'
import { $sessionTiles, knownOwnerForSession } from '@/store/session-states'
import type { SessionInfo } from '@/types/hermes'

const POLL_MS = 10_000
// When `change_events` is available, `sessions.changed` triggers a per-profile
// probe when a chat moves; idle open sources with no known live work only need
// a slow backstop to catch work started without touching state.db (or a missed event).
export const ROSTER_IDLE_BACKSTOP_MS = 120_000
export const ROSTER_SESSIONS_CHANGE_COALESCE_MS = 1_000
export const ROSTER_SESSIONS_CHANGE_MIN_GAP_MS = 5_000
// A job that ends and the turn it wakes arrive together from the focused window.
const PEER_COALESCE_MS = 200
// A closed socket whose last read showed work is re-dialed this often, not every tick.
const COLD_BUSY_MS = 60_000
// Window focus re-reads every source at most this often (alt-tab bursts).
const FOCUS_MIN_GAP_MS = 5_000
const MAX_BACKOFF_MS = 5 * 60_000
// Reserved key that no profile name or registry route key can produce.
const AMBIENT_SOURCE_KEY = '\0ambient'

const isWindowViewed = () => document.visibilityState === 'visible' && document.hasFocus()

interface RosterResult {
  sessions?: unknown[]
}

interface RosterSource {
  /** Stored ids of the rows this source answers for. */
  covers: string[]
  open: boolean
  owner: SessionOwnerScope
}

const routeOf = (owner: SessionOwnerScope) =>
  isSessionOwnerRoute(owner)
    ? gatewayRouteState(owner.connectionId, owner.profile)
    : gatewayRouteState(null, String(owner ?? ''))

function rowCoverIds(row: Pick<SessionInfo, '_lineage_ids' | '_lineage_root_id' | 'id'>): string[] {
  const ids = new Set<string>()

  if (row.id) {
    ids.add(row.id)
  }

  if (row._lineage_root_id) {
    ids.add(row._lineage_root_id)
  }

  for (const id of row._lineage_ids ?? []) {
    if (id) {
      ids.add(id)
    }
  }

  return [...ids]
}

function ownerForSidebarRow(row: SessionInfo, localPrimaryProfile: null | string): SessionOwnerScope {
  const connectionId = row.connection_id?.trim()
  const profile = row.profile?.trim()

  if (connectionId) {
    if (connectionId === LOCAL_CONNECTION_ID && (profile || 'default') === localPrimaryProfile) {
      return localPrimaryProfile
    }

    return { connectionId, profile: profile || 'default' }
  }

  if (profile) {
    return profile
  }

  return knownOwnerForSession(row.id, [row])
}

function addSourceCovers(sources: Map<string, RosterSource>, owner: SessionOwnerScope, ids: readonly string[]) {
  if (!owner || ids.length === 0) {
    return
  }

  const route = routeOf(owner)
  const source = sources.get(route.key)

  if (source) {
    source.covers.push(...ids)
  } else {
    sources.set(route.key, { covers: [...ids], open: route.open, owner })
  }
}

/** Every backend the sidebar shows rows for (recents, cron, messaging and
 *  hydrated project-only rows alike), keyed by the socket a read would ride,
 *  so one backend is asked once however many spellings its owner has (the
 *  launch profile used to be asked three times a tick). The ambient socket
 *  answers for the active profile; a row owned by another profile (or
 *  connection) is asked on the route its own session RPCs take, so each
 *  backend only reports conversations stored in that profile. */
function rosterSources(): Map<string, RosterSource> {
  // The ambient read carries no profile, so it shares a key only when it IS the
  // window primary answering for its own profile.
  const primary = isActivePrimary()
  const ambientKey = primary ? gatewayRouteState(null, activeGatewayProfileKey()).key : AMBIENT_SOURCE_KEY
  const sources = new Map<string, RosterSource>([[ambientKey, { covers: [], open: true, owner: undefined }]])

  // A local primary can be serving its profile before it has a registry id.
  // An unnamed remote can too, so require positive evidence from the descriptor.
  // `$connection` describes the primary only while the primary is in front.
  const route = $primaryGatewayRoute.get()
  const descriptor = primaryWireSource(route, primary ? $connection.get() : null)
  const localPrimaryProfile =
    !route.connectionId &&
    descriptor?.mode === 'local' &&
    (!descriptor.connectionId || descriptor.connectionId === LOCAL_CONNECTION_ID)
      ? primaryGatewayProfile()
      : null

  // One row list per tick, each owner resolved against its own row: resolving
  // through the whole list per row made a tick O(rows²). Every non-local row
  // is stamped with `connection_id` at the response boundary, while primary-pool
  // rows carry only `profile` (`session-owner-stamp.ts`); read those explicit
  // stamps directly so a retained bare-ID hint or tile for another connection
  // never hijacks roster coverage.
  for (const row of ownerLookupSessionRows()) {
    addSourceCovers(sources, ownerForSidebarRow(row, localPrimaryProfile), rowCoverIds(row))
  }

  // Hydrated project-only sidebar rows live in `$portalProjectSessions` rather
  // than `$sessions`. Use only hydrated, owner-stamped rows (cache keys
  // normalize `local` to null, so unhydrated membership entries cannot
  // distinguish local from a remote primary).
  for (const entry of Object.values($portalProjectSessions.get())) {
    for (const row of entry.sessions ?? []) {
      addSourceCovers(sources, ownerForSidebarRow(row, localPrimaryProfile), rowCoverIds(row))
    }
  }

  return sources
}

function syncRosterRoutes(sources: Map<string, RosterSource>) {
  const routes: Record<string, readonly string[]> = {}

  for (const [key, source] of sources) {
    routes[key] = source.covers
  }

  setLiveWorkRosterRoutes(routes)
}

/** App-level hydration of `$liveWorkRoster` (sidebar rows not on screen, and
 *  every row after a reload / socket reconnect): one `subagent.roster` read per
 *  backend on connect and window focus, then every 10 s while the window is
 *  visible. Each source reads and publishes on its own, with a one-tick request
 *  timeout, so a hung backend never freezes the other sources' rows. Interval
 *  ticks are passive: after a source's first read on this connection they read
 *  only sockets already open, plus a closed one whose last read showed work once
 *  a minute (so a finished child clears without re-dialing every tick). A backend
 *  without the RPC is probed at the slowest retry cadence. Other failures back
 *  off exponentially. Neither failure is evidence that work has ended. A window that is visible without
 *  the focus polls nothing; the other windows tell it which chats' work started or ended. */
export function useLiveWorkRoster() {
  const gatewayState = useStore($gatewayState)
  // Route keys (`primary:<profile>`, `ambient`) name a socket, not a backend:
  // a soft re-home of the primary must start over, even while the foreground
  // socket (a secondary) stays open, or old buckets and stops outlive it.
  const { connectionId: primaryConnection, mode: primaryMode } = useStore($primaryGatewayRoute)

  useEffect(() => {
    // Counts from a dropped socket or a previous primary are unverified; the
    // (re)connect re-reads them.
    $liveWorkRoster.set({})
    $liveWorkRosterRoutes.set({})

    if (gatewayState !== 'open') {
      return
    }

    let cancelled = false
    let lastHydrate = -Infinity
    let current = new Set<string>()
    const inFlight = new Set<string>()
    // When each source was last asked on this connection: rows that load after
    // the connect (the session list, a newly shown profile) get their first read.
    const sentAt = new Map<string, number>()
    const backoff = new Map<string, { failures: number; until: number }>()
    const sessionTimers = new Map<string, number>()
    const dirty = new Set<string>()

    const ownerIdentity = (owner: SessionOwnerScope): { connectionId: null | string; profile: string } => {
      if (isSessionOwnerRoute(owner)) {
        return { connectionId: owner.connectionId, profile: owner.profile }
      }

      if (owner) {
        return { connectionId: primaryConnection, profile: String(owner) }
      }

      return { connectionId: primaryConnection, profile: activeGatewayProfileKey() }
    }

    const readSource = async (
      key: string,
      { covers, owner }: RosterSource,
      ambient: ReturnType<typeof ambientRequestFor>
    ) => {
      const at = Date.now()
      sentAt.set(key, at)
      dirty.delete(key)
      inFlight.add(key)

      try {
        const result = await requestForSessionProfile<RosterResult>(owner, ambient, 'subagent.roster', {}, POLL_MS)
        if (!Array.isArray(result?.sessions)) {
          throw new Error('Invalid subagent.roster response')
        }

        backoff.delete(key)

        // A source whose rows left the sidebar mid-read stays pruned.
        if (!cancelled && current.has(key)) {
          setLiveWorkRosterSource(key, result.sessions, at, covers)
        }
      } catch (error) {
        if (cancelled || !current.has(key)) {
          return
        }

        const failures = (backoff.get(key)?.failures ?? 0) + 1
        const missing = isMissingRpcMethod(error)
        const delay = missing ? MAX_BACKOFF_MS : Math.min(POLL_MS * 2 ** failures, MAX_BACKOFF_MS)
        backoff.set(key, { failures, until: Date.now() + delay })

        if (failures === 1) {
          console.warn(
            '[live-work-roster] subagent.roster %s for %s; retry in %d ms',
            missing ? 'unsupported' : 'failed',
            key,
            delay
          )
        }
      } finally {
        inFlight.delete(key)
      }
    }

    const refresh = (hydrate: boolean) => {
      const gateway = $gateway.get()

      if (cancelled || !gateway) {
        return
      }

      const ambient = ambientRequestFor(gateway)
      const sources = rosterSources()
      syncRosterRoutes(sources)
      const roster = $liveWorkRoster.get()
      const now = Date.now()
      // Rows lit right now: a closed source covering one is re-read on the busy
      // cadence even when its last read was empty, so work an event feed saw
      // start after that read still gets its end confirmed.
      const lit = new Set([...$backgroundRunningSessionIds.get(), ...$delegatingSessionIds.get()])
      current = new Set(sources.keys())

      // Owners whose rows left the sidebar stop contributing.
      for (const key of Object.keys(roster)) {
        if (!current.has(key)) {
          setLiveWorkRosterSource(key, null)
        }
      }

      const onBattery = $onBattery.get()
      const idleCadenceMs = batteryPollInterval(ROSTER_IDLE_BACKSTOP_MS, onBattery)
      const coldBusyCadenceMs = batteryPollInterval(COLD_BUSY_MS, onBattery)

      for (const [key, source] of sources) {
        const last = sentAt.get(key)
        const due = !inFlight.has(key) && now >= (backoff.get(key)?.until ?? 0)
        const busy = rosterSourceHasWork(roster, key) || source.covers.some(sessionId => lit.has(sessionId))
        const retrying = backoff.has(key)
        const changeEvents = changeEventsAvailableForConnection(ownerIdentity(source.owner).connectionId)
        const openCadenceMs = busy || retrying || dirty.has(key) || !changeEvents ? POLL_MS : idleCadenceMs

        const warm =
          hydrate ||
          last === undefined ||
          (source.open ? now - last >= openCadenceMs : busy && now - last >= coldBusyCadenceMs)

        if (due && warm) {
          void readSource(key, source, ambient)
        }
      }
    }

    const probeSourceOnSessionChange = (tick: number) => {
      if (cancelled || !isWindowViewed()) {
        return
      }

      const notice = sessionsChangeNoticeForTick(tick)
      const sources = rosterSources()
      const roster = $liveWorkRoster.get()
      const lit = new Set([...$backgroundRunningSessionIds.get(), ...$delegatingSessionIds.get()])
      const now = Date.now()
      current = new Set(sources.keys())

      for (const [key, source] of sources) {
        if (!source.open) {
          continue
        }

        const id = ownerIdentity(source.owner)

        if (!changeEventsAvailableForConnection(id.connectionId)) {
          continue
        }

        const busy = rosterSourceHasWork(roster, key) || source.covers.some(sessionId => lit.has(sessionId))

        if (busy || now < (backoff.get(key)?.until ?? 0)) {
          continue
        }

        if (!sessionsNoticeMatchesOwner(notice, id.connectionId, id.profile)) {
          continue
        }

        if (inFlight.has(key)) {
          dirty.add(key)
          continue
        }

        if (sessionTimers.has(key)) {
          continue
        }

        const since = now - (sentAt.get(key) ?? -Infinity)
        const delay = Math.max(ROSTER_SESSIONS_CHANGE_COALESCE_MS, ROSTER_SESSIONS_CHANGE_MIN_GAP_MS - since)
        const handle = window.setTimeout(() => {
          sessionTimers.delete(key)
          const gateway = $gateway.get()

          if (cancelled || !gateway || !isWindowViewed() || Date.now() < (backoff.get(key)?.until ?? 0)) {
            return
          }

          if (inFlight.has(key)) {
            dirty.add(key)

            return
          }

          const freshSources = rosterSources()
          current = new Set(freshSources.keys())
          const fresh = freshSources.get(key)

          if (fresh?.open) {
            void readSource(key, fresh, ambientRequestFor(gateway))
          }
        }, delay)
        sessionTimers.set(key, handle)
      }
    }

    const hydrate = () => {
      if (Date.now() - lastHydrate >= FOCUS_MIN_GAP_MS) {
        lastHydrate = Date.now()
        refresh(true)
      }
    }

    const tellWorkChanged = (ids: readonly string[], before: readonly string[] = []) => {
      const changed = [...ids.filter(id => !before.includes(id)), ...before.filter(id => !ids.includes(id))]

      // Also without the focus: the others must hear that work they show has ended.
      if (changed.length > 0) {
        tellPeers({ ids: changed, kind: 'live-work' })
      }
    }

    const peerIds = new Set<string>()
    let peerTimer: null | number = null

    const readPeerWork = () => {
      const gateway = $gateway.get()
      const sources = [...rosterSources()].filter(
        ([, { covers, open }]) => open && covers.some(sessionId => peerIds.has(sessionId))
      )
      peerTimer = null

      // A read sent before the change would answer with the old state.
      if (sources.some(([key]) => inFlight.has(key))) {
        peerTimer = window.setTimeout(readPeerWork, PEER_COALESCE_MS)

        return
      }

      peerIds.clear()

      if (!gateway || document.visibilityState !== 'visible') {
        return
      }

      for (const [key, source] of sources) {
        if (Date.now() >= (backoff.get(key)?.until ?? 0)) {
          current.add(key)
          void readSource(key, source, ambientRequestFor(gateway))
        }
      }
    }

    const onPeerWork = ({ ids }: { ids: string[] }) => {
      ids.forEach(id => peerIds.add(id))
      peerTimer ??= window.setTimeout(readPeerWork, PEER_COALESCE_MS)
    }

    const syncCurrentRoutes = () => {
      if (!cancelled) {
        syncRosterRoutes(rosterSources())
      }
    }

    const unsubscribers = [
      $connection.listen(syncCurrentRoutes),
      $sessions.listen(syncCurrentRoutes),
      $cronSessions.listen(syncCurrentRoutes),
      $messagingSessions.listen(syncCurrentRoutes),
      $unlistedSessionOwnerRows.listen(syncCurrentRoutes),
      $portalProjectSessions.listen(syncCurrentRoutes),
      $sessionOwnerHintsVersion.listen(syncCurrentRoutes),
      $sessionTiles.listen(syncCurrentRoutes),
      $sessionsChangeTick.listen(probeSourceOnSessionChange),
      $backgroundRunningSessionIds.listen(tellWorkChanged),
      $delegatingSessionIds.listen(tellWorkChanged),
      onPeerChange('live-work', onPeerWork)
    ]

    let timer: null | number = null

    const stopTimer = () => {
      if (timer !== null) {
        window.clearInterval(timer)
        timer = null
      }
    }

    const startTimer = () => {
      if (timer === null) {
        timer = window.setInterval(() => {
          if (isWindowViewed()) {
            refresh(false)
          }
        }, POLL_MS)
      }
    }

    const syncViewed = () => {
      if (isWindowViewed()) {
        startTimer()
        hydrate()
      } else {
        stopTimer()

        for (const handle of sessionTimers.values()) {
          window.clearTimeout(handle)
        }

        sessionTimers.clear()
      }
    }

    hydrate()

    if (isWindowViewed()) {
      startTimer()
    }

    const onPowerResume = () => {
      if (cancelled) {
        return
      }

      lastHydrate = Date.now()
      backoff.clear()
      refresh(true)
    }

    window.addEventListener('focus', syncViewed)
    window.addEventListener('blur', syncViewed)
    document.addEventListener('visibilitychange', syncViewed)
    const unsubscribePower = window.hermesDesktop?.onPowerResume?.(onPowerResume)

    return () => {
      cancelled = true
      stopTimer()
      window.clearTimeout(peerTimer ?? undefined)

      for (const handle of sessionTimers.values()) {
        window.clearTimeout(handle)
      }

      sessionTimers.clear()
      window.removeEventListener('focus', syncViewed)
      window.removeEventListener('blur', syncViewed)
      document.removeEventListener('visibilitychange', syncViewed)
      unsubscribePower?.()
      unsubscribers.forEach(unsubscribe => unsubscribe())
      $liveWorkRosterRoutes.set({})
    }
  }, [gatewayState, primaryConnection, primaryMode])
}
