import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { capabilityScoped, getApiRequestConnection, hermesApi } from '@/api/client'
import type { SessionInfo, SessionSearchResponse } from '@/hermes'
import { CANONICAL_CHAT_TITLE } from '@/plugins/hermes-bots/canonical-chat'
import { $fleetRoster } from '@/store/fleet-roster'
import { useMachineLinkCheck } from '@/store/machine-status'
import { $profiles } from '@/store/profile'

import { searchResultToSession } from './search-result-to-session'
import { sessionRowKey, useAmbientOwnerConnectionId } from './simplified-session-identity'
import { useSimplifiedOwner } from './use-simplified-agents'

/** Unloaded chats are searched once typing pauses: longer than the gap between two keys, or every
 *  key would send a request per agent, and a slow SSH machine would answer them all in turn. */
const TYPING_PAUSE_MS = 400

interface SearchScope {
  connectionId?: string
  profile: string
}

interface SearchHit {
  connectionId?: string
  profile: string
  reported?: null | number
  row: SessionInfo
}

/** The hits landed so far, one row per owner and chat. */
function mergeHits(results: PromiseSettledResult<SearchHit[]>[], pending: boolean) {
  const rows = new Map<string, SessionInfo>()
  // Activity each hit explicitly reported, by row key; excludes the mapper's start-time/clock fallback.
  const reportedActivity = new Map<string, number>()

  for (const { connectionId, profile, row, reported } of results.flatMap(result =>
    result.status === 'fulfilled' ? result.value : []
  )) {
    const owned: SessionInfo = { ...row, connection_id: connectionId, profile }
    const key = sessionRowKey(owned)

    if (!rows.has(key)) {
      rows.set(key, owned)

      if (typeof reported === 'number' && Number.isFinite(reported)) {
        reportedActivity.set(key, reported)
      }
    }
  }

  return {
    rows: [...rows.values()],
    reportedActivity,
    pending,
    failed: !pending && results.length > 0 && results.every(result => result.status === 'rejected')
  }
}

/** Only v2 searches the union of agents; classic keeps its existing search contract. */
export function useSimplifiedSessionSearch(query: string, newest = false) {
  const profiles = useStore($profiles)
  const roster = useStore($fleetRoster)
  const owner = useSimplifiedOwner()
  const linkOpen = useMachineLinkCheck({ liveOnly: true })
  const [state, setState] = useState({
    rows: [] as SessionInfo[],
    // Activity each hit explicitly reported, by row key; excludes the mapper's start-time/clock fallback.
    reportedActivity: new Map<string, number>(),
    pending: false,
    failed: false
  })
  // An untagged capability scope rides the ambient request; this is the connection that request
  // actually lands on. The same backend reached through an explicit `local` pin (a profile row's
  // scope, a roster agent's `connectionId`) must not be searched a second time: both answers would
  // be the same chats, and the duplicate rows then shared one stored id across two owner tags
  // (HADESK-608). One canonical owner per (machine, profile).
  const ambientConnection =
    useAmbientOwnerConnectionId() ?? owner ?? roster?.primaryConnectionId ?? undefined
  const scopes = new Map<string, SearchScope>()

  const addScope = (connectionId: string | undefined, profile: string) => {
    const pinned = (connectionId ?? '').trim()
    const scope = pinned ? { connectionId: pinned, profile } : { profile }
    const key = JSON.stringify([pinned || ambientConnection || '', profile])

    if (!scopes.has(key)) {
      scopes.set(key, scope)
    }
  }

  // Skip offline, signed-out, and connect-on-demand sources (sleeping Cloud machines, undialed
  // SSH hosts, deferred local backends): querying them wakes sleeping machines or rejects every
  // keystroke while working scopes still return results. A deferred source this window already
  // holds a live link to is not asleep (SSH stays `connect-on-demand` even while connected).
  // This device is not exempted: it is deferred because it has no backend running, and a window
  // whose remote connection carries no saved id would pass for it.
  const skippedSources = new Set(
    (roster?.sources ?? [])
      .filter(
        source =>
          source.reachable === false ||
          source.needsSignIn === true ||
          (source.error === 'connect-on-demand' && (source.kind === 'local' || !linkOpen(source.connectionId)))
      )
      .map(source => source.connectionId)
  )

  const ownerConnection = (owner ?? '').trim() || ambientConnection || ''
  const rosterAgentsForOwner = new Map(
    (roster?.agents ?? [])
      .filter(agent => agent.connectionId === ownerConnection)
      .map(agent => [agent.profile, agent])
  )

  if (!ownerConnection || !skippedSources.has(ownerConnection)) {
    for (const p of profiles) {
      const rosterAgent = rosterAgentsForOwner.get(p.name)

      if (rosterAgent?.reachable === false) {
        continue
      }

      addScope(owner ?? undefined, rosterAgent?.targetProfile || p.name)
    }
  }

  for (const agent of roster?.agents ?? []) {
    if (agent.reachable === false || skippedSources.has(agent.connectionId)) {
      continue
    }

    addScope(agent.connectionId, agent.targetProfile || agent.profile)
  }

  const scopeKey = JSON.stringify([...scopes.values()])
  useEffect(() => {
    let cancelled = false
    setState({ rows: [], reportedActivity: new Map(), pending: Boolean(query), failed: false })

    if (!query) {
      return
    }

    const targets: SearchScope[] = JSON.parse(scopeKey)
    // Stamped once: a connection switch mid-flight must not relabel rows that answer the old one.
    const ambientStamp = getApiRequestConnection() ?? undefined

    const searchScope = async (scope: SearchScope): Promise<SearchHit[]> => {
      const response = await hermesApi<SessionSearchResponse>({
        ...capabilityScoped(scope),
        path: `/api/sessions/search?q=${encodeURIComponent(query)}&profile=${encodeURIComponent(scope.profile)}${newest ? '&sort=newest' : ''}`
      })

      // Tag the row with the owner its actions must route to. A scope that resolves to the
      // ambient machine keeps the ambient stamp the loaded list uses (null stays bare), so a
      // search hit for an already-loaded chat collapses onto that row instead of appearing as a
      // second, owner-conflicting twin. The backend's own `profile` wins over the requested one:
      // gateways that resolve a profile alias report the profile that actually served the hit.
      const sameMachine = ((scope.connectionId ?? '').trim() || ambientConnection || '') === (ambientConnection || '')
      const connectionId = sameMachine ? ambientStamp : scope.connectionId

      // An agent's own Bot Chat is in no list, so a search is where its text is looked for (#175123). Its hit
      // is marked: the row opens it as the agent's card does and offers no ordinary chat actions. An
      // archived one is not the chat the card opens, and stays out.
      return response.results
        .filter(hit => hit.title !== CANONICAL_CHAT_TITLE || !hit.archived)
        .map(hit => ({
          connectionId,
          profile: (hit.profile ?? '').trim() || scope.profile,
          row: { ...searchResultToSession(hit), ...(hit.title === CANONICAL_CHAT_TITLE && { bot_chat: true }) },
          reported: hit.last_active
        }))
    }

    const timer = window.setTimeout(async () => {
      const results: PromiseSettledResult<SearchHit[]>[] = []

      // Each machine's hits show as they land, in scope order: a slow one holds back only its own.
      const publish = (pending: boolean) => {
        if (!cancelled) {
          setState(mergeHits(results, pending))
        }
      }

      await Promise.all(
        targets.map(async (scope, index) => {
          ;[results[index]] = await Promise.allSettled([searchScope(scope)])
          publish(true)
        })
      )
      publish(false)
    }, TYPING_PAUSE_MS)

    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [ambientConnection, query, scopeKey, newest])

  // A recents refresh does not replace a search-only hit for an unchanged query.
  function saveUnread(row: SessionInfo, unread: boolean) {
    const key = sessionRowKey(row)
    setState(current => {
      const index = current.rows.findIndex(hit => sessionRowKey(hit) === key)

      return index < 0 ? current : { ...current, rows: current.rows.with(index, { ...current.rows[index], unread }) }
    })
  }

  return { ...state, saveUnread }
}
