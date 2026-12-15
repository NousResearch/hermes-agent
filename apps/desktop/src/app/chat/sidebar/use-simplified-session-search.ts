import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useState } from 'react'

import { capabilityScoped, getApiRequestConnection, hermesApi } from '@/api/client'
import type { SessionInfo, SessionSearchMatch, SessionSearchResponse } from '@/hermes'
import { CANONICAL_CHAT_TITLE } from '@/plugins/hermes-bots/canonical-chat'
import { $fleetRoster } from '@/store/fleet-roster'
import { $profiles } from '@/store/profile'

import { searchResultToSession } from './search-result-to-session'
import { sessionRowKey, useAmbientOwnerConnectionId } from './simplified-session-identity'
import { useSimplifiedOwner } from './use-simplified-agents'

export interface SearchScope {
  connectionId?: string
  /** What the sidebar calls this agent: its profile, plus the machine when that is not this one. */
  label: string
  profile: string
}

interface ScopedHit {
  connectionId?: string
  profile: string
  reported?: null | number
  row: SessionInfo
}

interface SearchHits {
  rows: SessionInfo[]
  // Activity each hit explicitly reported, by row key; excludes the mapper's start-time/clock fallback.
  reportedActivity: Map<string, number>
  // Why the gateway matched each hit, by row key: a loaded row that replaces the hit keeps it.
  matches: Map<string, SessionSearchMatch>
}

interface SearchState extends SearchHits {
  pending: boolean
  /** Some agent could not be searched: the rows are only what the others answered. */
  failed: boolean
  /** The agents whose search failed; Retry asks only these again. */
  failedScopes: SearchScope[]
  /** Identifies one search (query + agents); an answer for another token is stale and dropped. */
  token: object
}

const emptyHits = (): SearchHits => ({ matches: new Map(), reportedActivity: new Map(), rows: [] })

/** Adds each hit not already listed; the first answer for a chat wins, as within one search. */
function mergeHits(into: SearchHits, hits: readonly ScopedHit[]): SearchHits {
  const rows = new Map(into.rows.map(row => [sessionRowKey(row), row]))
  const reportedActivity = new Map(into.reportedActivity)
  const matches = new Map(into.matches)

  for (const { connectionId, profile, row, reported } of hits) {
    const owned: SessionInfo = { ...row, connection_id: connectionId, profile }
    const key = sessionRowKey(owned)

    if (rows.has(key)) {
      continue
    }

    rows.set(key, owned)

    if (typeof reported === 'number' && Number.isFinite(reported)) {
      reportedActivity.set(key, reported)
    }

    if (owned.search_match) {
      matches.set(key, owned.search_match)
    }
  }

  return { matches, reportedActivity, rows: [...rows.values()] }
}

/** Only v2 searches the union of agents; classic keeps its existing search contract. */
export function useSimplifiedSessionSearch(query: string) {
  const profiles = useStore($profiles)
  const roster = useStore($fleetRoster)
  const owner = useSimplifiedOwner()
  const [state, setState] = useState<SearchState>(() => ({
    ...emptyHits(),
    failed: false,
    failedScopes: [],
    pending: false,
    token: {}
  }))
  // An untagged capability scope rides the ambient request; this is the connection that request
  // actually lands on. The same backend reached through an explicit `local` pin (a profile row's
  // scope, a roster agent's `connectionId`) must not be searched a second time: both answers would
  // be the same chats, and the duplicate rows then shared one stored id across two owner tags
  // (HADESK-608). One canonical owner per (machine, profile).
  const ambientConnection =
    useAmbientOwnerConnectionId() ?? owner ?? roster?.primaryConnectionId ?? undefined
  const scopes = new Map<string, SearchScope>()

  const addScope = (connectionId: string | undefined, profile: string, label: string) => {
    const pinned = (connectionId ?? '').trim()
    const scope = pinned ? { connectionId: pinned, label, profile } : { label, profile }
    const key = JSON.stringify([pinned || ambientConnection || '', profile])

    if (!scopes.has(key)) {
      scopes.set(key, scope)
    }
  }

  for (const p of profiles) {
    addScope(owner ?? undefined, p.name, p.name)
  }

  for (const agent of roster?.agents ?? []) {
    const machine = agent.connectionKind !== 'local' ? agent.connectionLabel?.trim() : ''
    addScope(agent.connectionId, agent.profile, machine ? `${agent.profile} (${machine})` : agent.profile)
  }

  const scopeKey = JSON.stringify([...scopes.values()])

  const searchTargets = useCallback(
    async (targets: readonly SearchScope[], ambientStamp: string | undefined) => {
      const results = await Promise.allSettled(
        targets.map(async scope => {
          const response = await hermesApi<SessionSearchResponse>({
            ...capabilityScoped(scope),
            path: `/api/sessions/search?q=${encodeURIComponent(query)}&profile=${encodeURIComponent(scope.profile)}`
          })

          // Tag the row with the owner its actions must route to. A scope that resolves to the
          // ambient machine keeps the ambient stamp the loaded list uses (null stays bare), so a
          // search hit for an already-loaded chat collapses onto that row instead of appearing as a
          // second, owner-conflicting twin. The backend's own `profile` wins over the requested one:
          // gateways that resolve a profile alias report the profile that actually served the hit.
          const sameMachine = ((scope.connectionId ?? '').trim() || ambientConnection || '') === (ambientConnection || '')
          const connectionId = sameMachine ? ambientStamp : scope.connectionId

          // Canonical chats have their own row and opening flow; never expose ordinary session actions.
          return response.results
            .filter(hit => hit.title !== CANONICAL_CHAT_TITLE)
            .map(hit => ({
              connectionId,
              profile: (hit.profile ?? '').trim() || scope.profile,
              row: searchResultToSession(hit),
              reported: hit.last_active
            }))
        })
      )

      return {
        failedScopes: targets.filter((_, index) => results[index].status === 'rejected'),
        hits: results.flatMap(result => (result.status === 'fulfilled' ? result.value : []))
      }
    },
    [ambientConnection, query]
  )

  useEffect(() => {
    // A fresh token per query + agent set, so an answer for an older search (a retry's included)
    // never lands on the newer one.
    const token = {}
    let cancelled = false
    setState({ ...emptyHits(), failed: false, failedScopes: [], pending: Boolean(query), token })

    if (!query) {
      return
    }

    // Stamped once: a connection switch mid-flight must not relabel rows that answer the old one.
    const ambientStamp = getApiRequestConnection() ?? undefined

    const timer = window.setTimeout(async () => {
      const { failedScopes, hits } = await searchTargets(JSON.parse(scopeKey), ambientStamp)

      if (!cancelled) {
        setState({ ...mergeHits(emptyHits(), hits), failed: failedScopes.length > 0, failedScopes, pending: false, token })
      }
    }, 200)

    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [scopeKey, searchTargets, query])

  const { failedScopes, pending, token } = state

  /** Asks only the agents that failed again, keeping every answer already listed. */
  const retryFailed = useCallback(async () => {
    if (!failedScopes.length || pending) {
      return
    }

    setState(prev => (prev.token === token ? { ...prev, pending: true } : prev))
    const answer = await searchTargets(failedScopes, getApiRequestConnection() ?? undefined)

    setState(prev =>
      prev.token === token
        ? {
            ...prev,
            ...mergeHits(prev, answer.hits),
            failed: answer.failedScopes.length > 0,
            failedScopes: answer.failedScopes,
            pending: false
          }
        : prev
    )
  }, [failedScopes, pending, searchTargets, token])

  return { ...state, retryFailed }
}
