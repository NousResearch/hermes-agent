import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { capabilityScoped, getApiRequestConnection, hermesApi } from '@/api/client'
import type { SessionInfo, SessionSearchResponse, SessionSearchResult } from '@/hermes'
import { CANONICAL_CHAT_TITLE } from '@/plugins/hermes-bots/canonical-chat'
import { $fleetRoster } from '@/store/fleet-roster'
import { $profiles } from '@/store/profile'

import { searchResultToSession } from './search-result-to-session'
import { sessionRowKey, useAmbientOwnerConnectionId } from './simplified-session-identity'
import { useSimplifiedOwner } from './use-simplified-agents'

interface SearchScope {
  connectionId?: string
  profile: string
}

/** Only v2 searches the union of agents; classic keeps its existing search contract. */
export function useSimplifiedSessionSearch(query: string) {
  const profiles = useStore($profiles)
  const roster = useStore($fleetRoster)
  const owner = useSimplifiedOwner()
  const [state, setState] = useState({
    rows: [] as SessionInfo[],
    // Activity each hit explicitly reported, by row key; excludes the mapper's start-time/clock fallback.
    reportedActivity: new Map<string, number>(),
    // Per-message hits, straight from the search response (a session row drops them on its way to
    // SessionInfo). The sidebar lists one row per matching message and jumps to it, so they have to
    // survive the mapping into rows.
    hitResults: [] as SessionSearchResult[],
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

  for (const p of profiles) {
    addScope(owner ?? undefined, p.name)
  }

  for (const agent of roster?.agents ?? []) {
    addScope(agent.connectionId, agent.profile)
  }

  const scopeKey = JSON.stringify([...scopes.values()])
  useEffect(() => {
    let cancelled = false
    setState({ rows: [], reportedActivity: new Map(), hitResults: [], pending: Boolean(query), failed: false })

    if (!query) {
      return
    }

    const targets: SearchScope[] = JSON.parse(scopeKey)
    // Stamped once: a connection switch mid-flight must not relabel rows that answer the old one.
    const ambientStamp = getApiRequestConnection() ?? undefined

    const timer = window.setTimeout(async () => {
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
            .filter(result => result.title !== CANONICAL_CHAT_TITLE)
            .map(result => ({
              connectionId,
              profile: (result.profile ?? '').trim() || scope.profile,
              result,
              row: searchResultToSession(result),
              reported: result.last_active
            }))
        })
      )

      if (!cancelled) {
        const hits = results.flatMap(result => (result.status === 'fulfilled' ? result.value : []))
        const rows = new Map<string, SessionInfo>()
        const reportedActivity = new Map<string, number>()
        const hitResults: SessionSearchResult[] = []

        for (const { connectionId, profile, result, row, reported } of hits) {
          const owned: SessionInfo = {
            ...row,
            connection_id: connectionId,
            profile
          }
          const key = sessionRowKey(owned)

          if (!rows.has(key)) {
            rows.set(key, owned)

            if (typeof reported === 'number' && Number.isFinite(reported)) {
              reportedActivity.set(key, reported)
            }

            // Only the first answer for an owner keeps its message hits: a duplicate scope would
            // list the same rows twice under one stored id (HADESK-608).
            if (result.hits?.length) {
              hitResults.push({ ...result, session_id: owned.id })
            }
          }
        }

        setState({
          rows: [...rows.values()],
          reportedActivity,
          hitResults,
          pending: false,
          failed: results.some(result => result.status === 'rejected')
        })
      }
    }, 200)

    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [ambientConnection, query, scopeKey])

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
