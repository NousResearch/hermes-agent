import { useEffect, useMemo, useState } from 'react'

import { searchSessions, type SessionSearchResult } from '@/hermes'
import { ALL_PROFILES, normalizeProfileKey } from '@/store/profile'

const SEARCH_DEBOUNCE_MS = 200
const NO_MATCHES: SessionSearchResult[] = []

export interface ServerSessionSearch {
  serverMatches: SessionSearchResult[]
  searchPending: boolean
  searchFailed: boolean
  retrySearch: () => void
}

/**
 * Debounced full-text search across *all* sessions (not just the loaded page)
 * so old sessions stay findable. Hits come from the profile the sidebar shows:
 * an unscoped request searches the primary backend's launch profile, whatever
 * profile is on screen. "All profiles" asks the primary as before.
 */
export function useServerSessionSearch(query: string, profileScope: string): ServerSessionSearch {
  const [attempt, setAttempt] = useState(0)
  const profile = profileScope === ALL_PROFILES ? null : normalizeProfileKey(profileScope)
  const request = useMemo(() => ({ query, profile, attempt }), [query, profile, attempt])

  const [outcome, setOutcome] = useState<{
    request: typeof request
    matches: SessionSearchResult[]
    failed: boolean
  } | null>(null)

  useEffect(() => {
    if (!request.query) {
      return
    }

    let cancelled = false

    const timeout = window.setTimeout(() => {
      void searchSessions(request.query, request.profile).then(
        result => {
          if (!cancelled) {
            setOutcome({ request, matches: result.results, failed: false })
          }
        },
        () => {
          if (!cancelled) {
            setOutcome({ request, matches: NO_MATCHES, failed: true })
          }
        }
      )
    }, SEARCH_DEBOUNCE_MS)

    return () => {
      cancelled = true
      window.clearTimeout(timeout)
    }
  }, [request])

  // Do not display old hits even for the render before the effect runs.
  const current = query && outcome?.request === request ? outcome : null

  return {
    searchPending: Boolean(query) && !current,
    searchFailed: current?.failed ?? false,
    serverMatches: current?.matches ?? NO_MATCHES,
    retrySearch: () => setAttempt(value => value + 1)
  }
}
