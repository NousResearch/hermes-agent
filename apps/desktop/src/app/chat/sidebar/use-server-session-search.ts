import { useEffect, useState } from 'react'

import { searchSessions, type SessionSearchResult } from '@/hermes'
import { ALL_PROFILES, normalizeProfileKey } from '@/store/profile'

const SEARCH_DEBOUNCE_MS = 200

export interface ServerSessionSearch {
  serverMatches: SessionSearchResult[]
  searchPending: boolean
}

/**
 * Debounced full-text search across *all* sessions (not just the loaded page)
 * so old sessions stay findable. Hits come from the profile the sidebar shows:
 * an unscoped request searches the primary backend's launch profile, whatever
 * profile is on screen. "All profiles" asks the primary as before.
 */
export function useServerSessionSearch(query: string, profileScope: string): ServerSessionSearch {
  const [serverMatches, setServerMatches] = useState<SessionSearchResult[]>([])
  const [searchPending, setSearchPending] = useState(false)
  const profile = profileScope === ALL_PROFILES ? null : normalizeProfileKey(profileScope)

  useEffect(() => {
    if (!query) {
      setServerMatches([])
      setSearchPending(false)

      return
    }

    let cancelled = false

    setSearchPending(true)

    // TEMP DIAGNOSTIC (jump-bug measurement): trace the search request.
    console.debug('[search-probe] effect', JSON.stringify(query), 'profile=', profile)

    const id = window.setTimeout(() => {
      console.debug('[search-probe] firing', JSON.stringify(query), 'profile=', profile)
      void searchSessions(query, profile)
        .then(res => {
          if (!cancelled) {
            console.debug('[search-probe] ok', JSON.stringify(query), 'results=', res.results?.length)
            setServerMatches(res.results)
          }
        })
        .catch((error: unknown) => {
          console.debug('[search-probe] rejected', JSON.stringify(query), String(error).slice(0, 200))

          return undefined
        })
        .finally(() => {
          if (!cancelled) {
            setSearchPending(false)
          }
        })
    }, SEARCH_DEBOUNCE_MS)

    return () => {
      cancelled = true
      window.clearTimeout(id)
    }
  }, [query, profile])

  return { searchPending, serverMatches }
}
