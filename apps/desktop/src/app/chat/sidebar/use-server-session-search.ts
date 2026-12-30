import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useState } from 'react'

import { searchSessions, type SessionInfo, type SessionSearchResult } from '@/hermes'
import { $lockedHiddenSessionIds, isSessionLockedHidden } from '@/store/chat-lock'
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
  const lockedHidden = useStore($lockedHiddenSessionIds)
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

    const id = window.setTimeout(() => {
      void searchSessions(query, profile)
        .then(res => {
          if (!cancelled) {
            setServerMatches(res.results)
          }
        })
        .catch(() => undefined)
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

  const visibleServerMatches = useMemo(
    () =>
      lockedHidden.size === 0
        ? serverMatches
        : serverMatches.filter(match => !isSessionLockedHidden(match.session_id)),
    [lockedHidden, serverMatches]
  )

  return { searchPending, serverMatches: visibleServerMatches }
}

export function useExcludeLockedSessions(rows: SessionInfo[]): SessionInfo[] {
  const lockedHidden = useStore($lockedHiddenSessionIds)

  return useMemo(
    () => (lockedHidden.size === 0 ? rows : rows.filter(s => !isSessionLockedHidden(s.id, s._lineage_root_id))),
    [lockedHidden, rows]
  )
}
