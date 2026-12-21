import { useInfiniteQuery, useQuery } from '@tanstack/react-query'
import { useEffect, useRef } from 'react'

import { type ProfileScope, profileScopeKey } from '@/api/client'
import { type ProviderSearchPage, searchProvider } from '@/api/skill-catalog'
import { getSkillHubUpdates, type SkillHubUpdatesResponse } from '@/api/skills'
import { memoArgs } from '@/lib/memo-args'
import { queryClient } from '@/lib/query-client'
import { HUB_SOURCES_KEY } from '@/store/hub-actions'
import type { CatalogSource } from '@/types/skill-catalog'

import { parseCatalog } from './catalog-data'
import type { SourceMore } from './catalog-discovery'
import type { CheckedUpdates } from './skill-catalog-data'

export const PROVIDER_CATALOG_KEY = 'skill-provider-catalog'
export const PROVIDER_PREVIEW_KEY = 'skill-provider-preview'

/** One source's page of a search, tagged with the source that answered. */
type SourcePage = ProviderSearchPage & { source: string }
/** The cursor each live source continues from; `null` starts that source's first page. */
type SourceCursors = Record<string, string | null>

/**
 * The `/hub/updates` check. Upstream check fetches every hub skill's source: cache it for a
 * while, and never let a slow or failed check hold up the page. Managed installs take their
 * update verdict from the provider check rows of this response, so with managed installs the
 * check waits for bootstrap to publish the ready sources and is keyed by them: a source
 * becoming ready re-checks its installs instead of reading a stale answer as current.
 * Profiles without managed installs keep the stock mount-time check.
 */
export function useProviderUpdates(profile: ProfileScope, flags: { hasHubSkills: boolean; hasManagedSkills: boolean; bootstrapPending: boolean }, sources: CatalogSource[], inventory: Record<string, string> = {}) {
  const readySources = sources.filter(source => source.state === 'ready').map(source => source.id)
  const checkSources = flags.hasManagedSkills ? readySources : []
  const scope = profileScopeKey(profile)
  const readyKey = readySources.join('\n')

  // A check answered for a source that has since lost readiness is not current when it returns:
  // drop it, so the source becoming ready again re-checks instead of reading the old answer.
  useEffect(() => {
    if (!flags.bootstrapPending) { retireUpdateChecks(scope, readyKey ? readyKey.split('\n') : []) }
  }, [scope, readyKey, flags.bootstrapPending])

  const check = useQuery({
    queryKey: [...HUB_SOURCES_KEY, 'updates', scope, checkSources],
    // Each answer carries the inventory generation it was asked about, so a row that
    // names neither version nor revision cannot be read against a later install.
    queryFn: async (): Promise<CheckedUpdates> => {
      const asked = inventory
      return { ...await getSkillHubUpdates(profile), inventory: asked }
    },
    enabled: flags.hasManagedSkills ? !flags.bootstrapPending && (flags.hasHubSkills || checkSources.length > 0) : flags.hasHubSkills,
    // An answer naming a checked source whose check failed leaves that source's installs without
    // a verdict: it is shown with a retry and not kept for the stale time, so the next mount re-asks.
    staleTime: query => checkFailures(query.state.data, checkSources).length ? 0 : 15 * 60_000,
    retry: false
  })

  // A rejected refetch retains the previous body, including any old per-source errors.
  const requestFailed = checkSources.length > 0 && check.isError
  const failures = requestFailed ? [] : checkFailures(check.data, checkSources)

  return { data: check.data, requestFailed, failures, refetch: check.refetch }
}

/** Evict scoped update checks that covered a source no longer ready. */
export function retireUpdateChecks(scope: string, ready: string[]) {
  queryClient.removeQueries({
    queryKey: [...HUB_SOURCES_KEY, 'updates', scope],
    predicate: query => Array.isArray(query.queryKey[3]) && (query.queryKey[3] as string[]).some(id => !ready.includes(id))
  })
}

/** The checked sources whose `/hub/updates` check failed; their managed installs have no verdict. */
function checkFailures(data: SkillHubUpdatesResponse | undefined, checkSources: string[]) {
  return (data?.provider_errors ?? []).filter(error => checkSources.includes(error.source))
}

/**
 * Discovery data (search pages, previews) lives only while its source is live. When a
 * source's lifecycle ends (disable, owner replacement, loss of readiness) its pages and
 * previews are dropped, so a reappearance fetches a new first page before any entry,
 * cursor or action is shown as current. An in-flight confirmation is not discovery data;
 * `useProviderAction` keeps it separately and nothing here touches it.
 */
export function retireSourceCaches(scope: string, live: string[]) {
  queryClient.removeQueries({
    queryKey: [PROVIDER_CATALOG_KEY, scope],
    predicate: query => (query.queryKey[2] as string[]).some(id => !live.includes(id))
  })
  queryClient.removeQueries({
    queryKey: [PROVIDER_PREVIEW_KEY, scope],
    predicate: query => !live.some(id => String(query.queryKey[2]).startsWith(`${id}:`))
  })
}

// React Query hands out the same `pages` array until a page changes. Parse once per array so the
// installed feed, keyed by these entries' identities, is not rebuilt on every render.
const providerEntries = memoArgs((pages: ProviderSearchPage[][] | undefined) =>
  parseCatalog('skills', (pages ?? []).flat().flatMap(page => page.results).map(row => ({
    ...row, author: row.provider?.author, version: row.provider?.version, installIdentifier: row.identifier
  })))
)

/** Provider pages have their own scoped cache; public discovery never waits on them. */
export function useProviderCatalog(sources: CatalogSource[], profile: ProfileScope, query: string) {
  const ready = sources.filter(source => source.state === 'ready' && source.searchable)
  const scope = profileScopeKey(profile)
  const liveKey = ready.map(source => source.id).join('\n')
  // The sources one "Load more" names. A further page follows only their cursors: another
  // shelf's cursor stays where it is until its own button asks for it.
  const requested = useRef<string[] | null>(null)

  useEffect(() => {
    retireSourceCaches(scope, liveKey ? liveKey.split('\n') : [])
  }, [scope, liveKey])

  const result = useInfiniteQuery({
    queryKey: [PROVIDER_CATALOG_KEY, scope, ready.map(source => source.id), query],
    queryFn: async ({ pageParam, signal }: { pageParam: SourceCursors; signal?: AbortSignal }): Promise<SourcePage[]> => {
      const only = requested.current
      requested.current = null

      return Promise.all(Object.entries(pageParam).filter(([source]) => !only || only.includes(source)).map(async ([source, cursor]) => {
        try { return { source, ...await searchProvider(profile, source, query, cursor, signal) } }
        catch (error) { return { source, results: [], next_cursor: null, provider_errors: [{ source, code: 'provider_unavailable', message: String(error instanceof Error ? error.message : error) }] } }
      }))
    },
    initialPageParam: Object.fromEntries(ready.map(source => [source.id, null] as const)) as SourceCursors,
    getNextPageParam: (_last: SourcePage[], pages: SourcePage[][]) => nextPageParam(pages),
    enabled: ready.length > 0,
    staleTime: 60_000,
    retry: false
  })

  const pages = result.data?.pages.flat() ?? []
  const entries = providerEntries(result.data?.pages)

  const failures = pages.flatMap(page => [
    ...(page.provider_errors ?? []).map(error => error.message),
    ...(page.timed_out ?? [])
  ])

  // The sources whose latest page left a cursor: each one's shelf ends with the "Load more" that fetches it.
  const next = result.data?.pages.length ? nextPageParam(result.data.pages) : undefined

  const sourceMore: SourceMore | undefined = next
    ? {
        sources: Object.keys(next),
        pending: result.isFetchingNextPage,
        onMore: only => {
          requested.current = only
          void result.fetchNextPage({ cancelRefetch: false }).finally(() => { if (requested.current === only) { requested.current = null } })
        }
      }
    : undefined

  return { ...result, entries, failures, sourceMore }
}

/**
 * Each source's cursor from its latest page, unless that page repeated the cursor its previous page
 * already followed; `undefined` ends paging. Sources page independently, so a source's latest page
 * need not be the last page fetched.
 */
function nextPageParam(pages: SourcePage[][]): SourceCursors | undefined {
  const bySource = new Map<string, SourcePage[]>()

  for (const page of pages.flat()) { bySource.set(page.source, [...(bySource.get(page.source) ?? []), page]) }

  const next: SourceCursors = {}

  for (const [source, sourcePages] of bySource) {
    const latest = sourcePages[sourcePages.length - 1]

    if (latest.next_cursor && !sourcePages.slice(0, -1).some(previous => previous.next_cursor === latest.next_cursor)) {
      next[source] = latest.next_cursor
    }
  }

  return Object.keys(next).length ? next : undefined
}
