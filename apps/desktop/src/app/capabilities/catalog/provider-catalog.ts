import { useQueries, useQuery } from '@tanstack/react-query'
import { useEffect, useState } from 'react'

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
/** The pages one source has shown for one query, in order. Each source pages on its own. */
interface SourcePages {
  pages: SourcePage[]
}

/**
 * The `/hub/updates` check. Upstream check fetches every hub skill's source: cache it for a
 * while, and never let a slow or failed check hold up the page. Managed installs take their
 * update verdict from the provider check rows of this response, so with managed installs the
 * check waits for bootstrap to publish the ready sources and is keyed by them: a source
 * becoming ready re-checks its installs instead of reading a stale answer as current.
 * Profiles without managed installs keep the stock mount-time check.
 */
export function useProviderUpdates(
  profile: ProfileScope,
  flags: { hasHubSkills: boolean; hasManagedSkills: boolean; bootstrapPending: boolean },
  sources: CatalogSource[],
  inventory: Record<string, string> = {}
) {
  const checkSources = flags.hasManagedSkills
    ? sources.filter(source => source.state === 'ready').map(source => source.id)
    : []
  const scope = profileScopeKey(profile)
  const checkKey = checkSources.join('\n')

  // A check answers for the source set it was keyed by. When that set changes, every answer
  // for another set belongs to an earlier source lifecycle: A → AB → A must ask again rather
  // than read A's first answer after AB reported something newer. Only the current key stays.
  useEffect(() => {
    if (!flags.bootstrapPending) {
      retireUpdateChecks(scope, checkKey ? checkKey.split('\n') : [])
    }
  }, [scope, checkKey, flags.bootstrapPending])

  const check = useQuery({
    queryKey: [...HUB_SOURCES_KEY, 'updates', scope, checkSources],
    // Each answer carries the inventory generation it was asked about, so a row that
    // names neither version nor revision cannot be read against a later install.
    queryFn: async (): Promise<CheckedUpdates> => {
      const asked = inventory
      return { ...(await getSkillHubUpdates(profile)), inventory: asked }
    },
    enabled: flags.hasManagedSkills
      ? !flags.bootstrapPending && (flags.hasHubSkills || checkSources.length > 0)
      : flags.hasHubSkills,
    // An answer naming a checked source whose check failed leaves that source's installs without
    // a verdict: it is shown with a retry and not kept for the stale time, so the next mount re-asks.
    staleTime: query => (checkFailures(query.state.data, checkSources).length ? 0 : 15 * 60_000),
    retry: false
  })

  // A rejected refetch retains the previous body, including any old per-source errors.
  const requestFailed = checkSources.length > 0 && check.isError
  const failures = requestFailed ? [] : checkFailures(check.data, checkSources)

  return { data: check.data, requestFailed, failures, refetch: check.refetch }
}

/** Evict the scoped update checks keyed by any source set other than the current one. */
export function retireUpdateChecks(scope: string, current: string[]) {
  queryClient.removeQueries({
    queryKey: [...HUB_SOURCES_KEY, 'updates', scope],
    predicate: query => {
      const checked = query.queryKey[3]

      return (
        Array.isArray(checked) &&
        (checked.length !== current.length || checked.some((id, index) => id !== current[index]))
      )
    }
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
    predicate: query => !live.includes(String(query.queryKey[2]))
  })
  queryClient.removeQueries({
    queryKey: [PROVIDER_PREVIEW_KEY, scope],
    predicate: query => !live.some(id => String(query.queryKey[2]).startsWith(`${id}:`))
  })
}

// React Query hands out the same data object per source until one of its pages changes. Parse
// once per set of them so the installed feed, keyed by these entries' identities, is not rebuilt
// on every render.
const providerEntries = memoArgs((...sources: (SourcePages | undefined)[]) =>
  parseCatalog(
    'skills',
    sources
      .flatMap(data => data?.pages ?? [])
      .flatMap(page => page.results)
      .map(row => ({
        ...row,
        author: row.provider?.author,
        version: row.provider?.version,
        installIdentifier: row.identifier
      }))
  )
)

const providerKey = (scope: string, source: string, query: string) =>
  [PROVIDER_CATALOG_KEY, scope, source, query] as const

/** One source page. A failure is that source's notice, never the other sources' loss. */
async function sourcePage(
  profile: ProfileScope,
  source: string,
  query: string,
  cursor: string | null,
  signal?: AbortSignal
): Promise<SourcePage> {
  try {
    return { source, ...(await searchProvider(profile, source, query, cursor, signal)) }
  } catch (error) {
    return {
      source,
      results: [],
      next_cursor: null,
      provider_errors: [
        { source, code: 'provider_unavailable', message: String(error instanceof Error ? error.message : error) }
      ]
    }
  }
}

/** The cursor a source's latest page left, unless an earlier page already followed it; `null` ends that source. */
function nextCursor(pages: SourcePage[] | undefined): string | null {
  const latest = pages?.[pages.length - 1]

  return latest?.next_cursor && !pages!.slice(0, -1).some(page => page.next_cursor === latest.next_cursor)
    ? latest.next_cursor
    : null
}

/**
 * Provider pages have their own scoped cache; public discovery never waits on them. Each ready
 * source has its own cache entry for the query, holding the pages that source has shown, so a
 * source's "Load more" and any refetch touch only that source: a refetch walks the source's own
 * cursors again to the depth it had reached, never another source's.
 */
export function useProviderCatalog(sources: CatalogSource[], profile: ProfileScope, query: string) {
  const ready = sources.filter(source => source.state === 'ready' && source.searchable)
  const scope = profileScopeKey(profile)
  const liveKey = ready.map(source => source.id).join('\n')
  const [loadingMore, setLoadingMore] = useState<ReadonlySet<string>>(new Set())

  useEffect(() => {
    retireSourceCaches(scope, liveKey ? liveKey.split('\n') : [])
  }, [scope, liveKey])

  const results = useQueries({
    queries: ready.map(source => ({
      queryKey: providerKey(scope, source.id, query),
      queryFn: async ({ signal }: { signal?: AbortSignal }): Promise<SourcePages> => {
        const depth = Math.max(
          1,
          queryClient.getQueryData<SourcePages>(providerKey(scope, source.id, query))?.pages.length ?? 1
        )
        const pages: SourcePage[] = [await sourcePage(profile, source.id, query, null, signal)]

        for (let cursor = nextCursor(pages); cursor && pages.length < depth; cursor = nextCursor(pages)) {
          pages.push(await sourcePage(profile, source.id, query, cursor, signal))
        }

        return { pages }
      },
      staleTime: 60_000,
      retry: false
    }))
  })

  const datas = results.map(result => result.data)
  const entries = providerEntries(...datas)
  const pages = datas.flatMap(data => data?.pages ?? [])

  const failures = pages.flatMap(page => [
    ...(page.provider_errors ?? []).map(error => error.message),
    ...(page.timed_out ?? [])
  ])

  /** Append the next page of each named source. A page answered after its source's pages were
   *  replaced (refetch, retirement) is dropped rather than appended to the newer pages. */
  const loadMore = (ids: string[]) => {
    for (const id of ids) {
      const key = providerKey(scope, id, query)
      const before = queryClient.getQueryData<SourcePages>(key)
      const cursor = nextCursor(before?.pages)

      if (!before || !cursor || loadingMore.has(id)) {
        continue
      }

      setLoadingMore(current => new Set(current).add(id))
      void sourcePage(profile, id, query, cursor)
        .then(page => {
          if (queryClient.getQueryData(key) === before) {
            queryClient.setQueryData<SourcePages>(key, { pages: [...before.pages, page] })
          }
        })
        .finally(() =>
          setLoadingMore(current => {
            const next = new Set(current)
            next.delete(id)
            return next
          })
        )
    }
  }

  // The sources whose latest page left a cursor: each one's shelf ends with the "Load more" that fetches it.
  const more = ready.map(source => source.id).filter((_, index) => nextCursor(datas[index]?.pages))

  const sourceMore: SourceMore | undefined = more.length
    ? { sources: more, pending: [...loadingMore], onMore: loadMore }
    : undefined

  return {
    entries,
    failures,
    sourceMore,
    error: results.find(result => result.error)?.error ?? null,
    isFetching: results.some(result => result.isFetching),
    isSuccess: results.length > 0 && results.every(result => result.isSuccess),
    refetch: () => Promise.all(results.map(result => result.refetch()))
  }
}
