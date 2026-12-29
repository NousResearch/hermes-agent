// GitHub pull-request links in chat: parse the URL, decide the visible label, and read the backend's
// live preview (`GET /api/git/github-pr`, hermes_cli/github_pr_preview.py) through the query layer.
//
// The backend owns the GitHub call and its credentials (public and private repositories, per
// profile); the query cache holds its answer keyed by the owning (connection, profile) and the PR,
// so a transcript with many links to one PR asks once, and another gateway or profile asks anew.

import { type QueryKey, queryOptions, useQuery } from '@tanstack/react-query'
import { useCallback, useMemo } from 'react'

import {
  $apiRequestLocalMode,
  $apiRequestScope,
  ambientOwnerConnectionId,
  getApiRequestConnection,
  getApiRequestProfile
} from '@/api/client'
import { hermesApi } from '@/hermes'
import { queryClient } from '@/lib/query-client'
import { useStoresSelector } from '@/lib/use-session-slice'

export type GithubPrState = 'closed' | 'draft' | 'merged' | 'open'

export interface GithubPrRef {
  owner: string
  repo: string
  number: number
  /** What follows `/pull/N`: `files`, `commits`, `checks`, … ('' for the PR itself). */
  subpath: string
  /** The URL fragment without `#` (`discussion_r…`, `issuecomment-…`), or ''. */
  fragment: string
}

export interface GithubPrPreview {
  owner: string
  repo: string
  number: number
  title: string
  state: GithubPrState
  draft: boolean
  merged: boolean
  headRef: string
  baseRef: string
  author: string
  bodyExcerpt: string
  url: string
  isPrivate: boolean
  additions: null | number
  deletions: null | number
  changedFiles: null | number
  updatedAt: string
}

export type GithubPrPreviewEntry =
  /** `retryable`: the failure says nothing about the PR (network, rate limit, 5xx), so a hover or
   *  focus asks again before the error's TTL runs out. */
  | { retryable: boolean; status: 'error' }
  | { status: 'loading' }
  | { data: GithubPrPreview; status: 'ready' }

const OWNER_RE = /^[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}$/
const REPO_RE = /^[A-Za-z0-9._-]{1,100}$/
const PR_PATH_RE = /^\/([^/]+)\/([^/]+)\/pull\/(\d{1,10})(?:\/([^?#]*))?\/?$/
const GITHUB_HOSTS = new Set(['github.com', 'www.github.com'])
const MAX_NUMBER = 2 ** 31 - 1

/** `https://github.com/<owner>/<repo>/pull/<n>[/files|/commits|/checks…][#fragment]`, else null. */
export function parseGithubPrUrl(href: null | string | undefined): GithubPrRef | null {
  if (!href) {
    return null
  }

  let url: URL

  try {
    url = new URL(href.trim())
  } catch {
    return null
  }

  if (url.protocol !== 'https:' && url.protocol !== 'http:') {
    return null
  }

  if (!GITHUB_HOSTS.has(url.hostname.toLowerCase()) || url.username || url.password || url.port) {
    return null
  }

  const match = PR_PATH_RE.exec(url.pathname)

  if (!match) {
    return null
  }

  const [, owner, repo, digits, rest = ''] = match
  const number = Number(digits)

  if (!OWNER_RE.test(owner) || !REPO_RE.test(repo) || repo === '.' || repo === '..') {
    return null
  }

  if (!Number.isSafeInteger(number) || number < 1 || number > MAX_NUMBER || digits.startsWith('0')) {
    return null
  }

  return { fragment: url.hash.replace(/^#/, ''), number, owner, repo, subpath: rest.replace(/\/+$/, '') }
}

function sameRepo(a: string, b: string): boolean {
  return a.toLowerCase() === b.toLowerCase()
}

/** True when a link's visible text only restates the PR (the bare URL, `#N`, `PR #N`), so the chip
 *  may replace it with `PR #N`. Any other authored label is kept, including `owner/repo#N`: it
 *  tells apart PRs of different repositories in one message. */
export function isRestatedPrLabel(text: string, ref: GithubPrRef): boolean {
  const label = text.trim()

  if (!label) {
    return true
  }

  const parsed = parseGithubPrUrl(/^https?:\/\//i.test(label) ? label : `https://${label}`)

  if (parsed && parsed.number === ref.number && sameRepo(parsed.owner, ref.owner) && sameRepo(parsed.repo, ref.repo)) {
    return true
  }

  const short = /^(?:(?:pr|pull request)\s*)?#(\d+)$/i.exec(label)

  return short !== null && Number(short[1]) === ref.number
}

export function githubPrKey(ref: Pick<GithubPrRef, 'number' | 'owner' | 'repo'>): string {
  return `${ref.owner.toLowerCase()}/${ref.repo.toLowerCase()}#${ref.number}`
}

// ── preview query ─────────────────────────────────────────────────────────────────────────────────

/** Mirrors the backend TTLs: moving PRs refresh sooner than settled ones; failures retry later. */
const TTL_ACTIVE_MS = 5 * 60_000
const TTL_SETTLED_MS = 30 * 60_000
const TTL_ERROR_MS = 2 * 60_000
const QUERY_ROOT = 'github-pr'
const LOADING: GithubPrPreviewEntry = { status: 'loading' }
const ERROR: GithubPrPreviewEntry = { retryable: false, status: 'error' }
const RETRYABLE_ERROR: GithubPrPreviewEntry = { retryable: true, status: 'error' }

/** The gateway + profile a preview is asked of. A profile belongs to one gateway, so both halves key
 *  the answer: another gateway or profile may see a private repository this one cannot. */
export interface GithubPrOwner {
  /** Registry connection pin (null → the window's primary). Sent as the request's routing pin. */
  connectionId: null | string
  /** Cache identity of the serving connection (`'local'` for the local pool); never sent. */
  identity: string
  profile: null | string
}

export function githubPrOwner(): GithubPrOwner {
  return {
    connectionId: getApiRequestConnection(),
    identity: ambientOwnerConnectionId() ?? 'primary',
    profile: getApiRequestProfile()
  }
}

/** A surface's own session owner (a split-pane or Bot tile), when it differs from the window's. */
export interface GithubPrScopeOwner {
  connectionId?: null | string
  profile?: null | string
}

/** The window's owner with a tile's owner laid over it: a tile asks its own gateway and profile. */
export function githubPrOwnerFor(scope?: GithubPrScopeOwner): GithubPrOwner {
  const ambient = githubPrOwner()

  if (!scope?.connectionId && !scope?.profile) {
    return ambient
  }

  // The window's profile names a profile on the window's gateway; a tile pinned to another gateway
  // without a profile of its own asks that gateway's default profile instead.
  const otherGateway =
    Boolean(scope.connectionId) &&
    scope.connectionId !== ambient.connectionId &&
    scope.connectionId !== ambient.identity

  return {
    connectionId: scope.connectionId || ambient.connectionId,
    identity: scope.connectionId || ambient.identity,
    profile: scope.profile || (otherGateway ? null : ambient.profile)
  }
}

function useGithubPrOwner(scope?: GithubPrScopeOwner): GithubPrOwner {
  const scopeConnection = scope?.connectionId ?? null
  const scopeProfile = scope?.profile ?? null

  // Local mode is part of the identity (local pool vs an untagged remote primary), so it re-keys too.
  const identity = useStoresSelector([$apiRequestScope, $apiRequestLocalMode], (): string =>
    JSON.stringify(githubPrOwnerFor({ connectionId: scopeConnection, profile: scopeProfile }))
  )

  return useMemo((): GithubPrOwner => JSON.parse(identity) as GithubPrOwner, [identity])
}

export function githubPrQueryKey(owner: GithubPrOwner, ref: Pick<GithubPrRef, 'number' | 'owner' | 'repo'>): QueryKey {
  return [QUERY_ROOT, owner.identity, owner.profile ?? '', githubPrKey(ref)]
}

function ttlFor(entry: GithubPrPreviewEntry | undefined): number {
  if (entry?.status === 'ready') {
    return entry.data.state === 'merged' || entry.data.state === 'closed' ? TTL_SETTLED_MS : TTL_ACTIVE_MS
  }

  return TTL_ERROR_MS
}

function isPreview(value: unknown): value is GithubPrPreview {
  const data = value as GithubPrPreview | null

  return Boolean(
    data &&
    typeof data === 'object' &&
    typeof data.title === 'string' &&
    ['closed', 'draft', 'merged', 'open'].includes(data.state)
  )
}

// Auth / not-found / bad-request answers are this owner's verdict on the PR; anything else (network,
// timeout, 429, 5xx) is transient. Errors arrive as text that leads with or names the status.
const DEFINITIVE_STATUS_RE = /\b(400|401|403|404)\b/

// A visible message may hold dozens of PR links: at most this many lookups are in flight at once,
// the rest wait their turn in order, so a burst never floods the backend or GitHub's budget.
export const GITHUB_PR_MAX_CONCURRENT = 4
let lookupsInFlight = 0
let gatewaySwitchEpoch = 0
const waitingLookups: Array<() => void> = []

function abortError(signal?: AbortSignal): Error {
  if (signal?.reason instanceof Error) {
    return signal.reason
  }

  return new DOMException('Aborted', 'AbortError')
}

async function withLookupSlot<T>(run: () => Promise<T>, signal?: AbortSignal): Promise<T> {
  if (signal?.aborted) {
    throw abortError(signal)
  }

  if (lookupsInFlight < GITHUB_PR_MAX_CONCURRENT) {
    lookupsInFlight += 1
  } else {
    // The finishing lookup hands its slot straight to the next in line. If a query is cancelled
    // while waiting (unmount, gateway switch), drop it from the queue without taking a slot.
    await new Promise<void>((resolve, reject) => {
      const onAbort = () => {
        const index = waitingLookups.indexOf(grant)

        if (index >= 0) {
          waitingLookups.splice(index, 1)
        }

        reject(abortError(signal))
      }

      const grant = () => {
        signal?.removeEventListener('abort', onAbort)
        resolve()
      }

      waitingLookups.push(grant)
      signal?.addEventListener('abort', onAbort, { once: true })
    })
  }

  try {
    if (signal?.aborted) {
      throw abortError(signal)
    }

    return await run()
  } finally {
    const next = waitingLookups.shift()

    if (next) {
      next()
    } else {
      lookupsInFlight -= 1
    }
  }
}

interface FetchResult {
  entry: GithubPrPreviewEntry
  /** Whether a failure says nothing about the PR (keep the last good answer through it). */
  transient: boolean
}

function ambientOwnerChanged(owner: GithubPrOwner, startEpoch: number, startLocalMode: boolean): boolean {
  if (owner.connectionId !== null) {
    return false
  }

  return (
    gatewaySwitchEpoch !== startEpoch ||
    $apiRequestLocalMode.get() !== startLocalMode ||
    Boolean($apiRequestScope.get().connectionId)
  )
}

async function fetchPreview(
  owner: GithubPrOwner,
  ref: Pick<GithubPrRef, 'number' | 'owner' | 'repo'>,
  signal?: AbortSignal
): Promise<FetchResult> {
  if (typeof window === 'undefined' || !window.hermesDesktop?.api) {
    return { entry: ERROR, transient: false }
  }

  const query = new URLSearchParams({ number: String(ref.number), owner: ref.owner, repo: ref.repo })
  const startEpoch = gatewaySwitchEpoch
  const startLocalMode = $apiRequestLocalMode.get()

  try {
    // Passive read: the owner's profile routes it, without the foreground slot an explicit scope takes.
    const value = await withLookupSlot(() => {
      if (ambientOwnerChanged(owner, startEpoch, startLocalMode)) {
        throw abortError(signal)
      }

      return hermesApi<unknown>({
        ...(owner.connectionId ? { connectionId: owner.connectionId } : {}),
        ...(owner.profile ? { profile: owner.profile } : {}),
        passive: true,
        path: `/api/git/github-pr?${query.toString()}`,
        timeoutMs: 15_000
      })
    }, signal)

    return { entry: isPreview(value) ? { data: value, status: 'ready' } : ERROR, transient: false }
  } catch (error) {
    if (signal?.aborted || ambientOwnerChanged(owner, startEpoch, startLocalMode)) {
      throw error
    }

    const text = error instanceof Error ? error.message : String(error ?? '')

    const transient = !DEFINITIVE_STATUS_RE.test(text)

    return { entry: transient ? RETRYABLE_ERROR : ERROR, transient }
  }
}

/** Never rejects: a missing endpoint (an older backend), no bridge, or a GitHub failure is an
 *  `{ status: 'error' }` entry and the link stays a plain shortened chip. A transient refresh failure
 *  keeps the last good data instead of flashing back to error; a not-found or auth answer drops it,
 *  so a preview the owner can no longer see is not kept on screen. */
function previewQuery(owner: GithubPrOwner, ref: Pick<GithubPrRef, 'number' | 'owner' | 'repo'>) {
  const queryKey = githubPrQueryKey(owner, ref)

  return queryOptions({
    queryFn: async ({ signal }): Promise<GithubPrPreviewEntry> => {
      const { entry, transient } = await fetchPreview(owner, ref, signal)
      const previous = queryClient.getQueryData<GithubPrPreviewEntry>(queryKey)

      return entry.status === 'error' && transient && previous?.status === 'ready' ? previous : entry
    },
    // Outlives every TTL so a failed refresh still finds the last good answer to keep.
    gcTime: TTL_SETTLED_MS * 2,
    queryKey,
    // Each lookup may spend the user's GitHub quota: nothing re-asks in the background. A link asks
    // when it first nears the viewport, on a remount once stale, and on hover / focus (`recheck`).
    refetchOnReconnect: false,
    refetchOnWindowFocus: false,
    retry: false,
    staleTime: query => ttlFor(query.state.data)
  })
}

/** The cached entry for a PR under the current owner (loading until the first answer); never fetches. */
export function peekGithubPrPreview(
  ref: Pick<GithubPrRef, 'number' | 'owner' | 'repo'>,
  owner: GithubPrOwner = githubPrOwner()
): GithubPrPreviewEntry {
  return queryClient.getQueryData<GithubPrPreviewEntry>(githubPrQueryKey(owner, ref)) ?? LOADING
}

/** Fetch (or join the in-flight fetch of) one PR's preview for an owner; a fresh entry answers from
 *  the cache. */
export function loadGithubPrPreview(
  ref: Pick<GithubPrRef, 'number' | 'owner' | 'repo'>,
  owner: GithubPrOwner = githubPrOwner()
): Promise<GithubPrPreviewEntry> {
  return queryClient.fetchQuery(previewQuery(owner, ref))
}

export interface GithubPrPreviewHandle {
  entry: GithubPrPreviewEntry | null
  /** Re-ask the backend when the entry is stale or a retryable error (the link's card is opening). */
  recheck: () => void
}

const IDLE_REF = { number: 0, owner: '', repo: '' }

/** Live preview entry for a PR link under the current (connection, profile), or the surface's own
 *  `scope` owner (a session tile) when it has one. Starts (or joins) the lookup once `visible` (the
 *  link has neared the viewport; a cached answer shows either way). Nothing re-asks in the
 *  background: `recheck` re-asks stale data or a retryable failure when the user looks at the PR,
 *  so a PR that merged since changes its glyph then. */
export function useGithubPrPreview(
  ref: GithubPrRef | null,
  scope?: GithubPrScopeOwner,
  visible = true
): GithubPrPreviewHandle {
  const owner = useGithubPrOwner(scope)
  const options = previewQuery(owner, ref ?? IDLE_REF)
  const { queryKey } = options

  const { data, refetch } = useQuery({ ...options, enabled: Boolean(ref) && visible }, queryClient)

  // Reads the query when called, not when rendered: a hover that opens the card later still sees
  // an answer that arrived in between, and never restarts a lookup already in flight.
  const recheck = useCallback(() => {
    const query = ref ? queryClient.getQueryCache().find<GithubPrPreviewEntry>({ exact: true, queryKey }) : undefined

    if (!query || query.state.fetchStatus === 'fetching') {
      return
    }

    const entry = query.state.data
    const stale = entry === undefined || query.isStaleByTime(ttlFor(entry))

    if (stale || (entry.status === 'error' && entry.retryable)) {
      void refetch({ cancelRefetch: false })
    }
  }, [queryKey, ref, refetch])

  return { entry: ref ? (data ?? LOADING) : null, recheck }
}

/** Forget every preview on a gateway switch: the untagged primary keeps its cache identity across
 *  gateways, and the previous gateway may have seen private repositories this one cannot. Mounted
 *  links ask the new gateway. */
export function resetGithubPrPreviews(): void {
  gatewaySwitchEpoch += 1
  void queryClient.resetQueries({ queryKey: [QUERY_ROOT] })
}

export function __resetGithubPrPreviewCache(): void {
  gatewaySwitchEpoch += 1
  queryClient.removeQueries({ queryKey: [QUERY_ROOT] })
}
