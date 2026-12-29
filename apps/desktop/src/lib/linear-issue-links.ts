// Linear issue links in chat: parse the URL, decide the visible label, and read the backend's live
// preview (`GET /api/linear/issue`) through the query layer.
//
// The backend owns the Linear call and its credentials (per profile); the query cache holds its
// answer keyed by the owning (connection, profile) and the issue, so a transcript with many links
// to one issue asks once, and another gateway or profile asks anew.

import { type QueryKey, queryOptions, useQuery } from '@tanstack/react-query'
import { useCallback, useMemo } from 'react'

import { $apiRequestLocalMode, $apiRequestScope } from '@/api/client'
import { hermesApi } from '@/hermes'
import { type GithubPrOwner, githubPrOwnerFor, type GithubPrScopeOwner } from '@/lib/github-pr-links'
import { queryClient } from '@/lib/query-client'
import { useStoresSelector } from '@/lib/use-session-slice'

export type LinearIssueStateType = 'backlog' | 'canceled' | 'completed' | 'started' | 'triage' | 'unstarted'

export const LINEAR_ISSUE_STATE_TYPES: readonly LinearIssueStateType[] = [
  'backlog',
  'canceled',
  'completed',
  'started',
  'triage',
  'unstarted'
]

export interface LinearIssueRef {
  /** Workspace URL key, lowercased. */
  workspace: string
  /** Issue identifier, uppercased (`HADESK-455`). */
  identifier: string
  /** The title slug after the identifier, or ''. */
  slug: string
  /** The URL fragment without `#` (`comment-…`), or ''. */
  fragment: string
}

export interface LinearIssueLabel {
  name: string
  color: string
}

export interface LinearIssuePreview {
  workspace: string
  identifier: string
  title: string
  stateName: string
  stateType: LinearIssueStateType
  stateColor: string
  /** 0 = none, 1 = urgent, 2 = high, 3 = medium, 4 = low. */
  priority: number
  priorityLabel: string
  assignee: string
  teamKey: string
  teamName: string
  projectName: string
  labels: LinearIssueLabel[]
  bodyExcerpt: string
  url: string
  updatedAt: string
}

/** An error's `retryable` says the failure tells nothing about the issue (network, rate limit, 5xx),
 *  so a hover or focus asks again before the error's TTL runs out. */
export type LinearIssuePreviewEntry =
  | { data: LinearIssuePreview; status: 'ready' }
  | { retryable: boolean; status: 'error' }
  | { status: 'loading' }

/** The (connection, profile) a preview is asked of: the same owner model as PR previews. */
export type LinearIssueOwner = GithubPrOwner
export type LinearIssueScopeOwner = GithubPrScopeOwner

type IssueKeyRef = Pick<LinearIssueRef, 'identifier' | 'workspace'>

const WORKSPACE_RE = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/
const IDENTIFIER_RE = /^[A-Za-z][A-Za-z0-9]{0,9}-[1-9][0-9]{0,9}$/
const ISSUE_PATH_RE = /^\/([^/]+)\/issue\/([^/]+)(?:\/([^/]*))?\/?$/
const LINEAR_HOSTS = new Set(['linear.app', 'www.linear.app'])

function parseHttpUrl(href: string): URL | null {
  try {
    const url = new URL(href.trim())

    return url.protocol === 'https:' || url.protocol === 'http:' ? url : null
  } catch {
    return null
  }
}

/** `https://linear.app/<workspace>/issue/<TEAM-123>[/<slug>][?…][#fragment]`, else null. */
export function parseLinearIssueUrl(href: null | string | undefined): LinearIssueRef | null {
  const url = href ? parseHttpUrl(href) : null

  if (!url || !LINEAR_HOSTS.has(url.hostname.toLowerCase()) || url.username || url.password || url.port) {
    return null
  }

  const match = ISSUE_PATH_RE.exec(url.pathname)

  if (!match) {
    return null
  }

  const [, workspace, identifier, slug = ''] = match

  if (!WORKSPACE_RE.test(workspace) || !IDENTIFIER_RE.test(identifier)) {
    return null
  }

  return {
    fragment: url.hash.replace(/^#/, ''),
    identifier: identifier.toUpperCase(),
    slug,
    workspace: workspace.toLowerCase()
  }
}

/** True when a link's visible text only restates the issue (the bare URL or its identifier), so the
 *  link may replace it with the identifier. Any other authored label is kept as written. */
export function isRestatedLinearIssueLabel(text: string, ref: IssueKeyRef): boolean {
  const label = text.trim()

  if (!label) {
    return true
  }

  if (label.toUpperCase() === ref.identifier.toUpperCase()) {
    return true
  }

  const parsed = parseLinearIssueUrl(/^https?:\/\//i.test(label) ? label : `https://${label}`)

  return parsed !== null && linearIssueKey(parsed) === linearIssueKey(ref)
}

export function linearIssueKey(ref: IssueKeyRef): string {
  return `${ref.workspace.toLowerCase()}/${ref.identifier.toUpperCase()}`
}

// ── preview query ─────────────────────────────────────────────────────────────────────────────────

/** Moving issues refresh sooner than settled ones; failures retry later. */
const TTL_ACTIVE_MS = 5 * 60_000
const TTL_SETTLED_MS = 30 * 60_000
const TTL_ERROR_MS = 2 * 60_000
const QUERY_ROOT = 'linear-issue'
const LOADING: LinearIssuePreviewEntry = { status: 'loading' }
const ERROR: LinearIssuePreviewEntry = { retryable: false, status: 'error' }
const RETRYABLE_ERROR: LinearIssuePreviewEntry = { retryable: true, status: 'error' }

export function linearIssueOwnerFor(scope?: LinearIssueScopeOwner): LinearIssueOwner {
  return githubPrOwnerFor(scope)
}

function useLinearIssueOwner(scope?: LinearIssueScopeOwner): LinearIssueOwner {
  const scopeConnection = scope?.connectionId ?? null
  const scopeProfile = scope?.profile ?? null

  // Local mode is part of the identity (local pool vs an untagged remote primary), so it re-keys too.
  const identity = useStoresSelector([$apiRequestScope, $apiRequestLocalMode], (): string =>
    JSON.stringify(linearIssueOwnerFor({ connectionId: scopeConnection, profile: scopeProfile }))
  )

  return useMemo((): LinearIssueOwner => JSON.parse(identity) as LinearIssueOwner, [identity])
}

export function linearIssueQueryKey(owner: LinearIssueOwner, ref: IssueKeyRef): QueryKey {
  return [QUERY_ROOT, owner.identity, owner.profile ?? '', linearIssueKey(ref)]
}

function ttlFor(entry: LinearIssuePreviewEntry | undefined): number {
  if (entry?.status !== 'ready') {
    return TTL_ERROR_MS
  }

  const settled = entry.data.stateType === 'completed' || entry.data.stateType === 'canceled'

  return settled ? TTL_SETTLED_MS : TTL_ACTIVE_MS
}

function isPreview(value: unknown): value is LinearIssuePreview {
  const data = value as LinearIssuePreview | null

  return Boolean(
    data &&
    typeof data === 'object' &&
    typeof data.title === 'string' &&
    typeof data.identifier === 'string' &&
    LINEAR_ISSUE_STATE_TYPES.includes(data.stateType)
  )
}

/** Fills the optional fields an older or partial answer may leave out, so the card never reads
 *  `undefined`. */
function normalizePreview(data: LinearIssuePreview): LinearIssuePreview {
  return {
    ...data,
    assignee: data.assignee || '',
    bodyExcerpt: data.bodyExcerpt || '',
    labels: Array.isArray(data.labels) ? data.labels.filter(label => typeof label?.name === 'string') : [],
    priority: Number.isInteger(data.priority) ? data.priority : 0,
    projectName: data.projectName || '',
    stateName: data.stateName || '',
    teamKey: data.teamKey || '',
    teamName: data.teamName || '',
    updatedAt: data.updatedAt || '',
    workspace: data.workspace || ''
  }
}

// Auth / not-found / bad-request answers are this owner's verdict on the issue; anything else
// (network, timeout, 429, 5xx) is transient. Errors arrive as text that leads with or names the status.
const DEFINITIVE_STATUS_RE = /\b(400|401|403|404)\b/

// A visible message may hold dozens of issue links: at most this many lookups are in flight at once,
// the rest wait their turn in order, so a burst never floods the backend or Linear's budget.
export const LINEAR_ISSUE_MAX_CONCURRENT = 4
let lookupsInFlight = 0
let gatewaySwitchEpoch = 0
const waitingLookups: Array<() => void> = []

function abortError(signal?: AbortSignal): Error {
  return signal?.reason instanceof Error ? signal.reason : new DOMException('Aborted', 'AbortError')
}

function waitForSlot(signal?: AbortSignal): Promise<void> {
  // The finishing lookup hands its slot straight to the next in line. A query cancelled while
  // waiting (unmount, gateway switch) leaves the queue without taking a slot.
  return new Promise<void>((resolve, reject) => {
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

function releaseSlot() {
  const next = waitingLookups.shift()

  if (next) {
    next()
  } else {
    lookupsInFlight -= 1
  }
}

async function withLookupSlot<T>(run: () => Promise<T>, signal?: AbortSignal): Promise<T> {
  if (signal?.aborted) {
    throw abortError(signal)
  }

  if (lookupsInFlight < LINEAR_ISSUE_MAX_CONCURRENT) {
    lookupsInFlight += 1
  } else {
    await waitForSlot(signal)
  }

  try {
    if (signal?.aborted) {
      throw abortError(signal)
    }

    return await run()
  } finally {
    releaseSlot()
  }
}

interface FetchResult {
  entry: LinearIssuePreviewEntry
  /** Whether a failure says nothing about the issue (keep the last good answer through it). */
  transient: boolean
}

function ambientOwnerChanged(owner: LinearIssueOwner, startEpoch: number, startLocalMode: boolean): boolean {
  if (owner.connectionId !== null) {
    return false
  }

  return (
    gatewaySwitchEpoch !== startEpoch ||
    $apiRequestLocalMode.get() !== startLocalMode ||
    Boolean($apiRequestScope.get().connectionId)
  )
}

function requestPreview(owner: LinearIssueOwner, ref: IssueKeyRef): Promise<unknown> {
  const query = new URLSearchParams({ identifier: ref.identifier, workspace: ref.workspace })

  // Passive read: the owner's profile routes it, without the foreground slot an explicit scope takes.
  return hermesApi<unknown>({
    ...(owner.connectionId ? { connectionId: owner.connectionId } : {}),
    ...(owner.profile ? { profile: owner.profile } : {}),
    passive: true,
    path: `/api/linear/issue?${query.toString()}`,
    timeoutMs: 15_000
  })
}

async function fetchPreview(owner: LinearIssueOwner, ref: IssueKeyRef, signal?: AbortSignal): Promise<FetchResult> {
  if (typeof window === 'undefined' || !window.hermesDesktop?.api) {
    return { entry: ERROR, transient: false }
  }

  const startEpoch = gatewaySwitchEpoch
  const startLocalMode = $apiRequestLocalMode.get()

  try {
    const value = await withLookupSlot(() => {
      if (ambientOwnerChanged(owner, startEpoch, startLocalMode)) {
        throw abortError(signal)
      }

      return requestPreview(owner, ref)
    }, signal)

    return { entry: isPreview(value) ? { data: normalizePreview(value), status: 'ready' } : ERROR, transient: false }
  } catch (error) {
    if (signal?.aborted || ambientOwnerChanged(owner, startEpoch, startLocalMode)) {
      throw error
    }

    const transient = !DEFINITIVE_STATUS_RE.test(error instanceof Error ? error.message : String(error ?? ''))

    return { entry: transient ? RETRYABLE_ERROR : ERROR, transient }
  }
}

/** Never rejects: a missing endpoint (an older backend), no bridge, or a Linear failure is an
 *  `{ status: 'error' }` entry and the link stays a plain prose link. A transient refresh failure
 *  keeps the last good data; a not-found or auth answer drops it. */
function previewQuery(owner: LinearIssueOwner, ref: IssueKeyRef) {
  const queryKey = linearIssueQueryKey(owner, ref)

  return queryOptions({
    queryFn: async ({ signal }): Promise<LinearIssuePreviewEntry> => {
      const { entry, transient } = await fetchPreview(owner, ref, signal)
      const previous = queryClient.getQueryData<LinearIssuePreviewEntry>(queryKey)

      return entry.status === 'error' && transient && previous?.status === 'ready' ? previous : entry
    },
    // Outlives every TTL so a failed refresh still finds the last good answer to keep.
    gcTime: TTL_SETTLED_MS * 2,
    queryKey,
    // Nothing re-asks in the background: a link asks when it first nears the viewport, on a remount
    // once stale, and on hover / focus (`recheck`).
    refetchOnReconnect: false,
    refetchOnWindowFocus: false,
    retry: false,
    staleTime: query => ttlFor(query.state.data)
  })
}

/** The cached entry for an issue under the current owner (loading until the first answer); never fetches. */
export function peekLinearIssuePreview(
  ref: IssueKeyRef,
  owner: LinearIssueOwner = linearIssueOwnerFor()
): LinearIssuePreviewEntry {
  return queryClient.getQueryData<LinearIssuePreviewEntry>(linearIssueQueryKey(owner, ref)) ?? LOADING
}

/** Fetch (or join the in-flight fetch of) one issue's preview for an owner; a fresh entry answers
 *  from the cache. */
export function loadLinearIssuePreview(
  ref: IssueKeyRef,
  owner: LinearIssueOwner = linearIssueOwnerFor()
): Promise<LinearIssuePreviewEntry> {
  return queryClient.fetchQuery(previewQuery(owner, ref))
}

export interface LinearIssuePreviewHandle {
  entry: LinearIssuePreviewEntry | null
  /** Re-ask the backend when the entry is stale or a retryable error (the link's card is opening). */
  recheck: () => void
}

const IDLE_REF: IssueKeyRef = { identifier: '', workspace: '' }

/** Live preview entry for a Linear issue link under the current (connection, profile), or the
 *  surface's own `scope` owner (a session tile). Starts (or joins) the lookup once `visible`;
 *  `recheck` re-asks stale data or a retryable failure when the user looks at the issue. */
export function useLinearIssuePreview(
  ref: LinearIssueRef | null,
  scope?: LinearIssueScopeOwner,
  visible = true
): LinearIssuePreviewHandle {
  const owner = useLinearIssueOwner(scope)
  const options = previewQuery(owner, ref ?? IDLE_REF)
  const { queryKey } = options

  const { data, refetch } = useQuery({ ...options, enabled: Boolean(ref) && visible }, queryClient)

  // Reads the query when called, not when rendered: a hover that opens the card later still sees
  // an answer that arrived in between, and never restarts a lookup already in flight.
  const recheck = useCallback(() => {
    const query = ref ? queryClient.getQueryCache().find<LinearIssuePreviewEntry>({ exact: true, queryKey }) : undefined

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

/** Forget every preview on a gateway switch: the previous gateway may have seen private
 *  workspaces this one cannot. Mounted links ask the new gateway. */
export function resetLinearIssuePreviews(): void {
  gatewaySwitchEpoch += 1
  void queryClient.resetQueries({ queryKey: [QUERY_ROOT] })
}

export function __resetLinearIssuePreviewCache(): void {
  gatewaySwitchEpoch += 1
  queryClient.removeQueries({ queryKey: [QUERY_ROOT] })
}
