// GitHub pull-request links in chat: parse the URL, decide the visible label, and keep a small
// renderer cache of the backend's live preview (`GET /api/git/github-pr`, hermes_cli/github_pr_preview.py).
//
// The backend owns the GitHub call and its credentials (public and private repositories); this is a
// cache of its answer so a transcript with many links to one PR asks once, and a remount does not
// ask again until the entry goes stale.

import { useEffect, useSyncExternalStore } from 'react'

import { hermesApi } from '@/hermes'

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
  | { status: 'error' }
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

/** True when a link's visible text only restates the PR (`the bare URL`, `owner/repo#N`, `#N`,
 *  `PR #N`), so the chip may replace it with `PR #N`. Any other authored label is kept. */
export function isRestatedPrLabel(text: string, ref: GithubPrRef): boolean {
  const label = text.trim()

  if (!label) {
    return true
  }

  const parsed = parseGithubPrUrl(/^https?:\/\//i.test(label) ? label : `https://${label}`)

  if (parsed && parsed.number === ref.number && sameRepo(parsed.owner, ref.owner) && sameRepo(parsed.repo, ref.repo)) {
    return true
  }

  const short = /^(?:(?:pr|pull request)\s*)?(?:([\w.-]+)\/([\w.-]+))?#(\d+)$/i.exec(label)

  if (!short || Number(short[3]) !== ref.number) {
    return false
  }

  return !short[1] || (sameRepo(short[1], ref.owner) && sameRepo(short[2], ref.repo))
}

export function githubPrKey(ref: Pick<GithubPrRef, 'number' | 'owner' | 'repo'>): string {
  return `${ref.owner.toLowerCase()}/${ref.repo.toLowerCase()}#${ref.number}`
}

// ── renderer cache ────────────────────────────────────────────────────────────────────────────────

/** Mirrors the backend TTLs: moving PRs refresh sooner than settled ones; failures retry later. */
const TTL_ACTIVE_MS = 5 * 60_000
const TTL_SETTLED_MS = 30 * 60_000
const TTL_ERROR_MS = 2 * 60_000
const MAX_ENTRIES = 300

interface CacheSlot {
  entry: GithubPrPreviewEntry
  expires: number
}

const cache = new Map<string, CacheSlot>()
const inflight = new Map<string, Promise<GithubPrPreviewEntry>>()
const listeners = new Map<string, Set<() => void>>()
const LOADING: GithubPrPreviewEntry = { status: 'loading' }

function emit(key: string) {
  listeners.get(key)?.forEach(listener => listener())
}

function store(key: string, entry: GithubPrPreviewEntry) {
  const settled = entry.status === 'ready' && (entry.data.state === 'merged' || entry.data.state === 'closed')
  const ttl = entry.status === 'error' ? TTL_ERROR_MS : settled ? TTL_SETTLED_MS : TTL_ACTIVE_MS

  cache.delete(key)
  cache.set(key, { entry, expires: Date.now() + ttl })

  while (cache.size > MAX_ENTRIES) {
    const oldest = cache.keys().next().value

    if (oldest === undefined) {
      break
    }

    cache.delete(oldest)
  }

  emit(key)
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

/** The cached entry for a PR (loading until the first answer), never fetching by itself. */
export function peekGithubPrPreview(ref: Pick<GithubPrRef, 'number' | 'owner' | 'repo'>): GithubPrPreviewEntry {
  return cache.get(githubPrKey(ref))?.entry ?? LOADING
}

/** Fetch (or join the in-flight fetch of) one PR's preview. Never rejects: a missing endpoint (an
 *  older backend), no bridge, or a GitHub failure resolves to `{ status: 'error' }` and the link
 *  stays a plain shortened chip. */
export function loadGithubPrPreview(
  ref: Pick<GithubPrRef, 'number' | 'owner' | 'repo'>
): Promise<GithubPrPreviewEntry> {
  const key = githubPrKey(ref)
  const slot = cache.get(key)

  if (slot && slot.expires > Date.now()) {
    return Promise.resolve(slot.entry)
  }

  const pending = inflight.get(key)

  if (pending) {
    return pending
  }

  if (typeof window === 'undefined' || !window.hermesDesktop?.api) {
    store(key, { status: 'error' })

    return Promise.resolve(cache.get(key)!.entry)
  }

  const query = new URLSearchParams({ number: String(ref.number), owner: ref.owner, repo: ref.repo })

  const promise = Promise.resolve()
    .then(() =>
      hermesApi<unknown>({ passive: true, timeoutMs: 15_000, path: `/api/git/github-pr?${query.toString()}` })
    )
    .then(
      (value): GithubPrPreviewEntry => (isPreview(value) ? { data: value, status: 'ready' } : { status: 'error' }),
      (): GithubPrPreviewEntry => ({ status: 'error' })
    )
    .then(entry => {
      inflight.delete(key)
      // A stale answer after a refresh keeps the newer one's data instead of flashing back to error.
      const previous = cache.get(key)?.entry

      store(key, entry.status === 'error' && previous?.status === 'ready' ? previous : entry)

      return cache.get(key)!.entry
    })

  inflight.set(key, promise)

  return promise
}

function subscribe(key: string, listener: () => void): () => void {
  const set = listeners.get(key) ?? new Set()

  set.add(listener)
  listeners.set(key, set)

  return () => {
    set.delete(listener)

    if (!set.size) {
      listeners.delete(key)
    }
  }
}

/** Live preview entry for a PR link; starts (or joins) the lookup on mount and when stale. */
export function useGithubPrPreview(ref: GithubPrRef | null): GithubPrPreviewEntry | null {
  const key = ref ? githubPrKey(ref) : ''

  const entry = useSyncExternalStore(
    listener => (key ? subscribe(key, listener) : () => undefined),
    () => (key ? (cache.get(key)?.entry ?? LOADING) : null),
    () => (key ? (cache.get(key)?.entry ?? LOADING) : null)
  )

  const owner = ref?.owner ?? ''
  const repo = ref?.repo ?? ''
  const number = ref?.number ?? 0

  useEffect(() => {
    if (key) {
      void loadGithubPrPreview({ number, owner, repo })
    }
  }, [key, number, owner, repo])

  return entry
}

export function __resetGithubPrPreviewCache(): void {
  cache.clear()
  inflight.clear()
  listeners.clear()
}
