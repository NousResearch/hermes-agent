import { backendScopeKey, backendScopePrefix } from '@hermes/shared'
import { useMemo, useSyncExternalStore } from 'react'

import { recentPageUrl } from '@/lib/recent-page-url'
import { readKey, writeKey } from '@/lib/storage'

import { previewTabInAnyProfile, previewTabOwnerProfile } from './preview'
import { currentSessionId } from './preview-ownership'
import { normalizeProfileKey } from './profile'
import { $connection, knownSessionOwner, ownerLookupSessionRows } from './session'

/**
 * The pages the user visited in the in-app Browser, kept on this device, one
 * list per agent: a profile on one machine (`recentPagesOwner`). Every change
 * re-reads storage first: two windows share it, and neither may write back a
 * stale copy.
 */
export interface RecentPage {
  at: number
  title: string
  url: string
  visits: number
}

const STORAGE_KEY = 'hermes.desktop.browserRecents'
const MAX_PAGES = 100
const MAX_TITLE = 200
const DAY_MS = 86_400_000

const listeners = new Set<() => void>()

const keyFor = (owner: string) => `${STORAGE_KEY}.${encodeURIComponent(owner)}`

/** The machine this window is on; a saved address without a registry id is named by that address. */
function windowConnection(): string {
  const connection = $connection.get()

  return connection?.connectionId?.trim() || (connection?.mode === 'remote' ? `url:${connection.baseUrl}` : '')
}

/** The key of one agent's list. Without a machine, the one this window is on. */
export const recentPagesOwner = (profile: string, connectionId: null | string = null): string =>
  backendScopeKey(connectionId?.trim() || windowConnection(), normalizeProfileKey(profile))

/** Whose list a Browser tab uses: its chat's agent, else the agent and machine it was opened under. */
export function recentPagesOwnerOfTab(sessionId: null | string | undefined, tabId?: null | string): string {
  const owner = knownSessionOwner(ownerLookupSessionRows(), currentSessionId(sessionId))
  const route = typeof owner === 'object' ? owner : undefined
  const profile = typeof owner === 'string' ? owner : (route?.targetProfile ?? route?.profile)
  const tab = tabId ? previewTabInAnyProfile(tabId) : undefined

  return recentPagesOwner(profile?.trim() || previewTabOwnerProfile(tabId), route?.connectionId || tab?.connectionId)
}

function isRecentPage(value: unknown): value is RecentPage {
  const page = value as null | Partial<RecentPage>

  return (
    typeof page?.url === 'string' &&
    typeof page.title === 'string' &&
    typeof page.at === 'number' &&
    typeof page.visits === 'number'
  )
}

function parse(raw: null | string): RecentPage[] {
  try {
    const stored = JSON.parse(raw ?? '[]') as unknown

    return Array.isArray(stored) ? stored.filter(isRecentPage) : []
  } catch {
    return []
  }
}

const read = (owner: string) => parse(readKey(keyFor(owner)))

const changed = () => listeners.forEach(listener => listener())

// Another window wrote.
if (typeof window !== 'undefined') {
  window.addEventListener('storage', changed)
}

function write(owner: string, pages: RecentPage[]) {
  writeKey(keyFor(owner), pages.length ? JSON.stringify(pages) : null)
  changed()
}

function subscribe(listener: () => void) {
  listeners.add(listener)

  return () => void listeners.delete(listener)
}

/** Recent and often-visited first. */
function byUse(now: number) {
  const score = ({ at, visits }: RecentPage) => visits / (1 + Math.max(0, now - at) / DAY_MS)

  return (a: RecentPage, b: RecentPage) => score(b) - score(a) || b.at - a.at
}

/** Keep one visit. Returns the address it is kept under, or null when it is not kept. */
export function recordRecentPage(owner: string, rawUrl: string, title = ''): null | string {
  const url = recentPageUrl(rawUrl)

  if (!url) {
    return null
  }

  const now = Date.now()
  const pages = read(owner)
  const seen = pages.find(page => page.url === url)
  const page = { at: now, title: title.slice(0, MAX_TITLE) || seen?.title || '', url, visits: (seen?.visits ?? 0) + 1 }
  const others = pages.filter(item => item !== seen).sort(byUse(now))

  // The page just opened always stays, however busy the others are.
  write(owner, [page, ...others.slice(0, MAX_PAGES - 1)])

  return url
}

export function titleRecentPage(owner: string, url: string, title: string): void {
  const pages = read(owner)
  const next = title.trim().slice(0, MAX_TITLE)

  if (next && pages.some(page => page.url === url && page.title !== next)) {
    write(
      owner,
      pages.map(page => (page.url === url ? { ...page, title: next } : page))
    )
  }
}

export function removeRecentPage(owner: string, url: string): void {
  write(
    owner,
    read(owner).filter(page => page.url !== url)
  )
}

export function clearRecentPages(owner: string): void {
  write(owner, [])
}

/** A renamed agent keeps its list. */
export function moveRecentPages(from: string, to: string): void {
  const moved = read(from)

  if (moved.length && from !== to) {
    write(to, moved)
    write(from, [])
  }
}

/** The machine is gone from this app, and with it every agent on it. */
export function clearRecentPagesForConnection(connectionId: string): void {
  const prefix = keyFor(backendScopePrefix(connectionId))
  const keys = Array.from({ length: window.localStorage.length }, (_, index) => window.localStorage.key(index) ?? '')

  keys.filter(key => key.startsWith(prefix)).forEach(key => writeKey(key, null))
  changed()
}

/** The origin `host` was last opened with, so a bare word can mean that host again. */
export function openedOrigin(owner: string, host: string): null | string {
  const page = read(owner)
    .sort((a, b) => b.at - a.at)
    .find(item => new URL(item.url).host === host)

  return page ? new URL(page.url).origin : null
}

/** Pages whose title or address holds every typed word. */
export function matchRecentPages(pages: readonly RecentPage[], typed: string, limit: number): RecentPage[] {
  const words = typed.toLowerCase().split(/\s+/).filter(Boolean)

  if (!words.length) {
    return []
  }

  return pages
    .filter(page => {
      const text = `${page.title} ${page.url}`.toLowerCase()

      return words.every(word => text.includes(word))
    })
    .sort(byUse(Date.now()))
    .slice(0, limit)
}

/** This agent's list, newest first; follows every window's changes. */
export function useRecentPages(owner: string): RecentPage[] {
  const raw = useSyncExternalStore(subscribe, () => readKey(keyFor(owner)))

  return useMemo(() => parse(raw).sort((a, b) => b.at - a.at), [raw])
}
