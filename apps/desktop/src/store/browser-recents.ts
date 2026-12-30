import { useMemo, useSyncExternalStore } from 'react'

import { migrateBrowserProfilePrefs } from '@/lib/browser-profile-prefs'
import { recentPageUrl } from '@/lib/recent-page-url'
import { readKey, writeKey } from '@/lib/storage'

import { normalizeProfileKey } from './profile'

/**
 * The pages the user visited in the in-app Browser, on this device, one list
 * per profile (the same split as its cookies). Every change re-reads storage
 * first: two windows share it, and neither may write back a stale copy.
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

const keyFor = (profile: string) => `${STORAGE_KEY}.${encodeURIComponent(normalizeProfileKey(profile))}`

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

const read = (profile: string) => parse(readKey(keyFor(profile)))

const changed = () => listeners.forEach(listener => listener())

// Another window wrote.
if (typeof window !== 'undefined') {
  window.addEventListener('storage', changed)
}

function write(profile: string, pages: RecentPage[]) {
  writeKey(keyFor(profile), pages.length ? JSON.stringify(pages) : null)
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
export function recordRecentPage(profile: string, rawUrl: string, title = ''): null | string {
  const url = recentPageUrl(rawUrl)

  if (!url) {
    return null
  }

  const now = Date.now()
  const pages = read(profile)
  const seen = pages.find(page => page.url === url)
  const page = { at: now, title: title.slice(0, MAX_TITLE) || seen?.title || '', url, visits: (seen?.visits ?? 0) + 1 }
  const others = pages.filter(item => item !== seen).sort(byUse(now))

  // The page just opened always stays, however busy the others are.
  write(profile, [page, ...others.slice(0, MAX_PAGES - 1)])

  return url
}

export function titleRecentPage(profile: string, url: string, title: string): void {
  const pages = read(profile)
  const next = title.trim().slice(0, MAX_TITLE)

  if (next && pages.some(page => page.url === url && page.title !== next)) {
    write(
      profile,
      pages.map(page => (page.url === url ? { ...page, title: next } : page))
    )
  }
}

export function removeRecentPage(profile: string, url: string): void {
  write(
    profile,
    read(profile).filter(page => page.url !== url)
  )
}

export function clearRecentPages(profile: string): void {
  write(profile, [])
}

/** A renamed profile keeps its in-app Browser preferences and recent pages. */
export function migrateBrowserDataForProfile(oldProfile: string, newProfile: string): void {
  migrateBrowserProfilePrefs(oldProfile, newProfile)

  const moved = read(oldProfile)

  if (moved.length && keyFor(oldProfile) !== keyFor(newProfile)) {
    const kept = read(newProfile).filter(page => !moved.some(item => item.url === page.url))
    write(newProfile, [...moved, ...kept].sort(byUse(Date.now())).slice(0, MAX_PAGES))
    write(oldProfile, [])
  }
}

/** The origin `host` was last opened with, so a bare word can mean that host again. */
export function openedOrigin(profile: string, host: string): null | string {
  const page = read(profile)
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

/** This profile's list, newest first; follows every window's changes. */
export function useRecentPages(profile: string): RecentPage[] {
  const raw = useSyncExternalStore(subscribe, () => readKey(keyFor(profile)))

  return useMemo(() => parse(raw).sort((a, b) => b.at - a.at), [raw])
}
