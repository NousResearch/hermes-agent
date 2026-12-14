import type { HermesGateway } from '@/hermes'
import type { SessionOwnerScope } from '@/store/session-request-router'

import { completionOwnerKey, requestCompletion } from './hooks/completion-route'

/**
 * The owner's prompt history: every prompt typed in the classic CLI, the TUI
 * or Desktop (`<profile home>/.hermes_history`, read and appended through the
 * gateway's `prompt.history.*`). The composer ghost-completes from it the way
 * the CLI's history auto-suggest does.
 *
 * Cached per backend + profile, newest first, and re-read at most once a
 * minute while the user types, so prompts typed in a terminal meanwhile show
 * up. A backend that predates the method answers with an error: the cache
 * stays empty and the composer still completes from this chat's own messages.
 */
const REFRESH_MS = 60_000
const MAX_ENTRIES = 1000

interface CacheEntry {
  entries: string[]
  loadedAt: number
  pending?: Promise<void>
  /** Sent since the in-flight read began: the file it returns may not hold them yet. */
  sentDuringRead: string[]
}

const cache = new Map<string, CacheEntry>()

function cacheKey(owner: SessionOwnerScope, profile: null | string | undefined) {
  return `${completionOwnerKey(owner)}|${profile ?? ''}`
}

function params(profile: null | string | undefined): Record<string, unknown> {
  return profile ? { profile } : {}
}

export function loadPromptHistory(
  gateway: HermesGateway,
  owner: SessionOwnerScope,
  profile: null | string | undefined
): void {
  const key = cacheKey(owner, profile)
  const hit = cache.get(key)

  if (hit && (hit.pending || Date.now() - hit.loadedAt < REFRESH_MS)) {
    return
  }

  const entry: CacheEntry = hit ?? emptyEntry()

  entry.sentDuringRead = []
  entry.pending = requestCompletion<{ entries?: unknown }>(gateway, owner, 'prompt.history.list', params(profile))
    .then(result => {
      const fetched = Array.isArray(result?.entries) ? result.entries.filter(e => typeof e === 'string') : []
      entry.entries = dedupe([...entry.sentDuringRead, ...fetched])
    })
    .catch(() => undefined)
    .finally(() => {
      entry.loadedAt = Date.now()
      entry.pending = undefined
    })
  cache.set(key, entry)
}

export function promptHistoryEntries(owner: SessionOwnerScope, profile: null | string | undefined): readonly string[] {
  return cache.get(cacheKey(owner, profile))?.entries ?? []
}

/** Record a sent prompt locally (so it completes at once) and in the shared file. */
export function rememberPrompt(
  gateway: HermesGateway | null,
  owner: SessionOwnerScope,
  profile: null | string | undefined,
  text: string
): void {
  const trimmed = text.trim()

  if (!trimmed) {
    return
  }

  const key = cacheKey(owner, profile)
  const entry = cache.get(key) ?? emptyEntry()

  entry.entries = dedupe([trimmed, ...entry.entries])

  if (entry.pending) {
    entry.sentDuringRead.unshift(trimmed)
  }

  cache.set(key, entry)

  if (gateway) {
    void requestCompletion(gateway, owner, 'prompt.history.add', { ...params(profile), text: trimmed }).catch(
      () => undefined
    )
  }
}

function emptyEntry(): CacheEntry {
  return { entries: [], loadedAt: 0, sentDuringRead: [] }
}

function dedupe(entries: readonly string[]): string[] {
  return [...new Set(entries)].slice(0, MAX_ENTRIES)
}

/**
 * The CLI's history auto-suggest (prompt_toolkit `AutoSuggestFromHistory`):
 * the draft's last line, when not blank, is matched against every line of every
 * entry, newest first; the first line that extends it supplies the rest.
 */
export function suggestFromHistory(draft: string, entries: readonly string[]): null | string {
  const line = draft.slice(draft.lastIndexOf('\n') + 1)

  if (!line.trim()) {
    return null
  }

  for (const entry of entries) {
    const lines = entry.split('\n')

    for (let i = lines.length - 1; i >= 0; i--) {
      const candidate = lines[i]!

      if (candidate.length > line.length && candidate.startsWith(line)) {
        return candidate.slice(line.length)
      }
    }
  }

  return null
}

export function resetPromptHistoryCache() {
  cache.clear()
}
