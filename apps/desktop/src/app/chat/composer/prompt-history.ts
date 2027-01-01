import type { HermesGateway } from '@/hermes'
import { hasCredentialShape } from '@/lib/browser-client-log-redaction'
import { gatewayActivationEpoch, gatewayRouteState } from '@/store/gateway'
import { primaryIdentity } from '@/store/gateway-shared-route'
import { $gatewaySocketStates } from '@/store/gateway-socket-states'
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
  epoch?: number
  routeGeneration?: number
  entries: string[]
  loadedAt: number
  pending?: Promise<void>
  /** Sent since the in-flight read began: the file it returns may not hold them yet. */
  sentDuringRead: string[]
}

let socketCaches = new WeakMap<object, Map<string, CacheEntry>>()

const resolving = new Map<string, { entry: CacheEntry; opened?: Map<string, CacheEntry> }>()

function ownerRoute(owner: NonNullable<SessionOwnerScope>) {
  return typeof owner === 'string' ? gatewayRouteState(null, owner) : gatewayRouteState(owner.connectionId, owner.profile)
}

// A tile's owner can ride a different socket from the foreground composer.
// Never fall back to ambient history while a known owner is disconnected.
function cacheFor(gateway: HermesGateway | null | undefined, owner: SessionOwnerScope) {
  const client = owner ? ownerRoute(owner).gateway : gateway
  const socket = client?.socketIdentity

  if (!socket) {
    return undefined
  }

  let cache = socketCaches.get(socket)

  if (!cache) {
    cache = new Map()
    socketCaches.set(socket, cache)
  }

  return cache
}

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
  const cache = cacheFor(gateway, owner)
  const cold = resolving.get(key)
  const attempts = cache ?? cacheFor(gateway, null)
  const unresolvedKey = `unresolved:${key}`
  const attemptKey = cache ? key : unresolvedKey
  const epoch = cache ? undefined : gatewayActivationEpoch()
  const scope = !cache && owner ? ownerRoute(owner).key : null
  const routeGeneration = scope ? primaryIdentity(scope).generation : undefined
  const hit = attempts?.get(attemptKey)
  const fresh = hit && hit.epoch === epoch && Date.now() - hit.loadedAt < REFRESH_MS
  const pendingHere = cold?.opened ? cold.opened === cache : cache?.get(unresolvedKey)?.pending

  if (!attempts || pendingHere || (hit && hit.routeGeneration === routeGeneration && (hit.pending || fresh))) {
    return
  }

  const entry = cache && hit ? hit : emptyEntry()
  const read = { entry, opened: cache }
  const generation = socketCaches
  let served: Map<string, CacheEntry> | undefined

  let off: (() => void) | undefined
  if (scope) {
    // A pick can advance the epoch before this dial opens. Coalesce on its first
    // open unless the profile moved; only onServed identifies the reply's source.
    entry.routeGeneration = routeGeneration
    resolving.set(key, read)
    off = $gatewaySocketStates.listen(() => {
      if (cacheFor(gateway, null) === attempts && primaryIdentity(scope).generation === routeGeneration) {
        read.opened ??= cacheFor(gateway, owner)
      }
    })
  }

  entry.epoch = epoch
  entry.sentDuringRead = []
  entry.pending = requestCompletion<{ entries?: unknown }>(gateway, owner, 'prompt.history.list', params(profile), {
    onServed: client => {
      served = cacheFor(client, null)
    }
  })
    .then(result => {
      if (!served || generation !== socketCaches || (!owner && cache !== served)) {
        return
      }
      if (cacheFor(gateway, owner) !== served) {
        return
      }

      const fetched = Array.isArray(result?.entries) ? result.entries.filter(e => typeof e === 'string') : []
      // Keep any concurrent read's pending send buffer attached to this dial.
      const target = served.get(key) ?? emptyEntry()
      const local = served === cache ? [] : target.entries
      const sent = cache && cache !== served ? [] : entry.sentDuringRead
      target.entries = dedupe([...local, ...sent, ...fetched])
      target.loadedAt = Date.now()
      served.set(key, target)
    })
    .catch(() => undefined)
    .finally(() => {
      off?.()
      entry.loadedAt = Date.now()
      entry.pending = undefined

      if (resolving.get(key) === read) {
        resolving.delete(key)
      }
      // Disposal wakes the ghost. Keep only a timestamp for this selection,
      // never the retired socket's prompts. Lookup failures use router backoff.
      if (!cache && attempts.get(attemptKey) === entry) {
        attempts.delete(attemptKey)
        if (!cacheFor(gateway, owner) && (read.opened || served)) {
          attempts.set(attemptKey, { ...emptyEntry(), epoch, routeGeneration, loadedAt: entry.loadedAt })
        }
      }
    })
  attempts.set(attemptKey, entry)
}

export function promptHistoryEntries(
  owner: SessionOwnerScope,
  profile: null | string | undefined,
  gateway: HermesGateway | null | undefined
): readonly string[] {
  return cacheFor(gateway, owner)?.get(cacheKey(owner, profile))?.entries ?? []
}

/**
 * Record a sent prompt in the shared file, and locally so it completes at once in every chat. A
 * credential shape is never cached here (the owner leaves it out of the file too), and a prompt the
 * owner did not keep (refused, timed out, failed) leaves the cache again through {@link settle}.
 */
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

  const credential = hasCredentialShape(trimmed)
  const cache = cacheFor(gateway, owner)
  const key = cacheKey(owner, profile)
  const entry = (cache ? cache.get(key) : resolving.get(key)?.entry) ?? emptyEntry()

  if (!credential) {
    entry.entries = dedupe([trimmed, ...entry.entries])

    if (entry.pending) {
      entry.sentDuringRead.unshift(trimmed)
    }

    cache?.set(key, entry)
  }

  if (gateway) {
    // The owner still decides for the file: its detector is the authority, this one only a pre-check.
    void requestCompletion<{ remembered?: unknown }>(gateway, owner, 'prompt.history.add', {
      ...params(profile),
      text: trimmed
    }).then(
      result => settle(gateway, owner, key, entry, trimmed, !credential && result?.remembered !== false),
      () => settle(gateway, owner, key, entry, trimmed, false)
    )
  }
}

/** Every way a save ends (kept, refused, timed out, failed) lands here once. */
function settle(
  gateway: HermesGateway,
  owner: SessionOwnerScope,
  key: string,
  entry: CacheEntry,
  text: string,
  kept: boolean
) {
  if (kept) {
    return
  }

  // Also the entry cached now: a read that settled meanwhile may have replaced it.
  for (const held of new Set([entry, cacheFor(gateway, owner)?.get(key)])) {
    if (held) {
      held.entries = held.entries.filter(e => e !== text)
      held.sentDuringRead = held.sentDuringRead.filter(e => e !== text)
    }
  }

  // A ghost painted from it meanwhile (any chat) recomputes now, not on the next keystroke.
  for (const listener of [...forgetListeners]) {
    listener()
  }
}

const forgetListeners = new Set<() => void>()

/** Called whenever a sent prompt leaves the cache because the owner did not keep it. */
export function onPromptHistoryForget(listener: () => void): () => void {
  forgetListeners.add(listener)

  return () => {
    forgetListeners.delete(listener)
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
 * entry, newest first; the first line that extends it supplies the rest. An entry `isSafe` refuses is
 * passed over; it is asked only about an entry that matches, as reading a long paste takes a while.
 */
export function suggestFromHistory(
  draft: string,
  entries: readonly string[],
  isSafe: (entry: string) => boolean = () => true
): null | string {
  const line = draft.slice(draft.lastIndexOf('\n') + 1)

  if (!line.trim()) {
    return null
  }

  for (const entry of entries) {
    const suffix = lastLineSuffix(entry, line)

    if (suffix !== null && isSafe(entry)) {
      return suffix
    }
  }

  return null
}

/** What follows `line` in the last line of `text` that extends it. Searches in place: this runs on every
 *  caret move, and splitting a pasted log into its lines each time takes longer than a frame. */
function lastLineSuffix(text: string, line: string): null | string {
  let suffixStart = -1

  for (let start = 0; ; ) {
    const end = start + line.length

    if (text.startsWith(line, start) && end < text.length && text[end] !== '\n') {
      suffixStart = end
    }

    const newline = text.indexOf(`\n${line}`, start)

    if (newline < 0) {
      break
    }

    start = newline + 1
  }

  return suffixStart < 0 ? null : text.slice(suffixStart).split('\n', 1)[0]!
}

export function resetPromptHistoryCache() {
  resolving.clear()
  socketCaches = new WeakMap()
}
