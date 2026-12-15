import type { HermesGateway } from '@/hermes'
import { gatewayActivationEpoch, gatewayRouteState } from '@/store/gateway'
import { $primaryGatewayGeneration, $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { gatewayState } from '@/store/gateway-registry-state'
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
  entries: string[]
  loadedAt: number
  pending?: Promise<void>
  /** Sent since the in-flight read began: the file it returns may not hold them yet. */
  sentDuringRead: string[]
}

let socketCaches = new WeakMap<object, Map<string, CacheEntry>>()

const resolving = new Map<string, CacheEntry>()
const retries = new WeakMap<object, Map<string, { epoch: number; loadedAt: number }>>()
const socketVersion = () => `${$primaryGatewayGeneration.get()}:${$gatewaySocketStates.get()}`

// A tile's owner can ride a different socket from the foreground composer.
// Never fall back to ambient history while a known owner is disconnected.
function cacheFor(gateway: HermesGateway | null | undefined, owner: SessionOwnerScope) {
  const client = owner
    ? typeof owner === 'string'
      ? gatewayRouteState(null, owner).gateway
      : gatewayRouteState(owner.connectionId, owner.profile).gateway
    : gateway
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

  if (resolving.has(key)) {
    return
  }

  // Without a rider hint or pooled entry, only the primary can already be open.
  // Opening any secondary or swapping primaries changes socketVersion, so we
  // can prove which dial answered even though the router returns only data.
  const expected = cache ?? (owner && cacheFor(gatewayState().primaryGateway, null))

  if (!expected) {
    return
  }

  const epoch = cache ? 0 : gatewayActivationEpoch()

  if (!cache && owner) {
    const retry = retries.get(expected)?.get(key)

    if (retry?.epoch === epoch && Date.now() - retry.loadedAt < REFRESH_MS) {
      return
    }

    const { connectionId, profile: name } = typeof owner === 'string' ? { connectionId: null, profile: owner } : owner
    const foreign = connectionId && connectionId !== $primaryGatewayRoute.get().connectionId

    if (foreign || gatewayState().secondaries.has(gatewayRouteState(connectionId, name).key)) {
      return
    }
  }
  const version = cache ? null : socketVersion()
  const hit = cache?.get(key)

  if (hit && (hit.pending || Date.now() - hit.loadedAt < REFRESH_MS)) {
    return
  }

  const entry: CacheEntry = hit ?? emptyEntry()

  let discarded = false

  entry.sentDuringRead = []
  entry.pending = requestCompletion<{ entries?: unknown }>(gateway, owner, 'prompt.history.list', params(profile))
    .then(result => {
      if (cacheFor(gateway, owner) !== expected || (!cache && version !== socketVersion())) {
        discarded = true

        return
      }

      const fetched = Array.isArray(result?.entries) ? result.entries.filter(e => typeof e === 'string') : []
      const local = cache ? [] : expected.get(key)?.entries ?? []
      entry.entries = dedupe([...local, ...entry.sentDuringRead, ...fetched])
      expected.set(key, entry)

      if (!cache) {
        resolving.delete(key)
      }
    })
    .catch(() => undefined)
    .finally(() => {
      entry.loadedAt = Date.now()
      entry.pending = undefined

      if (resolving.get(key) === entry) {
        resolving.delete(key)
      }

      // Request-only socket disposal wakes the ghost. Throttle a read that saw
      // socket activity (discarded or rejected) on the dispatch-time primary
      // dial and selection; a lookup the router refused without dialing is
      // left to the router's own cooldown.
      if (!cache && (discarded || version !== socketVersion())) {
        const markers = retries.get(expected) ?? new Map()
        markers.set(key, { epoch, loadedAt: entry.loadedAt })
        retries.set(expected, markers)
      }
    })
  ;(cache ?? resolving).set(key, entry)
}

export function promptHistoryEntries(
  owner: SessionOwnerScope,
  profile: null | string | undefined,
  gateway: HermesGateway | null | undefined
): readonly string[] {
  return cacheFor(gateway, owner)?.get(cacheKey(owner, profile))?.entries ?? []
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

  const cache = cacheFor(gateway, owner)
  const key = cacheKey(owner, profile)
  const entry = (cache ?? resolving).get(key) ?? emptyEntry()

  entry.entries = dedupe([trimmed, ...entry.entries])

  if (entry.pending) {
    entry.sentDuringRead.unshift(trimmed)
  }

  cache?.set(key, entry)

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
  resolving.clear()
  socketCaches = new WeakMap()
}
