import { atom, computed, type ReadableAtom } from 'nanostores'

import { type ProfileScope, profileScopeKey } from '@/api/client'
import { getSessionMessage } from '@/api/sessions'
import { parseStoredToolResult } from '@/lib/chat-messages/tool-parts'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, getSessionOwnerHint } from '@/store/session'
import { transcriptTailState } from '@/store/transcript-tail'

export type ToolOutputExpansionEntry =
  | { status: 'loading' }
  | { result: unknown; status: 'loaded' }
  | { error: string; status: 'error' }

const MAX_EXPANDED_ENTRIES = 64

const $toolOutputExpansions = atom<Record<string, ToolOutputExpansionEntry>>({})
const inFlight = new Map<string, Promise<unknown>>()
const keyOrder: string[] = []
// Bumped by every clear, so a request that started before it never writes into the reset cache.
let cacheGeneration = 0

/** Resolve the owning connection/profile scope for a stored session's on-demand tool read. */
export function resolveToolOutputScope(storedSessionId: string): ProfileScope | undefined {
  const connection = $connection.get()
  const connectionId = connection?.connectionId || (connection?.mode === 'local' ? 'local' : '')
  const activeProfile = $activeGatewayProfile.get()
  const owner = getSessionOwnerHint(
    storedSessionId,
    connectionId ? { connectionId, profile: activeProfile } : undefined
  )

  if (owner) {
    return { connectionId: owner.connectionId, profile: owner.targetProfile || owner.profile }
  }

  return transcriptTailState(storedSessionId)?.profile
}

/** Stable per-owner cache key for one stored tool-result row. */
export function toolOutputExpansionKey(sessionId: string, rowId: number, scope?: ProfileScope): string {
  return `${profileScopeKey(scope)}::${sessionId}::${rowId}`
}

/** Narrow selector for one tool row so expanding one output never re-renders siblings. */
export function $toolOutputExpansion(key: string | null): ReadableAtom<ToolOutputExpansionEntry | undefined> {
  return computed($toolOutputExpansions, map => (key ? map[key] : undefined))
}

function recordExpansionEntry(key: string, entry: ToolOutputExpansionEntry) {
  const existingIdx = keyOrder.indexOf(key)

  if (existingIdx >= 0) {
    keyOrder.splice(existingIdx, 1)
  }

  keyOrder.push(key)

  const next = { ...$toolOutputExpansions.get(), [key]: entry }

  while (keyOrder.length > MAX_EXPANDED_ENTRIES) {
    const oldest = keyOrder.shift()

    if (oldest && oldest !== key) {
      delete next[oldest]
    }
  }

  $toolOutputExpansions.set(next)
}

/**
 * Fetch the full, untruncated tool result for one previewed row on demand.
 * Single-flight per (scope, session, rowId) and cached in `$toolOutputExpansions`
 * so background transcript refreshes never revert an expanded row to a preview.
 */
export async function loadFullToolOutput(
  sessionId: string,
  rowId: number,
  scope?: ProfileScope
): Promise<unknown> {
  const key = toolOutputExpansionKey(sessionId, rowId, scope)
  const existing = $toolOutputExpansions.get()[key]

  if (existing?.status === 'loaded') {
    return existing.result
  }

  const running = inFlight.get(key)

  if (running) {
    return running
  }

  recordExpansionEntry(key, { status: 'loading' })
  const generation = cacheGeneration

  const request: Promise<unknown> = getSessionMessage(sessionId, rowId, scope)
    .then(response => {
      const parsed = parseStoredToolResult(response.message.content)

      if (generation === cacheGeneration) {
        recordExpansionEntry(key, { result: parsed, status: 'loaded' })
      }

      return parsed
    })
    .catch((err: unknown) => {
      if (generation === cacheGeneration) {
        const message = err instanceof Error ? err.message : String(err || 'Failed to load output')
        recordExpansionEntry(key, { error: message, status: 'error' })
      }

      throw err
    })
    .finally(() => {
      if (inFlight.get(key) === request) {
        inFlight.delete(key)
      }
    })

  inFlight.set(key, request)

  return request
}

/** Drop cached full tool outputs on gateway switch or test teardown. */
export function clearToolOutputExpansions() {
  cacheGeneration += 1
  inFlight.clear()
  keyOrder.length = 0
  $toolOutputExpansions.set({})
}

/** Human-readable byte size for the preview bar (e.g. `48.9 KB`, `1.2 MB`). */
export function formatToolOutputBytes(bytes?: number): string | null {
  if (typeof bytes !== 'number' || !Number.isFinite(bytes) || bytes <= 0) {
    return null
  }

  if (bytes < 1024) {
    return `${Math.round(bytes)} B`
  }

  const kb = bytes / 1024

  if (kb < 1024) {
    return `${kb >= 100 ? Math.round(kb) : kb.toFixed(1)} KB`
  }

  const mb = kb / 1024

  return `${mb >= 100 ? Math.round(mb) : mb.toFixed(1)} MB`
}
