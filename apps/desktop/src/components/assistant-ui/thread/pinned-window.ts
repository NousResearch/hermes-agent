/**
 * Pinned transcript windows: the pin registry.
 *
 * Pure data + LRU eviction: no React, no DOM, no scrollTop writes. The
 * transcript render path (list.tsx / window-rows.tsx) wires a pin into the
 * viewport window so a revisit can warm-start from the state it left.
 *
 * A pin is the per-session snapshot that lets a switch back to a recently
 * visited session start from the window that session already had instead of
 * rebuilding it: the content version it was built from (the transcript's
 * structural signature), the render budget the session had reached, the
 * measured row heights, and the scroll position the reader left it at.
 *
 * Keying is by sessionKey (the list's session key) and validity is by content
 * version: a pin built from a different structural signature is a miss, so a
 * message added/removed/swapped in the background invalidates it, while a
 * streaming part-append (weight-only tick) does not.
 */

/** How many visited sessions keep a pin (LRU). */
export const PINNED_WINDOW_LIMIT = 3

/** Quiet time after the last commit before the idle pin refresh runs. */
export const PINNED_WINDOW_IDLE_REFRESH_MS = 400

export interface PinnedWindowEntry {
  /** Session the pin belongs to (the transcript list's sessionKey). */
  sessionKey: string
  /** Content version the pin was built from. */
  version: string
  /** Render budget (cost units) the session had reached at pin time. */
  renderBudget: number
  /** Measured row heights at pin time (rowKey -> px), the height cache snapshot. */
  heights: ReadonlyArray<readonly [string, number]>
  /** Scroll offset of the transcript viewport at pin time. */
  scrollTop: number
  /** Height of the transcript viewport at pin time. */
  viewportHeight: number
  /** Monotonic use stamp for LRU eviction. */
  lastUsed: number
}

export type PinnedWindowInput = Omit<PinnedWindowEntry, 'lastUsed'>

export class PinnedWindowRegistry {
  private readonly entries = new Map<string, PinnedWindowEntry>()
  private readonly limit: number
  private clock = 0

  constructor(limit: number = PINNED_WINDOW_LIMIT) {
    this.limit = Math.max(1, limit)
  }

  /** The pin for `sessionKey`, only when it was built from `version`. */
  get(sessionKey: string | null | undefined, version: string): PinnedWindowEntry | null {
    if (!sessionKey) {
      return null
    }

    const entry = this.entries.get(sessionKey)

    if (!entry) {
      return null
    }

    if (entry.version !== version) {
      // A version-mismatched pin can never hit again (its heights were
      // measured for another structural signature); drop it on lookup so the
      // slot is freed now instead of waiting for LRU eviction.
      this.entries.delete(sessionKey)

      return null
    }

    entry.lastUsed = ++this.clock

    return entry
  }

  /** Store (or replace) a pin; evicts the least recently used beyond the limit. */
  put(input: PinnedWindowInput): PinnedWindowEntry {
    const stored: PinnedWindowEntry = { ...input, lastUsed: ++this.clock }
    this.entries.delete(input.sessionKey)
    this.entries.set(input.sessionKey, stored)
    this.evict()

    return stored
  }

  invalidate(sessionKey: string | null | undefined): void {
    if (sessionKey) {
      this.entries.delete(sessionKey)
    }
  }

  clear(): void {
    this.entries.clear()
  }

  get size(): number {
    return this.entries.size
  }

  private evict(): void {
    while (this.entries.size > this.limit) {
      let oldestKey: string | null = null
      let oldest = Number.POSITIVE_INFINITY

      for (const [key, entry] of this.entries) {
        if (entry.lastUsed < oldest) {
          oldest = entry.lastUsed
          oldestKey = key
        }
      }

      if (oldestKey === null) {
        return
      }

      this.entries.delete(oldestKey)
    }
  }
}

export function createPinnedWindowRegistry(limit?: number): PinnedWindowRegistry {
  return new PinnedWindowRegistry(limit)
}

/**
 * Content version for a pin: FNV-1a over the transcript's structural
 * signature (index:id:role per message). Cheap and deterministic; a hash
 * collision can only reuse a window whose row keys still exist, because the
 * split walks the live row keys.
 */
export function pinnedWindowVersion(structuralSignature: string): string {
  let hash = 0x811c9dc5

  for (let index = 0; index < structuralSignature.length; index++) {
    hash ^= structuralSignature.charCodeAt(index)
    hash = Math.imul(hash, 0x01000193) >>> 0
  }

  return `${structuralSignature.length}:${hash.toString(16)}`
}

/** The process-wide pin registry (shared by the list and its window). */
export const pinnedWindows = createPinnedWindowRegistry()
