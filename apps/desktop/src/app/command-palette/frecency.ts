/**
 * ⌘K usage memory (frecency): how often and how lately each row ran.
 *
 * Two uses, both in the palette root and its pages:
 *  - a typed search breaks near-ties toward rows you run, so "pla" lands on the
 *    "Play…" row you use daily before an unused row that matches a little better;
 *  - an empty palette opens with a short Recent group.
 *
 * The record lives in this window's localStorage: row ids only, no labels, no
 * search text. It is capped, so it never grows past MAX_ENTRIES rows.
 */

import { Codecs, persistentAtom } from '@/lib/persisted'

export interface PaletteUse {
  /** Runs, capped at MAX_COUNT so an old habit can still be overtaken. */
  count: number
  /** Epoch ms of the last run. */
  last: number
}

export type PaletteUsage = Record<string, PaletteUse>

const MAX_COUNT = 50
const MAX_ENTRIES = 200
const HALF_LIFE_DAYS = 14
const DAY_MS = 86_400_000
/** The most a usage boost adds to a text score (scores are 0..1 in tiers ~0.05-0.1 apart). */
export const MAX_BOOST = 0.2

const sanitize = (value: unknown): PaletteUsage => {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return {}
  }

  const out: PaletteUsage = {}

  for (const [id, use] of Object.entries(value as Record<string, unknown>)) {
    const { count, last } = (use ?? {}) as Partial<PaletteUse>

    if (id && Number.isFinite(count) && Number.isFinite(last) && (count as number) > 0) {
      out[id] = { count: Math.min(MAX_COUNT, Math.floor(count as number)), last: last as number }
    }
  }

  return out
}

export const $paletteUsage = persistentAtom<PaletteUsage>(
  'hermes.desktop.commandPalette.usage',
  {},
  Codecs.json<PaletteUsage>(sanitize)
)

/** Frecency: runs, halved every HALF_LIFE_DAYS since the last one. */
export function frecency(use: PaletteUse | undefined, now = Date.now()): number {
  if (!use) {
    return 0
  }

  const ageDays = Math.max(0, now - use.last) / DAY_MS

  return use.count * 0.5 ** (ageDays / HALF_LIFE_DAYS)
}

/** The score a search adds for usage: grows fast for the first runs, then saturates at MAX_BOOST. */
export function usageBoost(use: PaletteUse | undefined, now = Date.now()): number {
  const f = frecency(use, now)

  return f > 0 ? (MAX_BOOST * f) / (f + 2) : 0
}

/** Count one run of `id`. Drops the weakest rows past MAX_ENTRIES. */
export function recordPaletteUse(id: string, now = Date.now()): void {
  if (!id) {
    return
  }

  const usage = { ...$paletteUsage.get() }
  const prior = usage[id]
  usage[id] = { count: Math.min(MAX_COUNT, (prior?.count ?? 0) + 1), last: now }

  const ids = Object.keys(usage)

  if (ids.length > MAX_ENTRIES) {
    ids
      .sort((a, b) => frecency(usage[a], now) - frecency(usage[b], now))
      .slice(0, ids.length - MAX_ENTRIES)
      .forEach(stale => delete usage[stale])
  }

  $paletteUsage.set(usage)
}

/** Ids from `usage` by frecency, highest first; rows never run are left out. */
export function rankedUsage(usage: PaletteUsage, limit: number, now = Date.now()): string[] {
  return Object.keys(usage)
    .map(id => ({ id, score: frecency(usage[id], now) }))
    .filter(entry => entry.score > 0.05)
    .sort((a, b) => b.score - a.score)
    .slice(0, limit)
    .map(entry => entry.id)
}
