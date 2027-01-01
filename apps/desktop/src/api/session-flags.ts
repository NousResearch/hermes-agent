import type { SessionInfo } from '@/types/hermes'

/** The by-id read, and the rows a locate request answers with, carry their flags as SQLite's 0/1 where the lists answer booleans. Pin sync reads a
 *  `pinned` that is no boolean as "this gateway cannot say" and sent its own stale pin back, so an
 *  unpinned chat was pinned again by opening it (#169317). A flag the gateway left out stays out. */
export function withBooleanFlags(row: SessionInfo): SessionInfo {
  const flags = (['archived', 'pinned'] as const).filter(flag => typeof row?.[flag] === 'number')

  return flags.length ? { ...row, ...Object.fromEntries(flags.map(flag => [flag, Boolean(row[flag])])) } : row
}
