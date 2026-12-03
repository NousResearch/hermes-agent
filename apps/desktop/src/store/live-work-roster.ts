import { atom } from 'nanostores'

import { lineageAliases } from './session'

// App-wide answer to "which conversations still have work running outside
// their turn?" from the backend's `subagent.roster` read. The event-fed stores
// ($subagentsBySession, $backgroundStatusBySession) only hear about sessions
// whose tile is mounted, and their `subagent.list` / `process.list` snapshots
// need the session attached to this transport — so a row that is not on
// screen, and every row right after a reload or socket reconnect, read idle
// while children ran. Keyed by STORED session id (the backend reports the
// durable conversation id), one bucket per backend source so a failing source
// never wipes another's rows. Each bucket carries the time its read was SENT,
// so an event-fed entry is authoritative only when it is newer than that read.

export interface LiveWorkCounts {
  background: number
  subagents: number
}

export interface LiveWorkBucket {
  at: number
  /** Stored ids of the sidebar rows this source answers for: a row it covers
   *  and does not list has no live work as of `at`. */
  covers: ReadonlySet<string>
  sessions: Record<string, LiveWorkCounts>
}

export type LiveWorkRoster = Record<string, LiveWorkBucket>

export const $liveWorkRoster = atom<LiveWorkRoster>({})

export function setLiveWorkRosterSource(
  source: string,
  entries: readonly unknown[] | null,
  at = Date.now(),
  covers: readonly string[] = []
) {
  const current = $liveWorkRoster.get()

  if (!entries) {
    if (!(source in current)) {
      return
    }

    const { [source]: _dropped, ...rest } = current
    $liveWorkRoster.set(rest)

    return
  }

  const bucket: Record<string, LiveWorkCounts> = {}

  for (const entry of entries) {
    if (!entry || typeof entry !== 'object') {
      continue
    }

    const row = entry as Record<string, unknown>
    const sid = typeof row.session_id === 'string' ? row.session_id : ''

    if (!sid) {
      continue
    }

    bucket[sid] = { background: Number(row.background) || 0, subagents: Number(row.subagents) || 0 }
  }

  $liveWorkRoster.set({ ...current, [source]: { at, covers: new Set(covers), sessions: bucket } })
}

export interface RosterLiveEntry {
  aliases: string[]
  count: number
}

/** Each conversation the roster says has `kind` running, with all its lineage
 *  aliases and the count the read reported. `eventFedAt` maps each alias an
 *  event-fed entry speaks for to when that entry last heard from the backend:
 *  an entry NEWER than the roster read stays authoritative (a child that
 *  finished after the read was sent), while an older one (retained history from
 *  a pane that stopped listening) never hides work the roster saw start since. */
export function rosterLiveEntries(
  roster: LiveWorkRoster,
  kind: keyof LiveWorkCounts,
  eventFedAt: ReadonlyMap<string, number>,
  sessions: Parameters<typeof lineageAliases>[1]
): RosterLiveEntry[] {
  const entries: RosterLiveEntry[] = []

  for (const { at, sessions: bucket } of Object.values(roster)) {
    for (const [storedId, counts] of Object.entries(bucket)) {
      if (counts[kind] <= 0) {
        continue
      }

      const aliases = lineageAliases(storedId, sessions)

      if (aliases.some(alias => (eventFedAt.get(alias) ?? -Infinity) >= at)) {
        continue
      }

      entries.push({ aliases, count: counts[kind] })
    }
  }

  return entries
}

/** Stored ids (all lineage aliases) the roster says have `kind` running; see `rosterLiveEntries`. */
export function rosterLiveIds(
  roster: LiveWorkRoster,
  kind: keyof LiveWorkCounts,
  eventFedAt: ReadonlyMap<string, number>,
  sessions: Parameters<typeof lineageAliases>[1]
): string[] {
  return [...new Set(rosterLiveEntries(roster, kind, eventFedAt, sessions).flatMap(entry => entry.aliases))]
}

/** True when a source that answers for this conversation read it AFTER `eventAt`
 *  and found no `kind` work: an event-fed "running" entry that old is a
 *  leftover from a pane that stopped listening (its poll pauses while hidden,
 *  and a silent process exit sends no event), so the row must not stay lit
 *  until the user clicks back into it. A conversation no source covers keeps
 *  its event-fed state. */
export function rosterSaysIdle(
  roster: LiveWorkRoster,
  kind: keyof LiveWorkCounts,
  aliases: readonly string[],
  eventAt: number
): boolean {
  return Object.values(roster).some(
    ({ at, covers, sessions }) =>
      at > eventAt &&
      aliases.some(alias => covers.has(alias)) &&
      aliases.every(alias => (sessions[alias]?.[kind] ?? 0) <= 0)
  )
}

/** Record `at` for every alias, keeping the freshest stamp per alias. */
export function noteEventFed(eventFedAt: Map<string, number>, aliases: readonly string[], at: number) {
  for (const alias of aliases) {
    eventFedAt.set(alias, Math.max(at, eventFedAt.get(alias) ?? -Infinity))
  }
}

/** True when the source's last read reported any live work. */
export const rosterSourceHasWork = (roster: LiveWorkRoster, source: string) =>
  Object.values(roster[source]?.sessions ?? {}).some(c => c.subagents > 0 || c.background > 0)

/** Newest roster read timestamp reporting active `kind` work for any alias of a
 *  session, or null when no source currently reports work for it. */
export function latestRosterKindAt(
  roster: LiveWorkRoster,
  kind: keyof LiveWorkCounts,
  aliases: readonly string[]
): null | number {
  let latest: null | number = null

  for (const { at, sessions } of Object.values(roster)) {
    if (aliases.some(alias => (sessions[alias]?.[kind] ?? 0) > 0)) {
      latest = latest === null ? at : Math.max(latest, at)
    }
  }

  return latest
}
