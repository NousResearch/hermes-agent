import { atom } from 'nanostores'

import { $heldBackgroundByStoredId } from './durable-status-holds'
import { $loopNews } from './loop-news'
import { lineageAliases } from './session'
import type { RuntimeBindings } from './stored-id-by-runtime'
import { $subagentsBySession, type SubagentStatus } from './subagents'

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

export type LiveWorkKind = 'background' | 'loop' | 'subagents'

export interface RosterSubagentTask {
  goal: string
  id: string
  startedAt: number
  status: SubagentStatus
}

export interface LiveWorkCounts {
  background: number
  /** 1 while the conversation has an active /loop. A schedule, not running work: `bucketHasWork` ignores it. */
  loop?: number
  subagents: number
  tasks?: readonly RosterSubagentTask[]
}

export interface LiveWorkBucket {
  at: number
  /** Stored ids of the sidebar rows this source answers for: a row it covers
   *  and does not list has no live work as of `at`. */
  covers: ReadonlySet<string>
  /** This read says nothing about loops: an older gateway, or one that could not read them. */
  loopsUnknown?: boolean
  sessions: Record<string, LiveWorkCounts>
}

export type LiveWorkRoster = Record<string, LiveWorkBucket>
export type LiveWorkRosterRoutes = Record<string, ReadonlySet<string>>

export const $liveWorkRoster = atom<LiveWorkRoster>({})
/** Current sidebar row-to-source ownership published synchronously from
 *  `rosterSources()` before any poll replies and on sidebar ownership changes.
 *  When non-empty, this map is solely authoritative over historical reply
 *  `covers` so a pending, failed, idle or reassigned owner never borrows a
 *  colliding id's count or task label from another source. */
export const $liveWorkRosterRoutes = atom<LiveWorkRosterRoutes>({})

// Single store-level tracker for the newest event-fed / held live-work timestamp.
// While `prev.at > lastLiveWorkEventAt`, no stale event-fed row can be waiting for
// a newer roster `at` watermark to prove idle, so identical idle polls can skip
// mutating `$liveWorkRoster`.
let lastLiveWorkEventAt = -Infinity

function recordLiveWorkEvent(at: number) {
  if (Number.isFinite(at) && at > lastLiveWorkEventAt) {
    lastLiveWorkEventAt = at
  }
}

$liveWorkRoster.listen(roster => {
  if (Object.keys(roster).length === 0) {
    lastLiveWorkEventAt = -Infinity
  }
})

$subagentsBySession.listen((bySession, previous) => {
  for (const [runtimeId, items] of Object.entries(bySession)) {
    if (items === previous[runtimeId] || items.length === 0) {
      continue
    }

    recordLiveWorkEvent(Math.max(...items.map(item => item.updatedAt || 0)))
  }
})

$loopNews.listen(news => {
  recordLiveWorkEvent(Math.max(...Object.values(news).map(({ at }) => at)))
})

$heldBackgroundByStoredId.listen((holds, previous) => {
  for (const [storedId, held] of Object.entries(holds)) {
    if (held === previous[storedId]) {
      continue
    }

    recordLiveWorkEvent(held.heardAt)
  }
})

function sameStringSet(a: ReadonlySet<string>, b: ReadonlySet<string>): boolean {
  if (a.size !== b.size) {
    return false
  }

  for (const value of b) {
    if (!a.has(value)) {
      return false
    }
  }

  return true
}

function sameRosterTasks(
  a: readonly RosterSubagentTask[] | undefined,
  b: readonly RosterSubagentTask[] | undefined
): boolean {
  if (a === b) {
    return true
  }

  if (!a || !b || a.length !== b.length) {
    return false
  }

  return a.every((left, i) => {
    const right = b[i]!

    return (
      left.id === right.id &&
      left.goal === right.goal &&
      left.status === right.status &&
      left.startedAt === right.startedAt
    )
  })
}

function sameRosterSessions(a: Record<string, LiveWorkCounts>, b: Record<string, LiveWorkCounts>): boolean {
  const keys = Object.keys(b)

  if (keys.length !== Object.keys(a).length) {
    return false
  }

  return keys.every(key => {
    const prev = a[key]
    const next = b[key]!

    return (
      prev !== undefined &&
      prev.background === next.background &&
      prev.loop === next.loop &&
      prev.subagents === next.subagents &&
      sameRosterTasks(prev.tasks, next.tasks)
    )
  })
}

export function setLiveWorkRosterRoutes(routes: Record<string, readonly string[]>) {
  const current = $liveWorkRosterRoutes.get()
  const keys = Object.keys(routes)
  const deduped: Record<string, Set<string>> = {}

  for (const key of keys) {
    deduped[key] = new Set(routes[key])
  }

  if (
    keys.length === Object.keys(current).length &&
    keys.every(key => {
      const prev = current[key]

      return prev !== undefined && sameStringSet(prev, deduped[key]!)
    })
  ) {
    return
  }

  $liveWorkRosterRoutes.set(deduped)
}

function parseRosterTasks(raw: unknown): RosterSubagentTask[] | undefined {
  if (!Array.isArray(raw)) {
    return undefined
  }

  const tasks: RosterSubagentTask[] = []

  for (const item of raw) {
    if (!item || typeof item !== 'object') {
      continue
    }

    const row = item as Record<string, unknown>
    const id = typeof row.subagent_id === 'string' ? row.subagent_id.trim() : ''

    if (!id) {
      continue
    }

    const goal = typeof row.goal === 'string' && row.goal.trim() ? row.goal : 'Subagent'
    const status: SubagentStatus = row.status === 'queued' ? 'queued' : 'running'

    const startedAt = typeof row.started_at === 'number' && Number.isFinite(row.started_at) ? row.started_at * 1000 : 0

    tasks.push({ goal, id, startedAt, status })
  }

  return tasks
}

function bucketHasWork(sessions: Record<string, LiveWorkCounts>): boolean {
  return Object.values(sessions).some(c => c.subagents > 0 || c.background > 0)
}

export function setLiveWorkRosterSource(
  source: string,
  entries: readonly unknown[] | null,
  at = Date.now(),
  covers: readonly string[] = [],
  loopsUnknown = false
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

    const tasks = parseRosterTasks(row.tasks)

    bucket[sid] = {
      background: Number(row.background) || 0,
      ...(row.loop === true ? { loop: 1 } : {}),
      subagents: Number(row.subagents) || 0,
      ...(tasks !== undefined ? { tasks } : {})
    }
  }

  const prev = current[source]
  const nextCovers = new Set(covers)

  if (
    prev !== undefined &&
    Boolean(prev.loopsUnknown) === loopsUnknown &&
    !bucketHasWork(bucket) &&
    sameStringSet(prev.covers, nextCovers) &&
    sameRosterSessions(prev.sessions, bucket) &&
    prev.at > lastLiveWorkEventAt
  ) {
    return
  }

  $liveWorkRoster.set({ ...current, [source]: { at, covers: nextCovers, loopsUnknown, sessions: bucket } })
}

export interface RosterLiveEntry {
  aliases: string[]
  count: number
  tasks: readonly RosterSubagentTask[]
}

function claimingSourcesFor(
  aliases: readonly string[],
  roster: LiveWorkRoster,
  routes: Readonly<LiveWorkRosterRoutes>,
  hasRoutes: boolean
): string[] {
  const claimants: string[] = []

  if (hasRoutes) {
    for (const [source, covers] of Object.entries(routes)) {
      if (aliases.some(alias => covers.has(alias))) {
        claimants.push(source)
      }
    }

    return claimants
  }

  for (const [source, { covers }] of Object.entries(roster)) {
    if (aliases.some(alias => covers.has(alias))) {
      claimants.push(source)
    }
  }

  return claimants
}

/** Children keep the stored id of the segment that spawned them, so one read can
 *  list a conversation's pre-compression segment and its tip as separate rows:
 *  add them up per source instead of letting one segment hide the other. */
function addConversationEntry(byConversation: Map<string, RosterLiveEntry>, entry: RosterLiveEntry) {
  const key = [...entry.aliases].sort().join('\n')
  const existing = byConversation.get(key)

  byConversation.set(
    key,
    existing
      ? { aliases: existing.aliases, count: existing.count + entry.count, tasks: [...existing.tasks, ...entry.tasks] }
      : entry
  )
}

/** Each conversation the roster says has `kind` running, with all its lineage
 *  aliases, the count, and any live subagent tasks the read reported (one entry
 *  per conversation per source).
 *  `eventFedAt` maps each alias an event-fed entry speaks for to when that
 *  entry last heard from the backend: an entry NEWER than the roster read
 *  stays authoritative (a child that finished after the read was sent), while
 *  an older one (retained history from a pane that stopped listening) never
 *  hides work the roster saw start since.
 *
 *  When `routes` (`$liveWorkRosterRoutes`) is populated, only current route
 *  owners may attribute work to a claimed row (stale reply-time `covers` never
 *  grants eligibility), and ambiguous multi-owner or multi-source unowned rows
 *  withhold task labels (`tasks: []`). */
export function rosterLiveEntries(
  roster: LiveWorkRoster,
  kind: LiveWorkKind,
  eventFedAt: ReadonlyMap<string, number>,
  sessions: Parameters<typeof lineageAliases>[1],
  routes: Readonly<LiveWorkRosterRoutes> = {}
): RosterLiveEntry[] {
  const entries: RosterLiveEntry[] = []
  const routeKeys = Object.keys(routes)
  const hasRoutes = routeKeys.length > 0
  const totalSources = new Set([...Object.keys(roster), ...routeKeys]).size

  for (const [source, { at, sessions: bucket }] of Object.entries(roster)) {
    const byConversation = new Map<string, RosterLiveEntry>()

    for (const [storedId, counts] of Object.entries(bucket)) {
      const count = counts[kind] ?? 0

      if (count <= 0) {
        continue
      }

      const aliases = lineageAliases(storedId, sessions)

      if (aliases.some(alias => (eventFedAt.get(alias) ?? -Infinity) >= at)) {
        continue
      }

      const claimants = claimingSourcesFor(aliases, roster, routes, hasRoutes)

      if (claimants.length > 0) {
        // Require a single authoritative owner: ambiguous multi-owner IDs withhold both
        // task labels and counts from ID-only projections so an idle twin never lights up.
        if (claimants.length !== 1 || claimants[0] !== source) {
          continue
        }

        addConversationEntry(byConversation, {
          aliases,
          count,
          tasks: kind === 'subagents' ? (counts.tasks ?? []) : []
        })

        continue
      }

      addConversationEntry(byConversation, {
        aliases,
        count,
        tasks: kind === 'subagents' && totalSources <= 1 ? (counts.tasks ?? []) : []
      })
    }

    entries.push(...byConversation.values())
  }

  return entries
}

/** Stored ids (all lineage aliases) the roster says have `kind` running; see `rosterLiveEntries`. */
export function rosterLiveIds(
  roster: LiveWorkRoster,
  kind: LiveWorkKind,
  eventFedAt: ReadonlyMap<string, number>,
  sessions: Parameters<typeof lineageAliases>[1],
  routes: Readonly<LiveWorkRosterRoutes> = {}
): string[] {
  return [...new Set(rosterLiveEntries(roster, kind, eventFedAt, sessions, routes).flatMap(entry => entry.aliases))]
}

let cachedLineageSessions: Parameters<typeof lineageAliases>[1] | null = null

let cachedLineageProjects: Readonly<Record<string, { sessions: Parameters<typeof lineageAliases>[1] | null }>> | null =
  null

let cachedLineageCombined: Parameters<typeof lineageAliases>[1] | null = null

/** Combine `$sessions` with hydrated project-only rows for lineage alias
 *  expansion, preserving reference identity while neither store changes so the
 *  reference-keyed lineage index cache stays warm during streaming. */
export function sessionsWithHydratedProjects(
  sessions: Parameters<typeof lineageAliases>[1],
  projectSessions: Readonly<Record<string, { sessions: Parameters<typeof lineageAliases>[1] | null }>>
): Parameters<typeof lineageAliases>[1] {
  if (sessions === cachedLineageSessions && projectSessions === cachedLineageProjects && cachedLineageCombined) {
    return cachedLineageCombined
  }

  let combined: Array<Parameters<typeof lineageAliases>[1][number]> | null = null

  for (const entry of Object.values(projectSessions)) {
    if (!entry.sessions?.length) {
      continue
    }

    combined ??= [...sessions]
    combined.push(...entry.sessions)
  }

  cachedLineageSessions = sessions
  cachedLineageProjects = projectSessions
  cachedLineageCombined = combined ?? sessions

  return cachedLineageCombined
}

/** True when current routes claim any alias in `aliases` for two or more distinct
 *  backend sources, so an ID-only projection cannot tell which twin owns it. */
export function hasAmbiguousRosterRoute(aliases: readonly string[], routes: Readonly<LiveWorkRosterRoutes>): boolean {
  let seen = 0

  for (const covers of Object.values(routes)) {
    if (aliases.some(alias => covers.has(alias))) {
      seen++

      if (seen > 1) {
        return true
      }
    }
  }

  return false
}

/** True when a source that answers for this conversation read it AFTER `eventAt`
 *  and found no `kind` work: an event-fed "running" entry that old is a
 *  leftover from a pane that stopped listening (its poll pauses while hidden,
 *  and a silent process exit sends no event), so the row must not stay lit
 *  until the user clicks back into it. A conversation no source covers keeps
 *  its event-fed state. */
export function rosterSaysIdle(
  roster: LiveWorkRoster,
  kind: LiveWorkKind,
  aliases: readonly string[],
  eventAt: number,
  routes: Readonly<LiveWorkRosterRoutes> = {}
): boolean {
  const hasRoutes = Object.keys(routes).length > 0
  const claimants = hasRoutes ? claimingSourcesFor(aliases, roster, routes, true) : []

  return Object.entries(roster).some(([source, { at, covers, loopsUnknown, sessions }]) => {
    if (kind === 'loop' && loopsUnknown) {
      return false
    }

    if (at <= eventAt || !aliases.some(alias => covers.has(alias))) {
      return false
    }

    if (hasRoutes && (claimants.length !== 1 || claimants[0] !== source)) {
      return false
    }

    return aliases.every(alias => (sessions[alias]?.[kind] ?? 0) <= 0)
  })
}

/** Record `at` for every alias, keeping the freshest stamp per alias. */
export function noteEventFed(eventFedAt: Map<string, number>, aliases: readonly string[], at: number) {
  for (const alias of aliases) {
    eventFedAt.set(alias, Math.max(at, eventFedAt.get(alias) ?? -Infinity))
  }
}

/** A `process.list` that found nothing running outranks any roster read sent before it. Finished
 *  rows clear themselves, so without this stamp a retained read would light the chat again. */
export function noteBackgroundSettledAt(
  eventFedAt: Map<string, number>,
  settledAt: Readonly<Record<string, number>>,
  bindings: RuntimeBindings,
  sessions: Parameters<typeof lineageAliases>[1]
) {
  for (const [runtimeId, at] of Object.entries(settledAt)) {
    noteEventFed(eventFedAt, lineageAliases(bindings[runtimeId] ?? runtimeId, sessions), at)
  }
}

/** True when the source's last read reported any live work. */
export const rosterSourceHasWork = (roster: LiveWorkRoster, source: string) =>
  bucketHasWork(roster[source]?.sessions ?? {})

/** Newest roster read timestamp reporting active `kind` work for any alias of a
 *  session, or null when no source currently reports work for it. */
export function latestRosterKindAt(
  roster: LiveWorkRoster,
  kind: LiveWorkKind,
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
