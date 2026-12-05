import { computed } from 'nanostores'

import {
  $backgroundSettledAtByRuntime,
  $backgroundStatusBySession,
  backgroundSnapshotWrittenAt,
  type ComposerStatusItem,
  type StatusItemType
} from './composer-status'
import {
  $liveWorkRoster,
  $liveWorkRosterRoutes,
  hasAmbiguousRosterRoute,
  type LiveWorkRoster,
  type LiveWorkRosterRoutes,
  noteEventFed,
  rosterLiveEntries,
  rosterSaysIdle,
  sessionsWithHydratedProjects
} from './live-work-roster'
import { $portalProjectSessions } from './portal-projects'
import { $sessions, lineageAliases } from './session'
import { $sessionStates } from './session-states'

/** How long a live background row survives WITHOUT a runtime (rebind window).
 *  Long enough to bridge resume/reconnect, short enough that a crashed relay
 *  cannot leave a ghost status forever. */
const HOLD_TTL_MS = 60_000

/** Hard cap so a pathological session list cannot pin unbounded rows. */
const MAX_HELD_STORED_IDS = 64

interface HeldBackgroundRows {
  /** When the backend last proved these rows live (event publish time). */
  heardAt: number
  items: ComposerStatusItem[]
  /** Last time this hold was refreshed, for TTL capping. */
  touchedAt: number
}

interface AliasRows {
  aliases: string[]
  items: ComposerStatusItem[]
}

type LineageRows = Parameters<typeof lineageAliases>[1]

let heldBackground = new Map<string, HeldBackgroundRows>()
let previousDurable: Record<string, ComposerStatusItem[]> = {}

/** Tests/teardown: drop every held row and the stabilized reference cache. */
export function resetDurableStatusCache(): void {
  heldBackground = new Map()
  previousDurable = {}
  $backgroundSettledAtByRuntime.set({})
}

const sameDurableItem = (a: ComposerStatusItem, b: ComposerStatusItem) =>
  a.id === b.id &&
  a.type === b.type &&
  a.state === b.state &&
  a.title === b.title &&
  a.output === b.output &&
  a.exitCode === b.exitCode &&
  a.currentTool === b.currentTool &&
  a.goalStatus === b.goalStatus &&
  a.todoStatus === b.todoStatus &&
  a.depth === b.depth &&
  a.sessionId === b.sessionId &&
  a.placeholder === b.placeholder

function mergedRowsEqual(a: readonly ComposerStatusItem[], b: readonly ComposerStatusItem[]): boolean {
  return a.length === b.length && a.every((item, index) => item === b[index])
}

function stabilizeDurable(
  previous: ComposerStatusItem[] | undefined,
  next: ComposerStatusItem[]
): ComposerStatusItem[] {
  if (!previous) {
    return next
  }

  const stabilized = next.map((item, index) =>
    previous[index] && sameDurableItem(previous[index]!, item) ? previous[index]! : item
  )

  return mergedRowsEqual(stabilized, previous) ? previous : stabilized
}

function claimRows(
  rowsByAlias: Map<string, Map<string, ComposerStatusItem>>,
  aliases: readonly string[],
  items: readonly ComposerStatusItem[]
) {
  for (const alias of aliases) {
    let rows = rowsByAlias.get(alias)

    if (!rows) {
      rows = new Map()
      rowsByAlias.set(alias, rows)
    }

    for (const item of items) {
      // First claimant wins: live rows are claimed before held rows, and held
      // rows before placeholders, so a live row always beats a placeholder.
      if (!rows.has(item.id)) {
        rows.set(item.id, item)
      }
    }
  }
}

/** Live runtime background rows → stored id, refreshing the rebind hold. */
function collectLiveBackground(
  statusItems: Record<string, ComposerStatusItem[] | undefined>,
  states: Record<string, { storedSessionId?: null | string } | undefined>,
  lineageRows: LineageRows,
  roster: LiveWorkRoster,
  routes: LiveWorkRosterRoutes,
  eventFedAt: Map<string, number>,
  now: number
): AliasRows[] {
  const live: AliasRows[] = []

  for (const [runtimeId, items] of Object.entries(statusItems)) {
    if (!items || items.length === 0) {
      continue
    }

    const running = items.filter(item => item.type === 'background' && item.state === 'running')

    if (running.length === 0) {
      continue
    }

    const storedId = states[runtimeId]?.storedSessionId ?? runtimeId
    const aliases = lineageAliases(storedId, lineageRows)

    // Same guard as $backgroundRunningSessionIds: an ID-only projection must
    // never attribute an ambiguous twin's work to this conversation.
    if (hasAmbiguousRosterRoute(aliases, routes)) {
      continue
    }

    const observedAt = backgroundSnapshotWrittenAt(items) ?? now

    noteEventFed(eventFedAt, aliases, observedAt)

    // A source that answers for this conversation read it AFTER the event and
    // found nothing running: the fed row is a leftover from a pane that
    // stopped listening.
    if (rosterSaysIdle(roster, 'background', aliases, observedAt, routes)) {
      continue
    }

    heldBackground.set(storedId, {
      heardAt: Math.max(observedAt, heldBackground.get(storedId)?.heardAt ?? -Infinity),
      items: running,
      touchedAt: now
    })
    live.push({ aliases, items: running })
  }

  return live
}

function latestSettledFor(
  aliases: readonly string[],
  states: Record<string, { storedSessionId?: null | string } | undefined>,
  lineageRows: LineageRows,
  settledAt: Record<string, number>
): number {
  let latest = -Infinity

  for (const [runtimeId, at] of Object.entries(settledAt)) {
    const storedId = states[runtimeId]?.storedSessionId ?? runtimeId

    if (aliases.includes(storedId) || lineageAliases(storedId, lineageRows).some(alias => aliases.includes(alias))) {
      latest = Math.max(latest, at)
    }
  }

  return latest
}

/** Retain rows across a runtime rebind; release only on proof of idle. */
function collectSurvivingHolds(
  states: Record<string, { storedSessionId?: null | string } | undefined>,
  lineageRows: LineageRows,
  settledAt: Record<string, number>,
  roster: LiveWorkRoster,
  routes: LiveWorkRosterRoutes,
  now: number
): AliasRows[] {
  const survivors: AliasRows[] = []

  for (const [storedId, held] of [...heldBackground]) {
    const aliases = lineageAliases(storedId, lineageRows)

    const released =
      now - held.touchedAt > HOLD_TTL_MS ||
      hasAmbiguousRosterRoute(aliases, routes) ||
      latestSettledFor(aliases, states, lineageRows, settledAt) >= held.heardAt ||
      rosterSaysIdle(roster, 'background', aliases, held.heardAt, routes)

    if (released) {
      heldBackground.delete(storedId)

      continue
    }

    // `touchedAt` only moves when live rows are observed, so the TTL bounds a
    // hold that never regains a runtime feed (do not refresh it on unrelated
    // store churn).
    survivors.push({ aliases, items: held.items })
  }

  while (heldBackground.size > MAX_HELD_STORED_IDS) {
    let oldestKey: null | string = null
    let oldestAt = Infinity

    for (const [storedId, held] of heldBackground) {
      if (held.touchedAt < oldestAt) {
        oldestAt = held.touchedAt
        oldestKey = storedId
      }
    }

    if (!oldestKey) {
      break
    }

    heldBackground.delete(oldestKey)
  }

  return survivors
}

/** Roster counts not represented by any real row become placeholders. */
function addRosterPlaceholders(
  rowsByAlias: Map<string, Map<string, ComposerStatusItem>>,
  roster: LiveWorkRoster,
  eventFedAt: ReadonlyMap<string, number>,
  lineageRows: LineageRows,
  routes: LiveWorkRosterRoutes
) {
  for (const { aliases, count } of rosterLiveEntries(roster, 'background', eventFedAt, lineageRows, routes)) {
    const covered = new Set<string>()

    for (const alias of aliases) {
      for (const id of rowsByAlias.get(alias)?.keys() ?? []) {
        covered.add(id)
      }
    }

    const missing = count - covered.size

    if (missing <= 0) {
      continue
    }

    const anchor = [...aliases].sort()[0] ?? ''

    for (let index = 0; index < missing; index += 1) {
      claimRows(rowsByAlias, aliases, [
        {
          id: `roster-bg:${anchor}:${index}`,
          placeholder: true,
          state: 'running',
          title: 'Background task',
          type: 'background'
        }
      ])
    }
  }
}

function stabilizeProjection(
  rowsByAlias: Map<string, Map<string, ComposerStatusItem>>,
  previous: Record<string, ComposerStatusItem[]>
): Record<string, ComposerStatusItem[]> {
  const next: Record<string, ComposerStatusItem[]> = {}

  for (const [alias, rows] of rowsByAlias) {
    if (rows.size > 0) {
      next[alias] = stabilizeDurable(previous[alias], [...rows.values()])
    }
  }

  return Object.keys(next).length === Object.keys(previous).length &&
    Object.keys(next).every(key => next[key] === previous[key])
    ? previous
    : next
}

/**
 * Stored-session-keyed projection of live background work (HADESK-427).
 *
 * The composer's status stack is keyed by RUNTIME id, but a session switch
 * commits the route before `session.resume` binds the new runtime. During that
 * window `$statusItemsBySession[sessionId]` is empty, so the stack painted at
 * 0px and popped in at first snapshot (~607ms), then bounced as the runtime
 * rebind cleared it.
 *
 * This projection answers "what work does this STORED conversation have?"
 * using the exact same ownership rules as `$backgroundRunningSessionIds`:
 * lineage aliases, the live-work roster's route ownership, ambiguity guards,
 * and route-covering idle reads. It additionally holds a row across a runtime
 * rebind (`sessionId = null → newId`) until a route-covering roster read says
 * the conversation is idle or a live `process.list` snapshot settles with no
 * running process. Placeholder rows cover roster-reported counts that no live
 * runtime row represents yet; `mergeStatusItems` drops them as soon as live
 * rows of the same type arrive, so a count can never double.
 */
export const $durableStatusItemsByStoredSession = computed(
  [
    $backgroundStatusBySession,
    $sessionStates,
    $sessions,
    $portalProjectSessions,
    $liveWorkRoster,
    $liveWorkRosterRoutes,
    $backgroundSettledAtByRuntime
  ],
  (statusItems, states, sessions, projectSessions, roster, routes, settledAt) => {
    const now = Date.now()
    const lineageRows = sessionsWithHydratedProjects(sessions, projectSessions)
    const eventFedAt = new Map<string, number>()
    const rowsByAlias = new Map<string, Map<string, ComposerStatusItem>>()

    for (const live of collectLiveBackground(statusItems, states, lineageRows, roster, routes, eventFedAt, now)) {
      claimRows(rowsByAlias, live.aliases, live.items)
    }

    for (const held of collectSurvivingHolds(states, lineageRows, settledAt, roster, routes, now)) {
      claimRows(rowsByAlias, held.aliases, held.items)
    }

    addRosterPlaceholders(rowsByAlias, roster, eventFedAt, lineageRows, routes)
    previousDurable = stabilizeProjection(rowsByAlias, previousDurable)

    return previousDurable
  }
)

export interface MergeStatusItemsOptions {
  /** The runtime slice is bound to the SAME stored conversation the durable
   *  slice targets (so a settled live snapshot can retire placeholders). */
  runtimeReconciled?: boolean
  /** The live runtime slice belongs to the routed stored conversation. */
  storedBound?: boolean
  /** Item types the runtime slice is authoritative for; defaults to every
   *  type present in `runtimeItems`. */
  runtimeTypes?: readonly StatusItemType[]
}

/**
 * Merge the runtime-keyed status slice with the durable stored-id slice.
 * Runtime rows win by id. Placeholders exist only to bridge the frame(s)
 * before live rows arrive, so they are dropped whenever the runtime slice has
 * ANY row of that type — or when the runtime is bound and a `process.list`
 * snapshot has settled — so counts never double.
 */
export function mergeStatusItems(
  runtimeItems: readonly ComposerStatusItem[],
  durableItems: readonly ComposerStatusItem[],
  options: MergeStatusItemsOptions = {}
): ComposerStatusItem[] {
  const runtime = runtimeItems ?? []

  if (!durableItems || durableItems.length === 0) {
    return runtime as ComposerStatusItem[]
  }

  const byId = new Map<string, ComposerStatusItem>()

  for (const item of durableItems) {
    byId.set(item.id, item)
  }

  for (const item of runtime) {
    byId.set(item.id, item)
  }

  const authoritative = new Set(options.runtimeTypes ?? runtime.map(item => item.type))
  const settled = Boolean(options.storedBound && options.runtimeReconciled)
  const merged = [...byId.values()].filter(
    item => !(item.placeholder && (settled || authoritative.has(item.type)))
  )

  return mergedRowsEqual(merged, runtime) ? (runtime as ComposerStatusItem[]) : merged
}


// `clearAllSessionStates()` is the gateway-switch boundary. Holds are keyed by
// runtime/stored ids from the outgoing backend and must never survive it.
$sessionStates.listen(states => {
  if (Object.keys(states).length === 0) {
    resetDurableStatusCache()
  }
})
