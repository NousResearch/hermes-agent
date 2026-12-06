import { computed } from 'nanostores'

import {
  $backgroundStatusBySession,
  backgroundSnapshotWrittenAt,
  type ComposerStatusItem,
  stabilizeItems
} from './composer-status'
import {
  $backgroundSettledAtByRuntime,
  $heldBackgroundByStoredId,
  clearDurableStatusState,
  type HeldBackgroundRows,
  releaseBackgroundHold
} from './durable-status-holds'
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

interface AliasRows {
  aliases: string[]
  items: ComposerStatusItem[]
}

type LineageRows = Parameters<typeof lineageAliases>[1]

/** Runtime id → the stored conversation it is bound to. */
type RuntimeBindings = Readonly<Record<string, string>>

let previousBindings: RuntimeBindings = {}

/** `$sessionStates` republishes on every streaming delta, but the projection
 *  reads only each runtime's stored binding. Republish only when a binding
 *  moves, so a token in any chat never recomputes the projection. */
const $storedIdByRuntime = computed($sessionStates, states => {
  const next: Record<string, string> = {}
  let unchanged = true
  let count = 0

  for (const [runtimeId, state] of Object.entries(states)) {
    const storedId = state?.storedSessionId

    if (storedId) {
      next[runtimeId] = storedId
      count += 1
      unchanged &&= previousBindings[runtimeId] === storedId
    }
  }

  unchanged &&= count === Object.keys(previousBindings).length

  return (previousBindings = unchanged ? previousBindings : next)
})

let previousProjection: Record<string, ComposerStatusItem[]> = {}

/** Tests/teardown: drop every held row and settled stamp. */
export function resetDurableStatusCache(): void {
  clearDurableStatusState()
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

/** Live runtime background rows → stored id. A row without a backend snapshot
 *  stamp is locally owned and outranks any roster read, so it is treated as
 *  infinitely fresh rather than reading the clock here. */
function collectLiveBackground(
  statusItems: Record<string, ComposerStatusItem[] | undefined>,
  bindings: RuntimeBindings,
  lineageRows: LineageRows,
  roster: LiveWorkRoster,
  routes: LiveWorkRosterRoutes,
  eventFedAt: Map<string, number>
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

    const storedId = bindings[runtimeId] ?? runtimeId
    const aliases = lineageAliases(storedId, lineageRows)

    // Same guard as $backgroundRunningSessionIds: an ID-only projection must
    // never attribute an ambiguous twin's work to this conversation.
    if (hasAmbiguousRosterRoute(aliases, routes)) {
      continue
    }

    const observedAt = backgroundSnapshotWrittenAt(items) ?? Infinity

    noteEventFed(eventFedAt, aliases, observedAt)

    // A source that answers for this conversation read it AFTER the event and
    // found nothing running: the fed row is a leftover from a pane that
    // stopped listening.
    if (rosterSaysIdle(roster, 'background', aliases, observedAt, routes)) {
      continue
    }

    live.push({ aliases, items: running })
  }

  return live
}

function latestSettledFor(
  aliases: readonly string[],
  bindings: RuntimeBindings,
  lineageRows: LineageRows,
  settledAt: Record<string, number>
): number {
  let latest = -Infinity

  for (const [runtimeId, at] of Object.entries(settledAt)) {
    const storedId = bindings[runtimeId] ?? runtimeId

    if (aliases.includes(storedId) || lineageAliases(storedId, lineageRows).some(alias => aliases.includes(alias))) {
      latest = Math.max(latest, at)
    }
  }

  return latest
}

/** Retain rows across a runtime rebind; release only on proof of idle. */
function collectSurvivingHolds(
  heldByStoredId: Record<string, HeldBackgroundRows>,
  bindings: RuntimeBindings,
  lineageRows: LineageRows,
  settledAt: Record<string, number>,
  roster: LiveWorkRoster,
  routes: LiveWorkRosterRoutes
): AliasRows[] {
  const survivors: AliasRows[] = []

  for (const [storedId, held] of Object.entries(heldByStoredId)) {
    const aliases = lineageAliases(storedId, lineageRows)

    const released =
      hasAmbiguousRosterRoute(aliases, routes) ||
      latestSettledFor(aliases, bindings, lineageRows, settledAt) >= held.heardAt ||
      rosterSaysIdle(roster, 'background', aliases, held.heardAt, routes)

    if (released) {
      continue
    }

    survivors.push({ aliases, items: held.items })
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

    const anchor = [...aliases].sort((a, b) => a.localeCompare(b))[0] ?? ''

    for (let index = 0; index < missing; index += 1) {
      claimRows(rowsByAlias, aliases, [
        {
          id: `roster-bg:${anchor}:${index}`,
          placeholder: true,
          state: 'running',
          title: '',
          type: 'background'
        }
      ])
    }
  }
}

/** Release holds that a roster read has now proven idle (or ambiguous). The
 *  projection filters them anyway; deleting them keeps the atom bounded. */
function pruneIdleHolds() {
  const held = $heldBackgroundByStoredId.get()

  if (Object.keys(held).length === 0) {
    return
  }

  const lineageRows = sessionsWithHydratedProjects($sessions.get(), $portalProjectSessions.get())
  const roster = $liveWorkRoster.get()
  const routes = $liveWorkRosterRoutes.get()

  for (const [storedId, rows] of Object.entries(held)) {
    const aliases = lineageAliases(storedId, lineageRows)

    if (
      hasAmbiguousRosterRoute(aliases, routes) ||
      rosterSaysIdle(roster, 'background', aliases, rows.heardAt, routes)
    ) {
      releaseBackgroundHold(storedId)
    }
  }
}

$liveWorkRoster.listen(pruneIdleHolds)
$liveWorkRosterRoutes.listen(pruneIdleHolds)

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
 * and route-covering idle reads. It additionally paints rows retained in
 * `$heldBackgroundByStoredId` across a runtime rebind (`sessionId = null →
 * newId`) until a route-covering roster read says the conversation is idle or
 * a live `process.list` snapshot settles with no running process. Placeholder
 * rows cover roster-reported counts that no live runtime row represents yet;
 * `mergeStatusItems` drops them as soon as live rows of the same type arrive,
 * so a count can never double.
 *
 * The hold atom's TTL timer owns expiry, so this never reads the clock; the
 * only module state it touches is the previous output, kept for identity.
 */
export const $durableStatusItemsByStoredSession = computed(
  [
    $backgroundStatusBySession,
    $storedIdByRuntime,
    $sessions,
    $portalProjectSessions,
    $liveWorkRoster,
    $liveWorkRosterRoutes,
    $backgroundSettledAtByRuntime,
    $heldBackgroundByStoredId
  ],
  (statusItems, bindings, sessions, projectSessions, roster, routes, settledAt, heldByStoredId) => {
    const lineageRows = sessionsWithHydratedProjects(sessions, projectSessions)
    const eventFedAt = new Map<string, number>()
    const rowsByAlias = new Map<string, Map<string, ComposerStatusItem>>()

    for (const live of collectLiveBackground(statusItems, bindings, lineageRows, roster, routes, eventFedAt)) {
      claimRows(rowsByAlias, live.aliases, live.items)
    }

    for (const held of collectSurvivingHolds(heldByStoredId, bindings, lineageRows, settledAt, roster, routes)) {
      claimRows(rowsByAlias, held.aliases, held.items)
    }

    addRosterPlaceholders(rowsByAlias, roster, eventFedAt, lineageRows, routes)

    const projected: Record<string, ComposerStatusItem[]> = {}
    let unchanged = true

    // Same identity contract as `$statusItemsBySession`: an unchanged
    // conversation keeps its array, and an unchanged map keeps its reference
    // so `computed` skips the notify and no slice subscriber re-renders.
    for (const [alias, rows] of rowsByAlias) {
      if (rows.size > 0) {
        projected[alias] = stabilizeItems(previousProjection[alias], [...rows.values()])
        unchanged &&= projected[alias] === previousProjection[alias]
      }
    }

    unchanged &&= Object.keys(projected).length === Object.keys(previousProjection).length

    return (previousProjection = unchanged ? previousProjection : projected)
  }
)

export interface MergeStatusItemsOptions {
  /** The runtime slice is bound to the SAME stored conversation the durable
   *  slice targets (so a settled live snapshot can retire placeholders). */
  runtimeReconciled?: boolean
  /** The live runtime slice belongs to the routed stored conversation. */
  storedBound?: boolean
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

  const settled = Boolean(options.storedBound && options.runtimeReconciled)
  const merged = [...byId.values()].filter(
    item => !(item.placeholder && (settled || runtime.some(row => row.type === item.type)))
  )

  return stabilizeItems(runtime as ComposerStatusItem[], merged) === runtime
    ? (runtime as ComposerStatusItem[])
    : merged
}
