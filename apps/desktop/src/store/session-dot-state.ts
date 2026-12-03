/**
 * SESSION DOT STATE — one map from session id to the single status a surface
 * should paint, so the sidebar, the pane tabs, and the switcher can never
 * disagree about what a session is doing.
 *
 * It exists for two reasons the individual membership atoms cannot cover:
 *
 * 1. PRIORITY IN ONE PLACE. The signals overlap — a session can be working AND
 *    unread AND running a background job — and resolving that per call site is
 *    how surfaces drift apart.
 * 2. LINEAGE. Compression rotates a conversation's stored id, so a sidebar row,
 *    a persisted tile, and the route can each hold a different tip of one
 *    lineage. Every state is claimed under every alias (see `lineageAliases`),
 *    so a surface gets the right answer whichever tip it happens to hold.
 *
 * The inputs are all reference-stable across stream deltas, so this recomputes
 * on status edges rather than per token.
 *
 * Unread has TWO sources, both claiming the same state: the runtime marker
 * (a turn finished in the background while this window wasn't looking at it,
 * $unreadFinishedSessionIds — transient) and the backend's derived read-state
 * watermark (row.unread — persists across restarts and is visible to every
 * surface). The write side of the persisted flag lives in session-unread.ts.
 */

import { computed } from 'nanostores'

import { stableArray, stableRecord } from '@/lib/stable-array'

import { $backgroundRunningSessionIds } from './composer-status'
import { $liveWorkRoster, noteEventFed, rosterLiveIds, rosterSaysIdle } from './live-work-roster'
import { $pausedQueueSessionIds } from './owner-queue-reconcile'
import { $cronSessions, $messagingSessions, $sessions, $unreadFinishedSessionIds, lineageAliases } from './session'
import {
  $attentionSessionIds,
  $draftSessionIds,
  $sessionStates,
  $stalledSessionIds,
  $workingSessionIds
} from './session-states'
import { $unreadWriteGuard, UNREAD_WRITE_GUARD_MS } from './session-unread-remote'
import { $subagentsBySession, activeSubagentCount } from './subagents'

// Sessions parked in async delegation: the parent turn has ended (busy=false —
// delegate_task(background=true) returns its handle the moment the children
// are spawned) while those subagents keep working for minutes. Without this
// input the sidebar row dropped to a plain idle dot mid-delegation, reading as
// "done" while work was still running in child sessions. Same runtime→stored
// bridge and fresh-chat fallback as $backgroundRunningSessionIds:
// $subagentsBySession is keyed by runtime id, surfaces key on stored ids, and
// lineageAliases covers whichever tip of the conversation a surface holds.
let delegatingIds: readonly string[] = []
export const $delegatingSessionIds = computed(
  [$subagentsBySession, $sessionStates, $sessions, $liveWorkRoster],
  (bySession, states, sessions, roster) => {
    const ids = new Set<string>()
    const eventFedAt = new Map<string, number>()

    for (const [runtimeId, items] of Object.entries(bySession)) {
      if (items.length === 0) {
        continue
      }

      const aliases = lineageAliases(states[runtimeId]?.storedSessionId ?? runtimeId, sessions)
      const heardAt = Math.max(...items.map(item => item.updatedAt || 0))
      noteEventFed(eventFedAt, aliases, heardAt)

      if (activeSubagentCount(items) > 0 && !rosterSaysIdle(roster, 'subagents', aliases, heardAt)) {
        for (const alias of aliases) {
          ids.add(alias)
        }
      }
    }

    // Rows no current event feed speaks for (off screen, every row after a reload).
    for (const alias of rosterLiveIds(roster, 'subagents', eventFedAt, sessions)) {
      ids.add(alias)
    }

    return (delegatingIds = stableArray(delegatingIds, [...ids]))
  }
)

export type SessionDotState =
  | 'background'
  | 'delegating'
  | 'draft'
  | 'idle'
  | 'needs-input'
  | 'stalled'
  | 'unread'
  | 'working'

/** The sidebar row's arc. A quiet turn is still authoritatively running, so
 *  `stalled` keeps it; so do `background` and `delegating`, because a turn that ended on
 *  delegate_task(background=true) or terminal(background=true) still has work
 *  running in the session, and a row with no arc read as finished. A blocking
 *  prompt drops it, because the amber dot is the louder cue and two treatments
 *  at once fight each other. */
export const showsRunningArc = (state: SessionDotState): boolean =>
  state === 'background' || state === 'delegating' || state === 'stalled' || state === 'working'

/** Whether the session is live: brighter title, and the row's age yields to
 *  the actions menu. Wider than the arc — a turn waiting on an answer has not
 *  ended. */
export const hasLiveTurn = (state: SessionDotState): boolean => showsRunningArc(state) || state === 'needs-input'

/** The buckets the sidebar's status filter and ordering work in. `stalled`,
 *  `background`, and `delegating` fold into the state a user would name them. */
export type SessionStatusBucket = 'draft' | 'idle' | 'needs-input' | 'unread' | 'working'

export const sessionStatusBucket = (state: SessionDotState = 'idle'): SessionStatusBucket =>
  state === 'stalled' || state === 'background' || state === 'delegating' ? 'working' : state
const STATUS_RANK: Record<SessionStatusBucket, number> = {
  'needs-input': 0,
  working: 1,
  unread: 2,
  draft: 3,
  idle: 4
}

/** Loudest first — what ordering by status sorts on. */
export const sessionStatusRank = (state?: SessionDotState): number => STATUS_RANK[sessionStatusBucket(state)]

export type LiveSessionDotState = 'background' | 'delegating' | 'needs-input' | 'stalled' | 'working'

const LIVE_STATE_RANK: Record<LiveSessionDotState, number> = {
  'needs-input': 0,
  working: 1,
  stalled: 2,
  delegating: 3,
  background: 4
}

export interface CollapsedLiveSummary {
  dominant: LiveSessionDotState | null
  needsInput: number
  working: number
  running: number
}

export function summarizeLiveDotStates(
  sessions: readonly { id: string }[],
  states: Readonly<Record<string, SessionDotState>>
): CollapsedLiveSummary {
  let dominant: LiveSessionDotState | null = null
  let bestRank = Infinity
  let needsInput = 0
  let working = 0
  let running = 0

  for (const session of sessions) {
    const state = states[session.id]

    if (!state || !hasLiveTurn(state)) {
      continue
    }

    const liveState = state as LiveSessionDotState
    const rank = LIVE_STATE_RANK[liveState]

    if (rank < bestRank) {
      dominant = liveState
      bestRank = rank
    }

    if (liveState === 'needs-input') {
      needsInput += 1
    } else if (liveState === 'working' || liveState === 'stalled') {
      working += 1
    } else {
      running += 1
    }
  }

  return { dominant, needsInput, running, working }
}

export function dominantLiveDotState(
  sessions: readonly { id: string }[],
  states: Readonly<Record<string, SessionDotState>>
): LiveSessionDotState | null {
  return summarizeLiveDotStates(sessions, states).dominant
}

let dotStates: Readonly<Record<string, SessionDotState>> = {}

export const $sessionDotStateById = computed(
  [
    $attentionSessionIds,
    $workingSessionIds,
    $stalledSessionIds,
    $backgroundRunningSessionIds,
    $delegatingSessionIds,
    $unreadFinishedSessionIds,
    $draftSessionIds,
    $sessions,
    $messagingSessions,
    $cronSessions,
    $unreadWriteGuard,
    $pausedQueueSessionIds
  ],
  (
    attention,
    working,
    stalled,
    background,
    delegating,
    unread,
    draft,
    sessions,
    messaging,
    cron,
    unreadWriteGuard,
    paused
  ) => {
    const next: Record<string, SessionDotState> = {}

    const claim = (ids: readonly string[], state: SessionDotState) => {
      for (const id of ids) {
        for (const alias of lineageAliases(id, sessions)) {
          next[alias] = state
        }
      }
    }

    // Weakest claim first — each pass overwrites the one above it, so the order
    // below IS the priority order. A blocking prompt outranks everything: it is
    // the only state that needs the user.
    //
    // Draft is weakest of all: it says only "no turn has happened here yet", so
    // the first thing that does happen speaks over it.
    claim(draft, 'draft')
    claim(unread, 'unread')

    // Persisted read state (backend watermark): a row marked unread keeps the
    // same emerald dot a background finish would paint, and survives
    // restarts. Same tier as the runtime marker — both mean "there is
    // something here you haven't opened". A list page that predates one of
    // our own writes is fenced out by the write guard: keep OUR value until a
    // page confirms it or the guard expires. Every listed slice carries the
    // flag: a Telegram row lives only in messaging (#126732).
    const persistedUnread: string[] = []

    for (const s of [...sessions, ...messaging, ...cron]) {
      const entry = unreadWriteGuard.get(s.id)

      if (entry && Date.now() - entry.at < UNREAD_WRITE_GUARD_MS) {
        if (entry.value) {
          persistedUnread.push(s.id)
        }

        continue
      }

      if (s.unread === true) {
        persistedUnread.push(s.id)
      }
    }

    claim(persistedUnread, 'unread')

    claim(background, 'background')
    // Async delegation (HADESK-249): the parent turn has ended while background
    // subagents are still running — gets its own distinct pulsing violet state
    // (outranking passive shell background processes and yielding to `working`).
    claim(delegating, 'delegating')
    // never finished must not read as finished-unread. A turn actually running speaks over it.
    claim(paused, 'needs-input')
    claim(working, 'working')

    // Stalled REFINES working rather than rivalling it — the turn is still
    // authoritatively running, it has just gone quiet — so it only downgrades a
    // session already claimed as working. The hint outlives its turn by a tick
    // on some paths; without this it could invent a running session.
    for (const id of stalled) {
      for (const alias of lineageAliases(id, sessions)) {
        if (next[alias] === 'working') {
          next[alias] = 'stalled'
        }
      }
    }

    claim(attention, 'needs-input')

    return (dotStates = stableRecord(dotStates, next))
  }
)

/** Listed, non-archived rows whose resolved status is unread. Alias keys in
 *  `$sessionDotStateById` are ignored unless they are themselves a listed row. */
export function unreadSessionCount(
  byId: Readonly<Record<string, SessionDotState>>,
  ...lists: Array<readonly { archived?: boolean; id: string }[]>
): number {
  let n = 0

  for (const rows of lists) {
    for (const row of rows) {
      if (!row.archived && byId[row.id] === 'unread') {
        n++
      }
    }
  }

  return n
}

/** The titlebar badge. Cron sessions are deliberately EXCLUDED: cron runs
 *  finish unwatched by design, so counting them turns the badge into a cron
 *  run counter that is permanently lit (#93552). Their unread state stays
 *  visible where it belongs — the sidebar's cron section rows — and
 *  "mark all as read" still acks them (ackAllSessionsRead iterates cron rows). */
export const $unreadSessionCount = computed(
  [$sessionDotStateById, $sessions, $messagingSessions],
  (byId, sessions, messaging) => unreadSessionCount(byId, sessions, messaging)
)
