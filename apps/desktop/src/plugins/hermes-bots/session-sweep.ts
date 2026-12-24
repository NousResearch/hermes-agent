/**
 * The always-hidden reconciliation sweep: everything that walks Bot Mode's
 * own sessions on load and on each reconnect and pushes them back to hidden.
 *
 * Durable-visibility plumbing, not a surface. It reads the room store and the
 * roster cache and renders nothing, so the plugin's lifecycle can start the
 * scheduler without pulling a view in.
 */

import { host } from '@hermes/plugin-sdk'

import { PROFILE_SESSION_LIST_LIMIT } from './canonical-chat'
import { $lastRoster } from './data'
import { $groupChats, updateGroupChat } from './group-chat'
import { groupMemberKey, groupSessionMemberKey } from './group-membership'
import { backendTargetProfile, botConnectionRoute, requestForBot } from './routing'
import type { GroupMember, ProfileRoute, RosterRow } from './types'

/** Wait for a full minute of quiet (no reply, no chat/profile/connection switch)
 *  before running the legacy title sweep across bot profiles. */
export const TITLE_SWEEP_QUIET_MS = 60_000

/** The slice of the plugin context the scheduler needs to park its timers. */
interface HideSweepContext {
  onDispose?: (fn: () => void) => void
  storage?: unknown
}

const profileSweepKey = (connectionId: string, profile: string) => `${connectionId}\u0000${profile}`
const connectionFallbackKey = (connectionId: string) => `conn\u0000${connectionId}`

function rosterIdentityKey(rows: unknown): string {
  if (!Array.isArray(rows)) {
    return ''
  }

  return rows
    .map(row => {
      const entry = row as Partial<RosterRow> | null | undefined

      return `${String(entry?.connectionId ?? '')}\u0000${String(entry?.name ?? '')}`
    })
    .sort()
    .join('\n')
}

type OptionalReadableAtom<T> = { get?: () => T; listen?: (fn: () => void) => (() => void) | undefined } | undefined

function isTitleSweepBlocked(): boolean {
  const state = host.state as Record<string, OptionalReadableAtom<unknown>> | undefined
  const gateway = state?.gateway?.get?.()

  if (typeof gateway === 'string' && gateway !== 'open') {
    return true
  }

  if (state?.busy?.get?.() || state?.awaitingResponse?.get?.()) {
    return true
  }

  const busyMap = state?.busyBySession?.get?.()

  if (busyMap && typeof busyMap === 'object' && Object.values(busyMap as Record<string, unknown>).some(Boolean)) {
    return true
  }

  const focusedRuntime = state?.focusedSessionId ? state.focusedSessionId.get?.() : state?.activeSessionId?.get?.()

  if (state?.focusedStoredSessionId?.get?.() && focusedRuntime === null) {
    return true
  }

  return typeof document !== 'undefined' && Boolean(document.querySelector('[data-chat-surface][data-session-switching]'))
}

function subscribeSweepActivity(onActivity: () => void): () => void {
  const state = host.state as Record<string, OptionalReadableAtom<unknown>> | undefined
  const names = [
    'busy',
    'awaitingResponse',
    'busyBySession',
    'activeSessionId',
    'focusedSessionId',
    'focusedStoredSessionId',
    'gatewayProfile',
    'connectionId'
  ]
  const offs: Array<() => void> = []

  for (const name of names) {
    const off = state?.[name]?.listen?.(onActivity)

    if (typeof off === 'function') {
      offs.push(off)
    }
  }

  const rosterAtom = $lastRoster as unknown as OptionalReadableAtom<unknown>
  let lastRosterKey = rosterIdentityKey(rosterAtom?.get?.())
  const offRoster = rosterAtom?.listen?.(() => {
    const nextKey = rosterIdentityKey(rosterAtom?.get?.())

    if (nextKey !== lastRosterKey) {
      lastRosterKey = nextKey
      onActivity()
    }
  })

  if (typeof offRoster === 'function') {
    offs.push(offRoster)
  }

  return () => {
    for (const off of offs) {
      off()
    }
  }
}

/** One-time reconciliation: Bot Mode sessions are always hidden, but rooms
 *  and Bot Chats created before this policy (or while the old pref was off)
 *  left visible rows behind. Known room member session ids are hidden
 *  immediately on plugin load and reconnect (a 404 prunes the seat). The
 *  title-based ownership sweep across each bot profile's sessions runs once
 *  per `(connectionId, profile)` (remembered in plugin storage), sequentially,
 *  only after a minute of quiet (`TITLE_SWEEP_QUIET_MS`), and never during a
 *  reply or a session/profile switch. */
export function startHideSweepScheduler(ctx: HideSweepContext) {
  let idTimer: ReturnType<typeof setTimeout> | null = null
  let idInflight: Promise<unknown> | null = null
  let idPending = false
  let titleTimer: ReturnType<typeof setTimeout> | null = null
  let titleInflight: Promise<unknown> | null = null
  let titlePending = false
  let disposed = false
  const swept = new Set<string>()

  const clearIdTimer = () => {
    if (idTimer !== null) {
      clearTimeout(idTimer)
      idTimer = null
    }
  }

  const clearTitleTimer = () => {
    if (titleTimer !== null) {
      clearTimeout(titleTimer)
      titleTimer = null
    }
  }

  const runKnownIds = () => {
    idTimer = null

    if (disposed) {
      return
    }

    if (idInflight) {
      idPending = true

      return
    }

    idInflight = Promise.resolve()
      .then(() => hideKnownRoomSessions())
      .catch(() => undefined)
      .finally(() => {
        idInflight = null

        if (idPending && !disposed) {
          idPending = false
          scheduleKnownIds()
        }
      })
  }

  const scheduleKnownIds = () => {
    if (disposed) {
      return
    }

    try {
      clearIdTimer()
      idTimer = setTimeout(runKnownIds, 0)
    } catch {
      runKnownIds()
    }
  }

  const scheduleTitleSweep = () => {
    if (disposed || titleInflight) {
      return
    }

    clearTitleTimer()
    titleTimer = setTimeout(runTitleSweep, TITLE_SWEEP_QUIET_MS)
  }

  const runTitleSweep = () => {
    titleTimer = null

    if (disposed || titleInflight) {
      return
    }

    if (isTitleSweepBlocked()) {
      scheduleTitleSweep()

      return
    }

    let pausedMidSweep = false
    titleInflight = sweepBotProfileSessions(swept, () => disposed || isTitleSweepBlocked())
      .then(completed => {
        pausedMidSweep = !completed
      })
      .catch(() => undefined)
      .finally(() => {
        titleInflight = null

        if ((pausedMidSweep || titlePending) && !disposed) {
          titlePending = false
          scheduleTitleSweep()
        }
      })
  }

  const stopGatewayListener = host.state.gateway.listen(state => {
    if (state === 'open') {
      swept.clear()
      scheduleKnownIds()

      if (titleInflight) {
        titlePending = true
      } else {
        scheduleTitleSweep()
      }
    } else {
      clearTitleTimer()
    }
  })

  const stopActivity = subscribeSweepActivity(() => {
    if (!disposed) {
      scheduleTitleSweep()
    }
  })

  const teardown = () => {
    disposed = true
    stopGatewayListener()
    stopActivity()
    clearIdTimer()
    clearTitleTimer()
  }

  if (typeof ctx.onDispose === 'function') {
    ctx.onDispose(teardown)
  }

  scheduleKnownIds()
  scheduleTitleSweep()
}

/** One (owner, session id) pair the sweep will hide, plus the key it dedupes
 *  on when the same member session is seated in several rooms. */
interface RoomSessionEntry {
  dedupe: string
  group: string
  id: string
  key: string
  owner: RosterRow
}

function withLegacyLocalRoute(owner: Partial<RosterRow>, memberKey: string): RosterRow {
  const profile = String(owner.name || memberKey).trim() || memberKey

  if (
    memberKey.includes('::') ||
    owner.route?.connectionId ||
    owner.connectionId ||
    owner.remoteSource ||
    owner.sourceScoped
  ) {
    return { ...owner, name: profile }
  }

  return {
    ...owner,
    name: profile,
    route: {
      connectionId: 'local',
      mode: 'local',
      profile,
      targetProfile: String(owner.targetProfile || profile).trim() || profile
    }
  }
}

function hideKnownRoomSessions() {
  // `.filter(Boolean)` doesn't narrow away the nulls the map returns, so the
  // element type is restated here rather than at every read below.
  const roomEntries = Object.entries($groupChats.get()).flatMap(([group, room]) =>
    Object.entries(room?.sessions || {})
      .map(([key, id]) => {
        if (!id || id === true) {
          return null
        }

        const persisted = room?.sessionOwners?.[key]
        // Sessions are keyed per thread (`thread:<id>::<memberKey>`); the
        // owner lookup is a MEMBER question, so derive from the member half.
        const memberKey = groupSessionMemberKey(key)
        const derived = (room?.members || []).find((member: GroupMember) => groupMemberKey(member) === memberKey)

        // Bare keys are legacy local rooms: pin an explicit local route so a
        // sweep running while a remote gateway is active never queries or prunes
        // against the remote gateway. A source-qualified key without its
        // immutable owner is unsafe: never let it fall through ambient routing.
        const rawOwner =
          persisted ||
          derived ||
          (!memberKey.includes('::')
            ? {
                name: memberKey
              }
            : null)
        const owner = rawOwner ? withLegacyLocalRoute(rawOwner, memberKey) : null

        if (memberKey.includes('::')) {
          const route = owner?.route
          const sourceMarked = owner?.sourceScoped || owner?.remoteSource
          const routeKey = route?.connectionId && route?.profile ? `${route.connectionId}::${route.profile}` : ''

          if (!sourceMarked || !route?.targetProfile || routeKey !== memberKey) {
            return null
          }
        }

        return owner
          ? {
              owner,
              id,
              dedupe: `${key}\u0000${id}`,
              group,
              key
            }
          : null
      })
      .filter(Boolean)
  ) as RoomSessionEntry[]

  // The same member session can appear in several rooms (and legacy rooms can
  // share ids) — hide each (owner, id) pair exactly once.
  const rooms = [...new Map(roomEntries.map(entry => [entry.dedupe, entry])).values()]

  return Promise.all(
    rooms.map(entry =>
      hidePersistedBotSession(entry.owner, entry.id).catch(error => {
        if (isMissingPersistedSessionError(error)) {
          pruneMissingRoomSession(entry)
        }
      })
    )
  )
}

/** A 404 from the persisted-session endpoint is an authoritative absence.
 *  Other errors can be transient (or come from older Desktop hosts), so they
 *  intentionally leave the room reference intact for a later reconciliation. */
function isMissingPersistedSessionError(error: unknown) {
  const message = typeof error === 'string' ? error : (error as { message?: unknown })?.message

  return typeof message === 'string' && /\b404\b/.test(message) && /session not found/i.test(message)
}

/** Remove only the exact rejected room seat. A replacement written while the
 *  REST request was in flight must survive, and an unrelated transport error
 *  must not erase a session reference. */
function pruneMissingRoomSession({ group, id, key }: RoomSessionEntry) {
  if (!$groupChats.get()[group]) {
    return
  }

  updateGroupChat(group, room => {
    if (room.sessions?.[key] !== id) {
      return room
    }

    const sessions = { ...room.sessions }
    const sessionOwners = { ...room.sessionOwners }

    delete sessions[key]
    delete sessionOwners[key]

    return {
      ...room,
      sessionOwners,
      sessions
    }
  })
}

function explicitSweepRoute(bot: RosterRow, name: string): null | ProfileRoute {
  const connectionId = String(bot.route?.connectionId || bot.connectionId || '').trim()

  if (!connectionId) {
    return null
  }

  return {
    connectionId,
    mode: bot.route?.mode || (connectionId === 'local' ? 'local' : 'remote'),
    profile: String(bot.route?.profile || name).trim() || name,
    targetProfile: String(bot.route?.targetProfile || bot.targetProfile || name).trim() || name
  }
}

/** Resolve the owning gateway route for a background visibility sweep.
 *  Never falls back to the window's ambient connection when a roster row names
 *  a connectionId, carries remote/source-scoped flags with no connectionId
 *  (owner removed), or points at an unreachable / connect-on-demand source. */
function sweepBotRoute(bot: RosterRow): { route: null | ProfileRoute; skip: boolean } {
  const name = String(bot?.name || '').trim()

  if (
    !name ||
    bot.ghost ||
    bot.sourceMissing ||
    bot.unserved ||
    bot.sourceReachable === false ||
    Boolean(String(bot.sourceError || '').trim())
  ) {
    return { route: null, skip: true }
  }

  let route: null | ProfileRoute = null

  try {
    route = botConnectionRoute(bot)
  } catch {
    return { route: null, skip: true }
  }

  if (route) {
    return String(route.connectionId || '').trim() ? { route, skip: false } : { route: null, skip: true }
  }

  if (bot.remoteSource || bot.sourceScoped) {
    return { route: null, skip: true }
  }

  return { route: explicitSweepRoute(bot, name), skip: false }
}

/** Reconcile durable visibility through the source's primary REST backend.
 *  Never fall back to requestForBot: that compatibility path activates an
 *  absent profile backend, which is worse than deferring this best-effort sweep. */
function hidePersistedBotSession(
  bot: RosterRow,
  sessionId: string,
  profileOverride = '',
  resolvedRoute?: null | ProfileRoute
) {
  if (typeof host.setPersistedSessionHidden !== 'function') {
    return Promise.resolve()
  }

  let route: null | ProfileRoute

  if (resolvedRoute !== undefined) {
    route = resolvedRoute
  } else {
    const resolved = sweepBotRoute(bot)

    if (resolved.skip) {
      return Promise.resolve()
    }

    route = resolved.route
  }

  const fallback = String(bot?.name || '').trim() || 'default'
  const profile = profileOverride || backendTargetProfile(route, fallback)

  return Promise.resolve(
    host.setPersistedSessionHidden(route, {
      sessionId,
      profile,
      hidden: true
    })
  )
}

// Titles Bot Mode itself mints for its plumbing sessions. Bot-to-bot CLI
// handoffs (`hermes -p <bot> chat --in ~ -c "Bot Chat" --create-if-missing`)
// create sessions with EXACTLY these titles; the "Group: " prefix is the
// member-session title ensureGroupChatSession has
// used since group chats shipped. Exact/prefix matching is deliberate — a
// user's real conversation inside a bot profile keeps whatever title the
// user gave it and is never touched.
const BOT_MODE_SWEEP_TITLES = new Set(['Bot Chat', 'Agent Inbox'])
const BOT_MODE_SWEEP_MIN_AGE_SECONDS = 5 * 60

function isBotModeSweepTitle(title: null | string | undefined) {
  const t = String(title || '').trim()

  return BOT_MODE_SWEEP_TITLES.has(t) || t.startsWith('Group: ')
}

/** A persisted session row as the sweep reads it. Structural so both the REST
 *  list rows and a raw `session.list` payload satisfy it. */
interface SweepSessionRow {
  id: string
  /** Epoch seconds. */
  started_at?: number
  title?: null | string
}

function isBotModeSweepCandidate(row: SweepSessionRow | null | undefined, nowSeconds = Date.now() / 1000) {
  const startedAt = Number(row?.started_at)

  return (
    row &&
    row.id &&
    isBotModeSweepTitle(row.title) &&
    Number.isFinite(startedAt) &&
    startedAt > 0 &&
    nowSeconds - startedAt >= BOT_MODE_SWEEP_MIN_AGE_SECONDS
  )
}

/** `profiles.list` as Bot Mode reads it. */
interface ProfilesListResult {
  profiles?: RosterRow[]
}

async function fetchFallbackSweepRoster(
  swept: Set<string>,
  shouldStop: () => boolean
): Promise<{ connectionKey: null | string; roster: RosterRow[] } | null> {
  if (shouldStop()) {
    return null
  }

  const activeConnectionId = String(host.state.connectionId?.get?.() || '').trim()
  const activeProfile = String(host.state.gatewayProfile?.get?.() || 'default').trim() || 'default'
  const connKey = connectionFallbackKey(activeConnectionId || 'local')

  if (swept.has(connKey)) {
    return { connectionKey: null, roster: [] }
  }

  try {
    const activeBot = activeConnectionId
      ? {
          connectionId: activeConnectionId,
          name: activeProfile,
          route: {
            connectionId: activeConnectionId,
            mode: activeConnectionId === 'local' ? ('local' as const) : ('remote' as const),
            profile: activeProfile,
            targetProfile: activeProfile
          },
          sourceScoped: true
        }
      : { name: activeProfile }

    const res = (await requestForBot(activeBot, 'profiles.list', {})) as ProfilesListResult
    const raw = Array.isArray(res?.profiles) ? res.profiles : []
    const roster = activeConnectionId
      ? raw.map(bot => {
          const name = String(bot?.name || '').trim()

          if (!name || bot?.route?.connectionId || bot?.connectionId) {
            return bot
          }

          return {
            ...bot,
            connectionId: activeConnectionId,
            route: {
              connectionId: activeConnectionId,
              mode: activeConnectionId === 'local' ? ('local' as const) : ('remote' as const),
              profile: name,
              targetProfile: String(bot?.targetProfile || name).trim() || name
            },
            sourceScoped: true
          }
        })
      : raw

    return { connectionKey: connKey, roster }
  } catch {
    return null
  }
}

async function sweepSingleBotProfile(
  bot: RosterRow,
  swept: Set<string>,
  nowSeconds: number
): Promise<boolean> {
  const name = String(bot?.name || '').trim()

  if (!name) {
    return true
  }

  const resolved = sweepBotRoute(bot)

  if (resolved.skip) {
    return true
  }

  const route = resolved.route
  const profile = backendTargetProfile(route, name)
  const connectionId = String(route?.connectionId || 'local').trim() || 'local'
  const key = profileSweepKey(connectionId, profile)

  if (swept.has(key)) {
    return true
  }

  try {
    const res = await host.listPersistedSessions!(route, {
      profile,
      limit: PROFILE_SESSION_LIST_LIMIT
    })
    const rows = Array.isArray(res?.sessions) ? res.sessions : []
    let hasYoungCandidate = false

    for (const row of rows) {
      if (isBotModeSweepCandidate(row, nowSeconds)) {
        await hidePersistedBotSession(bot, row.id, profile, route)
      } else if (row?.id && isBotModeSweepTitle(row.title)) {
        const startedAt = Number(row.started_at)

        if (Number.isFinite(startedAt) && startedAt > 0 && nowSeconds - startedAt < BOT_MODE_SWEEP_MIN_AGE_SECONDS) {
          hasYoungCandidate = true
        }
      }
    }

    if (!hasYoungCandidate) {
      swept.add(key)
    }

    return !hasYoungCandidate
  } catch {
    /* older gateway / unreachable source — leave eligible for a later quiet window */
    return false
  }
}

/** Ownership-based title sweep across each bot profile, scoped to the current
 *  scheduler lifetime (cleared on gateway reconnect) and run sequentially while
 *  `shouldStop()` stays false. Returns `true` when it reached the end without
 *  being paused by a reply/switch/dispose. */
async function sweepBotProfileSessions(
  swept: Set<string>,
  shouldStop: () => boolean,
  nowSeconds = Date.now() / 1000
): Promise<boolean> {
  if (typeof host.listPersistedSessions !== 'function' || typeof host.setPersistedSessionHidden !== 'function') {
    return true
  }

  if (shouldStop()) {
    return false
  }

  const cached = $lastRoster.get()
  let roster: RosterRow[]
  let fallbackConnKey: null | string = null

  if (Array.isArray(cached) && cached.length) {
    roster = cached
  } else {
    const fallback = await fetchFallbackSweepRoster(swept, shouldStop)

    if (!fallback) {
      return !shouldStop()
    }

    roster = fallback.roster
    fallbackConnKey = fallback.connectionKey
  }

  let allSucceeded = true

  for (const bot of roster) {
    if (shouldStop()) {
      return false
    }

    const ok = await sweepSingleBotProfile(bot, swept, nowSeconds)

    if (!ok) {
      allSucceeded = false
    }
  }

  if (fallbackConnKey && allSucceeded && !shouldStop()) {
    swept.add(fallbackConnKey)
  }

  return true
}
