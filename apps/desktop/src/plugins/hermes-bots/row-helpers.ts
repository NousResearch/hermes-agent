/**
 * The row-level reads a roster row is assembled from: who sent the last
 * message, whether a bot counts as live, and whether its row owns the
 * highlight.
 *
 * Shared by the bot row, roster pane and open path rather than deriving
 * competing answers in each surface.
 */

import { atom, host, useValue } from '@hermes/plugin-sdk'

import { botActivitySession, botHandle, botRosterKey, isActiveRosterBot } from './data'
import { botUnreadConnection, botUnreadProfile } from './remote-roster'
import type { RosterActivityFilter, RosterRow } from './types'

// ── human-readable row helpers ───────────────────────────────────────────────

/** Bot-to-bot delivery prefix (see messagingProtocolSection): either the
 *  current "Message from 🤖 name (@handle):" form or the older
 *  "[Message from agent 'name']" shape. Captures the sender's handle. */
const A2A_RE = /^Message from (?:agent '([^']+)'|🤖\s*([^\s(@]+))/i

/** Strip the delivery prefix so a DM preview reads like a DM, not a log line. */
export const A2A_PREFIX_RE = /^Message from (?:agent '[^']+'|🤖[^:]+):\s*/i

/** Classify a roster preview: `{ fromBot: handle|null }`. A preview that
 *  starts with the delivery prefix is a bot-to-bot message — the receiving
 *  bot's row should show WHO sent it, not present it as the human's chat.
 *  `roster` + `connectionId` name the sender's row on the receiver's source,
 *  so its handle follows the roster (a real 'hermes' profile keeps @hermes). */
export function previewKind(
  preview: null | string | undefined,
  roster: readonly Partial<RosterRow>[] = [],
  connectionId?: string
): { fromBot: null | string } {
  const text = (preview || '').trim()

  if (!text) {
    return {
      fromBot: null
    }
  }

  const match = text.match(A2A_RE)

  if (match) {
    // The captured name is whatever the delivery prefix carried — a raw
    // profile name. Map it the way every other surface does so the primary
    // profile reads @hermes, never @default (#89484).
    const sender = (match[1] || match[2] || '').trim().toLowerCase()

    const row = roster.find(
      bot => bot?.name === sender && (!connectionId || String(bot?.connectionId || '') === connectionId)
    )

    return {
      fromBot: sender ? botHandle(sender, row) : null
    }
  }

  return {
    fromBot: null
  }
}

/** Roster liveness window: a bot whose last message landed within this many
 *  seconds is treated as "active now" (pulsing dot in its row). */
export const ACTIVE_WINDOW_S = 90
const RECENT_ACTIVITY_WINDOW_S = 7 * 24 * 60 * 60
export const BOT_ROSTER_SEARCH_THRESHOLD = 8

/** The stored session id this bot's canonical Bot Chat answers to — the
 *  compression-lineage tip the live-state atoms are keyed by, falling back to
 *  the durable registry id. THE id for anything core-keyed: the row's status
 *  dot reads it and the unread writes below key by it, so the two can never
 *  describe different conversations. Deliberately NOT botActivitySession —
 *  that may answer with `last_session`, a bare preview with no id belonging to
 *  another conversation entirely. */
export function botCanonicalSessionId(bot: null | RosterRow | undefined): null | string {
  return bot?.canonical_session?.resolved_id ?? bot?.canonical_session?.id ?? null
}

/** Which chat a bot's row speaks for and where its state is read from (the Bots row, the sidebar card). */
export function botChatPresentation(bot: RosterRow, available: boolean) {
  // A missing answer isn't an empty Bot Chat. Only a confirmed null should
  // show a draft, and a side session must never stand in for the remote chat.
  const unknown = bot.remoteSource && (bot.retained || !available || bot.canonical_session === undefined)
  const canonicalSessionId = botCanonicalSessionId(bot)
  const connectionId = botUnreadConnection(bot)
  const remoteStatus = unknown || bot.remoteTurn === 'unknown' ? 'idle' : bot.remoteTurn

  return {
    canonicalSessionId,
    ownerMarker:
      connectionId && bot.canonical_session?.id
        ? { connectionId, profile: botUnreadProfile(bot), id: bot.canonical_session.id }
        : undefined,
    previewSession: bot.canonical_session || (bot.remoteSource ? null : bot.last_session),
    remoteStatus: remoteStatus ?? (bot.remoteSource && canonicalSessionId ? ('idle' as const) : undefined)
  }
}

/** Match a bare or synthetic RosterRow (from Portal agent cards or Agent
 *  Settings) against the live roster and merge its canonical_session,
 *  last_session, and description while keeping the caller's explicit route
 *  fields intact. Single resolver home shared by SimplifiedBotChatRow and
 *  openRosterBot. */
export function listedRosterBot(bot: RosterRow, roster: readonly RosterRow[]): RosterRow | undefined {
  const key = botRosterKey(bot)
  const isLocal = !bot.connectionId || bot.connectionId === 'local'

  return (
    roster.find(row => botRosterKey(row) === key) ??
    (isLocal
      ? roster.find(
          row => (!row.connectionId || row.connectionId === 'local') && !row.remoteSource && row.name === bot.name
        )
      : undefined)
  )
}

/** `bot` with what the roster knows of it filled in. */
export function hydrateRosterBot(bot: RosterRow, roster: readonly RosterRow[]): RosterRow {
  const matched = listedRosterBot(bot, roster)

  if (!matched) {
    return bot
  }

  return {
    ...matched,
    ...bot,
    canonical_session: bot.canonical_session ?? matched.canonical_session,
    description: bot.description ?? matched.description,
    last_session: bot.last_session ?? matched.last_session
  }
}

/** Worker liveness window: kanban/tool workers heartbeat last_activity_at
 *  at least every 60s while running (agent/session_activity.py), so a
 *  worker whose stamp is older than this is finished or stalled. Wider
 *  than ACTIVE_WINDOW_S to bridge one missed heartbeat. */
const WORKER_ACTIVE_WINDOW_S = 150

/** True while this bot's freshest kanban/tool worker looks alive. Workers
 *  never surface in conversation lists, so without this a profile grinding
 *  through a 30-minute kanban task reads idle ("3 hr ago") the whole time
 *  (hermes-agent#90268). Older gateways omit worker_session — always false. */
export function workerActiveAt(bot: null | RosterRow | undefined, now = Date.now()): boolean {
  const ts = bot?.worker_session?.last_active || 0

  return Boolean(ts && now / 1000 - ts < WORKER_ACTIVE_WINDOW_S)
}

/** Older shells without the live-turn atom remain idle rather than reading socket state. */
const $idleTurn = atom(false)

export function useTurnBusy(): boolean {
  return useValue(host.state.busy || $idleTurn)
}

interface WorkingOwner {
  authoritative: boolean
  connectionId: string
  name: string
}

/** The busy atom follows tile focus, not the gateway socket or row selection. */
export function botWorkingMood(
  bot: RosterRow,
  owner: WorkingOwner | null,
  turnBusy: boolean,
  activeConnectionId = 'local',
  now = Date.now(),
  groupKeys?: ReadonlySet<string>
): 'idle' | 'think' | 'work' {
  if (groupKeys?.has(botRosterKey(bot))) {
    return 'think'
  }

  const botConnectionId = bot.connectionId || (bot.remoteSource ? '' : activeConnectionId)

  if (
    turnBusy &&
    owner?.authoritative &&
    owner.connectionId &&
    owner.name === bot.name &&
    owner.connectionId === botConnectionId
  ) {
    return 'think'
  }

  return workerActiveAt(bot, now) ? 'work' : 'idle'
}

/** Focused turns, recent messages and live workers, preserving roster order. */
export function activeBots(
  roster: null | RosterRow[] | undefined,
  owner: WorkingOwner | null,
  turnBusy: boolean,
  now = Date.now(),
  activeConnectionId = 'local',
  groupKeys?: ReadonlySet<string>
): RosterRow[] {
  return (roster || []).filter(bot => {
    const busyTurn = botWorkingMood(bot, owner, turnBusy, activeConnectionId, now, groupKeys) !== 'idle'
    const last = botActivitySession(bot)?.last_active || 0
    const inWindow = Boolean(last && now / 1000 - last < ACTIVE_WINDOW_S)

    return busyTurn || inWindow
  })
}

/** What the roster list wraps around a bot or group before filtering:
 *  `activity` is a millisecond stamp, `active` the live pulse. */
interface RosterActivityRow {
  active?: boolean
  activity?: number
}

export function rosterActivityMatches(
  row: null | RosterActivityRow | undefined,
  filter: null | RosterActivityFilter | undefined,
  now = Date.now()
): boolean {
  if (!filter || filter === 'all') {
    return true
  }

  if (filter === 'active') {
    return Boolean(row?.active)
  }

  const activity = Number(row?.activity || 0)
  const recent = Boolean(activity && now - activity <= RECENT_ACTIVITY_WINDOW_S * 1000)

  return filter === 'recent' ? recent : !recent
}

export function botRowOwnsWorkspace(
  bot: RosterRow,
  activeGroup: null | string,
  botChatFocused: boolean,
  focusedOwner: null | { authoritative: boolean; connectionId: string; name: string },
  selectedRosterKey: string
): boolean {
  if (activeGroup) {
    return false
  }

  if (!botChatFocused) {
    return selectedRosterKey === botRosterKey(bot)
  }

  return isActiveRosterBot(bot, focusedOwner)
}
