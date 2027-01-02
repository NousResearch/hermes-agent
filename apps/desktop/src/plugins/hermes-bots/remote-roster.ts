import { atom, host } from '@hermes/plugin-sdk'

import type { CanonicalSession, ProfileRoute, RosterRow } from './types'

// The active gateway confirms turns after publishing the row. Use the same
// per-owner observations on both sides of a switch, never for navigation.
export interface RosterWatermark {
  lastActive: number
  canonical?: { tip: string; at: number; count?: number } | null
  pending?: { tip: string; count?: number; read?: boolean }
  refreshing?: { tip: string; count: number }
}

export const rosterWatermarks = new Map<string, RosterWatermark>()

/** The turn running in a Bot Chat of the window's own machine, by `botUnreadKey`, as its gateway confirmed it
 *  after the chat moved. No live event of a chat nobody opened reaches this window. */
export const $confirmedBotTurns = atom<Readonly<Record<string, 'needs-input' | 'working'>>>({})

export function noteConfirmedTurn(key: string, turn?: RosterRow['remoteTurn']) {
  const turns = $confirmedBotTurns.get()
  const running = turn === 'needs-input' || turn === 'working' ? turn : undefined

  if (turns[key] !== running) {
    const { [key]: _ended, ...others } = turns
    $confirmedBotTurns.set(running ? { ...others, [key]: running } : others)
  }
}

/** Bot Chats, by `botUnreadKey`, whose machine this window lost: what the live feed last said of them may have
 *  ended since. Each counts again from its next turn; a confirmed turn counts at once. */
export const $lostBotFeeds = atom<Readonly<Record<string, true>>>({})

/** The window's own machine is gone: nothing says its chats still work, run or wait. */
export function dropLiveClaims(rows: readonly RosterRow[]) {
  $confirmedBotTurns.set({})
  $lostBotFeeds.set(Object.fromEntries(rows.filter(row => !row.remoteSource).map(row => [botUnreadKey(row), true])))
}

export function noteLiveFeed(key: string) {
  const { [key]: lost, ...others } = $lostBotFeeds.get()

  if (lost) {
    $lostBotFeeds.set(others)
  }
}

interface RemoteRosterSnapshot {
  install_id?: string
  profiles?: RosterRow[]
}

interface LiveSessions {
  sessions?: { id?: string; session_key?: string; status?: string }[]
}

// The SDK's RPC timeout starts AFTER a dial. Bound the optional read too, so
// a stuck dial cannot park the whole roster (and all future polls) behind it.
const READ_BUDGET_MS = 2000

// Capture this at profiles.list dispatch. Only local edges and unresolved
// turns need a new revision: identical idle polls must still share rows.
export let rosterRevision = 0

export function advanceRosterRevision() {
  return ++rosterRevision
}

async function readRemote<T>(route: ProfileRoute, method: string, params: Record<string, unknown>) {
  let timer: ReturnType<typeof setTimeout> | undefined

  try {
    return await Promise.race([
      host.requestProfile<T>(route, method, params, READ_BUDGET_MS),
      new Promise<null>(resolve => {
        timer = setTimeout(() => resolve(null), READ_BUDGET_MS)
      })
    ])
  } catch {
    return null
  } finally {
    clearTimeout(timer)
  }
}

export function unavailableSource(row: RosterRow) {
  return row.retained || row.sourceError || row.sourceReachable === false
}

/** A remote row whose machine is answering right now. Shared with the avatar
 *  pull: the publisher must not hand it rows whose source would only refuse
 *  the dial. */
export function readyRemote(row: RosterRow) {
  return row.remoteSource && row.sourceScoped && row.sourceReachable === true && !unavailableSource(row)
}

// Reuse the inventory socket. A host-scoped gateway can answer for a sibling
// by profile; a legacy peer may lack the method or know only its own sessions.
async function readTurn(route: ProfileRoute, profile: string, chat: CanonicalSession): Promise<RosterRow['remoteTurn']> {
  const live = await readRemote<LiveSessions>(route, 'session.active_list', { profile })
  if (!Array.isArray(live?.sessions)) {
    return 'unknown'
  }

  // active_list reports the logical owner across resets. Older peers can
  // report its current segment instead. Both ids come from profiles.list's
  // receipt-backed lookup; only the segment owns the transcript count.
  const find = (id?: string) => id ? live.sessions?.find(session => (session?.session_key || session?.id) === id) : undefined
  const owner = find(chat.id)
  const entry = !owner || owner.status === 'idle' ? find(chat.resolved_id) : owner

  if (!entry || entry.status === 'idle') {
    return undefined
  }

  if (entry.status === 'waiting') {
    return 'needs-input'
  }

  return entry.status === 'working' || entry.status === 'starting' ? 'working' : 'unknown'
}

export function botUnreadProfile(bot: RosterRow): string {
  return bot.route?.targetProfile || bot.targetProfile || bot.name
}

export function botUnreadConnection(bot: RosterRow) {
  return bot.route?.connectionId || bot.connectionId || undefined
}

// A configured alias becomes the backend profile when its gateway is
// active. Only navigation follows the alias; the conversation stays put.
export function botUnreadKey(bot: RosterRow) {
  return `${botUnreadConnection(bot) || 'legacy'}::${botUnreadProfile(bot)}`
}

function ownerProfile(row: RosterRow, snapshot: RemoteRosterSnapshot | null | undefined) {
  if (
    !Array.isArray(snapshot?.profiles) ||
    (row.installId && snapshot.install_id && row.installId !== snapshot.install_id)
  ) {
    return undefined
  }

  return snapshot.profiles.find(profile => profile?.name === botUnreadProfile(row))
}

/** Sample the owning gateway at the read edge, not at the next poll:
 * a later reply is not part of what the user saw. */
export async function readThrough(bot: RosterRow, checkLiveTurn = false) {
  if (!bot.route || (bot.remoteSource ? !readyRemote(bot) : unavailableSource(bot))) {
    return null
  }

  const snapshot = await readRemote<RemoteRosterSnapshot>(bot.route, 'profiles.list', {})
  // A transport failure tells us nothing about a live read. A successful
  // snapshot that no longer identifies this chat must invalidate it.
  if (!snapshot) {
    return undefined
  }
  const chat = ownerProfile(bot, snapshot)?.canonical_session
  const tip = chat?.resolved_id || chat?.id
  if (!chat || !tip) {
    return null
  }

  // If the socket still reports working, verify which side of its finish
  // the click sampled before retiring that edge.
  if (checkLiveTurn) {
    const { canonical_session, remoteTurn } = await readPolledChat(bot, bot.route, chat, true)

    return { chat: canonical_session, tip, turn: remoteTurn }
  }

  // Older peers may only expose a timestamp. A click on a still-running
  // prompt must leave its pending completion for the first idle poll.
  const turn = chat.message_count == null ? await readTurn(bot.route, botUnreadProfile(bot), chat) : undefined

  return { chat, tip, turn }
}

// profiles.list can still contain just the prompt when active_list reports
// idle. Before delivering a changed count, sample it on the idle side of the
// edge. If it moved, check that we haven't caught the next turn in flight.
export async function readPolledChat(row: RosterRow, route: ProfileRoute, chat: CanonicalSession, reconcile: boolean) {
  const tip = chat.resolved_id || chat.id
  const profile = botUnreadProfile(row)
  const turn = tip ? await readTurn(route, profile, chat) : 'unknown'
  if (!tip || turn || !reconcile || chat.message_count == null) {
    return { canonical_session: chat, remoteTurn: turn }
  }

  const snapshot = await readRemote<RemoteRosterSnapshot>(route, 'profiles.list', {})
  const latest = ownerProfile(row, snapshot)?.canonical_session
  if (
    !latest ||
    (latest.resolved_id || latest.id) !== tip ||
    latest.message_count == null ||
    latest.message_count < chat.message_count
  ) {
    return { canonical_session: chat, remoteTurn: 'unknown' as const }
  }

  const remoteTurn = latest.message_count > chat.message_count ? await readTurn(route, profile, latest) : undefined

  return { canonical_session: latest, remoteTurn }
}

function remoteProfileMetadata(remote: RosterRow): Partial<RosterRow> {
  const metadata: Partial<RosterRow> = {}

  if (typeof remote.display_name === 'string') {
    if (remote.display_name_from_machine === true) {
      metadata.display_name = undefined
      metadata.display_name_from_machine = true
    } else {
      metadata.display_name = remote.display_name.trim()
      metadata.display_name_from_machine = false
    }
  } else if (typeof remote.display_name_from_machine === 'boolean') {
    metadata.display_name_from_machine = remote.display_name_from_machine

    if (remote.display_name_from_machine) {
      metadata.display_name = undefined
    }
  }

  if (typeof remote.description === 'string') {
    metadata.description = remote.description.trim()
  }

  if (typeof remote.has_avatar === 'boolean') {
    metadata.has_avatar = remote.has_avatar
  }

  return { ...metadata, ...remotePluginMetadata(remote) }
}

/** The plugin records `profiles.list` carries for a row, and the Bot Mode title they imply. */
function remotePluginMetadata(remote: RosterRow): Partial<RosterRow> {
  const metadata: Partial<RosterRow> = {}

  const hasUiMeta = Boolean(remote.ui_meta && typeof remote.ui_meta === 'object' && !Array.isArray(remote.ui_meta))
  const hasUiMetaRevisions = Boolean(
    remote.ui_meta_revisions && typeof remote.ui_meta_revisions === 'object' && !Array.isArray(remote.ui_meta_revisions)
  )

  if (hasUiMeta) {
    metadata.ui_meta = remote.ui_meta
  }

  if (hasUiMetaRevisions) {
    metadata.ui_meta_revisions = remote.ui_meta_revisions

    // Revisions with no `ui_meta` mean every record was deleted: an empty object replaces the
    // copy the inventory read earlier. An older gateway sends neither and keeps that copy.
    if (!hasUiMeta) {
      metadata.ui_meta = {}
    }
  }

  // Authoritative `profiles.list` carries Bot Mode's title inside ui_meta['hermes-bots'];
  // sync or clear the thin-row `title` fallback from `/api/profiles` so a remote rename or
  // title clear cannot leave a stale `row.title` behind.
  if (hasUiMeta || hasUiMetaRevisions) {
    const botMeta = hasUiMeta ? remote.ui_meta?.['hermes-bots'] : undefined
    metadata.title =
      botMeta && typeof botMeta === 'object' && typeof botMeta.title === 'string' ? botMeta.title.trim() : ''
  } else if (typeof remote.title === 'string') {
    metadata.title = remote.title.trim()
  }

  return metadata
}

/** Share the initial roster read across profiles. Keep the union's
 * identity and routing; merge session summaries and profile metadata from the remote owner. */
export async function hydrateRemoteRoster(rows: RosterRow[], checkOwner: () => void): Promise<RosterRow[]> {
  const routes = new Map<string, ProfileRoute>()

  for (const row of rows) {
    const route = row.route

    if (readyRemote(row) && route && (!routes.has(route.connectionId) || route.targetProfile === 'default')) {
      routes.set(route.connectionId, route)
    }
  }

  const revision = rosterRevision
  const snapshots = new Map(
    [...routes].map(([id, route]) => [id, readRemote<RemoteRosterSnapshot>(route, 'profiles.list', {})])
  )

  return Promise.all(
    rows.map(async row => {
      if (!readyRemote(row) || !row.route) {
        return row
      }

      const route = routes.get(row.route.connectionId)
      const snapshot = await snapshots.get(row.route.connectionId)
      checkOwner()

      const remote = ownerProfile(row, snapshot)

      if (!route || !remote) {
        return row
      }

      // null means explicitly empty; older gateways may omit the field altogether.
      const { canonical_session, last_session, worker_session } = remote
      const metadata = remoteProfileMetadata(remote)

      const prior = rosterWatermarks.get(botUnreadKey(row))
      const changed =
        prior &&
        (prior.pending ||
          prior.canonical?.tip !== (canonical_session?.resolved_id || canonical_session?.id) ||
          prior.canonical?.count !== canonical_session?.message_count)
      const observed = canonical_session
        ? await readPolledChat(row, route, canonical_session, Boolean(changed))
        : { canonical_session, remoteTurn: undefined }

      return { ...row, ...metadata, ...observed, last_session, worker_session, rosterRevision: revision }
    })
  )
}
