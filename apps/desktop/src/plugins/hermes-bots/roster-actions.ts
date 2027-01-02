/**
 * The two roster actions that reach outside a component: the unread/toast
 * poll every roster refresh feeds, and the click path that fronts one exact
 * bot's canonical chat.
 *
 * They sit beside the surfaces rather than inside them — the bot row, the
 * roster pane and the plugin's own lifecycle all invoke them, and none of
 * them can own an action the others call without importing a sibling surface.
 */

import {
  ackStoredSessionId,
  atom,
  chatInView,
  DEFAULT_SESSION_HYDRATION_TIMEOUT_MS,
  haptic,
  host,
  listenChatInView,
  markSessionUnreadFinished,
  noteUnseenBotReply,
  setBotChatUnreadOwners,
  setHiddenChatReadRows,
  takeAnnouncedTurn,
  waitForBotChatReply
} from '@hermes/plugin-sdk'
import type { HiddenChatRead } from '@hermes/plugin-sdk'

import { $openBotChat, $pendingBotOpen, $selectedBot, lastToastedPreview, saveSelectedRosterBot } from './bot-state'
import { isStaleBotChatTile, notifyBotOpenFailure, openBotCanonicalChat, prepareBotSource } from './canonical-chat'
import type { BotChatOpenIntent, OpenWatch } from './canonical-chat'
import { $botMeta, $lastRoster, botActivitySession, botRosterKey, botSelectionKey } from './data'
import { $groupChats, $groupChatWorkspace } from './group-chat'
import { openGroupChat } from './group-chat-view'
import { liveGroupChatNames } from './group-membership'
import { closeGroupChatMainTab, groupOpenOrigin } from './group-panes'
import { displayName } from './labels'
import {
  $confirmedBotTurns,
  $lostBotFeeds,
  advanceRosterRevision,
  botUnreadConnection,
  botUnreadKey,
  botUnreadProfile,
  dropLiveClaims,
  noteConfirmedTurn,
  noteLiveFeed,
  readPolledChat,
  readThrough,
  rosterWatermarks,
  unavailableSource
} from './remote-roster'
import type { RosterWatermark } from './remote-roster'
import { botRosterMeta, botWorkspaceOwnerKey, setBotsWorkspaceOwner } from './routing'
import { botCanonicalSessionId, hydrateRosterBot } from './row-helpers'
import { bumpBotOpenGeneration, getBotOpenGeneration, getPluginCtx, ID } from './shared'
import type { CanonicalSession, RosterRow } from './types'

/** User pref: a toast on every new bot activity and, while Hermes is in the background, an OS
 *  notification for each new Bot Chat message. Default OFF — a busy roster
 *  (cron runs, bot-to-bot chatter) turns the toasts into a firehose, and the
 *  unread badge already carries the signal. Persisted via ctx.storage. */
export const $activityToasts = atom(false)

/** Flip the activity-toast pref and persist it. */
export function setActivityToasts(enabled: boolean) {
  $activityToasts.set(enabled)

  try {
    Promise.resolve(getPluginCtx()?.storage?.set?.('activity-toasts', enabled)).catch(() => undefined)
  } catch {
    /* storage unavailable — pref holds for this window only */
  }
}

/** Retire every distinct canonical session id under the bot's owning profile. */
function ackBotCanonicalIds(bot: RosterRow, ids: readonly (null | string | undefined)[]) {
  const profile = botUnreadProfile(bot)
  const connection = botUnreadConnection(bot)
  const seen = new Set<string>()

  for (const id of ids) {
    if (id && !seen.has(id)) {
      seen.add(id)
      if (connection) {
        ackStoredSessionId(id, profile, connection)
      }
      if (!bot.remoteSource) {
        ackStoredSessionId(id, profile)
      }
    }
  }
}

/** True when the session whose activity moved is already focused on screen
 *  under the same owning connection and profile (fails closed when the
 *  focused owner is absent or ambiguous). */
function isActivitySessionFocused(bot: RosterRow, activity: ReturnType<typeof botActivitySession>): boolean {
  const focused = String(host.state.focusedStoredSessionId?.get?.() || '')

  if (!focused || !activity) {
    return false
  }

  const idMatches =
    activity.id === focused ||
    ('resolved_id' in activity && Boolean(activity.resolved_id) && activity.resolved_id === focused)

  if (!idMatches) {
    return false
  }

  const focusedOwner = host.state.focusedSessionOwner?.get?.()
  const ownerProfile = String(focusedOwner?.profile || '').trim()
  const ownerConnectionId = String(focusedOwner?.connectionId || '').trim()

  if (!ownerProfile || !ownerConnectionId) {
    return false
  }

  const activeConnectionId = String(host.state.connectionId?.get?.() || 'local').trim() || 'local'
  const botConnectionId = String(
    bot.route?.connectionId || bot.connectionId || (bot.remoteSource ? '' : activeConnectionId)
  ).trim()

  if (!botConnectionId || ownerConnectionId !== botConnectionId) {
    return false
  }

  return ownerProfile === botUnreadProfile(bot) || ownerProfile === bot.name
}

// A live finish can be read and left before the roster sees idle. Order
// overlapping polls behind that one owner read, not behind a window timer.
const reading = new Map<string, { poll?: RosterRow }>()
const confirming = new Map<string, RosterWatermark>()
const readRevision = new Map<string, number>()
let connectionRevision = 0
// A roster idle can beat the matching socket idle. Once the roster has
// delivered that turn, a late socket edge must not undo an intervening read.
const liveTurns = new Map<string, { root: string; revision: number; polled: boolean }>()

// A pre-open draft cannot erase a confirmed title lookup. Likewise, an
// older working poll cannot re-arm a turn we just watched finish.
function predatesRead(bot: RosterRow) {
  const floor = Math.max(connectionRevision, readRevision.get(botUnreadKey(bot)) ?? 0)
  return bot.rosterRevision != null && bot.rosterRevision < floor
}

async function observeLiveRead(bot: RosterRow, chat: CanonicalSession) {
  const key = botUnreadKey(bot)
  const before = rosterWatermarks.get(key)
  const revision = advanceRosterRevision()
  const flight: { poll?: RosterRow } = {}
  reading.set(key, flight)
  const observed = await readThrough(bot)
  if (reading.get(key) !== flight) {
    return
  }

  reading.delete(key)
  if (rosterWatermarks.get(key) !== before) {
    return
  }

  const tip = chat.resolved_id || chat.id
  if (tip && revision > (readRevision.get(key) ?? 0) && !liveTurns.has(key)) {
    // The socket already confirmed this finish. If the snapshot timed out,
    // remember the read until idle, not a guessed new message count. Any
    // later working poll replaces this pending turn, even at the same time.
    if (observed === undefined) {
      readRevision.set(key, revision)
      const count = before?.pending?.tip === tip ? before.pending.count : undefined
      observePending(key, { tip, count, read: true })
    } else if (observed?.tip === tip && (!observed.turn || observed.turn === 'unknown')) {
      readRevision.set(key, revision)
      observeCanonical(key, observed.chat)
    }
  }
  if (flight.poll) {
    trackInboundActivity([flight.poll])
  }
}

// The last backend read state applied per bot, with the revision of the page that
// carried it. Each new state is applied once, and never from a page issued before
// the one already applied or before this window's last live turn edge, so an
// out-of-date page can neither clear a dot lit since nor light one read since.
const backendReads = new Map<string, { revision: number; state: string }>()
const turnEdges = new Map<string, number>()

function predatesBackendRead(bot: RosterRow, key = botUnreadKey(bot)) {
  const floor = Math.max(backendReads.get(key)?.revision ?? 0, turnEdges.get(key) ?? 0)

  return bot.rosterRevision != null && bot.rosterRevision < floor
}

/** The gateway already counts this page's Bot Chat as read: its watermark covers the newest message. */
function readOnBackend(bot: RosterRow, chat = bot.canonical_session) {
  return chat?.unread === false && (chat.last_read_at ?? 0) > 0 && !predatesBackendRead(bot)
}

/** The focused chat's transcript is in front of the user (core's rule); legacy hosts have no such signal. */
const focusedChatInView = () => !host.state.focusedStoredSessionId || chatInView(host.state.focusedStoredSessionId.get())

/** Backend read state is shared by every device. A new read that covers the tip
 *  retires this window's dot (read elsewhere); a new unread lights it unless the
 *  chat is in view (a reply landed while this device was away, or behind a page).
 *  Older gateways send no watermark and are left to the activity poll. Returns
 *  false for a page too old to apply. */
function reconcileBackendRead(bot: RosterRow, chat: CanonicalSession): boolean {
  const key = botUnreadKey(bot)
  if (!chat.id || predatesBackendRead(bot, key)) {
    return false
  }

  const seen = backendReads.get(key)
  const state = JSON.stringify([chat.resolved_id || chat.id, chat.last_read_at, chat.unread === true, chat.message_count])
  backendReads.set(key, { revision: bot.rosterRevision ?? seen?.revision ?? 0, state })
  if (seen?.state === state) {
    return true
  }

  if (chat.unread === true) {
    if (!(isActivityOnScreen(bot, chat, true) && focusedChatInView())) {
      // Keyed like the activity poll's mark (notifyActivity), so one ack clears both.
      const connection = botUnreadConnection(bot)
      if (connection) {
        markSessionUnreadFinished(chat.id, botUnreadProfile(bot), connection)
      } else {
        markSessionUnreadFinished(chat.resolved_id || chat.id, botUnreadProfile(bot))
      }
      // No live turn edge saw this reply (reload, app closed), so ask for it here.
      noteReply(bot, chat)
    }
  } else if ((chat.last_read_at ?? 0) > 0) {
    ackBotCanonicalIds(bot, [chat.id, chat.resolved_id])
  }

  return true
}

/** The Bot Chat as core's open-chat read sees it, so opening it here (or a reply landing while it
 *  shows) moves the watermark the other devices read. Older gateways send none and are skipped. */
function hiddenChatRead(bot: RosterRow, chat: CanonicalSession): HiddenChatRead | undefined {
  if (!chat.id || chat.last_read_at === undefined) {
    return undefined
  }

  const id = chat.resolved_id || chat.id

  return {
    id,
    otherIds: [chat.id, ...(chat.earlier_ids ?? [])].filter(other => other !== id),
    profile: botUnreadProfile(bot),
    connectionId: botUnreadConnection(bot),
    unread: chat.unread === true,
    lastReadAt: chat.last_read_at,
    messageCount: chat.message_count ?? 0
  }
}

/** A tab can focus the resolved tip without a roster click. Retire the
 * stable root marker only when both the session and its owner match. */
export function bindRosterReads() {
  // Live events can precede the first hydrated roster after creation. Keep
  // the confirmed identity across missing metadata, never for navigation.
  const known = new Map<string, CanonicalSession>()
  const acknowledge = () => {
    const owners = []
    for (const bot of $lastRoster.get()) {
      const key = botUnreadKey(bot)
      const chat = known.get(key)
      const connectionId = botUnreadConnection(bot)
      if (!chat?.id || !connectionId) {
        continue
      }

      const profile = botUnreadProfile(bot)
      // Seen only while its transcript is in front of the user, as core's reads require.
      const focused = isActivitySessionFocused(bot, chat) && focusedChatInView()
      const onRead = () => void observeLiveRead(bot, chat)
      const root = chat.id
      const onStart = () => {
        if (rosterWatermarks.get(key)?.pending?.read) {
          observePending(key, undefined)
        }
        noteLiveFeed(key)
        const revision = advanceRosterRevision()
        liveTurns.set(key, { root, revision, polled: false })
        turnEdges.set(key, revision)
      }
      const consumePolledFinish = () => {
        const turn = liveTurns.get(key)
        liveTurns.delete(key)
        noteConfirmedTurn(key)
        turnEdges.set(key, advanceRosterRevision())

        return turn?.root === root && turn.polled
      }
      const onRotate = (tip: string) => {
        readRevision.set(key, advanceRosterRevision())
        known.set(key, { id: chat.id, resolved_id: tip })
        acknowledge()
      }
      owners.push({
        connectionId,
        profile,
        alias: bot.name,
        id: root,
        tip: chat.resolved_id,
        focused,
        onStart,
        consumePolledFinish,
        onRead,
        onRotate
      })
      if (focused) {
        ackStoredSessionId(chat.id, profile, connectionId)
      }
    }
    setBotChatUnreadOwners(owners)
  }
  // Switching query keys can replay a cached draft. It may paint while the
  // new request runs, but it can't erase a newer chat identity or read.
  const stopConnection = host.state.connectionId.listen(() => {
    connectionRevision = advanceRosterRevision()
  })
  // Losing the machine, not moving to another agent or machine: those swap the gateway this state is read from.
  const gatewayInFront = () => `${host.state.connectionId.get()}::${host.state.gatewayProfile?.get?.()}`
  let served = gatewayInFront()
  const noteServed = () => void (served = gatewayInFront())
  const stopServed = [host.state.connectionId.listen(noteServed), host.state.gatewayProfile?.listen?.(noteServed)]
  const stopGateway = host.state.gateway?.listen?.((_state, before) => {
    if (served === gatewayInFront() && before === 'open') {
      confirming.clear()
      dropLiveClaims($lastRoster.get())
    }
    noteServed()
  })
  const stopOwner = host.state.focusedSessionOwner?.listen?.(acknowledge)
  // Covering the chat or leaving the window changes what counts as seen, between roster pages too.
  const stopView = listenChatInView(acknowledge)
  // The last read state published per bot. A page too old to apply, or a source
  // that did not answer, keeps it, so the chat's read can still be recorded.
  const published = new Map<string, HiddenChatRead>()
  const stopRoster = $lastRoster.subscribe(rows => {
    const listed = new Set<string>()
    for (const bot of rows) {
      const key = botUnreadKey(bot)
      listed.add(key)
      if (unavailableSource(bot) || predatesRead(bot)) {
        continue
      }

      if (bot.canonical_session === null) {
        known.delete(key)
        liveTurns.delete(key)
        backendReads.delete(key)
        turnEdges.delete(key)
        published.delete(key)
      } else if (bot.canonical_session?.id) {
        const { id, resolved_id } = bot.canonical_session
        known.set(key, { id, resolved_id })
        if (reconcileBackendRead(bot, bot.canonical_session)) {
          const read = hiddenChatRead(bot, bot.canonical_session)
          if (read) {
            published.set(key, read)
          } else {
            published.delete(key)
          }
        }
      }
    }
    for (const key of published.keys()) {
      if (!listed.has(key)) {
        published.delete(key)
      }
    }
    setHiddenChatReadRows(ID, [...published.values()])
    acknowledge()
  })
  const stopOpen = $openBotChat.listen(open => {
    if (open?.openedRegistryId) {
      const key = open.unreadKey ?? open.key
      readRevision.set(key, advanceRosterRevision())
      known.set(key, { id: open.openedRegistryId, resolved_id: open.openedSessionId })
      acknowledge()
    }
  })

  return () => {
    stopConnection()
    connectionRevision = 0
    stopServed.forEach(stop => stop?.())
    stopGateway?.()
    stopOwner?.()
    stopView()
    stopRoster()
    stopOpen()
    reading.clear()
    confirming.clear()
    liveTurns.clear()
    readRevision.clear()
    backendReads.clear()
    turnEdges.clear()
    $confirmedBotTurns.set({})
    $lostBotFeeds.set({})
    setBotChatUnreadOwners([])
    setHiddenChatReadRows(ID, [])
  }
}

/** Session id for the exact conversation returned by `botActivitySession`:
 *  uses the lineage tip (`resolved_id`) when present, else `id`, and returns
 *  `null` when the advancing row carries no usable id (older gateway) rather
 *  than misattributing activity to an unchanged sibling chat. */
function activitySessionId(activity: ReturnType<typeof botActivitySession> | undefined): null | string {
  if (!activity) {
    return null
  }

  return ('resolved_id' in activity && activity.resolved_id) || activity.id || null
}

/** Whether the advancing activity belongs to the conversation already focused
 *  on screen. Modern hosts require an owner-qualified session match so a side
 *  chat or another profile's colliding id never suppresses unread or triggers
 *  a background refresh; legacy hosts without `focusedStoredSessionId` fall
 *  back to `$selectedBot`. */
function isActivityOnScreen(
  bot: RosterRow,
  activity: ReturnType<typeof botActivitySession>,
  isCanonicalActivity: boolean
): boolean {
  return host.state.focusedStoredSessionId
    ? isActivitySessionFocused(bot, activity)
    : isCanonicalActivity && $selectedBot.get() === botSelectionKey(bot)
}

// After a failed read-through, allow for one prompt and answer (or the
// answer to a sampled prompt). Prefer a notice to swallowing a larger
// jump, e.g. tool rows. Without counts we only have the next idle edge.
function reconcilesRead(previous: RosterWatermark | undefined, tip: string, count?: number) {
  const pending = previous?.pending
  if (!pending?.read || pending.tip !== tip) {
    return false
  }

  const prior = previous?.canonical
  const baseline = prior === null ? 0 : prior?.count
  if (count == null || baseline == null || (prior && prior.tip !== tip)) {
    return true
  }

  return count <= Math.max(baseline + 2, (pending.count ?? 0) + 1)
}

// The gateway throttles last_active. A read during a stream and the final
// reply (or several complete turns) can all carry the same heartbeat.
function observeCanonical(key: string, chat: CanonicalSession | null | undefined, activityAt = 0): boolean {
  const previous = rosterWatermarks.get(key)
  const before = previous?.canonical
  const at = chat?.last_active || 0
  const tip = chat?.resolved_id || chat?.id
  const lastActive = Math.max(previous?.lastActive ?? 0, activityAt, at)

  if (!tip || at < (before?.at ?? 0)) {
    rosterWatermarks.set(key, chat === null ? { lastActive, canonical: null } : { ...previous, lastActive })

    return false
  }

  const count = chat?.message_count
  const priorCount = before?.tip === tip ? before.count : undefined
  if (priorCount != null && count != null) {
    rosterWatermarks.set(key, { lastActive, canonical: { tip, at, count: Math.max(priorCount, count) } })

    return count > priorCount && !reconcilesRead(previous, tip, count)
  }

  rosterWatermarks.set(key, { lastActive, canonical: { tip, at, count: count ?? priorCount } })

  // Only an explicit draft (null), a previous chat or a live edge is a
  // baseline. Side history alone doesn't make the first real answer new.
  const advanced = (before !== undefined && at > (before?.at ?? 0)) || previous?.pending?.tip === tip

  return advanced && !reconcilesRead(previous, tip, count)
}

function observePending(key: string, pending: RosterWatermark['pending'], lastActive = 0) {
  const prev = rosterWatermarks.get(key)
  const refreshing = pending === prev?.pending ? prev?.refreshing : undefined
  rosterWatermarks.set(key, { ...prev, lastActive: Math.max(prev?.lastActive ?? 0, lastActive), pending, refreshing })
}

function recordPolledFinish(bot: RosterRow) {
  const turn = liveTurns.get(botUnreadKey(bot))
  if (
    turn &&
    turn.root === bot.canonical_session?.id &&
    (bot.rosterRevision == null || bot.rosterRevision >= turn.revision)
  ) {
    turn.polled = true
  }
}

// Discovery can finish after the active roster paints. Seed each owner on
// its first real answer, never from a missing field or a retained row.
function advancedActivity(bot: RosterRow, key: string) {
  if (bot.remoteSource && unavailableSource(bot)) {
    return null
  }

  const prev = rosterWatermarks.get(key)
  const sideAt = bot.last_session?.last_active || 0
  const chat = bot.canonical_session
  const tip = chat?.resolved_id || chat?.id
  const lastActive = Math.max(sideAt, chat?.last_active || 0)
  if (bot.remoteSource && (chat === undefined || bot.remoteTurn === 'unknown')) {
    if (lastActive) {
      observePending(key, prev?.pending, lastActive)
    }

    return null
  }

  // A prompt can advance last_active before its reply. Leave the edge for
  // the first finished poll, including a turn already running at discovery.
  if (bot.remoteTurn) {
    observePending(key, tip ? { tip, count: chat?.message_count } : undefined, lastActive)

    return null
  }

  // The active source also tracks visible sessions. An inactive source
  // supplies only the Bot Chat's dot, even when a side chat is newer.
  return finishedActivity(bot, key, lastActive, prev)
}

// Only a confirmed draft starts at zero. First discovery of an existing
// conversation or a different compression tip has no count baseline.
function countAdvanced(before: RosterWatermark | undefined, tip: string, count?: number) {
  const prior = before?.canonical
  const baseline = prior === null ? 0 : prior?.tip === tip ? prior.count : undefined

  return baseline != null && count != null && count > baseline
}

// Idle proves a reply finished, not that the user saw it. Keep the count
// deliverable on leaving until the focused transcript covers this sample.
function deferFocusedRefresh(bot: RosterRow, chat: CanonicalSession, before?: RosterWatermark, finished = true) {
  const tip = chat.resolved_id || chat.id
  if (!before || !bot.route || !tip || !countAdvanced(before, tip, chat.message_count)) {
    return false
  }
  if (reconcilesRead(before, tip, chat.message_count) || !isActivitySessionFocused(bot, chat)) {
    return false
  }

  // Selected is not seen: Hermes itself may be in the background.
  if (finished) {
    announceBotChat(bot, chat)
  }

  // Defer only the Bot Chat. A newer side chat in the same remote
  // snapshot must not be announced again when the gateway activates.
  before.lastActive = Math.max(before.lastActive, bot.last_session?.last_active || 0)
  void refreshObservedChat(bot, chat, before)
  advanceRosterRevision()

  return true
}

// The activity counter includes deactivated prompts and model-only rows.
// Only the display count can be compared with a painted transcript.
function waitForPaint(bot: RosterRow, chat: CanonicalSession, focused: () => boolean) {
  const id = chat.resolved_id || chat.id
  const count = chat.live_message_count ?? chat.message_count
  if (!id || !count) {
    return false
  }

  const owner = { connectionId: botUnreadConnection(bot), profile: botUnreadProfile(bot), id }
  return waitForBotChatReply(owner, count, focused, DEFAULT_SESSION_HYDRATION_TIMEOUT_MS)
}

async function refreshObservedChat(bot: RosterRow, chat: CanonicalSession, before: RosterWatermark) {
  const key = botUnreadKey(bot)
  const tip = chat.resolved_id || chat.id
  const count = chat.message_count
  if (!tip || !count || (before.refreshing?.tip === tip && before.refreshing.count === count)) {
    return
  }

  const turn = liveTurns.get(key)
  const generation = getBotOpenGeneration()
  const refresh = refreshOpenBotChat(bot)
  if (!refresh) {
    return
  }

  const sample = { tip, count }
  before.refreshing = sample
  const focused = () => generation === getBotOpenGeneration() && isActivitySessionFocused(bot, chat)
  const painted = await waitForPaint(bot, chat, focused)
  const opened = painted && (await refresh)
  // A newer count, read or working edge supersedes this attempt. On a
  // timeout leave the same count eligible for the next regular refresh.
  const current = rosterWatermarks.get(key)
  if (current?.refreshing !== sample) {
    return
  }

  current.refreshing = undefined
  if (
    opened &&
    opened.openedId === tip &&
    opened.registryId === chat.id &&
    !reading.has(key) &&
    liveTurns.get(key) === turn &&
    !predatesRead(bot) &&
    focused()
  ) {
    observeCanonical(key, chat)
    recordPolledFinish(bot)
  }
}

// An active profiles.list has no turn status. Confirm ambiguous advances on
// the owner, off the paint path. A read, live finish or newer poll wins.
async function confirmActiveTurn(bot: RosterRow, key: string, chat: CanonicalSession, tip: string) {
  const turn = liveTurns.get(key)
  if (!bot.route || unavailableSource(bot) || (turn && (bot.rosterRevision ?? Infinity) < turn.revision)) {
    return
  }

  const before = rosterWatermarks.get(key)!
  confirming.set(key, before)
  const { canonical_session: latest, remoteTurn } = await readPolledChat(bot, bot.route, chat, true)
  if (confirming.get(key) !== before) {
    return
  }

  confirming.delete(key)
  if (rosterWatermarks.get(key) !== before || liveTurns.get(key) !== turn || reading.has(key) || predatesRead(bot)) {
    noteConfirmedTurn(key)

    return
  }

  noteConfirmedTurn(key, remoteTurn)

  if (remoteTurn && remoteTurn !== 'unknown') {
    // The final message may already be present while the owner still
    // reports working. Retry on a regular refresh even if nothing changed.
    observePending(key, { tip, count: latest.message_count })
    advanceRosterRevision()
  } else if (deferFocusedRefresh(bot, latest, before, remoteTurn !== 'unknown')) {
    return
  } else if (remoteTurn === 'unknown') {
    advanceRosterRevision()
  } else if (observeCanonical(key, latest)) {
    recordPolledFinish(bot)
    notifyActivity({ ...bot, canonical_session: latest }, key, latest)
    noteReply(bot, latest)
  }
}

function deferCanonicalTurn(bot: RosterRow, key: string, lastActive: number, prev: RosterWatermark | undefined) {
  const chat = bot.canonical_session
  const tip = chat?.resolved_id || chat?.id
  if (!chat || !tip) {
    return false
  }

  if (bot.remoteSource) {
    return deferFocusedRefresh(bot, chat, prev)
  }

  const turn = liveTurns.get(key)
  const live = turn && turn.root === chat.id && !turn.polled
  const prompt = prev?.pending?.tip === tip ? prev.pending : undefined
  if (!live && !prompt && !countAdvanced(prev, tip, chat.message_count)) {
    return false
  }

  // A legacy host without a keyed route can't confirm a pending prompt.
  if (!bot.route) {
    return Boolean(prompt && (prompt.count == null || chat.message_count == null || chat.message_count <= prompt.count))
  }

  observePending(key, prompt, lastActive)
  void confirmActiveTurn(bot, key, chat, tip)

  return true
}

function finishedActivity(bot: RosterRow, key: string, lastActive: number, prev: RosterWatermark | undefined) {
  const chat = bot.canonical_session
  const activity = bot.remoteSource ? chat : botActivitySession(bot)
  const visibleAdvance = !bot.remoteSource && prev && (activity?.last_active || 0) > prev.lastActive
  const pending = prev?.pending
  if (deferCanonicalTurn(bot, key, lastActive, prev)) {
    return visibleAdvance && activity !== chat ? activity : null
  }

  const canonicalAdvanced = observeCanonical(key, chat, lastActive)
  if (canonicalAdvanced && (bot.remoteSource || pending)) {
    recordPolledFinish(bot)
    if (visibleAdvance && activity && activity !== chat) {
      notifyActivity(bot, key, activity)
    }

    return chat
  }
  if (!visibleAdvance || (pending?.read && activity === chat && pending.tip === activitySessionId(activity))) {
    lastToastedPreview.set(key, (activity?.preview || '').trim())
    if (chat) {
      lastAnnounced.set(key, botChatMessage(chat))
    }

    return null
  }

  return activity
}

/** The canonical Bot Chat is hidden from the ordinary session list, and a
 *  delivery from another machine never touches this window's live turn edge.
 *  Polling is the only unread signal for that conversation. */
export function trackInboundActivity(roster: RosterRow[]) {
  for (const bot of roster) {
    if (predatesRead(bot)) {
      continue
    }
    const key = botUnreadKey(bot)
    // A retained or unreachable row supersedes the check, not the watermark.
    confirming.delete(key)
    const flight = reading.get(key)
    if (flight) {
      flight.poll = bot
      continue
    }

    const activity = advancedActivity(bot, key)

    // Nothing left to ask its gateway about: no turn is running there.
    if (!confirming.has(key)) {
      noteConfirmedTurn(key)
    }

    if (activity) {
      notifyActivity(bot, key, activity)
      // Another machine's row carries its turn: none here means it is over.
      if (bot.remoteSource && activity === bot.canonical_session) {
        noteReply(bot, activity)
      }
    }
  }
}

/** Which message a Bot Chat ends on. The time is no identity: it moves without a new message, and several
 *  replies can share one. A gateway too old to count messages leaves only the preview. */
function botChatMessage(chat: CanonicalSession): string {
  return `${chat.resolved_id || chat.id}:${chat.message_count ?? (chat.preview || '').trim()}`
}

/** The message each Bot Chat ended on when it was last announced, or first seen. */
const lastAnnounced = new Map<string, string>()

function activityCopy(label: string, preview: string) {
  const inbound = /^Message from/i.test(preview)

  return {
    message: preview.slice(0, 140) || 'Open the chat to see it.',
    title: inbound ? `\uD83E\uDD16 New message for ${label}` : `${label} has new activity`
  }
}

/** The OS notification for a finished Bot Chat message (the host shows it only while Hermes is in the
 *  background), once, and not after the finished turn already sent its own. */
function announceBotChat(bot: RosterRow, chat: CanonicalSession) {
  const key = botUnreadKey(bot)
  const message = botChatMessage(chat)
  const repeated = lastAnnounced.get(key) === message
  lastAnnounced.set(key, message)
  const meta = botRosterMeta(bot, $botMeta.get())
  if (repeated || takeAnnouncedTurn([chat.id, chat.resolved_id]) || meta?.hidden || !$activityToasts.get()) {
    return
  }

  // Read on another device already: not news.
  if (readOnBackend(bot, chat)) {
    return
  }

  const copy = activityCopy(displayName(bot, meta), (chat.preview || '').trim())
  getPluginCtx()?.os?.notify({
    title: copy.title,
    body: copy.message,
    tag: `${key}:${message}`,
    onActivate: () => void openRosterBot(bot)
  })
}

/** The turn is over on its gateway. Whether it left a reply is in the chat itself. */
function noteReply(bot: RosterRow, chat: CanonicalSession) {
  const connectionId = botUnreadConnection(bot)
  const tip = chat.resolved_id || chat.id
  if (connectionId && chat.id && tip) {
    void noteUnseenBotReply({ connectionId, profile: botUnreadProfile(bot), id: tip }, chat.id)
  }
}

function notifyActivity(bot: RosterRow, key: string, activity: NonNullable<ReturnType<typeof botActivitySession>>) {
  const canonical = activity === bot.canonical_session
  if (canonical && bot.canonical_session) {
    announceBotChat(bot, bot.canonical_session)
  }

  if (isActivityOnScreen(bot, activity, canonical)) {
    if (canonical) {
      void refreshOpenBotChat(bot)
    }

    // Focused behind a page or in a window left alone is not seen: the dot stays for it.
    if (!canonical || focusedChatInView()) {
      return
    }
  }

  // Read on another device before this page: the activity is not new to the user.
  if (canonical && readOnBackend(bot)) {
    return
  }

  // Compression rotates Bot Chat's tip. Use the root for its dot, but never
  // attribute an advance in a visible side session to that hidden chat.
  const id = activitySessionId(activity)
  if (id) {
    const connection = canonical && botUnreadConnection(bot)
    if (connection) {
      markSessionUnreadFinished(activity.id || id, botUnreadProfile(bot), connection)
    } else {
      markSessionUnreadFinished(id, botUnreadProfile(bot))
    }
  }

  // Hidden bots accumulate silently. Deduplicate toasts, not unread marks.
  const preview = (activity.preview || '').trim()
  const meta = botRosterMeta(bot, $botMeta.get())
  if (meta?.hidden || lastToastedPreview.get(key) === preview) {
    return
  }

  lastToastedPreview.set(key, preview)
  if ($activityToasts.get()) {
    host.notify({ kind: 'info', ...activityCopy(displayName(bot, meta), preview) })
  }
}

// Fronting a warm tile doesn't wait for hydration. Don't consume a
// reply between polls just because the old runtime was still usable.
async function frontedReplyVisible(bot: RosterRow, chat: CanonicalSession, openingStillCurrent: () => boolean) {
  const key = botUnreadKey(bot)
  const before = rosterWatermarks.get(key)
  const focused = () => openingStillCurrent() && isActivitySessionFocused(bot, chat)
  const painted = await waitForPaint(bot, chat, focused)
  return painted && focused() && rosterWatermarks.get(key) === before
}

// session.list proves identity but carries no last_active. A reply can
// finish between polls, so sample before reopening the transcript.
async function openAndObserve(
  bot: RosterRow,
  generation: number,
  intent: BotChatOpenIntent | 'fronted',
  watch?: OpenWatch
) {
  const openingStillCurrent = () => generation === getBotOpenGeneration()
  const key = botUnreadKey(bot)
  const turn = liveTurns.get(key)
  const observed = await readThrough(bot, Boolean(turn && !turn.polled))
  if (!openingStillCurrent()) {
    return null
  }

  const opened = await openBotCanonicalChat(
    bot,
    intent === 'fronted' ? { background: true, openingStillCurrent } : { intent, openingStillCurrent, watch }
  )
  if (
    opened &&
    openingStillCurrent() &&
    observed &&
    observed.turn !== 'unknown' &&
    (intent !== 'fronted' || isActivitySessionFocused(bot, observed.chat)) &&
    observed.tip === opened.openedId
  ) {
    if (observed.turn) {
      observePending(key, { tip: observed.tip })
    } else {
      if (intent === 'fronted' && observed.chat.message_count) {
        const visible = await frontedReplyVisible(bot, observed.chat, openingStillCurrent)
        if (!visible || liveTurns.get(key) !== turn) {
          return opened
        }
      }
      observeCanonical(key, observed.chat)
      if (turn && turn === liveTurns.get(key) && turn.root === opened.registryId) {
        turn.polled = true
      }
    }
  }

  return opened
}

/** The open Bot Chat's canonical session moved on the gateway (a cron
 *  `bot-chat:` delivery, a teammate's `message_agent`, a group round, a CLI
 *  turn) — none of those arrive on this window's live stream, so the pane
 *  kept painting a stale transcript until an app restart (#99393). Re-run the
 *  same registry open the row click uses: it fronts the chat in place and
 *  forceResume re-pulls the transcript. Only while that chat is the FOCUSED
 *  session — a group room or another tab owning the center must not be
 *  yanked away by background activity — and never mid-turn, when the
 *  activity is the turn itself, already streaming.
 *
 *  BACKGROUND wake: passed through as `background` so the refresh runs
 *  refreshInPlace and never navigates — this fires on roster activity,
 *  not a user gesture, so whatever route is showing stays showing (issue
 *  121874). */
function refreshOpenBotChat(bot: RosterRow, { allowWhileBusy = false }: { allowWhileBusy?: boolean } = {}) {
  const canonicalIds = [bot.canonical_session?.id, bot.canonical_session?.resolved_id].filter(Boolean).map(String)
  const focused = String(host.state.focusedStoredSessionId?.get?.() || '')

  if (!focused || !canonicalIds.includes(focused) || (!allowWhileBusy && host.state.busy.get())) {
    return
  }

  // Only a user open can read through a newer snapshot. An automatic
  // refresh may be a no-op if another tab takes focus during the request.
  const generation = getBotOpenGeneration()
  const refresh = allowWhileBusy
    ? openAndObserve(bot, generation, 'fronted')
    : openBotCanonicalChat(bot, { background: true, openingStillCurrent: () => generation === getBotOpenGeneration() })
  return refresh.catch(() => null)
}

/** Release the pending-open mark, but only for the flight that set it: a
 *  superseded flight settling late must not clear its successor's mark. */
function settlePendingBotOpen(generation: number) {
  if ($pendingBotOpen.get()?.generation === generation) {
    $pendingBotOpen.set(null)
  }
}

/** Front the bot's canonical Bot Chat when it is ALREADY open as a tab —
 *  presentation only, no registry round-trip. Returns the fronted stored id,
 *  or null when the chat is not on screen (or this shell cannot tell) and the
 *  caller must resolve the registry.
 *
 *  Only the canonical chat qualifies: a tile whose stored id is the roster's
 *  server-resolved `canonical_session` (registry row or its lineage tip). An
 *  earlier version fronted whatever bots-workspace tab the user last had
 *  active — a `+` side thread persisted in Local Storage across restarts and
 *  won every click forever while the row kept previewing the Bot Chat, so
 *  sidebar and center described two different conversations ("[Bots] -
 *  Sessions is not in sync again"). Side tabs stay open; they never answer a
 *  click aimed at the bot. Canonical-titled tiles at a foreign id are stale
 *  (hermes-agent#90102) and are discarded. Without `canonical_session` (older
 *  gateway) nothing can be verified, so nothing is fronted. */
function focusExistingBotTab(bot: RosterRow): null | { registryId: string; storedSessionId: string } {
  if (typeof host.focusOpenWorkspaceSession !== 'function') {
    return null
  }

  const canonical = bot?.canonical_session
  const canonicalIds = [canonical?.id, canonical?.resolved_id].filter(Boolean).map(String)

  if (canonicalIds.length === 0) {
    return null
  }

  try {
    const focused = host.focusOpenWorkspaceSession(
      botWorkspaceOwnerKey(bot),
      isStaleBotChatTile(canonicalIds),
      canonicalIds
    )

    return typeof focused === 'string' && focused
      ? { registryId: String(canonical!.id), storedSessionId: focused }
      : null
  } catch {
    return null
  }
}

/** Select one exact roster owner and open its canonical Bot Chat — the same
 *  session the row previews. Resolution always goes through the owner
 *  profile's "Bot Chat" title registry: an already-open canonical tab is
 *  fronted (focusExistingBotTab), otherwise openBotCanonicalChat resolves and
 *  opens it in place; side tabs the user opened with `+` stay open beside it. A click never fronts a side tab: an
 *  earlier "return to the last open tab" shortcut left the center on a `+`
 *  thread (persisted in Local Storage across restarts) while the row kept
 *  previewing the Bot Chat — sidebar and center described two different
 *  conversations ("[Bots] - Sessions is not in sync again"). The workspace
 *  remembers only this transient opened-view observation; it never stores or
 *  resolves a canonical-chat id. */
export interface OpenRosterBotOptions {
  /** `tab`: open the Bot Chat as a stacked tab beside the current chat
   *  (⌘/⌃-click, "Open in new tab") instead of loading it into main. An
   *  already-open Bot Chat is fronted either way. */
  intent?: BotChatOpenIntent
  /** The name the clicked row shows (the redesign's agent rows read the profile name). A failure
   *  toast names the agent with it and says why in its body, so it never names another agent. */
  label?: string
}

export async function openRosterBot(
  inputBot: RosterRow,
  { intent = 'in-place', label }: OpenRosterBotOptions = {}
): Promise<boolean> {
  const bot = inputBot.canonical_session ? inputBot : hydrateRosterBot(inputBot, $lastRoster.get())
  const generation = bumpBotOpenGeneration()
  const key = botRosterKey(bot)
  const unreadKey = botUnreadKey(bot)
  const claim = key === unreadKey ? { key } : { key, unreadKey }
  const meta = botRosterMeta(bot, $botMeta.get())
  // Keep the currently visible group as a fallback until this explicit action
  // has actually fronted a new owner; a failed open must not steal the center
  // from a group the user was reading.
  const previousGroup = $groupChatWorkspace.get()

  const previousGroupRef = previousGroup
    ? {
        group: previousGroup,
        roomId: String($groupChats.get()[previousGroup]?.roomId || '')
      }
    : null

  haptic('tap')
  saveSelectedRosterBot(bot)
  setBotsWorkspaceOwner(botWorkspaceOwnerKey(bot), bot)
  const dismissedGroup = dismissGroupChatForBotOpen()

  if (!dismissedGroup) {
    $groupChatWorkspace.set(null)
  }

  const restorePreviousGroup = () => {
    if (!previousGroupRef || $groupChatWorkspace.get()) {
      return
    }

    const restoreRef = dismissedGroup || previousGroupRef
    const rooms = $groupChats.get()

    const currentGroup = restoreRef.roomId
      ? Object.keys(rooms).find(
          name => !rooms[name]?.tombstone && String(rooms[name]?.roomId || '') === restoreRef.roomId
        )
      : liveGroupChatNames().includes(restoreRef.group)
        ? restoreRef.group
        : null

    if (!currentGroup) {
      return
    }

    openGroupChat(currentGroup, groupOpenOrigin(currentGroup))
  }

  const fronted = focusExistingBotTab(bot)

  if (fronted) {
    // The canonical chat is on screen: no source activation, no registry
    // round-trip. Retire every known canonical identity under the bot's owning
    // profile only once fronting succeeds, and record both identities so the
    // reclaim listener and roster-activity refresh treat it like a registry open.
    ackBotCanonicalIds(bot, [
      fronted.registryId,
      fronted.storedSessionId,
      botCanonicalSessionId(bot),
      bot.canonical_session?.id,
      bot.canonical_session?.resolved_id
    ])
    $openBotChat.set({ ...claim, openedRegistryId: fronted.registryId, openedSessionId: fronted.storedSessionId })

    // Fronting is presentation-only: the pane keeps whatever transcript it
    // last painted, which can predate rows the bot wrote while the user was
    // elsewhere (another bot's turn, a cron delivery, a teammate's
    // message_agent). Force a registry open so forceResume re-pulls the
    // latest transcript instead of leaving a stale snapshot until the next
    // user turn (#99393 class; #95600 only covered the not-yet-open path).
    void refreshOpenBotChat(bot, { allowWhileBusy: true })

    return true
  }

  // The click missed an already-open tab. Publish the target before the cold
  // backend start so the row can acknowledge it in this same turn (#120277).
  // Highlight, routing, drafts, and running turns are unchanged.
  $pendingBotOpen.set({ generation, key })
  let watch: OpenWatch

  try {
    // The click is the user's own open: a parked window machine (a Cloud primary waiting on its
    // Sign in again prompt) is redialed first, as Reconnect would.
    watch = await host.prepareUserOpen(bot.connectionId ?? null)
    // Activation selects this row's source only. Canonical identity is resolved
    // after that by the owner profile's "Bot Chat" title registry.
    await prepareBotSource(bot)
  } catch (error) {
    if (generation === getBotOpenGeneration()) {
      $openBotChat.set(null)
      restorePreviousGroup()
      notifyBotOpenFailure(error, bot, 'reach', label ? { botName: label, explain: true } : undefined)
    }

    settlePendingBotOpen(generation)

    return false
  }

  if (generation !== getBotOpenGeneration()) {
    settlePendingBotOpen(generation)

    return false
  }

  try {
    const opened = await openAndObserve(bot, generation, intent, watch)

    if (generation !== getBotOpenGeneration()) {
      settlePendingBotOpen(generation)

      return false
    }

    if (opened) {
      // Retire both the durable registry id and the compression-lineage tip under
      // the bot's owning profile once the chat actually opened — a failed or
      // superseded open leaves the unread indicator intact.
      ackBotCanonicalIds(bot, [
        opened.registryId,
        opened.openedId,
        botCanonicalSessionId(bot),
        bot.canonical_session?.id,
        bot.canonical_session?.resolved_id
      ])

      // This is not an identity preference: opening already completed through
      // the name registry. Keep only enough ephemeral state to release the
      // claim if another tab later claims the center. Track BOTH identities —
      // session focus reports the compression-lineage tip (openedId), not the
      // durable registry row, and matching focus against the registry id
      // alone released this claim on the first click of every compressed
      // Bot Chat.
      $openBotChat.set({
        ...claim,
        openedRegistryId: opened.registryId,
        openedSessionId: opened.openedId
      })
      settlePendingBotOpen(generation)

      return true
    }

    // A current click always lands on Bot Chat: openBotCanonicalChat finds it
    // or creates it as the canonical row. Never fall through to a generic new
    // chat — that opened an unrelated draft beside the real one (#130980).
    throw new Error(`Could not confirm ${bot.name}'s Bot Chat registry — not opening another chat`)
  } catch (error) {
    if (generation === getBotOpenGeneration()) {
      $openBotChat.set(null)
      restorePreviousGroup()
      notifyBotOpenFailure(error, bot, 'open', { botName: label || displayName(bot, meta), explain: Boolean(label) })
    }

    settlePendingBotOpen(generation)

    return false
  }
}

/** Bot-open handoff: capture the selected group and retire its registered
 * main tab (or clear the in-panel selection) before async source prep /
 * canonical open. */
function dismissGroupChatForBotOpen(): null | { group: string; roomId: string } {
  const group = $groupChatWorkspace.get()

  if (!group) {
    return null
  }

  const roomId = String($groupChats.get()[group]?.roomId || '')
  closeGroupChatMainTab(group)

  return {
    group,
    roomId
  }
}
