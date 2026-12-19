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
  haptic,
  host,
  markSessionUnreadFinished,
  setBotChatUnreadOwners
} from '@hermes/plugin-sdk'

import {
  $openBotChat,
  $pendingBotOpen,
  $selectedBot,
  lastToastedPreview,
  rosterWatermarks,
  saveSelectedRosterBot
} from './bot-state'
import { isStaleBotChatTile, notifyBotOpenFailure, openBotCanonicalChat, prepareBotSource } from './canonical-chat'
import type { BotChatOpenIntent } from './canonical-chat'
import { $botMeta, $lastRoster, botActivitySession, botRosterKey, botSelectionKey } from './data'
import { $groupChats, $groupChatWorkspace } from './group-chat'
import { openGroupChat } from './group-chat-view'
import { liveGroupChatNames } from './group-membership'
import { closeGroupChatMainTab, groupOpenOrigin } from './group-panes'
import { displayName } from './labels'
import {
  advanceRosterRevision,
  botUnreadConnection,
  botUnreadProfile,
  readThrough,
  unavailableSource
} from './remote-roster'
import { botRosterMeta, botWorkspaceOwnerKey, setBotsWorkspaceOwner } from './routing'
import { botCanonicalSessionId, hydrateRosterBot } from './row-helpers'
import { bumpBotOpenGeneration, getBotOpenGeneration, getPluginCtx } from './shared'
import type { CanonicalSession, RosterRow } from './types'

/** User pref: toast on every new bot activity. Default OFF — a busy roster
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
const readRevision = new Map<string, number>()

// A pre-open draft cannot erase a confirmed title lookup. Likewise, an
// older working poll cannot re-arm a turn we just watched finish.
function predatesRead(bot: RosterRow) {
  return bot.rosterRevision != null && bot.rosterRevision < (readRevision.get(botRosterKey(bot)) ?? 0)
}

async function observeLiveRead(bot: RosterRow, chat: CanonicalSession) {
  const key = botSelectionKey(bot)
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

  const owner = botRosterKey(bot)
  if (
    revision > (readRevision.get(owner) ?? 0) &&
    observed &&
    !observed.turn &&
    observed.tip === (chat.resolved_id || chat.id)
  ) {
    readRevision.set(owner, revision)
    observeCanonical(key, observed.chat)
  }
  if (flight.poll) {
    trackInboundActivity([flight.poll])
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
      const key = botRosterKey(bot)
      const chat = known.get(key)
      const connectionId = botUnreadConnection(bot)
      if (!chat?.id || !connectionId) {
        continue
      }

      const profile = botUnreadProfile(bot)
      const onRead = isActivitySessionFocused(bot, chat) ? () => void observeLiveRead(bot, chat) : undefined
      const onRotate = (tip: string) => {
        readRevision.set(key, advanceRosterRevision())
        known.set(key, { id: chat.id, resolved_id: tip })
        acknowledge()
      }
      owners.push({ connectionId, profile, alias: bot.name, id: chat.id, tip: chat.resolved_id, onRead, onRotate })
      if (onRead) {
        ackStoredSessionId(chat.id, profile, connectionId)
      }
    }
    setBotChatUnreadOwners(owners)
  }
  const stopOwner = host.state.focusedSessionOwner?.listen?.(acknowledge)
  const stopRoster = $lastRoster.subscribe(rows => {
    for (const bot of rows) {
      if (unavailableSource(bot) || predatesRead(bot)) {
        continue
      }

      const key = botRosterKey(bot)
      if (bot.canonical_session === null) {
        known.delete(key)
      } else if (bot.canonical_session?.id) {
        const { id, resolved_id } = bot.canonical_session
        known.set(key, { id, resolved_id })
      }
    }
    acknowledge()
  })
  const stopOpen = $openBotChat.listen(open => {
    if (open?.openedRegistryId) {
      readRevision.set(open.key, advanceRosterRevision())
      known.set(open.key, { id: open.openedRegistryId, resolved_id: open.openedSessionId })
      acknowledge()
    }
  })

  return () => {
    stopOwner?.()
    stopRoster()
    stopOpen()
    reading.clear()
    readRevision.clear()
    setBotChatUnreadOwners([])
  }
}

/** Session id for the exact conversation returned by `botActivitySession`:
 *  uses the lineage tip (`resolved_id`) when present, else `id`, and returns
 *  `null` when the advancing row carries no usable id (older gateway) rather
 *  than misattributing activity to an unchanged sibling chat. */
function activitySessionId(activity: ReturnType<typeof botActivitySession>): null | string {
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
  key: string,
  activity: ReturnType<typeof botActivitySession>,
  isCanonicalActivity: boolean
): boolean {
  return host.state.focusedStoredSessionId
    ? isActivitySessionFocused(bot, activity)
    : isCanonicalActivity && $selectedBot.get() === key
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
    rosterWatermarks.set(key, { ...previous, lastActive, canonical: chat === null ? null : before })

    return false
  }

  const count = chat?.message_count
  const priorCount = before?.tip === tip ? before.count : undefined
  if (priorCount != null && count != null) {
    rosterWatermarks.set(key, { lastActive, canonical: { tip, at, count: Math.max(priorCount, count) } })

    return count > priorCount
  }

  rosterWatermarks.set(key, { lastActive, canonical: { tip, at, count: count ?? priorCount } })

  // Only an explicit draft (null), a previous chat or a live edge is a
  // baseline. Side history alone doesn't make the first real answer new.
  return (before !== undefined && at > (before?.at ?? 0)) || previous?.pending === tip
}

function observePending(key: string, pending: string | undefined, sideAt = 0) {
  const prev = rosterWatermarks.get(key)
  rosterWatermarks.set(key, { ...prev, lastActive: Math.max(prev?.lastActive ?? 0, sideAt), pending })
}

// Discovery can finish after the active roster paints. Seed each owner on
// its first real answer, never from a missing field or a retained row.
function advancedActivity(bot: RosterRow, key: string) {
  if (bot.remoteSource && unavailableSource(bot)) {
    return null
  }

  const prev = rosterWatermarks.get(key)
  const sideAt = bot.last_session?.last_active || 0
  if (bot.remoteSource && (bot.canonical_session === undefined || bot.remoteTurn === 'unknown')) {
    if (sideAt) {
      observePending(key, prev?.pending, sideAt)
    }

    return null
  }

  // A prompt can advance last_active before its reply. Leave the edge for
  // the first finished poll, including a turn already running at discovery.
  if (bot.remoteTurn) {
    const chat = bot.canonical_session
    observePending(key, chat?.resolved_id || chat?.id, sideAt)

    return null
  }

  // The active source also tracks visible sessions. An inactive source
  // supplies only the Bot Chat's dot, even when a side chat is newer.
  const activity = bot.remoteSource ? bot.canonical_session : botActivitySession(bot)
  const ts = activity?.last_active || 0
  // Seed visible history even while inactive. Switching gateways isn't a new side message.
  const canonicalAdvanced = observeCanonical(key, bot.canonical_session, sideAt)
  const advanced = bot.remoteSource ? canonicalAdvanced : prev && ts > prev.lastActive

  if (!advanced) {
    lastToastedPreview.set(key, (activity?.preview || '').trim())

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
    const key = botSelectionKey(bot)
    const flight = reading.get(key)
    if (flight) {
      flight.poll = bot
      continue
    }

    const activity = advancedActivity(bot, key)

    if (!activity) {
      continue
    }

    const isCanonicalActivity = Boolean(bot.canonical_session) && activity === bot.canonical_session

    // Activity in the exact conversation on screen is already visible —
    // refresh the focused canonical Bot Chat in place and skip unread marking.
    // On modern hosts this requires an owner-qualified match so a colliding id
    // with a conflicting or ambiguous (null) focusedSessionOwner neither
    // suppresses unread nor refreshes the wrong profile into main.
    if (isActivityOnScreen(bot, key, activity, isCanonicalActivity)) {
      if (isCanonicalActivity) {
        refreshOpenBotChat(bot)
      }

      continue
    }

    // IDENTITY — the marker goes on the conversation whose activity moved.
    // `botActivitySession` answers with the FRESHER of the canonical Bot Chat
    // and the profile's newest visible session, while the roster row's dot
    // reads the canonical id (`botCanonicalSessionId`). Writing that canonical
    // marker for an advance in another session claims unread content the Bot
    // Chat does not have, and opening the Bot Chat then clears a dot for
    // content the user never read. The session that moved carries its own row
    // and its own marker.
    const advancedSessionId = activitySessionId(activity)

    if (advancedSessionId) {
      // Straight into core's unread store, keyed by the same id the matching
      // row's SessionStatusDot reads — a parallel map here would be a second
      // badge that drifts from the dot.
      const connection = isCanonicalActivity && botUnreadConnection(bot)
      if (connection) {
        // Compression can rotate the focused tip several times before the first read.
        markSessionUnreadFinished(bot.canonical_session?.id || advancedSessionId, botUnreadProfile(bot), connection)
      } else {
        markSessionUnreadFinished(advancedSessionId, botUnreadProfile(bot))
      }
    }

    // Roster-hidden bots stay quiet: the mark above accumulates silently
    // (unhiding reveals the dot) but a hidden bot never toasts.
    if (botRosterMeta(bot, $botMeta.get())?.hidden) {
      continue
    }

    // Toasts are opt-in: the unread mark is recorded above regardless, but the
    // per-message notification fires only when the user enabled it.
    const preview = (activity?.preview || '').trim()

    // Content-level dedup, tracked independently of the toast pref so the
    // memory stays accurate whether or not toasts are on: skip re-surfacing an
    // identical preview a busy bridge keeps re-pinging (last_active advances
    // but the visible content is unchanged). Unread marking above is unaffected.
    if (lastToastedPreview.get(key) === preview) {
      continue
    }

    lastToastedPreview.set(key, preview)

    if ($activityToasts.get()) {
      const meta = botRosterMeta(bot, $botMeta.get())
      const label = displayName(bot, meta)
      const inbound = /^Message from/i.test(preview)
      host.notify({
        kind: 'info',
        title: inbound ? `\uD83E\uDD16 New message for ${label}` : `${label} has new activity`,
        message: preview.slice(0, 140) || 'Open the chat to see it.'
      })
    }
  }
}

// session.list proves identity but carries no last_active. A reply can
// finish between polls, so sample before reopening the transcript.
async function openAndObserve(bot: RosterRow, generation: number, intent: BotChatOpenIntent | 'fronted') {
  const openingStillCurrent = () => generation === getBotOpenGeneration()
  const observed = await readThrough(bot)
  if (!openingStillCurrent()) {
    return null
  }

  const opened = await openBotCanonicalChat(
    bot,
    intent === 'fronted' ? { background: true, openingStillCurrent } : { intent, openingStillCurrent }
  )
  if (
    opened &&
    openingStillCurrent() &&
    observed &&
    (intent !== 'fronted' || isActivitySessionFocused(bot, observed.chat)) &&
    observed.tip === opened.openedId
  ) {
    const key = botSelectionKey(bot)
    if (observed.turn) {
      observePending(key, observed.tip)
    } else {
      observeCanonical(key, observed.chat)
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
  void refresh.catch(() => {
    /* the next click or reclaim event re-resolves it */
  })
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
    $openBotChat.set({ key, openedRegistryId: fronted.registryId, openedSessionId: fronted.storedSessionId })

    // Fronting is presentation-only: the pane keeps whatever transcript it
    // last painted, which can predate rows the bot wrote while the user was
    // elsewhere (another bot's turn, a cron delivery, a teammate's
    // message_agent). Force a registry open so forceResume re-pulls the
    // latest transcript instead of leaving a stale snapshot until the next
    // user turn (#99393 class; #95600 only covered the not-yet-open path).
    refreshOpenBotChat(bot, { allowWhileBusy: true })

    return true
  }

  // The click missed an already-open tab. Publish the target before the cold
  // backend start so the row can acknowledge it in this same turn (#120277).
  // Highlight, routing, drafts, and running turns are unchanged.
  $pendingBotOpen.set({ generation, key })

  try {
    // The click is the user's own open: a parked window machine (a Cloud primary waiting on its
    // Sign in again prompt) is redialed first, as Reconnect would.
    await host.prepareUserOpen(bot.connectionId ?? null)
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
    const opened = await openAndObserve(bot, generation, intent)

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
        key,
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
