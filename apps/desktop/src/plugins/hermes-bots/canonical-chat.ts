/**
 * The canonical Bot Chat: one bot, one forever-chat, resolved by exact title.
 *
 * Read the Bot Mode section of the repo root AGENTS.md before touching any of
 * this — the identity contract below is settled and has been regressed
 * repeatedly. The click-path orchestration that drives these lives in
 * plugin.tsx, which owns the workspace and group state a bot open competes
 * with.
 */

import * as sdk from '@hermes/plugin-sdk'
import { host } from '@hermes/plugin-sdk'
import type { SessionListRow } from '@hermes/plugin-sdk'

import { $botMeta, botMetaKey, botOwner, persistBotMetaSnapshot } from './data'
import { botsText } from './i18n'
import { reconcileTitle } from './labels'
import { backendTargetProfile, botConnectionRoute, botRosterMeta, botWorkspaceOwnerKey, requestForBot } from './routing'
import type { RpcErrorLike } from './routing'
import { getPluginCtx } from './shared'
import type { BotMeta, CanonicalSession, RosterRow } from './types'

// ── canonical bot chat ───────────────────────────────────────────────────────
// Each bot has ONE forever chat, identified by NAME, never by pointer: the
// session titled exactly "Bot Chat" on that bot's profile. The core
// UNIQUE(title) index makes (profile, "Bot Chat") an exact registry, so every
// open consults that registry directly — there is nothing to verify, re-pin,
// grandfather, or recover. Stored-id pins (ui_meta['hermes-bots'].chat) were
// the previous identity and are REMOVED: every lost-chat incident traced to a
// dangled or stolen pointer that later guards then welded in. Legacy
// ui_meta.chat keys are simply ignored.

/** Upper bound for per-profile session.list scans (hide sweep, canonical-chat
 *  adoption, stored-session lookups). */
export const PROFILE_SESSION_LIST_LIMIT = 200

/** The one canonical title. (profile, CANONICAL_CHAT_TITLE) IS the bot's
 *  forever-chat identity — see the header above. Exported for the roster
 *  click path's tile-staleness probe (hermes-agent#90102), which must
 *  recognize canonical-titled tabs without restating the literal. */
export const CANONICAL_CHAT_TITLE = 'Bot Chat'

/** A `session.list` row as the registry lookup reads it. CanonicalSession
 *  models the roster's `canonical_session` field, which carries no
 *  `message_count` — the listing row does. `readonly` because the count is
 *  read through an aliased guard, which TS only narrows for immutable
 *  properties. */
interface CanonicalChatRow extends CanonicalSession {
  readonly message_count?: SessionListRow['message_count']
  /** Absent on older gateways, which only report the denormalized total. */
  readonly live_message_count?: SessionListRow['live_message_count']
}

/** A Bot Chat tile left on an old compression segment: titled as the canonical
 *  chat but keyed to none of the lineage ids the owner currently resolves to. */
export const isStaleBotChatTile =
  (canonicalIds: readonly string[]) => (tile: { storedSessionId: string; workspaceTabTitle?: string }) =>
    tile.workspaceTabTitle === CANONICAL_CHAT_TITLE && !canonicalIds.includes(String(tile.storedSessionId))

/** Should the open wait for a painted transcript? The paintable row count
 *  decides when the gateway reports it; the denormalized total is the only
 *  fallback older gateways offer, and no count at all means the row is
 *  guesswork anyway — wait, so an empty paint still surfaces as an error
 *  instead of a silent blank chat. */
export function resolveExpectHistory(
  summary: null | undefined | Pick<SessionListRow, 'live_message_count' | 'message_count'>
): boolean {
  if (typeof summary?.live_message_count === 'number' && Number.isFinite(summary.live_message_count)) {
    return summary.live_message_count > 0
  }

  if (typeof summary?.message_count === 'number' && Number.isFinite(summary.message_count)) {
    return summary.message_count > 0
  }

  return true
}

/** Every stored id that names this bot's forever-chat: the durable registry
 *  row, the compression-lineage tip, and the ids it was stored under before. */
export function canonicalChatIds(bot: null | RosterRow | undefined): string[] {
  const canonical = bot?.canonical_session

  return [
    ...new Set([canonical?.id, canonical?.resolved_id, ...(canonical?.earlier_ids ?? [])].filter(Boolean).map(String))
  ]
}

/** Is the chat on screen the given bot's forever-chat?
 *
 *  Identity comes off the roster's `canonical_session`, resolved server-side
 *  by title, and matches ANY id the chat goes by — a compacted Bot Chat is on
 *  screen under its tip id while the registry still names it by the root, and
 *  a tab opened before an older version split the chat names an earlier one.
 *
 *  Takes the STORED id. The runtime id belongs to a different id space and
 *  matches neither, which is how the `/new` guard that calls this went dead. */
export function isCanonicalChatOnScreen(
  bot: null | RosterRow | undefined,
  storedSessionId: null | string | undefined
): boolean {
  return Boolean(storedSessionId) && canonicalChatIds(bot).includes(String(storedSessionId))
}

interface OpenStoredBotChatOptions {
  /** Background re-resume: thread refreshInPlace to host.openSession so the
   *  refresh never navigates (issue 121874). Await the transcript refresh
   *  only for explicit opens — a background wake resolves once the resume
   *  is requested, never blocking on a cold backend. */
  background?: boolean
  /** `tab`: open BESIDE the current chat as a stacked tab instead of loading
   *  into main. The default `in-place` spends main, so a second Bot Chat
   *  always replaced the first; ⌘-click / "Open in new tab" on a bot row
   *  pass `tab` so two Bot Chats can stay open side by side. */
  intent?: BotChatOpenIntent
  watch?: OpenWatch
}

export type OpenWatch = Awaited<ReturnType<typeof host.prepareUserOpen>>
export type BotChatOpenIntent = 'in-place' | 'tab'

async function openStoredBotChat(
  owner: RosterRow | string,
  storedId: string,
  summary: CanonicalChatRow,
  { background = false, intent = 'in-place', watch }: OpenStoredBotChatOptions = {}
): Promise<string> {
  if (!storedId || typeof host.openSession !== 'function') {
    throw new Error('This Hermes Desktop version cannot open stored sessions')
  }

  const { bot, name, route } = botOwner(owner)
  const ownerKey = botWorkspaceOwnerKey(bot)
  // Paintable rows decide the wait, not the denormalized total: a chat whose rows
  // are all folded (orphaned compaction marks, a full rewind) paints nothing, and
  // demanding its history wedges the open for the whole hydration budget before
  // failing closed. Older gateways report only the total — keep trusting it there.
  const expectHistory = resolveExpectHistory(summary)

  // Current SDKs export the Bot-specific budget. The fallback preserves
  // compatibility with older hosts and isolated plugin test harnesses.
  const hydrationTimeoutMs =
    typeof sdk !== 'undefined' && Number.isFinite(sdk.BOT_CHAT_SESSION_HYDRATION_TIMEOUT_MS)
      ? sdk.BOT_CHAT_SESSION_HYDRATION_TIMEOUT_MS
      : 60_000

  // A profile backend that just woke up can lose the hydration-timeout race
  // even though the session is fine (hermes-agent#89617) — clicking Retry
  // succeeds because the backend is warm by then. retryHydrationTimeoutOnce
  // asks the SDK layer to retry that same wait internally, BEFORE it arms the
  // core stranded-session overlay: a plugin-side retry can't do this because
  // only host.openSession sees the resume-exhausted latch that overlay reads.
  //
  // forceResume: an explicit bot switch must never trust a cached transcript.
  // The SDK's surface-health check passes whenever ANY non-empty transcript is
  // painted, including a stale snapshot the session-states cache kept from the
  // previous time this bot was open — which left the pane showing old messages
  // until an app restart (hermes-agent#93604). A resume is cheap and
  // idempotent, so on this explicit user navigation we always request one.
  //
  // Compression rotates the tip while tiles stay keyed by segment, and hidden
  // Bot Chats never reach the sidebar listing the lineage guard reads, so the
  // old-segment tile is discarded here or it survives beside the tip
  // (hermes-agent#120810). Same owner-scoped probe the roster click runs, but
  // discard-only (`[]` fronts nothing): a background refresh must never take
  // the tab strip (#121874), and the openSession below fronts explicit opens.
  const canonicalIds = [...new Set([summary?.id, storedId].filter(Boolean).map(String))]
  host.focusOpenWorkspaceSession?.(ownerKey, isStaleBotChatTile(canonicalIds), [])

  await host.openSession(storedId, {
    ...(route
      ? {
          route
        }
      : {}),
    profile: name,
    // Default to the same in-place behavior as a session row. Explicit tab
    // opens preserve main; either intent fronts an already-open session first.
    intent,
    awaitHydration: !background,
    expectHistory,
    forceResume: true,
    hydrationTimeoutMs,
    keepAllProfilesScope: true,
    ...(background ? { refreshInPlace: true } : {}),
    workspaceMode: 'bots',
    workspaceOwnerKey: ownerKey,
    retryHydrationTimeoutOnce: true,
    tabTitle: CANONICAL_CHAT_TITLE,
    watch
  })

  return storedId
}

/** True when a session summary IS the canonical registry row. root_title is
 *  the durable lineage-root title reported by exact-lookup gateways; plain
 *  title covers windowed listings. */
function isCanonicalBotChatHistory(history: CanonicalChatRow) {
  const rootTitle = String(history?.root_title || '').trim()
  const title = String(history?.title || '').trim()

  return rootTitle === CANONICAL_CHAT_TITLE || (!rootTitle && title === CANONICAL_CHAT_TITLE)
}

function confirmRegistryError(name: string): Error {
  return new Error(`Could not confirm ${name}'s Bot Chat registry — not starting a new chat`)
}

/** Definitive "this id is gone" — not a transport blip. Probe throws that
 *  are not this stay fail-closed so a mid-restart cannot mint (#98383). */
function isMissingSessionError(error: unknown): boolean {
  if (error == null) {
    return false
  }

  const obj = typeof error === 'object' ? (error as { data?: unknown; message?: unknown }) : null
  const data = obj?.data
  const reason = data && typeof data === 'object' ? (data as { reason?: unknown }).reason : undefined

  if (reason === 'not_found') {
    return true
  }

  const message = (typeof obj?.message === 'string' ? obj.message : String(error)).trim()

  return /^(?:4001\s*[:,-]?\s*)?(?:not_found|session not found)[.!]?$/i.test(message)
}

/** A get-by-id probe of the roster pointer. Live hidden "Bot Chat" → the
 *  title lookup lied and minting would fork. Archived, missing-shaped, or
 *  title≠Bot Chat (tombstone / title=NULL) → confirmed absence. */
function isLiveHiddenBotChatProbe(info: unknown): boolean {
  if (!info || typeof info !== 'object') {
    return false
  }

  const row = info as { archived?: unknown; title?: unknown }

  if (row.archived === true) {
    return false
  }

  return String(row.title || '').trim() === CANONICAL_CHAT_TITLE
}

function botModeGatewayNeedsUpdate(error: unknown) {
  const message = String((error as RpcErrorLike)?.message || error || '')

  return /(?:method not found|no handler for|unknown method|unsupported rpc)/i.test(message)
}

/** The one deep link to the Gateways settings tab (the route
 *  profile-switcher.tsx reaches via SETTINGS_ROUTE; plugins don't import app
 *  routes, so the literal lives here). */
const GATEWAY_SETTINGS_PATH = '/settings?tab=gateway'

/** Raw error text for the toast's muted `detail` line — never the body. */
function errorDetail(error: unknown): string | undefined {
  const text = String((error as RpcErrorLike)?.message || error || '').trim()

  return text || undefined
}

/** What the caller was doing when the open failed: `'reach'` — activating
 *  the bot's connection (a failure here means the computer the bot runs on
 *  could not be reached); `'open'` — resolving/opening the forever-chat. */
export type BotOpenStep = 'open' | 'reach'

/** How a failed open names its agent, and whether the toast body states the reason. */
export interface BotOpenFailureNaming {
  /** The agent's name as the clicked row shows it. */
  botName?: string
  /** Say why in one plain line in the body (the redesign's agent rows); the raw text stays in
   *  `detail`. Off, the body is the classic next step only. */
  explain?: boolean
}

/** Refusal reasons (JSON-RPC `data.reason`) for an agent whose runtime is not taking work right now:
 *  its gateway is restarting, or its profile is parked (gateway/parked_route_refusal.py). */
const NOT_RUNNING_REASONS: ReadonlySet<unknown> = new Set(['runtime_draining'])

/** The failure and the refusal it wraps (the registry lookup rethrows with its cause). */
function errorAndCause(error: unknown): unknown[] {
  const cause = error && typeof error === 'object' ? (error as { cause?: unknown }).cause : undefined

  return cause === undefined ? [error] : [error, cause]
}

// Main names a stopped or failed Cloud machine (its listing's lifecycle; no dial wakes it) in this
// sentence; an IPC rejection wraps it, so it is matched out of the message.
const CLOUD_NOT_RUNNING = /This Hermes Cloud machine is [a-z]+\. Start it in Hermes Cloud, then try again\./

// Main's refusal of a dial to an SSH machine whose update is running (shared/src/machine-updating.ts).
const MACHINE_UPDATING = /Hermes on “([^”]+)” is being updated\./

function cloudMachineNotRunningReason(error: unknown): null | string {
  const message = error instanceof Error ? error.message : typeof error === 'string' ? error : ''

  return message.match(CLOUD_NOT_RUNNING)?.[0] ?? null
}

/** A Hermes Cloud machine's refused Nous login (the host's `CloudSignInRequiredError`, read by name
 *  across realms): the host already shows its one Sign in again prompt for it. */
function isCloudSignInRefusal(error: unknown): boolean {
  return (error as { name?: unknown } | null)?.name === 'CloudSignInRequiredError'
}

function isNotRunningRefusal(error: unknown): boolean {
  const refusal = error as { data?: { reason?: unknown }; name?: unknown } | null

  // UnservedProfileError (lib/browser-served-profiles.ts): this tab's gateway does not serve the profile.
  return refusal?.name === 'UnservedProfileError' || NOT_RUNNING_REASONS.has(refusal?.data?.reason)
}

/** One plain line for why the open failed, or null when the error names no cause we can word.
 *  Classified on structured identity where the failure has one; the last three carry none. */
export function botOpenReason(error: unknown, bot: RosterRow, botName: string, step: BotOpenStep): null | string {
  const b = botsText().bot
  const errors = errorAndCause(error)
  const text = errorDetail(error) ?? ''

  if (errors.some(isNotRunningRefusal)) {
    return b.openReasonParked(botName)
  }

  // Version skew on the params: the backend's contract check (tui_gateway/contracts/registry.py)
  // answers code 4000, which other refusals share, so its own sentence is the only mark. A missing
  // method never reaches here: notifyBotOpenFailure answers that first.
  if (/out of sync \(different versions\)/i.test(text)) {
    return b.openNeedsUpdateMessage(bot.connectionLabel || bot.connectionId || 'Hermes')
  }

  // The RPC client's own deadline (`request timed out after Ns: method`) carries no code.
  if (/\btimed out\b/i.test(text)) {
    return b.openReasonTimeout(botName)
  }

  // The OS's socket errno, as the connection error spells it.
  if (step === 'reach' || /\bE(?:CONNREFUSED|NOTFOUND|HOSTUNREACH)\b/.test(text)) {
    return b.openReasonUnreachable
  }

  return null
}

/** Toast a failed bot open. Titles and bodies come from the plugin bundle and
 *  say what happened + what to do; the raw RPC/connection error only ever
 *  rides in `detail`. Every toast offers the Gateways settings tab. */
export function notifyBotOpenFailure(
  error: unknown,
  bot: RosterRow,
  step: BotOpenStep,
  { botName, explain = false }: BotOpenFailureNaming = {}
) {
  // The sign-in prompt is the answer: an error toast beside it repeats it, and outlives the sign-in
  // (the next click opens the chat, yet the old "Could not open" still quotes the old login).
  if (errorAndCause(error).some(isCloudSignInRefusal)) {
    return
  }

  const b = botsText().bot
  const action = { label: b.openGateways, onClick: () => host.navigate(GATEWAY_SETTINGS_PATH) }
  const detail = errorDetail(error)
  const name = botName || bot.name
  // A stopped Cloud machine says so, whatever step met it: no retry reaches it.
  const notRunning = errorAndCause(error).map(cloudMachineNotRunningReason).find(Boolean) ?? null
  const reason = notRunning ?? (explain ? botOpenReason(error, bot, name, step) : null)
  const updating = detail?.match(MACHINE_UPDATING)?.[1]

  // Not a failure, and nothing to fix in the gateway settings: it opens again once the update ends.
  if (updating) {
    host.notify?.({ kind: 'info', title: b.openChatFailedTitle(name), message: b.openReasonUpdating(updating) })

    return
  }

  if (botModeGatewayNeedsUpdate(error)) {
    const connectionLabel = bot.connectionLabel || bot.connectionId || 'Hermes'
    host.notify?.({
      kind: 'error',
      title: b.openNeedsUpdateTitle,
      message: b.openNeedsUpdateMessage(connectionLabel),
      ...(detail ? { detail } : {}),
      action
    })

    return
  }

  if (step === 'reach' && !explain && !notRunning) {
    host.notify?.({
      kind: 'error',
      title: b.openUnreachableTitle,
      message: b.openUnreachableMessage,
      ...(detail ? { detail } : {}),
      action
    })

    return
  }

  host.notify?.({
    kind: 'error',
    title: b.openChatFailedTitle(name),
    message: reason ?? (step === 'reach' ? b.openUnreachableMessage : b.openChatFailedMessage),
    ...(detail ? { detail } : {}),
    action
  })
}

/** THE identity lookup: the profile's session titled exactly "Bot Chat",
 *  consulted on the bot's OWN source. The core UNIQUE title index guarantees
 *  at most ONE such row per profile db — Profile → Named Session is an exact
 *  registry, so consult it exactly: `title` asks the gateway for an indexed
 *  WHERE title = ? lookup (window-free; a busy profile can push the
 *  forever-chat past any recency window). include_hidden is required
 *  (canonical chats are always hidden). Remote bots route via requestForBot
 *  on the immutable captured owner — activation is a UI concern and never
 *  authorizes this RPC. */
async function findExistingCanonicalChat(owner: RosterRow | string): Promise<CanonicalChatRow | null> {
  return (await lookupCanonicalChat(owner)).row
}

/** A registry consultation. `row` null with `absenceProven` false means the
 *  listing could not show the whole registry: the caller may only mint if
 *  the UNIQUE title write itself proves the title is free. */
interface CanonicalLookup {
  absenceProven: boolean
  row: CanonicalChatRow | null
}

async function lookupCanonicalChat(owner: RosterRow | string): Promise<CanonicalLookup> {
  const { bot, name } = botOwner(owner)
  const rows = await listProfileSessions(owner, { title: CANONICAL_CHAT_TITLE, limit: PROFILE_SESSION_LIST_LIMIT })
  const match = rows.find(row => isCanonicalBotChatHistory(row))

  if (match) {
    return { absenceProven: true, row: match }
  }

  // An exact-title reply holds only the canonical row, so a NONMATCHING row
  // proves the gateway predates that lookup and answered with its recency
  // window instead (#130980). Its length proves nothing either way: the
  // legacy handler applies its row limit before hiding worker sessions, so
  // a profile busy with tool/kanban runs answers a 200-row request with a
  // handful of visible chats while the hidden Bot Chat sits further back.
  // Scan the whole listing; a miss there is still not proof of absence.
  const titleIgnored = rows.length > 0
  const all = titleIgnored ? await listProfileSessions(owner, { limit: LEGACY_FULL_SCAN_LIMIT }) : []
  const legacyMatch = all.find(row => isCanonicalBotChatHistory(row))

  if (legacyMatch) {
    return { absenceProven: true, row: legacyMatch }
  }

  // A zero-row result can still be a lie: a profile backend mid-restart can
  // answer `session.list` successfully with an empty list (#98383). The
  // roster's `canonical_session` (resolved server-side by the same title) is
  // the last positive confirmation this profile HAD one, so probe that id.
  // A live "Bot Chat" there IS the forever-chat: open it. An archived,
  // missing or tombstoned id (title=NULL / no longer "Bot Chat") is confirmed
  // absence and lets the caller mint (#139779). A failed probe other than
  // not_found is a backend error, never absence.
  const hint = bot?.canonical_session
  const live = hint?.id ? await probeLiveBotChat(bot, name, hint.id) : false

  return {
    absenceProven: !titleIgnored,
    row: live && hint ? { ...hint, title: hint.title || CANONICAL_CHAT_TITLE } : null
  }
}

/** Full-listing bound for a gateway that ignores the exact-title filter. */
const LEGACY_FULL_SCAN_LIMIT = 10_000

/** The launch field a refused RPC names, with the gateway's own sentence for why.
 *  A refusal's JSON-RPC message is the bare reason code (`invalid_params`); the
 *  field and detail ride in `error.data` (`AuthorityRefusal`), so a refused Bot
 *  Chat lookup can say WHICH param failed instead of repeating the code
 *  (#163616). Only a name and the gateway's bounded sentence are folded in —
 *  never a request value, so no secret can ride along. Reads the wrapped
 *  `cause` too: IPC rejections may reach us as a fresh Error around the frame. */
function refusalDiagnosis(error: unknown): string {
  for (const candidate of errorAndCause(error)) {
    if (typeof candidate !== 'object' || candidate === null || !('data' in candidate)) {
      continue
    }

    const data = candidate.data

    if (typeof data !== 'object' || data === null) {
      continue
    }

    const field = 'field' in data && typeof data.field === 'string' ? data.field.trim() : ''
    const detail = 'detail' in data && typeof data.detail === 'string' ? data.detail.trim() : ''

    if (field || detail) {
      return [field, detail].filter(Boolean).join(': ')
    }
  }

  return ''
}

/** One `session.list` on the bot's own profile. FAIL CLOSED: a failed lookup
 *  MUST NOT read as "no Bot Chat exists" — that is the one remaining way to
 *  fork a bot's canonical chat. It fails on boot/reconnect races
 *  (a backend restart) and on a rejected request (a profile backend refusing the
 *  bot's own lookup, e.g. a stale stored cwd it re-feeds into adoption), so
 *  both open paths catch and toast "try again": retry, never mint. Every caller
 *  is a user gesture and this is its FIRST RPC, the one that cold-spawns the
 *  bot's backend, so it dials foreground (#105104). `include_hidden` is
 *  required: canonical chats are born hidden. */
async function listProfileSessions(
  owner: RosterRow | string,
  query: { limit: number; title?: string }
): Promise<CanonicalChatRow[]> {
  const { bot, name, route } = botOwner(owner)

  try {
    const res = await requestForBot<{ sessions?: CanonicalChatRow[] }>(
      bot,
      'session.list',
      { profile: backendTargetProfile(route, name), ...query, include_hidden: true },
      { spawnPriority: 'foreground' }
    )

    return res?.sessions ?? []
  } catch (error) {
    // Plugin tests and host bridges can return Error-like values from another
    // JS realm, where `instanceof Error` is false. Preserve the provider/RPC
    // message so update-required classification and diagnostics still work.
    const message = typeof (error as RpcErrorLike)?.message === 'string' ? (error as { message: string }).message : ''
    const diagnosis = refusalDiagnosis(error)
    const reason = [message, diagnosis].filter(Boolean).join(' — ')
    const detail = reason ? ` (${reason})` : ''
    // The cause keeps the refusal's structured identity for the open-failure toast to classify.
    throw new Error(`Could not check ${name}'s Bot Chat registry${detail} — not starting a new chat`, { cause: error })
  }
}

/** Does `sessionId` name a live "Bot Chat" on the bot's source? A missing id
 *  is a definitive no; any other probe failure throws. */
async function probeLiveBotChat(bot: null | RosterRow, name: string, sessionId: string): Promise<boolean> {
  try {
    const info = await requestForBot(bot, 'session.info', { session_id: sessionId }, { spawnPriority: 'foreground' })

    return isLiveHiddenBotChatProbe(info)
  } catch (error) {
    if (isMissingSessionError(error)) {
      return false
    }

    throw confirmRegistryError(name)
  }
}

/** The session the gateway names as already holding the canonical title. */
function titleHolder(error: unknown): string {
  return /already in use by session\s+([^\s'".,;]+)/i.exec(String((error as RpcErrorLike)?.message || ''))?.[1] || ''
}

interface CreateCanonicalChatOptions {
  /** How to open a row that turns out to EXIST (see OpenStoredBotChatOptions.intent);
   *  a freshly minted chat always lands in main. */
  intent?: BotChatOpenIntent
  kickoff?: boolean
  openingStillCurrent?: (() => boolean) | null
  watch?: OpenWatch
}

interface OpenCanonicalChatOptions {
  /** Re-resolve and REFRESH the open chat without any navigation: the wake
   *  was triggered by a background event (session.reclaimed, roster
   *  activity), and a background event must never take the route or the
   *  foreground away from whatever the user is reading (issue 121874 —
   *  /kanban was replaced by the Bot Chat route). Threaded to
   *  host.openSession's refreshInPlace; without an SDK that supports it the
   *  open degrades to the old navigating shape. */
  background?: boolean
  openingStillCurrent?: (() => boolean) | null
  /** See OpenStoredBotChatOptions.intent. Only honored for an EXISTING Bot
   *  Chat; a freshly minted one always lands in main. */
  intent?: BotChatOpenIntent
  /** What `host.prepareUserOpen` returned for this click. */
  watch?: OpenWatch
}

/** The self-introduction a brand-new bot is born with (#91827).
 *
 *  Localized because it is the FIRST line of the forever-chat: shipped in
 *  English it opened every non-English user's relationship with their bot in a
 *  foreign language, and the bot's reply followed the prompt's language, so one
 *  hardcoded string biased the whole conversation.
 *
 *  It is still submitted on the user's side, which is the half of #91827 this
 *  cannot close from here: `prompt.submit` IS the user-turn API, so an
 *  unattributed birth needs the lazy/silent path that issue proposes — a
 *  gateway contract change, not a rename. The intro itself is deliberate and
 *  documented in AGENTS.md ("kicked off with the bot's intro"); what this
 *  narrows is who has to read it in English. */
function kickoffText(): string {
  return getPluginCtx()?.i18n?.t('bot.kickoff') ?? 'Hey, tell me about yourself!'
}

/** The canonical row that beat this create to the title. The registry says
 *  it exists, so it is adopted, never forked: the lookup first, then the
 *  holder the gateway's own rejection names. Prompting the stray lazy row
 *  instead is how a missed lookup turned a bot click into an unrelated chat
 *  greeted with the kickoff (#130980). */
async function findTitleWinner(
  owner: RosterRow | string,
  conflict: unknown
): Promise<CanonicalChatRow & { id: string }> {
  const { bot, name } = botOwner(owner)
  const winner = await findExistingCanonicalChat(owner)

  if (winner?.id) {
    return { ...winner, id: winner.id }
  }

  const holder = titleHolder(conflict)

  if (holder && (await probeLiveBotChat(bot, name, holder))) {
    return { id: holder, title: CANONICAL_CHAT_TITLE }
  }

  throw confirmRegistryError(name)
}

/** The row a create without a stored id in its reply just registered.
 *  `confirmedEmpty`: this flight titled the row itself and sent no intro, so
 *  it holds no messages whatever count the lookup reports (the roster hint
 *  and older listings may carry none); the open must not wait for a paint. */
async function findCreatedRow(
  owner: RosterRow | string,
  confirmedEmpty: boolean
): Promise<CanonicalChatRow & { id: string }> {
  const created = await findExistingCanonicalChat(owner)

  if (!created?.id) {
    throw new Error(`Could not create ${botOwner(owner).name}'s Bot Chat — the gateway returned no session id`)
  }

  return { ...created, id: created.id, ...(confirmedEmpty ? { live_message_count: 0, message_count: 0 } : {}) }
}

/** What a canonical open landed on: the durable registry row that names the
 *  chat, and the session actually opened (its compression-lineage tip). */
export interface CanonicalChatOpen {
  openedId: string
  registryId: string
}

interface CanonicalCreation {
  /** Null only between the holder literal and the assignment two statements
   *  later; a flight is published to the map already carrying its promise. */
  run: null | Promise<CanonicalChatOpen | null>
}

// In-flight creations, keyed by bot name — double-clicking a row must not
// mint two canonical chats.
const canonicalCreations = new Map<string, CanonicalCreation>()

/** Create the bot's ONE forever chat: a real session titled "Bot Chat".
 *  Adopts the existing "Bot Chat" row instead of creating when the profile
 *  already has one — minting while a "Bot Chat" row exists is always wrong
 *  twice over: it forks the forever-chat AND the new row can never take the
 *  (already held) canonical title. Creates on the bot's own source via
 *  requestForBot. Returns the registry id; ensureCanonicalChat reports the
 *  opened tip beside it.
 *
 *  `kickoff` (New Agent creation ONLY): submit the self-introduction prompt
 *  so a brand-new bot greets its owner once. Every other caller — the bot
 *  row's click-path canonical resolution above all — must NOT pass it: a
 *  resolution miss (retitled row, hidden-listing gap, post-update skew)
 *  re-mints the session, and re-firing the intro there burned a model turn
 *  and stamped a user-attributed "Hey, tell me about yourself!" into the
 *  chat on every click (ScottFive report). The kickoff's original session-
 *  persistence job is done by the eager session.title write below on modern
 *  gateways; older gateways that reject the eager write keep a narrow
 *  compat kickoff, else the pruner reaps the empty lazy session and the
 *  chat never survives its own creation.
 *
 *  `openingStillCurrent` (click-path opens): a staleness probe consulted
 *  before every navigation — when the user has already moved on (opened a
 *  group, clicked another bot), the create still completes registry-side
 *  but never steals the workspace (#89834 family).
 *
 *  It gates WHETHER to navigate, never WHAT the session is. The bots
 *  workspace fields below ride every open unconditionally: they say this row
 *  is a bot's chat, which is true of a freshly minted one no matter who asked
 *  for it. Spreading them only when a probe was passed is how the create path
 *  — the one caller with no probe — opened its chat unscoped, and the
 *  composer, reading that scope to stand the branch rail down, showed the
 *  rail in a bot chat until the next click re-opened it scoped. */
export async function createCanonicalChat(
  owner: RosterRow | string,
  options: CreateCanonicalChatOptions = {}
): Promise<null | string> {
  return (await ensureCanonicalChat(owner, options))?.registryId ?? null
}

function ensureCanonicalChat(
  owner: RosterRow | string,
  { intent = 'in-place', kickoff = false, openingStillCurrent = null, watch }: CreateCanonicalChatOptions = {}
): Promise<CanonicalChatOpen | null> {
  const { bot, name, key, route } = botOwner(owner)
  const inflight = canonicalCreations.get(key)

  // Every open of a just-minted row is the same call — adopting a concurrent
  // flight's result, the retry after a failed eager title, the retry after the
  // compat kickoff. Only WHEN differs, so WHAT lives in one place.
  const openFreshCanonical = (sid: string) =>
    host.openSession!(sid, {
      ...(route
        ? {
            route
          }
        : {}),
      profile: name,
      intent: 'main',
      keepAllProfilesScope: route ? true : false,
      workspaceMode: 'bots',
      workspaceOwnerKey: botWorkspaceOwnerKey(bot),
      tabTitle: CANONICAL_CHAT_TITLE,
      watch
    })

  if (inflight) {
    if (!openingStillCurrent) {
      return inflight.run!
    }

    return inflight.run!.then(async opened => {
      if (opened && openingStillCurrent() && typeof host.openSession === 'function') {
        await openFreshCanonical(opened.openedId)
      }

      return opened
    })
  }

  const flight: CanonicalCreation = {
    run: null
  }

  const canNavigate = () => !openingStillCurrent || openingStillCurrent()

  // Open a registry row that already holds the title: an EXISTING chat, so
  // the caller's intent (tab beside main) holds. Adopting settles IDENTITY,
  // which is always correct to return; navigating is staleness-probed
  // because the user may have clicked away by now. The exact-lookup gateway
  // reports the compression-lineage tip as resolved_id: open the tip and
  // report it, the registry row stays the identity.
  const adopt = async (row: CanonicalChatRow & { id: string }): Promise<CanonicalChatOpen> => {
    const openedId = String(row.resolved_id || row.id)

    if (typeof host.openSession === 'function' && canNavigate()) {
      await openStoredBotChat(owner, openedId, row, { intent, watch })
    }

    return { openedId, registryId: String(row.id) }
  }

  const fresh = (sid: string): CanonicalChatOpen => ({ openedId: sid, registryId: sid })

  const run = (async () => {
    const lookup = await lookupCanonicalChat(owner)

    if (lookup.row?.id) {
      return adopt({ ...lookup.row, id: lookup.row.id })
    }

    // Same click gesture as the foreground lookup above: a first-ever open
    // has no row to find and mints one, still on the user's dial.
    const res = await requestForBot<{ session_id?: string; stored_session_id?: string }>(
      bot,
      'session.create',
      {
        profile: backendTargetProfile(route, name),
        title: CANONICAL_CHAT_TITLE,
        // A remote gateway has no HERMES_DESKTOP env, so an omitted source falls back to "tui".
        source: 'desktop',
        // Always born hidden from the global sidebar — Bot Mode sessions are
        // plugin-owned. Core applies this via the generic `hidden` flag
        // (deferred as pending_hidden until the row exists); older gateways
        // ignore the unknown param and it stays visible.
        hidden: true,
        // Explicit contract (PR #97008): this session's runtime always follows
        // the member profile's CURRENT config. Resume must NOT restore the
        // stored model/provider pin from an old row — that left bot DMs stuck
        // on a stale/dead provider after a profile switch. Older gateways
        // ignore the unknown param; the server's exact-title backfill then
        // covers the legacy path.
        follow_profile_config: true
      },
      { spawnPriority: 'foreground' }
    )

    const sid = res?.stored_session_id
    const runtime = res?.session_id

    // session.create is intentionally lazy: its stored row does not exist until
    // the first prompt. Mounting `sid` immediately therefore emits a noisy REST
    // 404 ("Session not found"), and the turn-start auto-titler can win the race
    // against the deferred `title: 'Bot Chat'` — under name-identity that is an
    // identity outage: until the row is titled, the registry has no "Bot Chat"
    // entry, so a second click during the intro turn mints a duplicate.
    // session.title materializes the row now and records a user-authority title
    // before either the open or kickoff, closing both the 404 race and the
    // untitled window. Older gateways may not support the eager write; retain
    // the kickoff-and-retry fallback below.
    let titled = false

    if (runtime) {
      try {
        await requestForBot(bot, 'session.title', {
          session_id: runtime,
          title: CANONICAL_CHAT_TITLE
        })
        titled = true
      } catch (error) {
        // ADOPT-BEFORE-MINT: a title-uniqueness rejection is not an old
        // gateway — it means another writer took the canonical title between
        // our registry miss and this write (peer dm minting server-side, a
        // second machine, cross-connection sync), or the listing never showed
        // it. Falling through to the compat path would prompt into OUR stray
        // session and fork the forever chat. Re-consult the registry and adopt
        // the winner; the stray lazy session holds zero messages and is simply
        // abandoned (the gateway prunes it).
        if (/already in use/i.test(String((error as RpcErrorLike)?.message || ''))) {
          return adopt(await findTitleWinner(owner, error))
        }
        /* compatibility fallback: prompt.submit will persist the lazy row */
      }
    }

    // A listing that could not show the whole registry leaves the UNIQUE
    // title write as the only proof the Bot Chat is absent. Without it, the
    // compat kickoff below would greet a row that may be a fork beside the
    // real chat: refuse, and the zero-message lazy row is pruned.
    if (!titled && !lookup.absenceProven) {
      throw confirmRegistryError(name)
    }

    // Intro turn: only on genuine New Agent creation (`kickoff`), or as the
    // COMPAT persistence write when the eager title failed — an old gateway
    // prunes the zero-message lazy session, so without some first prompt
    // the chat never survives its own creation. A titled row needs neither:
    // the user speaks first.
    const submitIntro = kickoff || !titled

    if (sid) {
      await mountFreshCanonical(sid, runtime, submitIntro, {
        canNavigate,
        open: openFreshCanonical,
        submit: text => requestForBot(bot, 'prompt.submit', { session_id: runtime, text })
      })

      return fresh(sid)
    }

    if (runtime && submitIntro) {
      await submitKickoff(text => requestForBot(bot, 'prompt.submit', { session_id: runtime, text }))
    }

    // No stored id in the reply: the row the create just titled (or the
    // kickoff persisted) is the registry entry, so open it by name.
    return adopt(await findCreatedRow(owner, !submitIntro))
  })().finally(() => {
    if (canonicalCreations.get(key) === flight) {
      canonicalCreations.delete(key)
    }
  })

  flight.run = run
  canonicalCreations.set(key, flight)

  return run
}

interface FreshMountSeams {
  canNavigate: () => boolean
  open: (sid: string) => Promise<unknown>
  submit: (text: string) => Promise<unknown>
}

/** Send the intro after the view is up; a failed submit leaves the chat
 *  under the canonical title, so the next click finds it by name. */
async function submitKickoff(submit: FreshMountSeams['submit']): Promise<boolean> {
  await new Promise(resolve => window.setTimeout(resolve, 400))

  try {
    await submit(kickoffText())

    return true
  } catch {
    return false
  }
}

/** Mount a just-minted row, then (when asked) send the intro turn. Mounting
 *  FIRST matters: submitting into an unmounted session left the intro reply
 *  invisible until reopen. */
async function mountFreshCanonical(
  sid: string,
  runtime: string | undefined,
  submitIntro: boolean,
  { canNavigate, open, submit }: FreshMountSeams
): Promise<void> {
  const canOpen = () => typeof host.openSession === 'function' && canNavigate()
  let opened = false

  if (canOpen()) {
    try {
      await open(sid)
      opened = true
    } catch {
      // The stored row may not exist until the kickoff persists it. Retry
      // after prompt.submit below instead of leaving the chat off-screen.
    }
  }

  if (!runtime) {
    return
  }

  if (submitIntro && !(await submitKickoff(submit))) {
    return
  }

  if (!opened && canOpen()) {
    try {
      await open(sid)
    } catch {
      /* row is titled and persistent — the next click opens it by name */
    }
  }
}

/** Open the bot's ONE forever chat and return the opened registry id.
 *
 *  The whole resolution is one registry consultation ON THE BOT'S OWN
 *  SOURCE: the profile's session titled "Bot Chat" exists → open it
 *  (lineage tip); it doesn't → create it. No id pointer is read or written
 *  anywhere in this path — remote bots included. The owner route rides
 *  every RPC (requestForBot) and the open (openStoredBotChat), so a remote
 *  bot's chat opens without re-homing Desktop's chrome. */
export async function openBotCanonicalChat(
  owner: RosterRow | string,
  { background = false, openingStillCurrent = null, intent = 'in-place', watch }: OpenCanonicalChatOptions = {}
): Promise<CanonicalChatOpen | null> {
  const existing = await findExistingCanonicalChat(owner)

  if (existing?.id && typeof host.openSession === 'function') {
    if (openingStillCurrent && !openingStillCurrent()) {
      return null
    }

    const openedId = existing.resolved_id || existing.id
    await openStoredBotChat(owner, openedId, existing, { background, intent, watch })

    // Both identities matter downstream: the durable registry row names the
    // chat; the resolved lineage tip is what actually takes session focus.
    // Callers matching focus against only the registry id mistook every
    // compressed Bot Chat for a stale open (first click bounced to the home).
    return {
      registryId: String(existing.id),
      openedId: String(openedId)
    }
  }

  // A background re-resume never MINTS: it fires while nobody asked for this
  // bot, so a resolution miss keeps whatever the user is looking at instead
  // of creating a fresh forever-chat under their feet.
  if (background) {
    return null
  }

  // A row that turns up during creation (a racing writer, a title conflict)
  // is an existing chat: it keeps the caller's tab intent and reports the
  // tip it actually opened.
  return ensureCanonicalChat(owner, { intent, openingStillCurrent, watch })
}

export async function prepareBotSource(bot: RosterRow) {
  if (!bot.sourceScoped) {
    return
  }

  // Cross-connection RPCs ride the immutable captured route (requestForBot →
  // host.requestProfile) — Desktop's active connection does not move, and
  // activation is a UI concern that never authorizes the calls. All this
  // gate does is refuse when the desktop predates routed profile requests.
  const route = botConnectionRoute(bot)

  if (route && typeof host.requestProfile !== 'function') {
    throw new Error(
      getPluginCtx()?.i18n?.t('bot.remoteConnectionsUnsupported') ??
        'Update Hermes Desktop to chat with bots on other connections.'
    )
  }

  if (!route && typeof host.ensureAgent === 'function') {
    // Source-annotated row on the ACTIVE connection (no captured route):
    // legacy activation path, unchanged. An absent connectionId is fine —
    // ensureGatewayAgent normalizes it with `(connectionId ?? '').trim() || null`.
    await host.ensureAgent(bot.connectionId, bot.name)
  }
}

export async function ensureBotMetadata(bot: RosterRow): Promise<BotMeta> {
  await readServerProfileRow(bot)

  return botRosterMeta(bot, $botMeta.get()) || {}
}

/** The row with the description its own backend holds now. SSH rows never carry one (roster
 *  polling must not dial them) and any row can be stale, so Edit and Duplicate read it here. */
export async function ensureBotProfile(bot: RosterRow): Promise<RosterRow> {
  const row = await readServerProfileRow(bot)

  return typeof row?.description === 'string' ? { ...bot, description: row.description } : bot
}

async function readServerProfileRow(bot: RosterRow) {
  if (!bot?.sourceScoped) {
    return null
  }

  const route = botConnectionRoute(bot)
  const backendProfile = backendTargetProfile(route, bot.name)

  const result = await requestForBot<{ profiles?: Array<Pick<RosterRow, 'description' | 'name' | 'ui_meta'>> }>(
    bot,
    'profiles.list',
    {}
  )

  const row = (result?.profiles || []).find(profile => profile?.name === backendProfile) || null
  const server = row?.ui_meta?.['hermes-bots']

  if (server && typeof server === 'object') {
    const key = botMetaKey(bot)
    const held = $botMeta.get()[key]
    const next = { ...held, ...server }
    if (bot.remoteSource) {
      reconcileTitle(next, held, String(server.title || '').trim())
    }
    $botMeta.set({ ...$botMeta.get(), [key]: next })
    persistBotMetaSnapshot($botMeta.get(), true)
  }

  return row
}
