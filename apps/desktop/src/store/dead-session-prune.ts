/**
 * Prune renderer-stored session references whose sessions no longer exist on
 * the backend.
 *
 * Pins (`hermes.desktop.pinnedSessions`), composer drafts
 * (`hermes:composer-drafts:v4`, mirrored to v3), queued prompts
 * (`hermes.desktop.composerQueue.v1`), interrupted sends
 * (`hermes:composer-outbox:v1:*`) and unsettled pending submissions
 * (`hermes.desktop.pendingSubmissions.v2:*`) are keyed by session id and re-asserted
 * or probed at boot. Unread markers (`hermes.desktop.unreadFinishedSessions`)
 * are keyed the same way and, worse, are COUNTED: the profile rail paints
 * every marker with no loaded row as an unread session. When a session is removed from state.db (retention purge,
 * manual delete, another surface pruning it), those keys go stale: nothing
 * ever drops them, so every boot re-requests the dead ids and the gateway
 * answers `404 {"detail":"Session not found"}` once per stale reference,
 * forever.
 *
 * This module sweeps for dead ids after the sidebar list has spoken. A session
 * is declared dead ONLY when a by-id probe 404s on every known profile — a 404
 * is profile-scoped ("not on this profile's state.db"), so a single miss never
 * prunes anything (a session can legitimately live on a non-active profile).
 * Any non-404 probe failure (gateway mid-restart, network) is inconclusive:
 * the id is deferred to a later pass instead of being dropped.
 *
 * The Webapp asks its gateway about all of them in one request (`locate-chats.ts`), and a machine that
 * refuses is not asked again in that pass: its chats are kept.
 */

import { sessionReadOwnerPin } from '@/api/client'
import { machine } from '@/api/locate-sessions'
import { getSession } from '@/hermes'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { mapPool } from '@/lib/pool'
import { clearSessionDraft, isFreshDraftScope, stashedDraftScopes } from '@/store/composer'
import { dropInterruptedSends, interruptedSendScopes } from '@/store/composer-outbox'
import { $queuedPromptsBySession, clearQueuedPrompts } from '@/store/composer-queue'
import { $pinnedSessionIds, dropPinnedSession } from '@/store/layout'
import { dropPendingSubmissions, journaledPendingSessions } from '@/store/pending-submissions'
import { $profiles, normalizeProfileKey } from '@/store/profile'
import { $sessions } from '@/store/session'
import { isSessionNotFoundError, sessionRefusalReason } from '@/store/session-gone-latch'
import { isSessionOwnerRoute, profileScopeForSessionOwner } from '@/store/session-request-router'
import { knownOwnerForSession } from '@/store/session-states'
import { $unreadFinishedMarkers, forgetSessionUnread } from '@/store/session-unread'

import { canLocateChat, type ChatHolders, gatewayRefused, locateChats, rememberedAgent } from './locate-chats'
import { forgetPinSyncState, unpinsAwaitingOwner } from './session-pin-sync'

const SWEEP_CONCURRENCY = 4
// After the first list payload, let boot settle (pin reconcile, resume probes)
// before probing; later list changes re-sweep debounced.
const FIRST_PASS_DELAY_MS = 2_000
const RERUN_DELAY_MS = 5_000
// How long an 'alive' verdict is trusted. Without expiry, a session deleted
// mid-session would stay cached alive until the next app restart — re-creating
// exactly the boot 404s this prune exists to remove. With expiry, a later
// sweep re-probes and heals it within one TTL.
const ALIVE_TTL_MS = 10 * 60_000

// Ids verified ALIVE this app session, id -> verdict expiry timestamp — later
// sweeps skip re-probing ids whose verdict is still fresh.
const alive = new Map<string, number>()
// Ids currently mid-probe, so overlapping sweeps don't double-probe.
const inFlight = new Set<string>()

let listLoaded = false
// Bumped by resetDeadSessionPrune: in-flight probes from a pre-reset sweep
// must not write verdicts (alive cache, drops) that belong to the OLD backend.
let epoch = 0
// Debounce deadline, clamped to the EARLIEST change since the last pass: a
// busy list that keeps changing must not starve the sweep indefinitely.
let sweepDueAt = 0
let sweepTimer: ReturnType<typeof setTimeout> | undefined

type Verdict = 'alive' | 'dead' | 'unknown'

/** A probe refusal that proves the stored session is gone: `not_found`, or
 *  `receipt_missing` — the gateway's terminal answer for a purged local session
 *  whose receipt no longer exists (#176757). Every other refusal, the transient
 *  `storage_unavailable` included, stays inconclusive so a healthy chat is never
 *  pruned. */
function probeSaysGone(error: unknown): boolean {
  return isSessionNotFoundError(error) || sessionRefusalReason(error) === 'receipt_missing'
}

/**
 * A stored id is dead only if a by-id lookup 404s unscoped AND on every named
 * profile. The unscoped probe reads the gateway's launch profile, which need not
 * be the active one, so the active profile is asked by name like the rest.
 *
 * Completeness assumption: `$profiles` is the same profile list the UI uses to
 * route and resolve sessions (resolveStoredSession, the picker). A session on
 * a profile the app does not know about is unreachable in the UI — it cannot
 * be opened, pinned, or drafted — so ids stored locally always reference a
 * listed profile. When the list is EMPTY (not yet loaded) nothing is declared
 * dead: another profile we can't rule out might own the id.
 */
async function sessionVerdict(id: string): Promise<Verdict> {
  // No known profiles → another profile we can't rule out might own the id.
  // Skip the probe entirely; there is nothing to gain from a lone unscoped hit.
  if ($profiles.get().length === 0) {
    return 'unknown'
  }

  try {
    await getSession(id)

    return 'alive'
  } catch (error) {
    if (!probeSaysGone(error)) {
      return 'unknown'
    }
  }

  const knownProfiles = [...new Set($profiles.get().map(profile => normalizeProfileKey(profile.name)))]

  for (const profile of knownProfiles) {
    try {
      await getSession(id, profile)

      return 'alive'
    } catch (error) {
      if (!probeSaysGone(error)) {
        return 'unknown'
      }
    }
  }

  // A connection change can empty the list while a lookup is pending; those 404s prove nothing.
  return $profiles.get().length === 0 ? 'unknown' : 'dead'
}

/** One Webapp pass. */
interface WebappPass {
  located: Map<string, ChatHolders> | null
  /** The machines that refused, or gave the shared request no answer: not asked again, their chats kept. */
  silent: Set<string>
}

const listedAgents = () => [...new Set($profiles.get().map(profile => normalizeProfileKey(profile.name)))]

/** The machine that is asked about this chat. */
const machineOf = (id: string) => machine(sessionReadOwnerPin(id).connectionId)

/** Every agent the app lists NOW must have been read: one added since the answer may hold the chat. */
function locatedVerdict({ holders, read, unread }: ChatHolders): Verdict {
  if (holders.size > 0) {
    return 'alive'
  }

  const agents = listedAgents()

  return unread.size === 0 && agents.length > 0 && agents.every(agent => read.has(agent)) ? 'dead' : 'unknown'
}

/** The agents whose own answer could still settle this chat. None while one the app does not list was not read. */
function agentsToAsk({ holders, read, unread }: ChatHolders): string[] {
  const agents = listedAgents()
  const settled = holders.size > 0 || [...unread].some(agent => read.has(agent) || !agents.includes(agent))

  return settled ? [] : agents.filter(agent => !read.has(agent))
}

/** `locateChats`, which leaves out a store that lags this version. Reading one chat by id brings such a store
 *  up to date, so each agent left out is asked once, and after a definite answer the others are located again. */
async function locateForPass(ids: readonly string[]): Promise<Map<string, ChatHolders> | null> {
  const located = await locateChats(ids)
  const [first, ...rest] = ids.filter(id => located && agentsToAsk(located.get(id)!).length > 0)

  if (!located || !first) {
    return located
  }

  let answered = false

  for (const agent of agentsToAsk(located.get(first)!)) {
    const { holders, read, rows, unread } = located.get(first)!

    try {
      await getSession(first, agent)
      located.set(first, { holders: new Set([...holders, agent]), read, rows, unread })
      answered = true
    } catch (error) {
      if (gatewayRefused(error)) {
        throw error
      }

      if (probeSaysGone(error)) {
        const stillUnread = new Set([...unread].filter(name => name !== agent))
        located.set(first, { holders, read: new Set([...read, agent]), rows, unread: stillUnread })
        answered = true
      }
    }
  }

  const again = answered && rest.length > 0 ? await locateChats(rest) : null

  return again ? new Map([...located, ...again]) : located
}

/** `sessionVerdict` for the Webapp: the agent the chat was last seen on first, and once the first request
 *  missed, all the others in one. */
async function webappVerdict(id: string, pass: WebappPass): Promise<Verdict> {
  const located = pass.located?.get(id)

  if (located) {
    return locatedVerdict(located)
  }

  const agents = listedAgents()

  if (agents.length === 0) {
    return 'unknown'
  }

  const remembered = rememberedAgent(id)
  const scopes = [undefined, ...agents.filter(agent => agent !== remembered)]

  if (remembered) {
    scopes.unshift(remembered)
  }

  const asked = machineOf(id)
  // This machine cannot speak for a chat of another one.
  const canLocate = canLocateChat(id) && !sessionReadOwnerPin(id).connectionId

  for (const [index, scope] of scopes.entries()) {
    try {
      const rest = index === 1 && scopes.length > 2 && canLocate ? await locateForPass([id]) : null
      const holders = rest?.get(id)

      if (holders) {
        return locatedVerdict(holders)
      }

      if (pass.silent.has(asked)) {
        return 'unknown'
      }

      await getSession(id, scope)

      return 'alive'
    } catch (error) {
      if (gatewayRefused(error)) {
        pass.silent.add(asked)

        return 'unknown'
      }

      if (!probeSaysGone(error)) {
        return 'unknown'
      }
    }
  }

  return $profiles.get().length === 0 ? 'unknown' : 'dead'
}

async function startWebappPass(candidates: readonly string[]): Promise<WebappPass> {
  const inFront = machine()
  const here = candidates.filter(id => canLocateChat(id) && !sessionReadOwnerPin(id).connectionId)

  try {
    // One chat is tried directly first: most often that finds it.
    const located = here.length > 1 && $profiles.get().length > 0 ? await locateForPass(here) : null

    return { located, silent: new Set() }
  } catch {
    return { located: null, silent: new Set([inFront]) }
  }
}

/**
 * Whether the chat's own recorded owner route says it is gone. Pending-send records live in storage
 * every window and connection shares, and the probes above ask this window's active gateway, which
 * need not own the chat. So a record is erased only on a 404 from its exact (connection, profile)
 * owner; without an owner route in this window (hints load once and are bounded) it is kept.
 */
async function pendingOwnerSaysGone(id: string, pass: null | WebappPass): Promise<boolean> {
  const owner = knownOwnerForSession(id)

  if (!isSessionOwnerRoute(owner) || !owner.connectionId.trim()) {
    return false
  }

  try {
    await getSession(id, profileScopeForSessionOwner(owner))

    return false
  } catch (error) {
    if (gatewayRefused(error)) {
      pass?.silent.add(owner.connectionId.trim())
    }

    return probeSaysGone(error)
  }
}

function addUncovered(
  candidates: Set<string>,
  covered: Set<string>,
  ids: Iterable<string>,
  skipFresh = false,
): void {
  for (const id of ids) {
    if (!covered.has(id) && !(skipFresh && isFreshDraftScope(id))) {
      candidates.add(id)
    }
  }
}

/** Stored ids no loaded sidebar row covers — the only ids that can be dead. */
function collectCandidates(): string[] {
  const rows = $sessions.get()
  const covered = new Set<string>()

  for (const row of rows) {
    if (row.id) {
      covered.add(row.id)
    }

    if (row._lineage_root_id) {
      covered.add(row._lineage_root_id)
    }
  }

  const candidates = new Set<string>()

  addUncovered(candidates, covered, $pinnedSessionIds.get())
  // An unpin whose owner never loaded waits for its row; a chat gone on every profile never gets one.
  addUncovered(candidates, covered, unpinsAwaitingOwner())
  addUncovered(candidates, covered, stashedDraftScopes(), true)
  // A new chat's queue is keyed by its fresh draft scope, never a session id (its first message
  // waits there while the profile's backend restarts).
  addUncovered(candidates, covered, Object.keys($queuedPromptsBySession.get()), true)
  // Fresh-chat keys are never session references (they expire with the outbox entry instead).
  addUncovered(candidates, covered, interruptedSendScopes(), true)
  for (const ids of Object.values($unreadFinishedMarkers.get())) {
    addUncovered(candidates, covered, ids)
  }

  // An unsettled send is re-read from its owner on every gateway open; a settled one expires by itself.
  // Only a chat whose exact owner this window knows can be proven gone (pendingOwnerSaysGone).
  for (const session of journaledPendingSessions()) {
    if (!covered.has(session) && !isFreshDraftScope(session) && isSessionOwnerRoute(knownOwnerForSession(session))) {
      candidates.add(session)
    }
  }

  return [...candidates].filter(id => {
    const expiresAt = alive.get(id)

    return !(expiresAt !== undefined && Date.now() < expiresAt) && !inFlight.has(id)
  })
}

function dropDeadId(id: string, ownerSaysGone: boolean): void {
  // Cheap re-verification before destructive drops: if a row for this id
  // appeared while the probe was in flight (a session resurrected or a slow
  // page landed), the id is no longer dead — keep every entry.
  const covered = $sessions.get().some(row => row.id === id || row._lineage_root_id === id)

  if (covered) {
    return
  }

  // Forget the pin's sync bookkeeping BEFORE unpinning: the reconcile listener
  // fires synchronously on unpin, and with the id still tracked it would
  // re-PATCH the dead id (a fresh 404 on every boot — the noise we're removing).
  if ($pinnedSessionIds.get().includes(id) || unpinsAwaitingOwner().includes(id)) {
    forgetPinSyncState(id)
    dropPinnedSession(id)
  }

  // No-ops for surfaces that don't hold the id — the guards also skip the
  // localStorage write a no-op clear would still perform.
  if (stashedDraftScopes().includes(id)) {
    clearSessionDraft(id)
  }

  if ($queuedPromptsBySession.get()[id]?.length) {
    clearQueuedPrompts(id)
  }

  dropInterruptedSends(id)

  // Dead on every profile, so every bucket holding the id is stale.
  for (const [profile, ids] of Object.entries($unreadFinishedMarkers.get())) {
    if (ids.includes(id)) {
      forgetSessionUnread([id], profile)
    }
  }

  if (ownerSaysGone) {
    dropPendingSubmissions([id])
  }
}

async function sweepOnce(requireLoaded = true): Promise<void> {
  if (requireLoaded && !listLoaded) {
    return
  }

  if (typeof window === 'undefined' || !window.hermesDesktop) {
    return
  }

  const sweepEpoch = epoch
  const candidates = collectCandidates()

  if (candidates.length === 0) {
    return
  }

  for (const id of candidates) {
    inFlight.add(id)
  }

  try {
    const pass = isBrowserHostedDesktop() ? await startWebappPass(candidates) : null

    await mapPool(candidates, SWEEP_CONCURRENCY, async id => {
      const asked = machineOf(id)

      if (epoch !== sweepEpoch || pass?.silent.has(asked)) {
        return
      }

      const verdict = pass ? await webappVerdict(id, pass) : await sessionVerdict(id)

      // A gateway switch (reset) while this probe was in flight invalidates
      // the verdict — it is about the backend we measured, not the live one.
      if (epoch !== sweepEpoch) {
        return
      }

      if (verdict === 'alive') {
        alive.set(id, Date.now() + ALIVE_TTL_MS)
      } else if (verdict === 'dead') {
        const ownerSaysGone = journaledPendingSessions().includes(id) && (await pendingOwnerSaysGone(id, pass))

        if (epoch === sweepEpoch && !pass?.silent.has(asked)) {
          dropDeadId(id, ownerSaysGone)
        }
      }
      // 'unknown' — neither cached nor dropped; a later sweep retries it.
    })
  } finally {
    for (const id of candidates) {
      inFlight.delete(id)
    }
  }
}

/** Run one prune pass now. Test-only hook — production never calls it. */
export function __runDeadSessionPrunePass(): Promise<void> {
  // Bypass the list-loaded gate WITHOUT mutating `listLoaded` (a mutation
  // here would leak into the watcher's first-payload timing).
  return sweepOnce(false)
}

/**
 * Sweep after the first sidebar payload, then re-sweep (debounced) whenever
 * the list changes — a purge while the app is running heals within one pass.
 * Call once per app, next to `watchSessionPins`. Returns the store unsubscribe
 * (used by tests).
 */
export function watchDeadSessionPrune(): () => void {
  return $sessions.listen(() => {
    const firstPayload = !listLoaded
    listLoaded = true

    const delay = firstPayload ? FIRST_PASS_DELAY_MS : RERUN_DELAY_MS

    // Clamp to the EARLIEST change since the last pass: constant list churn
    // must delay the sweep, not starve it.
    const dueAt = Date.now() + delay
    const nextDueAt = sweepTimer ? Math.min(sweepDueAt, dueAt) : dueAt

    if (sweepTimer && nextDueAt !== sweepDueAt) {
      clearTimeout(sweepTimer)
      sweepTimer = undefined
    }

    sweepDueAt = nextDueAt

    // Exactly one timer at a time: a churn that doesn't move the deadline
    // keeps the existing timer instead of stacking a second one.
    if (!sweepTimer) {
      sweepTimer = setTimeout(
        () => {
          sweepDueAt = 0
          sweepTimer = undefined
          void sweepOnce()
        },
        Math.max(0, nextDueAt - Date.now())
      )
    }
  })
}

/**
 * Forget probe results, because the backend they were measured against is
 * gone. `alive` means "alive on the gateway we probed"; a switched gateway has
 * its own state.db and must be re-probed from scratch.
 */
export function resetDeadSessionPrune(): void {
  epoch += 1
  alive.clear()
  inFlight.clear()
  listLoaded = false

  if (sweepTimer) {
    clearTimeout(sweepTimer)
    sweepTimer = undefined
  }

  sweepDueAt = 0
}
