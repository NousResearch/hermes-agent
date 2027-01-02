import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { connectionScopeSuffix } from '@/lib/connection-scoped'
import { persistString, storedString } from '@/lib/storage'

import { composerStorageScope } from './composer-scope'
import {
  $connection,
  composerScopeForOwner,
  getComposerSelectionGeneration,
  noteComposerSelectionIntent,
  releaseComposerModelSelection
} from './session'

const QUEUED_PICK_KEY = 'hermes.desktop.composer.queued-pick'
const queuedPickKey = (scope: string) => `${QUEUED_PICK_KEY}${composerStorageScope(scope)}`

interface ModelRoute {
  model: string
  provider: string
}

export interface DeferredModelPick {
  accepted: boolean
  committed?: Promise<ModelRoute | null>
}

export type ConsumeModelConfirmation = (route: ModelRoute) => DeferredModelPick['committed']

interface PendingModelPick {
  target: ModelRoute
  baseRevision: number | undefined
  intentGeneration?: number
  sawClassicTurnEnd: boolean
  settled: boolean
  committed: Promise<ModelRoute | null>
  acknowledgeDeferred: (revision: number | undefined, composerGeneration?: number) => boolean
  acknowledgeApplied: () => void
  noteCompetingCommit: (revision: number) => void
  fail: () => void
  finish: (route: ModelRoute | null) => void
}

interface SessionModelPicks {
  sessionId: string
  attempts: PendingModelPick[]
  queued?: PendingModelPick
}

const pendingModelPicks = new Map<string, SessionModelPicks>()

export function getPendingModelPicks(key: string): PendingModelPick[] {
  const picks = pendingModelPicks.get(key)

  if (!picks) {
    return []
  }

  const pending = [...picks.attempts].reverse()
  if (picks.queued) {
    pending.push(picks.queued)
  }
  return pending.filter(pick => !pick.settled)
}

export const getPendingModelPick = (key: string): PendingModelPick | undefined => getPendingModelPicks(key)[0]

/** Track the attempt before sending the RPC. A queued pick stays live until its replacement is accepted. */
export function trackPendingModelPick(
  key: string,
  sessionId: string,
  target: ModelRoute,
  baseRevision: number | undefined,
  lifetime: AbortSignal
): PendingModelPick {
  const picks: SessionModelPicks = pendingModelPicks.get(key) ?? { sessionId, attempts: [] }
  const { promise, resolve } = Promise.withResolvers<ModelRoute | null>()
  let competingRevision: number | undefined

  const finish = (route: ModelRoute | null) => {
    if (!pick.settled) {
      pick.settled = true
      lifetime.removeEventListener('abort', fail)
      resolve(route)
    }

    if (picks.queued === pick) {
      picks.queued = undefined
    }

    if (!picks.attempts.length && !picks.queued && pendingModelPicks.get(key) === picks) {
      pendingModelPicks.delete(key)
    }
  }

  const fail = () => {
    const index = picks.attempts.indexOf(pick)
    if (index !== -1) {
      picks.attempts.splice(index, 1)
    }

    finish(null)
  }

  const accept = () => {
    const index = picks.attempts.indexOf(pick)
    if (index === -1) {
      return false
    }

    picks.queued?.finish(null)
    for (const older of picks.attempts.splice(0, index)) {
      older.finish(null)
    }
    picks.attempts.shift()

    return true
  }

  const pick: PendingModelPick = {
    target,
    baseRevision,
    sawClassicTurnEnd: false,
    settled: false,
    committed: promise,
    acknowledgeDeferred: (revision, composerGeneration) => {
      const retiredGeneration = picks.queued?.intentGeneration
      if (!accept()) {
        return false
      }

      pick.baseRevision = revision ?? baseRevision

      if (pick.settled || (competingRevision !== undefined && competingRevision > (pick.baseRevision ?? -1))) {
        finish(null)

        return false
      }

      // Overlapping RPCs can start at the same generation. Only the queue
      // this pick replaced can pass its newer composer intent on to it.
      const currentGeneration = getComposerSelectionGeneration()
      if (composerGeneration !== undefined &&
          (currentGeneration === composerGeneration || currentGeneration === retiredGeneration)) {
        pick.intentGeneration = noteComposerSelectionIntent()
      }

      // Once queued, the gateway owns the pick across composer unmounts.
      lifetime.removeEventListener('abort', fail)
      picks.queued = pick

      return true
    },
    acknowledgeApplied: () => {
      if (accept()) {
        finish(null)
      }
    },
    noteCompetingCommit: revision => {
      // A commit can arrive before the queued reply. Its revision must be
      // newer than the receipt before it can retire the deferred pick.
      if (picks.queued === pick) {
        finish(null)
      } else {
        competingRevision = Math.max(competingRevision ?? -1, revision)
      }
    },
    fail,
    finish
  }
  picks.attempts.push(pick)
  pendingModelPicks.set(key, picks)
  lifetime.addEventListener('abort', fail)

  return pick
}

const pendingConfirmCommits = new Map<string, { target: ModelRoute; committed: Promise<ModelRoute | null> }>()

export function notePendingConfirmCommit(key: string, target: ModelRoute, committed: Promise<ModelRoute | null>): void {
  pendingConfirmCommits.set(key, { target, committed })
}

export function consumePendingConfirmCommit(key: string, target: ModelRoute): Promise<ModelRoute | null> | undefined {
  const pending = pendingConfirmCommits.get(key)

  if (pending?.target.model === target.model && pending.target.provider === target.provider) {
    pendingConfirmCommits.delete(key)

    return pending.committed
  }
}

export function clearPendingConfirmCommit(key: string): void {
  pendingConfirmCommits.delete(key)
}

export function clearPendingModelPick(key: string): void {
  const picks = pendingModelPicks.get(key)
  if (picks) {
    for (const attempt of [...picks.attempts]) {
      attempt.fail()
    }
    picks.queued?.fail()
  }
  clearPendingConfirmCommit(key)
}

export function clearPendingModelPicks(sessionId?: string): void {
  for (const [key, picks] of pendingModelPicks) {
    if (sessionId === undefined || picks.sessionId === sessionId) {
      clearPendingModelPick(key)
    }
  }

  // A confirmation awaiting the user's answer can outlive its original RPC.
  for (const key of pendingConfirmCommits.keys()) {
    if (sessionId === undefined || key.endsWith(`\n${sessionId}`)) {
      clearPendingConfirmCommit(key)
    }
  }
}

interface QueuedLaunchPick {
  model: string
  provider: string
  sessionId: string
}

// Every read and write names the owner scope captured when the pick started: a result can outlive a switch.
function storedQueuedLaunchPick(scope: string): null | QueuedLaunchPick {
  try {
    const pick = JSON.parse(storedString(queuedPickKey(scope)) ?? 'null') as null | QueuedLaunchPick

    return typeof pick?.sessionId === 'string' ? pick : null
  } catch {
    return null
  }
}

// The newest pick (ledger order) that answered for each owner's session in this run: replies can arrive out of
// order, and another owner can hold a session with the same id (imports).
const newestAnswerBySession = new Map<string, number>()

/** A primary pick the gateway queues for its session's next turn is saved as the launch pick at once. Record which
 *  session queued which route, next to that pick in its owner's storage (across reloads), so only that session's
 *  refusal or decline can release it; any later pick on the session retires the record, an older one's late reply
 *  never does. */
export const noteQueuedLaunchPick = (
  sessionId: string,
  route: { model: string; provider: string } | null,
  scope: null | string,
  pickOrder?: number
) => {
  if (scope === null) {
    return
  }

  if (pickOrder !== undefined) {
    const answered = `${composerStorageScope(scope)}\n${sessionId}`

    if (pickOrder < (newestAnswerBySession.get(answered) ?? 0)) {
      return
    }

    newestAnswerBySession.set(answered, pickOrder)
  }

  if (route || storedQueuedLaunchPick(scope)?.sessionId === sessionId) {
    persistString(
      queuedPickKey(scope),
      route ? JSON.stringify({ model: route.model, provider: route.provider, sessionId }) : null
    )
  }
}

/** The session's queued pick of `model` was refused or declined: release the route it saved for owner `scope`. */
export const releaseQueuedLaunchPick = (sessionId: string, model: unknown, scope: null | string, provider?: unknown): void => {
  const queued = scope === null ? null : storedQueuedLaunchPick(scope)

  if (queued?.sessionId === sessionId && queued.model === model && (!provider || queued.provider === provider)) {
    noteQueuedLaunchPick(sessionId, null, scope)
    releaseComposerModelSelection(queued, scope)
  }
}

/** Rename counterpart (local connection only, like the tiles it joins). A rename never lands on a live profile's
 *  name, so whatever the new name holds was left by a deleted one and is replaced. */
export function migrateQueuedLaunchPicksForProfile(from: string, to: string): void {
  const key = (profile: string) => `${QUEUED_PICK_KEY}${composerScopeForOwner(LOCAL_CONNECTION_ID, profile)}`

  persistString(key(to), storedString(key(from)))
  persistString(key(from), null)
}

/** The deleted profile's record on the connection it was deleted from: `connectionId` names it ('' is local);
 *  without one, the active connection (the bare local scope names no profile). */
export function dropQueuedLaunchPicksForProfile(profile: string, connectionId?: string): void {
  const connection = $connection.get()

  if (connectionId === undefined && connection?.mode === 'remote' && !connection.connectionId) {
    persistString(`${QUEUED_PICK_KEY}${connectionScopeSuffix({ ...connection, profile })}`, null)

    return
  }

  const owner = (connectionId ?? connection?.connectionId ?? '').trim() || LOCAL_CONNECTION_ID
  persistString(`${QUEUED_PICK_KEY}${composerScopeForOwner(owner, profile)}`, null)
}
