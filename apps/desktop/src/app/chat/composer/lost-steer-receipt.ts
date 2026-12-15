import { jsonRpcErrorReason, type PromptReceiptResult } from '@hermes/shared'

import type { GatewayRequest } from '@/app/session/hooks/use-prompt-actions/utils'
import { $queuedPromptsBySession } from '@/store/composer-queue'
import { $connectionSockets } from '@/store/connection-sockets'
import { $gatewayState, $sessions } from '@/store/session'
import { isSessionOwnerResolutionError } from '@/store/session-owner-resolution'
import { isSessionOwnerRoute } from '@/store/session-request-router'
import {
  $sessionTiles,
  $workingSessionIds,
  knownOwnerForSession,
  requestForOwnedSession,
  storedSessionIdForRuntimeId
} from '@/store/session-states'

import { steerQueuedPrompt } from './discard-lost-prompt'

/** What a Steer whose acknowledgement never arrived actually reached, read back from the owner's
 *  durable `prompt.receipt`. `steered`: it landed in the live turn. `consumed` / `needs_confirmation`
 *  / `unknown`: it was steered into a turn that then ended, and a model response came back after it
 *  was sent / none came back / there is no evidence. Neither says the correction was applied. */
export type LostSteerOutcome = 'consumed' | 'needs_confirmation' | 'steered' | 'unknown'

/** Why a pending recheck woke: the chat's turn settled, the owner's socket came back, or the
 *  admission's card moved in the owner's pending fanout. */
export type ReceiptRecheckWake = 'changed' | 'reconnected' | 'settled'

/** Owner refusals of `prompt.steer_queued` answered before the row was touched
 *  (gateway/session_queued_controls.py::steer_queued): the admission stays queued, so the steer
 *  provably never landed. Any other failure (a dropped socket, a timeout, storage_unavailable
 *  after a possible commit) leaves delivery open, and only the owner's receipt can close it. */
const NEVER_LANDED = new Set(['not_found', 'permission_denied', 'session_idle', 'steer_unavailable', 'unsupported_control'])

/** Reads per lost acknowledgement, the first included. Each later read waits for an event, never a
 *  clock; past the cap delivery is reported unconfirmed, never as not sent. */
export const MAX_RECEIPT_READS = 8

const ownerIdentity = (queueSessionKey: string) => JSON.stringify(knownOwnerForSession(queueSessionKey) ?? null)

const storedKey = (queueSessionKey: string) => storedSessionIdForRuntimeId(queueSessionKey) ?? queueSessionKey

const chatWorking = (queueSessionKey: string) => $workingSessionIds.get().includes(storedKey(queueSessionKey))

/** Whether the socket that serves this chat's owner is open: its pooled connection's own sockets
 *  when this window holds any, else the primary socket. */
function ownerOnline(queueSessionKey: string): boolean {
  const owner = knownOwnerForSession(queueSessionKey)
  const socket = isSessionOwnerRoute(owner) ? $connectionSockets.get()[owner.connectionId] : undefined

  return socket ? socket === 'open' : $gatewayState.get() === 'open'
}

const cardStatus = (queueSessionKey: string, admissionId: string) =>
  $queuedPromptsBySession.get()[queueSessionKey]?.find(entry => entry.id === admissionId)?.serverStatus ?? 'gone'

/** Resolve on the next event that can change what the receipt says, or null once the chat's owner
 *  is no longer `ownerKey` (its evidence would prove nothing about this steer). Store listeners
 *  only, no timer; every listener is released the moment it resolves. */
export function nextReceiptRecheck(
  queueSessionKey: string,
  admissionId: string,
  ownerKey: string
): Promise<ReceiptRecheckWake | null> {
  const snapshot = () => ({
    card: cardStatus(queueSessionKey, admissionId),
    online: ownerOnline(queueSessionKey),
    owner: ownerIdentity(queueSessionKey),
    working: chatWorking(queueSessionKey)
  })

  let last = snapshot()

  return new Promise(resolve => {
    let done = false
    const stops: (() => void)[] = []

    const finish = (wake: ReceiptRecheckWake | null) => {
      if (!done) {
        done = true
        stops.splice(0).forEach(stop => stop())
        resolve(wake)
      }
    }

    const check = () => {
      const now = snapshot()

      if (now.owner !== ownerKey) {
        return finish(null)
      }

      const wake: ReceiptRecheckWake | null =
        last.working && !now.working
          ? 'settled'
          : !last.online && now.online
            ? 'reconnected'
            : now.card !== last.card
              ? 'changed'
              : null

      last = now

      if (wake) {
        finish(wake)
      }
    }

    for (const store of [$workingSessionIds, $sessions, $sessionTiles, $connectionSockets, $gatewayState, $queuedPromptsBySession]) {
      stops.push(store.listen(check))
    }

    check()
  })
}

type Verdict = Exclude<LostSteerOutcome, 'steered'> | 'not_sent' | 'pending' | 'steered'

/** One receipt read against the steer's failure. `pending`: delivery is still open (the read
 *  failed, or the admission is queued under a live turn / in transfer), so wait and read again. */
function classify(receipt: PromptReceiptResult | null, refused: boolean, working: boolean): Verdict {
  if (!receipt) {
    return 'pending'
  }

  if (receipt.status === 'terminal') {
    if (receipt.outcome === 'steered') {
      return 'steered'
    }

    // Settled some other way (ran as its own turn, withdrawn): a steer settles only those two.
    return receipt.outcome === 'interrupted' ? (receipt.steer_evidence ?? 'unknown') : 'not_sent'
  }

  if (receipt.status === 'unknown') {
    return 'unknown' // lost to an owner restart: it never settles by itself
  }

  if (receipt.status === 'queued') {
    // A refusal kept it queued; an idle chat has no turn a steer could be in.
    return refused || !working ? 'not_sent' : 'pending'
  }

  return 'pending' // started: in transfer (steering) or running, its turn decides
}

async function readReceipt(
  sessionId: string | null | undefined,
  queueSessionKey: string,
  admissionId: string,
  request: GatewayRequest
): Promise<PromptReceiptResult | null> {
  try {
    return await requestForOwnedSession<PromptReceiptResult>(queueSessionKey, request, 'prompt.receipt', {
      session_id: sessionId ?? queueSessionKey,
      admission_id: admissionId
    })
  } catch {
    return null
  }
}

async function reconcileLostSteer(
  sessionId: string | null | undefined,
  queueSessionKey: string,
  admissionId: string,
  request: GatewayRequest,
  steerError: unknown,
  ownerBefore: string
): Promise<LostSteerOutcome> {
  const reason = jsonRpcErrorReason(steerError)
  const refused = typeof reason === 'string' && NEVER_LANDED.has(reason)

  for (let read = 1; ; read++) {
    // Owner checked before each read and after it: evidence from a backend that no longer owns this
    // chat (or about another admission) proves nothing about where the steer went.
    if (ownerIdentity(queueSessionKey) !== ownerBefore) {
      return 'unknown'
    }

    const receipt = await readReceipt(sessionId, queueSessionKey, admissionId, request)

    if (ownerIdentity(queueSessionKey) !== ownerBefore || (receipt && receipt.admission_id !== admissionId)) {
      return 'unknown'
    }

    const verdict = classify(receipt, refused, chatWorking(queueSessionKey))

    if (verdict === 'not_sent') {
      throw steerError
    }

    if (verdict !== 'pending') {
      return verdict
    }

    if (read >= MAX_RECEIPT_READS || !(await nextReceiptRecheck(queueSessionKey, admissionId, ownerBefore))) {
      return 'unknown'
    }
  }
}

// One reconciliation per admission: a second Steer on a card whose first is unresolved joins it
// instead of sending again.
const inFlight = new Map<string, Promise<LostSteerOutcome>>()

/** Steer a server-queued admission; if the acknowledgement is lost, ask the SAME owner what the
 *  admission reached instead of guessing, and while that stays open (offline, still queued under a
 *  live turn, in transfer) ask again when the turn settles, the owner reconnects or the card moves.
 *  Never re-sends: every follow-up is a read. Rejects with the steer's own error only when the steer
 *  provably never landed (no owner, a refusal, still queued on an idle chat, settled some other
 *  way); every ambiguous end reports delivery unconfirmed. */
export function steerQueuedPromptReconciled(
  sessionId: string | null | undefined,
  queueSessionKey: string,
  admissionId: string,
  request: GatewayRequest
): Promise<LostSteerOutcome> {
  const key = `${queueSessionKey}\u0000${admissionId}`
  const pending = inFlight.get(key)

  if (pending) {
    return pending
  }

  const ownerBefore = ownerIdentity(queueSessionKey)

  const run = steerQueuedPrompt(sessionId, queueSessionKey, admissionId, request).then(
    (): LostSteerOutcome => 'steered',
    (steerError: unknown) => {
      if (isSessionOwnerResolutionError(steerError)) {
        throw steerError
      }

      return reconcileLostSteer(sessionId, queueSessionKey, admissionId, request, steerError, ownerBefore)
    }
  )

  const tracked = run.finally(() => inFlight.delete(key))
  inFlight.set(key, tracked)

  return tracked
}
