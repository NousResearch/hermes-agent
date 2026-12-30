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
 *  was sent / none came back / there is no evidence (also every receipt this client cannot read).
 *  `ran_separately` / `ran_separately_failed`: the steer never reached the turn, but the queue then
 *  ran the message as its own turn, which completed / failed. Delivered either way, so never "not
 *  sent". None of them says the correction was applied. */
export type LostSteerOutcome =
  | 'consumed'
  | 'needs_confirmation'
  | 'ran_separately'
  | 'ran_separately_failed'
  | 'steered'
  | 'unknown'

/** Why a pending recheck woke: the chat's turn settled, the owner's socket came back, or the
 *  admission's card moved in the owner's pending fanout. */
export type ReceiptRecheckWake = 'changed' | 'reconnected' | 'settled'

/** Owner refusals of `prompt.steer_queued` answered before the row was touched
 *  (gateway/session_queued_controls.py::steer_queued): the admission stays queued, so the steer
 *  provably never landed. Any other failure (a dropped socket, a timeout, storage_unavailable
 *  after a possible commit) leaves delivery open, and only the owner's receipt can close it. */
const NEVER_LANDED = new Set([
  'not_found',
  'permission_denied',
  'session_idle',
  'steer_unavailable',
  'unsupported_control'
])

/** Explicit gateway refusals that answer definitively before steering without implying a dropped
 *  connection (e.g., the queued prompt already started running on its own, or the route/epoch
 *  rejected the request). Rethrown immediately so the composer surfaces the refusal promptly. */
const EXPLICIT_REFUSALS = new Set([
  'admission_started',
  'profile_mismatch',
  'runtime_draining',
  'runtime_retired',
  'stale_epoch'
])

/** Reads per lost acknowledgement, the first included. Past the cap delivery is reported
 *  unconfirmed, never as not sent. */
export const MAX_RECEIPT_READS = 8

/** Wall-clock bound on one reconciliation, reads and waits together: an owner that never answers
 *  and a turn that never moves end it as delivery unconfirmed, releasing every listener. */
export const RECEIPT_RECHECK_WINDOW_MS = 5 * 60_000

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

interface ReceiptRecheckWatch {
  /** The first wake since the previous call: one that landed during a read resolves at once, so
   *  the read that may predate it is repeated. Null once the watch ended. */
  next(): Promise<ReceiptRecheckWake | null>
  /** Resolves when the watch ends: the owner changed, the window elapsed, or it was cancelled. */
  readonly ended: Promise<null>
  close(): void
}

/** Watch the events that can change what the receipt says, armed BEFORE the first read and kept
 *  across reads so nothing between a read's send and its answer is missed. It ends on its own when
 *  the chat's owner is no longer `ownerKey` (its evidence would prove nothing about this steer),
 *  after `RECEIPT_RECHECK_WINDOW_MS`, or on `signal`; ending releases every listener and the timer. */
function watchReceiptRechecks(
  queueSessionKey: string,
  admissionId: string,
  ownerKey: string,
  signal: AbortSignal
): ReceiptRecheckWatch {
  const snapshot = () => ({
    card: cardStatus(queueSessionKey, admissionId),
    online: ownerOnline(queueSessionKey),
    owner: ownerIdentity(queueSessionKey),
    working: chatWorking(queueSessionKey)
  })

  let last = snapshot()
  let latched: ReceiptRecheckWake | null = null
  let waiter: ((wake: ReceiptRecheckWake | null) => void) | null = null
  let closed = false
  let markEnded!: (value: null) => void
  const ended = new Promise<null>(resolve => (markEnded = resolve))
  const stops: (() => void)[] = []

  const close = () => {
    if (!closed) {
      closed = true
      stops.splice(0).forEach(stop => stop())
      waiter?.(null)
      waiter = null
      markEnded(null)
    }
  }

  const check = () => {
    if (closed) {
      return
    }

    const now = snapshot()

    if (now.owner !== ownerKey) {
      return close()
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

    if (wake && waiter) {
      const wakeUp = waiter
      waiter = null
      wakeUp(wake)
    } else if (wake) {
      latched ??= wake
    }
  }

  for (const store of [
    $workingSessionIds,
    $sessions,
    $sessionTiles,
    $connectionSockets,
    $gatewayState,
    $queuedPromptsBySession
  ]) {
    stops.push(store.listen(check))
  }

  const timer = setTimeout(close, RECEIPT_RECHECK_WINDOW_MS)
  stops.push(() => clearTimeout(timer))
  signal.addEventListener('abort', close, { once: true })
  stops.push(() => signal.removeEventListener('abort', close))

  if (signal.aborted) {
    close()
  }

  return {
    close,
    ended,
    next() {
      if (closed) {
        return Promise.resolve(null)
      }

      const wake = latched
      latched = null

      return wake ? Promise.resolve(wake) : new Promise(resolve => (waiter = resolve))
    }
  }
}

type Verdict = LostSteerOutcome | 'not_sent' | 'pending'

/** A terminal admission's outcome (gateway/session_authority.py settlements) as the steer's
 *  verdict. `interrupted` reads the steer's evidence instead; only `cancelled` (withdrawn) proves
 *  the message reached no turn at all. An outcome missing from this table reads as unconfirmed. */
const SETTLED_AS: Partial<Record<string, Verdict>> = {
  cancelled: 'not_sent',
  completed: 'ran_separately',
  failed: 'ran_separately_failed',
  steered: 'steered'
}

/** One receipt read against the steer's failure. `pending`: delivery is still open (the read
 *  failed, the admission is still queued after an ambiguous failure, or it is in transfer), so wait
 *  and read again. Only the owner's answer closes it: the local turn state can lag the owner, so an
 *  idle-looking chat never turns a lost acknowledgement into "not sent". A receipt this client
 *  cannot read (an unknown status or outcome) is unconfirmed, never "not sent" and never waited on. */
function classify(receipt: PromptReceiptResult | null, refused: boolean): Verdict {
  if (!receipt) {
    return 'pending'
  }

  if (receipt.status === 'terminal') {
    if (receipt.outcome === 'interrupted') {
      return receipt.steer_evidence ?? 'unknown'
    }

    return (receipt.outcome && SETTLED_AS[receipt.outcome]) || 'unknown'
  }

  if (receipt.status === 'queued') {
    // A refusal kept it queued. After an ambiguous failure the steer may still reach the turn, or
    // the queue may run it on its own: the card moving or the turn settling says which.
    return refused ? 'not_sent' : 'pending'
  }

  // started: in transfer (steering) or running, its turn decides. `unknown` (lost to an owner
  // restart) and any status this client does not know never settle by themselves.
  return receipt.status === 'started' ? 'pending' : 'unknown'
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

const ENDED = Symbol('ended')

async function reconcileLostSteer(
  sessionId: string | null | undefined,
  queueSessionKey: string,
  admissionId: string,
  request: GatewayRequest,
  steerError: unknown,
  ownerBefore: string,
  signal: AbortSignal
): Promise<LostSteerOutcome> {
  const reason = jsonRpcErrorReason(steerError)
  const refused = typeof reason === 'string' && NEVER_LANDED.has(reason)
  const watch = watchReceiptRechecks(queueSessionKey, admissionId, ownerBefore, signal)

  try {
    for (let read = 1; ; read++) {
      // Owner checked before each read and after it: evidence from a backend that no longer owns
      // this chat (or about another admission) proves nothing about where the steer went.
      if (signal.aborted || ownerIdentity(queueSessionKey) !== ownerBefore) {
        return 'unknown'
      }

      // A read that never answers is bounded by the watch's window, and a cancel ends it at once.
      const receipt = await Promise.race([
        readReceipt(sessionId, queueSessionKey, admissionId, request),
        watch.ended.then((): typeof ENDED => ENDED)
      ])

      if (
        receipt === ENDED ||
        signal.aborted ||
        ownerIdentity(queueSessionKey) !== ownerBefore ||
        (receipt && receipt.admission_id !== admissionId)
      ) {
        return 'unknown'
      }

      const verdict = classify(receipt, refused)

      if (verdict === 'not_sent') {
        throw steerError
      }

      if (verdict !== 'pending') {
        return verdict
      }

      if (read >= MAX_RECEIPT_READS || !(await watch.next())) {
        return 'unknown'
      }
    }
  } finally {
    watch.close()
  }
}

// One reconciliation per admission: a second Steer on a card whose first is unresolved joins it
// instead of sending again.
const inFlight = new Map<string, { controller: AbortController; outcome: Promise<LostSteerOutcome> }>()

const reconciliationKey = (queueSessionKey: string, admissionId: string) => `${queueSessionKey}\u0000${admissionId}`

/** Stop waiting on a lost Steer's receipt: its listeners and timer are released, no further read
 *  is sent, and the open reconciliation resolves as delivery unconfirmed. The steer request itself
 *  cannot be recalled: cancelled before it answers, the card keeps joining it until it does, and
 *  then reads nothing. A no-op once it closed. */
export function cancelLostSteerReconciliation(queueSessionKey: string, admissionId: string): void {
  inFlight.get(reconciliationKey(queueSessionKey, admissionId))?.controller.abort()
}

/** Steer a server-queued admission; if the acknowledgement is lost, ask the SAME owner what the
 *  admission reached instead of guessing, and while that stays open (offline, still queued, in
 *  transfer) ask again when the turn settles, the owner reconnects or the card moves, including
 *  when that happens while a read is in flight. Bounded by `RECEIPT_RECHECK_WINDOW_MS` and
 *  `MAX_RECEIPT_READS`, and cancellable. Never re-sends: every follow-up is a read. Rejects with the
 *  steer's own error only when the message provably reached no turn (no owner, a refusal that kept
 *  it queued, withdrawn); a message the queue ran as its own turn reports that, and every
 *  ambiguous end reports delivery unconfirmed. */
export function steerQueuedPromptReconciled(
  sessionId: string | null | undefined,
  queueSessionKey: string,
  admissionId: string,
  request: GatewayRequest
): Promise<LostSteerOutcome> {
  const key = reconciliationKey(queueSessionKey, admissionId)
  const pending = inFlight.get(key)

  if (pending) {
    return pending.outcome
  }

  const ownerBefore = ownerIdentity(queueSessionKey)
  const controller = new AbortController()
  let steerAnswered = false

  const run = steerQueuedPrompt(sessionId, queueSessionKey, admissionId, request).then(
    (): LostSteerOutcome => 'steered',
    (steerError: unknown) => {
      steerAnswered = true

      const reason = jsonRpcErrorReason(steerError)

      if (isSessionOwnerResolutionError(steerError) || (typeof reason === 'string' && EXPLICIT_REFUSALS.has(reason))) {
        throw steerError
      }

      return reconcileLostSteer(
        sessionId,
        queueSessionKey,
        admissionId,
        request,
        steerError,
        ownerBefore,
        controller.signal
      )
    }
  )

  const entry = { controller, outcome: run }

  entry.outcome = run.finally(() => {
    if (inFlight.get(key) === entry) {
      inFlight.delete(key)
    }
  })
  inFlight.set(key, entry)

  // Cancelled while reading: free the card for a fresh Steer at once. Cancelled while the steer
  // itself is unanswered: keep joining until it answers, so a second Steer never sends it twice.
  controller.signal.addEventListener(
    'abort',
    () => {
      if (steerAnswered && inFlight.get(key) === entry) {
        inFlight.delete(key)
      }
    },
    { once: true }
  )

  return entry.outcome
}
