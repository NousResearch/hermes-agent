import type { ComposerConfirmedResult, ConfirmedSubmitGuard } from '@/app/chat/composer/confirmed-submit'
import { normalizeProfileKey } from '@/store/profile'
import { $connection } from '@/store/session'
import { isSessionOwnerRoute } from '@/store/session-request-router'
import { $sessionStates, knownOwnerForSession } from '@/store/session-states'

import type { SubmissionDestination } from './submission-destination'

/**
 * The send-side half of a confirmed submit (`SubmitTextOptions.confirmed`): the composer verified
 * the fresh draft's agent and model when it took the request; these checks hold the prompt to
 * exactly that identity until `prompt.submit` leaves. They read the delivery's own session (its
 * published owner and model), never the ambient new-chat draft, so a follow-up into a chat this
 * flow just created (a `/learn` kickoff) is judged on that chat, not on whatever is now on screen.
 */

/** Nothing sent: the send would have queued, steered or waited behind a running turn. */
export const CONFIRMED_BUSY: ComposerConfirmedResult = { reason: 'busy', status: 'unavailable' }

/** Nothing sent: the submit resolved into an existing chat instead of a fresh one. */
export const CONFIRMED_EXISTING_CHAT: ComposerConfirmedResult = { reason: 'route', status: 'mismatch' }

type Confirmed = Pick<ConfirmedSubmitGuard, 'settle'> | undefined

/** A confirmed submit is one fresh admission or nothing: never queued behind, steered into or retried
 *  against a running turn. True when `wouldWait` says it would, after settling it busy. */
export function refuseConfirmedBusy(confirmed: Confirmed, wouldWait: () => boolean): boolean {
  if (!confirmed || !wouldWait()) {
    return false
  }

  confirmed.settle(CONFIRMED_BUSY)

  return true
}

/** Without an explicit follow-up runtime, a confirmed submit only ever creates its chat: any runtime
 *  or stored chat it would resolve into is an existing conversation. True after settling it so. */
export function refuseConfirmedExistingChat(
  confirmed: Confirmed,
  followUpRuntimeId: null | string | undefined,
  resolvesInto: readonly (null | string | undefined)[]
): boolean {
  if (!confirmed || followUpRuntimeId || !resolvesInto.some(Boolean)) {
    return false
  }

  confirmed.settle(CONFIRMED_EXISTING_CHAT)

  return true
}

/** The agent a send to `runtimeId` lands on: its published owner route, else the captured socket. */
function deliveryOwner(runtimeId: string, destination: SubmissionDestination) {
  const owner = knownOwnerForSession(runtimeId)
  const route = isSessionOwnerRoute(owner) ? owner : destination.source
  const connection = $connection.get()
  const ambient = String(connection?.connectionId || (connection?.mode === 'local' ? 'local' : '')).trim()

  return {
    connectionId: String(route.connectionId ?? '').trim() || ambient,
    profile: normalizeProfileKey(route.profile)
  }
}

/** Whether `runtimeId` already holds a user turn other than this send's own optimistic bubble. */
function holdsEarlierUserTurn(runtimeId: string, optimisticId: string): boolean {
  return Boolean(
    $sessionStates.get()[runtimeId]?.messages.some(message => message.role === 'user' && message.id !== optimisticId)
  )
}

export interface ConfirmedDelivery {
  destination: SubmissionDestination
  optimisticId: string
  /** The runtime this confirmed send was bound to: the chat its create minted, or the follow-up's. */
  pinnedRuntimeId: string
  /** No create in this submit verified the model (a follow-up): an unreported model refuses. */
  requireModel: boolean
  runtimeId: string
}

/**
 * Null when `prompt.submit` may leave for `runtimeId` now; else the mismatch to settle with nothing
 * sent. A recovery that moved the send to another runtime, an owner other than the expected agent,
 * a chat that already holds a user turn, or a model that changed since the request all refuse.
 */
export function confirmedDeliveryRefusal(
  guard: Pick<ConfirmedSubmitGuard, 'expect'>,
  delivery: ConfirmedDelivery
): ComposerConfirmedResult | null {
  const { expect } = guard
  const owner = deliveryOwner(delivery.runtimeId, delivery.destination)

  if (
    delivery.runtimeId !== delivery.pinnedRuntimeId ||
    owner.profile !== expect.profile.trim() ||
    owner.connectionId !== String(expect.connectionId ?? '').trim() ||
    holdsEarlierUserTurn(delivery.runtimeId, delivery.optimisticId)
  ) {
    return { actual: owner, reason: 'route', status: 'mismatch' }
  }

  const model = $sessionStates.get()[delivery.runtimeId]?.model?.trim() ?? ''

  if (model ? model !== expect.model.trim() : delivery.requireModel) {
    return { actual: { model }, reason: 'model', status: 'mismatch' }
  }

  return null
}

/** The send's linearization point (nothing awaits between this and `prompt.submit`): true after
 *  settling the mismatch when a confirmed send may not leave. An unconfirmed send always may. */
export function refuseConfirmedDelivery(
  confirmed: (Pick<ConfirmedSubmitGuard, 'expect' | 'isSettled'> & NonNullable<Confirmed>) | undefined,
  delivery: ConfirmedDelivery
): boolean {
  if (confirmed?.isSettled?.()) {
    return true
  }

  const refusal = confirmed ? confirmedDeliveryRefusal(confirmed, delivery) : null

  if (refusal) {
    confirmed?.settle(refusal)
  }

  return Boolean(refusal)
}

/** Settles a confirmed send whose receipt was not a fresh admission; that refusal, else null. */
export function settleConfirmedReceipt(
  confirmed: Confirmed,
  result: Parameters<typeof confirmedReceiptRefusal>[0]
): ComposerConfirmedResult | null {
  const refusal = confirmed ? confirmedReceiptRefusal(result) : null

  if (refusal) {
    confirmed?.settle(refusal)
  }

  return refusal
}

/** A receipt that is not a fresh admission of THIS prompt (forwarded to an owner FIFO, deduped,
 *  lost, or answered by a voice stop phrase): it may have left, but it was not admitted as asked. */
export function confirmedReceiptRefusal(
  result: { forwarded?: boolean | null; status?: string; voice_stopped?: boolean } | undefined
): ComposerConfirmedResult | null {
  const fresh = result?.status === 'started' || result?.status === 'queued'

  return !fresh || result?.forwarded === true || result?.voice_stopped === true
    ? { reason: 'not-admitted', status: 'unconfirmed' }
    : null
}
