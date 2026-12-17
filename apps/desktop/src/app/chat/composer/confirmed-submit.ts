/**
 * A confirmed external submit (`host.composer.submitConfirmed`): one send whose result is the
 * backend's admission of THIS prompt, never a busy flag or a session id appearing on screen.
 *
 * The request carries a `verify` the claiming composer runs at the send's linearization point
 * (route + model still the ones the caller showed the user) and a `settle` that receives exactly
 * one result. Accepted means the submit's own `onAccepted` admission callback fired. Anything
 * else is `unconfirmed` once the text may have left (never retried), or `unavailable` /
 * `mismatch` when nothing was sent. Unlike a plain external submit, a confirmed one is never
 * steered into a running turn and never queued: a busy or paused composer refuses it.
 */

export interface ComposerConfirmedIdentity {
  connectionId: string
  model: string
  profile: string
}

export type ComposerConfirmedResult =
  | { runtimeSessionId: string; status: 'accepted'; storedSessionId: null | string }
  | { actual?: Partial<ComposerConfirmedIdentity>; reason: 'model' | 'route'; status: 'mismatch' }
  | {
      reason: 'busy' | 'invalid' | 'no-composer' | 'unsupported-address'
      status: 'unavailable'
    }
  | { reason: 'delivery-unknown' | 'not-admitted' | 'rejected' | 'timeout'; status: 'unconfirmed' }

export interface ConfirmedSubmitGuard {
  readonly expect: Readonly<ComposerConfirmedIdentity>
  /** The caller may time out while a gateway starts. Never initiate a send after settlement. */
  isSettled?: () => boolean
  /** Runs synchronously in the claiming composer right before it sends; non-null refuses. */
  verify: () => ComposerConfirmedResult | null
  /** Receives the single result; later calls are ignored by the caller's once-guard. */
  settle: (result: ComposerConfirmedResult) => void
}

export interface ConfirmedSubmitHandle extends ConfirmedSubmitGuard {
  /** Set by the composer that took the request, so the requester can tell an unclaimed bus. */
  claimed?: boolean
}

type DispatchSubmit = (
  text: string,
  attachments: [],
  displayKind: undefined,
  target: {
    confirmed: ConfirmedSubmitGuard
    onAccepted: (identity: { runtimeSessionId: string; storedSessionId: null | string }) => void
    onDeliveryUnknown: () => void
  },
  onRejected: () => void
) => Promise<unknown>

/**
 * The composer side. `busy`/`paused` are read as the request arrives; either refuses with
 * nothing sent (a plain external submit would steer or queue, which the caller could not
 * confirm). The draft and its attachments are untouched: the request brings its own text.
 */
export function runConfirmedExternalSubmit(
  handle: ConfirmedSubmitHandle,
  text: string,
  state: { busy: boolean; paused: boolean },
  dispatchSubmit: DispatchSubmit
) {
  if (handle.claimed) {
    return
  }

  handle.claimed = true

  if (state.busy || state.paused) {
    handle.settle({ reason: 'busy', status: 'unavailable' })

    return
  }

  const refusal = handle.verify()

  if (refusal) {
    handle.settle(refusal)

    return
  }

  let uncertain = false
  let rejected = false

  void dispatchSubmit(
    text,
    [],
    undefined,
    {
      confirmed: Object.freeze({ expect: handle.expect, isSettled: handle.isSettled, settle: handle.settle, verify: handle.verify }),
      onAccepted: ({ runtimeSessionId, storedSessionId }) =>
        handle.settle({ runtimeSessionId, status: 'accepted', storedSessionId }),
      onDeliveryUnknown: () => {
        uncertain = true
      }
    },
    // Never back into the queue or the draft: the caller reports it and the user decides.
    () => {
      rejected = true
    }
  ).finally(() =>
    // Settles only if `onAccepted` did not: a slash command answered locally, a queued
    // kickoff, a refusal after an uncertain delivery. None of them is this prompt's admission.
    handle.settle({
      reason: uncertain ? 'delivery-unknown' : rejected ? 'rejected' : 'not-admitted',
      status: 'unconfirmed'
    })
  )
}
