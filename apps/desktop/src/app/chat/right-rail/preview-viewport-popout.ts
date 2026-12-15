/**
 * Restores a popped-out Browser's temporary viewport when the turn that set it
 * ends. The pop-out window holds the lease but not the chat's turn state, so
 * the chat window (which forwarded the request and sees the turn) owns the
 * restore: it remembers which turn sized the pop-out and sends it `reset` once
 * that turn is over (`preview-viewport-turn.ts`: Stop, a newer turn, or an
 * idle turn the backend no longer runs; a reconnect's cleared `busy` is not).
 *
 * Every forwarded request is its own lease, numbered when it is sent. The
 * pop-out can answer late and out of order: only the newest answer per chat
 * counts, so an older request's reply never drops or replaces a newer size.
 * A reply for a turn that is already over restores at once, even when the same
 * chat's next turn is running: the size belonged to the stopped turn.
 */

import type { PreviewActAction, PreviewActResult } from '@/lib/preview-act/types'
import type { PreviewOwner } from '@/store/preview-ownership'
import { ownerIdentity } from '@/store/preview-ownership'
import { $sessionStates } from '@/store/session-states'

import { requestPopoutPreviewAct } from './preview-popout-bridge'
import { currentTurnId, endFinishedTurns, type TurnBound, type TurnStates } from './preview-viewport-turn'

/** One forwarded viewport request: its chat, turn and send order. */
export interface PopoutLease extends TurnBound {
  owner: PreviewOwner | undefined
  runtimeId: string
  seq: number
}

let forwarded: Record<string, PopoutLease> = {}
let stopListening: (() => void) | undefined
const newestSeq: Record<string, number> = {}
let sentSeq = 0

/** The lease a request forwarded now would hold (taken before the pop-out answers). */
export function popoutLease(owner: PreviewOwner | undefined): PopoutLease | undefined {
  const runtimeId = ownerIdentity(owner ?? null).runtimeId

  return runtimeId ? { owner, runtimeId, seq: ++sentSeq, turnId: currentTurnId(runtimeId) } : undefined
}

/** True for an answer newer than every one already applied for its chat. */
function newest(lease: PopoutLease): boolean {
  if (lease.seq <= (newestSeq[lease.runtimeId] ?? 0)) {
    return false
  }

  newestSeq[lease.runtimeId] = lease.seq

  return true
}

function drop(runtimeId: string): void {
  const { [runtimeId]: _gone, ...rest } = forwarded
  forwarded = rest

  if (!Object.keys(forwarded).length) {
    stopListening?.()
    stopListening = undefined
  }
}

function restoreFinishedPopouts(states: TurnStates): void {
  endFinishedTurns(forwarded, states, (runtimeId, lease) => {
    if (forwarded[runtimeId] === lease) {
      drop(runtimeId)
      void requestPopoutPreviewAct({ kind: 'viewport', reset: true }, lease.owner).catch(() => {})
    }
  })
}

/** The pop-out applied `lease`'s size: reset it when that turn ends (at once
 *  when it already has). The reset carries the owner, so the pop-out clears
 *  only that chat's leases. */
export function notePopoutViewport(lease: PopoutLease | undefined): void {
  if (!lease || !newest(lease)) {
    return
  }

  forwarded = { ...forwarded, [lease.runtimeId]: lease }
  stopListening ??= $sessionStates.listen(restoreFinishedPopouts)
  restoreFinishedPopouts($sessionStates.get())
}

/** The agent reset the pop-out itself: nothing is left for turn end to restore. */
export function forgetPopoutViewport(lease: PopoutLease | undefined): void {
  if (lease && newest(lease) && forwarded[lease.runtimeId]) {
    drop(lease.runtimeId)
  }
}

/** Forward `action` to the popped-out Browser (null = no pop-out answered),
 *  keeping the viewport bookkeeping above. */
export async function actInPopout(
  action: PreviewActAction,
  owner: PreviewOwner | undefined
): Promise<null | PreviewActResult> {
  const lease = action.kind === 'viewport' ? popoutLease(owner) : undefined
  const remote = await requestPopoutPreviewAct(action, owner)

  if (remote && action.reset) {
    forgetPopoutViewport(lease)
  } else if (remote?.success) {
    notePopoutViewport(lease)
  }

  return remote
}
