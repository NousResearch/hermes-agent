/**
 * Restores a popped-out Browser's temporary viewport when the turn that set it
 * settles. The pop-out window holds the lease but not the chat's turn state,
 * so the chat window (which forwarded the request and sees the turn) owns the
 * restore: it remembers which turn sized the pop-out and sends it `reset` once
 * that runtime is idle, Stop included.
 *
 * The pop-out can answer late. A reply for a turn that already settled
 * restores at once, even when the same chat's next turn is already running:
 * the size belonged to the stopped turn, not to the new one.
 */

import type { PreviewOwner } from '@/store/preview-ownership'
import { ownerIdentity } from '@/store/preview-ownership'
import { $sessionStates } from '@/store/session-states'

import { requestPopoutPreviewAct } from './preview-popout-bridge'
import { settledViewportTabs } from './preview-viewport'

type Forwarded = { owner: PreviewOwner | undefined; runtimeId: string }
type States = Readonly<Record<string, { busy: boolean }>>

/** Which turn a forwarded request belongs to: its runtime's settle count then. */
export type PopoutTurnMark = { runtimeId: string; settles: number }

let forwarded: Record<string, Forwarded> = {}
let stopListening: (() => void) | undefined

// Turns seen to settle per runtime (busy → idle edges), so a late reply can
// tell its own turn from the same chat's next one.
const settles: Record<string, number> = {}
let wasBusy: Record<string, boolean> = {}

function countSettles(states: States): void {
  for (const runtimeId of Object.keys(wasBusy)) {
    if (wasBusy[runtimeId] && !states[runtimeId]?.busy) {
      settles[runtimeId] = (settles[runtimeId] ?? 0) + 1
    }
  }

  wasBusy = Object.fromEntries(Object.entries(states).map(([id, state]) => [id, state.busy]))
}

countSettles($sessionStates.get())
$sessionStates.listen(countSettles)

/** Mark the turn `owner`'s request was forwarded in (before the pop-out answers). */
export function popoutTurnMark(owner: PreviewOwner | undefined): PopoutTurnMark | undefined {
  const runtimeId = ownerIdentity(owner ?? null).runtimeId

  return runtimeId ? { runtimeId, settles: settles[runtimeId] ?? 0 } : undefined
}

/** A viewport the pop-out applied for `owner`'s turn: reset it when that turn
 *  ends — at once when that turn already settled before the pop-out answered
 *  (Stop), whether or not the chat has started another. The reset carries
 *  `owner`, so the pop-out clears only that chat's leases. */
export function notePopoutViewport(owner: PreviewOwner | undefined, mark?: PopoutTurnMark): void {
  const runtimeId = ownerIdentity(owner ?? null).runtimeId

  if (!runtimeId) {
    return
  }

  if (mark?.runtimeId === runtimeId && (settles[runtimeId] ?? 0) !== mark.settles) {
    void requestPopoutPreviewAct({ kind: 'viewport', reset: true }, owner).catch(() => {})

    return
  }

  forwarded = { ...forwarded, [runtimeId]: { owner, runtimeId } }
  stopListening ??= $sessionStates.listen(restoreSettledPopouts)
  restoreSettledPopouts($sessionStates.get())
}

/** A reset the agent sent itself leaves nothing for turn end to restore. */
export function forgetPopoutViewport(owner: PreviewOwner | undefined): void {
  const runtimeId = ownerIdentity(owner ?? null).runtimeId

  if (runtimeId && forwarded[runtimeId]) {
    const { [runtimeId]: _gone, ...rest } = forwarded
    forwarded = rest
  }
}

function restoreSettledPopouts(states: States): void {
  for (const runtimeId of settledViewportTabs(forwarded, states)) {
    const { owner } = forwarded[runtimeId]
    forgetPopoutViewport(owner)
    void requestPopoutPreviewAct({ kind: 'viewport', reset: true }, owner).catch(() => {})
  }

  if (!Object.keys(forwarded).length) {
    stopListening?.()
    stopListening = undefined
  }
}
