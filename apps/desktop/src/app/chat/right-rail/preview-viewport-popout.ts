/**
 * Restores a popped-out Browser's temporary viewport when the turn that set it
 * settles. The pop-out window holds the lease but not the chat's turn state,
 * so the chat window (which forwarded the request and sees the turn) owns the
 * restore: it remembers which turn sized the pop-out and sends it `reset` once
 * that runtime is idle, Stop included.
 */

import type { PreviewOwner } from '@/store/preview-ownership'
import { ownerIdentity } from '@/store/preview-ownership'
import { $sessionStates } from '@/store/session-states'

import { requestPopoutPreviewAct } from './preview-popout-bridge'
import { settledViewportTabs } from './preview-viewport'

type Forwarded = { owner: PreviewOwner | undefined; runtimeId: string }

let forwarded: Record<string, Forwarded> = {}
let stopListening: (() => void) | undefined

/** A viewport the pop-out applied for `owner`'s turn: reset it when that turn
 *  ends — at once when Stop already landed before the pop-out answered. The
 *  reset carries `owner`, so the pop-out clears only that chat's leases. */
export function notePopoutViewport(owner: PreviewOwner | undefined): void {
  const runtimeId = ownerIdentity(owner ?? null).runtimeId

  if (!runtimeId) {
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

function restoreSettledPopouts(states: Readonly<Record<string, { busy: boolean }>>): void {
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
