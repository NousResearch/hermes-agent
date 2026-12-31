import { atom } from 'nanostores'
import type { ReactNode } from 'react'

import { getApiRequestConnection, getApiRequestProfile } from '@/api/client'

export interface ConfirmRequest {
  title: string
  description?: ReactNode
  confirmLabel?: string
  busyLabel?: string
  doneLabel?: string
  details?: { label: string; value: string }[]
  onConfirm?: () => Promise<void>
  cancelLabel?: string
  destructive?: boolean
  /** Open on Cancel in the classic shell too (ConfirmDialog's safeDefault). */
  safeDefault?: boolean
  /** Over every other surface: the app waits for this answer (ConfirmDialog's overEverything). */
  overEverything?: boolean
  /** A third, non-destructive way out beside Cancel (ConfirmDialog's
   *  secondaryAction), so niche flows keep their escape hatch in the shared
   *  dialog instead of mounting a sidebar-local copy that unmounts on resize. */
  secondaryAction?: { label: string; onClick: () => void }
}

export interface PendingConfirm extends ConfirmRequest {
  id: number
  resolve: (confirmed: boolean) => void
  phase?: 'running' | 'done'
}

export const $confirmRequest = atom<null | PendingConfirm>(null)
let nextRequestId = 0

// Imperative front door to ConfirmDialog, for handlers that want the answer
// inline the way window.confirm gave it — `if (!ok) return`. Pass onConfirm
// to use the shared dialog's progress, completion and inline error states.
export function confirm(request: ConfirmRequest): Promise<boolean> {
  // An action already in progress must not lose its owner or completion UI.
  if ($confirmRequest.get()?.phase) {
    return Promise.resolve(false)
  }

  // One modal at a time: a second ask supersedes an unanswered question.
  settleConfirm(false)

  return new Promise<boolean>(resolve => {
    $confirmRequest.set({ ...request, id: ++nextRequestId, resolve })
  })
}

// The window's ambient (connection, profile) request scope, as one comparable value.
const ambientScope = () => `${getApiRequestConnection() ?? ''}\0${getApiRequestProfile() ?? ''}`

/** `confirm` for an action whose target rides the window's ambient (connection, profile) scope. A
 *  switch that finishes while the dialog is open moves that target, so the answer is then a no: a
 *  dialog naming one machine or profile never acts on another. */
export async function confirmInScope(request: ConfirmRequest): Promise<boolean> {
  const asked = ambientScope()

  return (await confirm(request)) && ambientScope() === asked
}

/** Run the captured request, not a replacement that arrived during I/O. */
export async function runConfirm(pending: PendingConfirm): Promise<void> {
  if ($confirmRequest.get() !== pending || pending.phase) {
    return
  }

  if (!pending.onConfirm) {
    settleConfirm(true, pending)

    return
  }

  pending.phase = 'running'

  try {
    await pending.onConfirm()
    pending.phase = 'done'
  } catch (error) {
    delete pending.phase
    throw error
  }
}

/** Answer the open request, if there still is one. Idempotent. */
export function settleConfirm(confirmed: boolean, expected?: PendingConfirm): void {
  const pending = $confirmRequest.get()

  if (!pending || pending.phase === 'running' || (expected && pending !== expected)) {
    return
  }

  $confirmRequest.set(null)
  pending.resolve(confirmed)
}
