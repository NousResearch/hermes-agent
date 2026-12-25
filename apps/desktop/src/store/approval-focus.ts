import { atom } from 'nanostores'

interface ApprovalFocusTarget {
  storedSessionId: string
  requestId: string
  isCurrent: () => boolean
}

interface ApprovalFocusOptions {
  focus?: 'approval'
  requestId?: string
  refreshInPlace?: boolean
  intent?: string
}

/** A short-lived navigation hint, never an approval response or persisted state. */
export const $approvalFocusTarget = atom<ApprovalFocusTarget | null>(null)
let dispose: (() => void) | undefined

export function cancelApprovalFocus(): void {
  dispose?.()
  dispose = undefined
  $approvalFocusTarget.set(null)
}

export function requestApprovalFocus(
  storedSessionId: string,
  options: ApprovalFocusOptions,
  isCurrent: () => boolean
): void {
  cancelApprovalFocus()

  if (
    options.focus !== 'approval' ||
    !options.requestId ||
    options.refreshInPlace ||
    options.intent === 'window' ||
    !isCurrent()
  ) {
    return
  }

  const hash = window.location.hash
  const onNavigation = () => {
    if (window.location.hash !== hash) {
      cancelApprovalFocus()
    }
  }
  // Cold resumes may replay pending approvals after the route has painted. Bound
  // that wait, and yield immediately to any newer user interaction/navigation.
  const timer = window.setTimeout(cancelApprovalFocus, 10_000)
  window.addEventListener('hashchange', onNavigation)
  window.addEventListener('pointerdown', cancelApprovalFocus, true)
  window.addEventListener('keydown', cancelApprovalFocus, true)
  dispose = () => {
    window.clearTimeout(timer)
    window.removeEventListener('hashchange', onNavigation)
    window.removeEventListener('pointerdown', cancelApprovalFocus, true)
    window.removeEventListener('keydown', cancelApprovalFocus, true)
  }
  $approvalFocusTarget.set({ storedSessionId, requestId: options.requestId, isCurrent })
}
