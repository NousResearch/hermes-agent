/**
 * Live active-work wait state for backend updates (`HADESK-425`).
 *
 * Kept separate from `store/updates.ts` so pre-flight inspection, structured
 * active-work rows, cancel/force tracking, and statusbar hints stay cohesive
 * without adding branching to the core apply loop.
 */

import { atom } from 'nanostores'

import { type ResolvedOwner, resolveOwnerNow } from '@/api/client'
import { cancelHermesUpdate, getUpdateActiveWork } from '@/hermes'
import { $connection } from '@/store/session'
import type { ActionStatusResponse, UpdateActiveWorkUnit } from '@/types/hermes'

export type BackendUpdateOwnerMode = 'local' | 'remote' | null

export interface BackendUpdateWaitState {
  waitingForIdle: boolean
  canCancel: boolean
  waitRemainingS: number | null
  activeWork: readonly UpdateActiveWorkUnit[]
  cancelling: boolean
  forcing: boolean
  cancelError: string | null
  actionId: string | null
  owner: ResolvedOwner | null
  ownerMode: BackendUpdateOwnerMode
  preflightWork: readonly UpdateActiveWorkUnit[]
  preflightLoading: boolean
  preflightInstallPending: boolean
  preflightOwner: ResolvedOwner | null
  preflightOwnerMode: BackendUpdateOwnerMode
}

const INITIAL_WAIT: BackendUpdateWaitState = {
  waitingForIdle: false,
  canCancel: false,
  waitRemainingS: null,
  activeWork: [],
  cancelling: false,
  forcing: false,
  cancelError: null,
  actionId: null,
  owner: null,
  ownerMode: null,
  preflightWork: [],
  preflightLoading: false,
  preflightInstallPending: false,
  preflightOwner: null,
  preflightOwnerMode: null
}

export const $backendUpdateWait = atom<BackendUpdateWaitState>(INITIAL_WAIT)

// Incremented whenever the user explicitly cancels a waiting update so the
// active poll loop exits quietly instead of painting a false error modal.
let cancelGeneration = 0

export function backendWaitCancelGeneration(): number {
  return cancelGeneration
}

export function bumpBackendWaitCancelGeneration(): number {
  cancelGeneration += 1

  return cancelGeneration
}

export function setBackendUpdateWaitOwner(owner: ResolvedOwner | null, ownerMode: BackendUpdateOwnerMode): void {
  const current = $backendUpdateWait.get()
  $backendUpdateWait.set({ ...current, owner, ownerMode })
}

export function setBackendUpdateActionId(actionId: string | null): void {
  const current = $backendUpdateWait.get()

  if (current.actionId === actionId) {
    return
  }

  $backendUpdateWait.set({ ...current, actionId })
}

export function setBackendUpdateWaitError(message: string | null): void {
  const current = $backendUpdateWait.get()

  if (current.cancelError === message) {
    return
  }

  $backendUpdateWait.set({ ...current, cancelError: message })
}

export function setBackendUpdatePreflightInstallPending(pending: boolean): void {
  const current = $backendUpdateWait.get()

  if (current.preflightInstallPending === pending) {
    return
  }

  $backendUpdateWait.set({ ...current, preflightInstallPending: pending })
}

export function resetBackendUpdateWait(options?: { keepPreflight?: boolean }): void {
  const current = $backendUpdateWait.get()

  $backendUpdateWait.set({
    ...INITIAL_WAIT,
    preflightWork: options?.keepPreflight ? current.preflightWork : [],
    preflightInstallPending: options?.keepPreflight ? current.preflightInstallPending : false,
    preflightOwner: options?.keepPreflight ? current.preflightOwner : null,
    preflightOwnerMode: options?.keepPreflight ? current.preflightOwnerMode : null
  })
}

export function clearBackendUpdatePreflight(): void {
  const current = $backendUpdateWait.get()

  if (
    current.preflightWork.length === 0 &&
    !current.preflightLoading &&
    !current.preflightInstallPending &&
    !current.preflightOwner
  ) {
    return
  }

  $backendUpdateWait.set({
    ...current,
    preflightWork: [],
    preflightLoading: false,
    preflightInstallPending: false,
    preflightOwner: null,
    preflightOwnerMode: null
  })
}

export function ingestBackendWaitStatus(status: ActionStatusResponse): void {
  const current = $backendUpdateWait.get()

  // Pin the followed action ID: if another tab replaced this action with a newer
  // one between polls, retire our controls rather than transferring confirmation.
  if (current.actionId && status.action_id && status.action_id !== current.actionId) {
    $backendUpdateWait.set({
      ...current,
      waitingForIdle: false,
      canCancel: false,
      waitRemainingS: null,
      activeWork: [],
      forcing: false,
      cancelError: null
    })

    return
  }

  const cancelling = Boolean(status.running && status.cancelling)
  const waitingForIdle = !cancelling && Boolean(status.running && status.waiting_for_idle)
  const canCancel = !cancelling && Boolean(status.running && status.can_cancel)
  const waitRemainingS =
    waitingForIdle && typeof status.wait_remaining_s === 'number' && Number.isFinite(status.wait_remaining_s)
      ? Math.max(0, Math.round(status.wait_remaining_s))
      : null
  const activeWork = Array.isArray(status.active_work) ? status.active_work : []

  if (cancelling) {
    // Another tab's accepted Cancel won the gate: record pending-exit locally so our
    // polling loop returns CANCELLED_RESULT on exit instead of fanning out Update Everything.
    cancelPendingExit = true
  }

  $backendUpdateWait.set({
    ...current,
    waitingForIdle,
    canCancel,
    cancelling: cancelling || current.cancelling,
    waitRemainingS,
    activeWork,
    actionId: current.actionId ?? status.action_id ?? null,
    forcing: waitingForIdle ? current.forcing : false,
    cancelError: waitingForIdle || canCancel ? current.cancelError : null
  })
}

let preflightRequestSeq = 0
let backendInstallIntentGeneration = 0

export function nextBackendInstallIntent(): number {
  return ++backendInstallIntentGeneration
}

export function invalidateBackendInstallIntent(): void {
  backendInstallIntentGeneration += 1
}

export function isCurrentBackendInstallIntent(intentGen: number): boolean {
  return intentGen === backendInstallIntentGeneration
}

export async function refreshBackendUpdatePreflight(
  owner?: ResolvedOwner,
  ownerMode?: BackendUpdateOwnerMode
): Promise<readonly UpdateActiveWorkUnit[]> {
  const seq = ++preflightRequestSeq
  const resolvedOwner = owner ?? resolveOwnerNow()
  const resolvedMode = ownerMode ?? $connection.get()?.mode ?? null
  $backendUpdateWait.set({
    ...$backendUpdateWait.get(),
    preflightLoading: true,
    preflightOwner: resolvedOwner,
    preflightOwnerMode: resolvedMode
  })

  try {
    const response = await getUpdateActiveWork(resolvedOwner)
    const items = Array.isArray(response?.active_work) ? response.active_work : []

    if (seq === preflightRequestSeq) {
      $backendUpdateWait.set({
        ...$backendUpdateWait.get(),
        preflightLoading: false,
        preflightWork: items,
        preflightOwner: resolvedOwner,
        preflightOwnerMode: resolvedMode
      })
    }

    return items
  } catch {
    if (seq === preflightRequestSeq) {
      $backendUpdateWait.set({
        ...$backendUpdateWait.get(),
        preflightLoading: false,
        preflightWork: [],
        preflightOwner: resolvedOwner,
        preflightOwnerMode: resolvedMode
      })
    }

    return []
  }
}

let pendingCancelPromise: Promise<{ ok: boolean; pendingExit?: boolean; error?: string }> | null = null
let cancelPendingExit = false

export function isBackendCancelPendingExit(): boolean {
  return cancelPendingExit
}

export function clearBackendCancelPendingExit(): void {
  cancelPendingExit = false
}

export async function awaitPendingBackendCancel(): Promise<boolean> {
  if (cancelPendingExit) {
    return true
  }

  if (!pendingCancelPromise) {
    return false
  }

  const outcome = await pendingCancelPromise.catch(() => ({ ok: false }))

  return Boolean(outcome?.ok)
}

export function requestCancelBackendUpdate(
  owner?: ResolvedOwner,
  actionId?: string
): Promise<{ ok: boolean; pendingExit?: boolean; error?: string }> {
  const current = $backendUpdateWait.get()

  if (current.cancelling) {
    return pendingCancelPromise ?? Promise.resolve({ ok: cancelPendingExit, pendingExit: cancelPendingExit })
  }

  const targetOwner = owner ?? current.owner ?? undefined
  const targetActionId = actionId ?? current.actionId ?? undefined
  $backendUpdateWait.set({ ...current, cancelling: true, cancelError: null })

  const run = (async () => {
    try {
      const response = await cancelHermesUpdate(
        targetOwner || targetActionId ? { owner: targetOwner, actionId: targetActionId } : undefined
      )

      if (response?.cancelled && response.pending_exit) {
        // Cancel won the gate, but the updater is still rolling back gateways: suppress follow-up
        // legs immediately and keep polling until the updater actually exits.
        cancelPendingExit = true
        $backendUpdateWait.set({ ...$backendUpdateWait.get(), cancelling: true, canCancel: false })

        return { ok: true, pendingExit: true }
      }

      if (response?.cancelled) {
        cancelPendingExit = false
        bumpBackendWaitCancelGeneration()
        resetBackendUpdateWait()

        return { ok: true, pendingExit: false }
      }

      $backendUpdateWait.set({ ...$backendUpdateWait.get(), cancelling: false })

      return { ok: false }
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error)
      $backendUpdateWait.set({
        ...$backendUpdateWait.get(),
        cancelling: false,
        canCancel: false,
        cancelError: message
      })

      return { ok: false, error: message }
    }
  })().finally(() => {
    if (pendingCancelPromise === run) {
      pendingCancelPromise = null
    }
  })

  pendingCancelPromise = run

  return run
}

export function setBackendUpdateForcing(forcing: boolean): void {
  const current = $backendUpdateWait.get()

  if (current.forcing === forcing) {
    return
  }

  $backendUpdateWait.set({ ...current, forcing })
}

export function formatWaitDuration(seconds: number | null | undefined): string {
  if (typeof seconds !== 'number' || !Number.isFinite(seconds) || seconds < 0) {
    return ''
  }

  const total = Math.round(seconds)

  if (total < 60) {
    return `${total}s`
  }

  const minutes = Math.floor(total / 60)

  if (minutes < 60) {
    return `${minutes}m`
  }

  const hours = Math.floor(minutes / 60)
  const remMinutes = minutes % 60

  return remMinutes > 0 ? `${hours}h ${remMinutes}m` : `${hours}h`
}
