/**
 * Live active-work wait state for backend updates (`HADESK-425`).
 *
 * Kept separate from `store/updates.ts` so pre-flight inspection, structured
 * active-work rows, cancel/force tracking, and statusbar hints stay cohesive
 * without adding branching to the core apply loop.
 */

import { atom } from 'nanostores'

import { cancelHermesUpdate, getUpdateActiveWork } from '@/hermes'
import type { ActionStatusResponse, UpdateActiveWorkUnit } from '@/types/hermes'

export interface BackendUpdateWaitState {
  waitingForIdle: boolean
  canCancel: boolean
  waitRemainingS: number | null
  activeWork: readonly UpdateActiveWorkUnit[]
  cancelling: boolean
  forcing: boolean
  cancelError: string | null
  preflightWork: readonly UpdateActiveWorkUnit[]
  preflightLoading: boolean
}

const INITIAL_WAIT: BackendUpdateWaitState = {
  waitingForIdle: false,
  canCancel: false,
  waitRemainingS: null,
  activeWork: [],
  cancelling: false,
  forcing: false,
  cancelError: null,
  preflightWork: [],
  preflightLoading: false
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

export function resetBackendUpdateWait(options?: { keepPreflight?: boolean }): void {
  const current = $backendUpdateWait.get()

  $backendUpdateWait.set({
    ...INITIAL_WAIT,
    preflightWork: options?.keepPreflight ? current.preflightWork : []
  })
}

export function clearBackendUpdatePreflight(): void {
  const current = $backendUpdateWait.get()

  if (current.preflightWork.length === 0 && !current.preflightLoading) {
    return
  }

  $backendUpdateWait.set({ ...current, preflightWork: [], preflightLoading: false })
}

export function ingestBackendWaitStatus(status: ActionStatusResponse): void {
  const current = $backendUpdateWait.get()
  const waitingForIdle = Boolean(status.running && status.waiting_for_idle)
  const canCancel = Boolean(status.running && status.can_cancel)
  const waitRemainingS =
    waitingForIdle && typeof status.wait_remaining_s === 'number' && Number.isFinite(status.wait_remaining_s)
      ? Math.max(0, Math.round(status.wait_remaining_s))
      : null
  const activeWork = Array.isArray(status.active_work) ? status.active_work : []

  $backendUpdateWait.set({
    ...current,
    waitingForIdle,
    canCancel,
    waitRemainingS,
    activeWork,
    forcing: waitingForIdle ? current.forcing : false,
    cancelError: canCancel ? current.cancelError : null
  })
}

let preflightRequestSeq = 0

export async function refreshBackendUpdatePreflight(): Promise<readonly UpdateActiveWorkUnit[]> {
  const seq = ++preflightRequestSeq
  $backendUpdateWait.set({ ...$backendUpdateWait.get(), preflightLoading: true })

  try {
    const response = await getUpdateActiveWork()
    const items = Array.isArray(response?.active_work) ? response.active_work : []

    if (seq === preflightRequestSeq) {
      $backendUpdateWait.set({ ...$backendUpdateWait.get(), preflightLoading: false, preflightWork: items })
    }

    return items
  } catch {
    if (seq === preflightRequestSeq) {
      $backendUpdateWait.set({ ...$backendUpdateWait.get(), preflightLoading: false, preflightWork: [] })
    }

    return []
  }
}

export async function requestCancelBackendUpdate(): Promise<{ ok: boolean; error?: string }> {
  const current = $backendUpdateWait.get()

  if (current.cancelling) {
    return { ok: false }
  }

  $backendUpdateWait.set({ ...current, cancelling: true, cancelError: null })

  try {
    const response = await cancelHermesUpdate()

    if (response?.cancelled) {
      bumpBackendWaitCancelGeneration()
      resetBackendUpdateWait()

      return { ok: true }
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
